"""The cold steps of ``ccn-longform``: each calls the library the CLI calls, never the CLI.

Every step reads its inputs from the params and the earlier steps' runner-recorded outputs
(artifact ids), keeps its scratch under ``AAR_WORK_DIR`` (:mod:`~aar.recipes.ccn.scratch`: never
the system temp dir, never the artifact store's disk), removes it on success and failure, stores
what it makes as artifacts, and fails with a typed :class:`~aar.recipes.context.StepFailure` (a
stable code and a fix hint). A worker that is stopping before a step's work began raises
:class:`~aar.recipes.ccn.transcript.StepInterrupted` past the worker, so the claim lapses and the
(idempotent) step is claimed again instead of using an attempt. The transcriber and the laughs
analysis are injectable (:func:`set_transcriber`, :func:`set_laughs_runner`) so tests need no
model and no paid API.

**The agent's plan is checked against the run, not trusted** (:func:`check_plan`): before the
render and the export, every source of the submitted plan must be one of the stub's, with the
same media path (and that path inside ``AAR_MEDIA_ROOT``, as the params are checked) and the same
recording, frame size and start timecode, and the plan's frame rate, resolution, kind, project
and timeline must be the stub's. The export's folder and file names come from the stub step's
runner-recorded outputs, never from the plan.
"""

from __future__ import annotations

import json
import os
import signal
import sys
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from aar.analyze.common import input_identity, offset_from_plan
from aar.analyze.errors import AnalyzeError
from aar.analyze.laughs import LaughSettings, analyse_laughs
from aar.analyze.sync import SyncSettings, sync_files
from aar.hub.lessons import lessons_for_guide
from aar.plan.export import ExportError, export_fcpxml, media_map_from_mapping
from aar.plan.inputs import LaughMap, Transcript
from aar.plan.model import EditPlan
from aar.plan.profile import Profile
from aar.plan.render import RenderError, RenderTerminated, render_plan
from aar.plan.stub import StubError, StubSource, build_stub
from aar.qa.report import QAReport
from aar.recipes.ccn import transcript as transcript_mod
from aar.recipes.ccn.export_files import copy_out, export_root, safe_name
from aar.recipes.ccn.faults import (
    ENCODED_PEAK_CHECKS,
    encoded_peak_not_held,
    qa_failure_upstream,
    upstream_failure,
)
from aar.recipes.ccn.guide import artifact_get, build_guide
from aar.recipes.ccn.handoff import NOTES_MIME, NOTES_SUFFIX, handoff_notes, refusal_lines
from aar.recipes.ccn.params import CcnLongformParams, check_hub_file, media_root
from aar.recipes.ccn.scratch import drop_scratch, op_scratch
from aar.recipes.ccn.transcript import (
    StepInterrupted,
    check_cancelled,
    library_timeout,
    media_seconds,
    set_transcriber,
    transcript_cache_key,
    whisper_settings,
)
from aar.recipes.context import StepContext, StepFailure, StepOutput
from aar.recipes.gates import GateResult, qa_gate
from aar.recipes.state import load_state

#: The QA checks a review render must clear. ``size-cap`` is required too, but for a render QA'd
#: at the plan's own kind it is skipped as not applicable (the gate counts that as clear): the
#: review MP4 never leaves the hub, so the 20 MB review-transfer cap does not apply to it.
REQUIRED_QA = (
    "decode",
    "loudness",
    "clipping",
    "longest-silence",
    "size-cap",
    "duration",
    "join-quiet",
)
#: Only the longest silence may warn; a loudness, clipping or join warning fails the gate.
ALLOW_WARN = frozenset({"longest-silence"})
SIZE_CAP_NOTE = (
    "not applied: QA runs at the plan's kind, so the 20 MB review-transfer cap (QA kind review) "
    "does not apply; this review MP4 stays on the hub and reaches the PC through the export share"
)
QA_NOT_REQUIRED = {
    "join-retranscribe": "needs a transcriber in QA; the hub render runs QA without one",
    "caption-coverage": "a long-form plan has no captions",
}
#: The plan source fields that must equal the stub's (produce copies them from the stub).
SOURCE_FIELDS = (
    "media",
    "recording_id",
    "frame_size",
    "start_timecode",
    "start_timecode_rate",
    "part",
    "part_placement",
)
#: And, for a part the stub placed (``part_placement``), where it lies on the recording clock.
PART_FIELDS = ("recording_origin", "duration")
PLAN_FIELDS = ("fps", "resolution", "kind", "project", "timeline")

LaughsRunner = Callable[..., dict[str, Any]]
_LAUGHS: list[LaughsRunner] = [analyse_laughs]


def set_laughs_runner(fn: LaughsRunner | None) -> None:
    """Use ``fn`` (``analyse_laughs``'s signature) for the laughs step; None restores it."""
    _LAUGHS[0] = fn or analyse_laughs


# -- shared helpers ---------------------------------------------------------------------------


def _params(ctx: StepContext) -> CcnLongformParams:
    if not isinstance(ctx.params, CcnLongformParams):
        raise StepFailure("invalid_params", "the params are not ccn-longform params", "")
    return ctx.params


def _profile(ctx: StepContext) -> Profile:
    if ctx.profile is None:
        raise StepFailure(
            "no_profile",
            "the recipe's brief has no loadable rule profile",
            "create the brief with a built-in rule_profile such as ccn",
        )
    return ctx.profile


def _need(ctx: StepContext, step: str, key: str) -> Any:
    value = ctx.needs.get(step, {}).get(key)
    if value is None:
        raise StepFailure("missing_input", f"step {step!r} has no output {key!r}", "")
    return value


def _json_artifact(ctx: StepContext, value: Any, role: str) -> str:
    data = json.dumps(value, indent=1, sort_keys=True).encode("utf-8")
    return ctx.put(data, mime="application/json", meta={"role": role})


def _stub_plan(ctx: StepContext) -> EditPlan:
    return EditPlan.model_validate_json(ctx.get(_need(ctx, "stub", "stub")))


def _transcript(ctx: StepContext) -> Transcript:
    return Transcript.model_validate_json(ctx.get(_need(ctx, "transcript", "transcript")))


def _laughs(ctx: StepContext) -> LaughMap | None:
    map_id = ctx.needs.get("laughs", {}).get("map")
    return None if map_id is None else LaughMap.model_validate_json(ctx.get(map_id))


def _analyze_failure(step: str, exc: AnalyzeError) -> StepFailure:
    """A typed step failure from an analysis error (``transcript_model-missing``...)."""
    return StepFailure(f"{step}_{exc.type}", str(exc), exc.hint)


def _library_failure(step: str, exc: RenderError | ExportError) -> StepFailure:
    """The step failure for a render or export refusal: ``<step>_<code>``, marked upstream when
    :func:`~aar.recipes.ccn.faults.upstream_failure` says the cut caused it."""
    code = f"{step}_{exc.code}"
    upstream = upstream_failure(code, exc.details)
    hint = exc.fix_hint
    if upstream:
        hint = f"{hint}; in the plan: reopen the cut (recipe_reopen cut) and submit a changed one"
    return StepFailure(code, exc.message, hint, upstream=upstream)


def _round(ctx: StepContext) -> int:
    state = load_state(ctx.log, ctx.recipe_node, project_id=ctx.project_id)
    return next((op.round for op in state.ops if op.op_id == ctx.op_node), state.current_round())


# -- 1. stub ----------------------------------------------------------------------------------


def stub_step(ctx: StepContext) -> StepOutput:
    """Build the plan stub from the params' sources (``aar.plan.stub``) and store it."""
    params = _params(ctx)
    brief = ctx.brief
    if brief is None:
        raise StepFailure(
            "no_brief", "the recipe has no typed brief", "create it with brief_create"
        )
    if brief.kind != params.kind:
        raise StepFailure(
            "kind_mismatch",
            f"the brief is a {brief.kind}, the params ask for a {params.kind}",
            "make the params' kind the brief's",
        )
    check_cancelled(ctx)
    sources = [
        StubSource(s.path, camera=s.camera, shot_size=s.shot_size, id=s.id, part=s.part)
        for s in params.sources
    ]
    extra_sources = [
        StubSource(s.path, camera=s.camera, shot_size=s.shot_size, id=s.id)
        for s in params.extra_sources
    ]
    try:  # before the probes: a file replaced while they run differs at the render
        identities = [
            input_identity(Path(s.path)) for s in [*params.sources, *params.extra_sources]
        ]
    except OSError as exc:
        raise StepFailure(
            "stub_unreadable", f"cannot stat a source: {exc}", "check the file"
        ) from None
    try:
        result = build_stub(
            sources,
            recording_id=params.recording_id,
            project=brief.show,
            timeline=params.timeline,
            kind=params.kind,
            profile=brief.rule_profile,
            allow_unknown_timecode=params.allow_unknown_timecode,
            placement=params.part_placement,
            extra_sources=extra_sources,
        )
    except StubError as exc:
        raise StepFailure(f"stub_{exc.code}", exc.message, exc.hint) from None
    text = result.plan.model_dump_json(indent=2, exclude_none=True) + "\n"
    stub_id = ctx.put(text.encode("utf-8"), mime="application/json", meta={"role": "stub"})
    trim = params.pause_trim_on()
    report = result.report
    # the stub lists the reference camera's parts first: identities go by path, not position
    every = [*params.sources, *params.extra_sources]
    by_path = {s.path: identity for s, identity in zip(every, identities, strict=True)}
    fps = result.plan.fps

    def sec(frames: int) -> float:
        return round(fps.seconds(frames), 3)

    parts = [
        {
            "id": part["id"],
            "part": part["part"],
            "start_s": sec(part["recording_origin"]),
            "end_s": sec(part["recording_origin"] + part["duration"]),
            "gap_s": sec(part["gap_frames"]),
            "placement": part["placement"],
        }
        for part in report["parts"]
    ]
    outputs: dict[str, Any] = {
        "stub": stub_id,
        "project": result.plan.project,
        "timeline": result.plan.timeline,
        "fps": report["fps"],
        "resolution": report["resolution"],
        "recording_id": params.recording_id,
        "reference": result.plan.sources[0].id,
        "cameras": len(report["cameras"]),
        "camera_labels": report["cameras"],
        "sources": [
            {
                "id": s["id"],
                "camera": s["camera"],
                "duration": s["duration"],
                "start_timecode": (s["start_timecode"] or {}).get("timecode"),
                **({"part": s["part"]} if s["part"] is not None else {}),
                **by_path[_param_path(params, s["media"])],
            }
            for s in report["sources"]
        ],
        # the reference camera's files, in recording seconds (none for one file)
        "parts": parts,
        "part_placement": report["part_placement"],
        "unknown_timecode": report["unknown_timecode"],
        "pause_trim": "on" if trim else "off",
        "pause_trim_flag": "--pause-trim" if trim else "--no-pause-trim",
        "warnings": [w["code"] for w in report["warnings"]][:20],
    }
    if params.fusion_templates:
        outputs["fusion_templates"] = list(params.fusion_templates)
    return StepOutput(outputs=outputs, artifact_ids=(stub_id,))


def _param_path(params: CcnLongformParams, media: str) -> str:
    """The params path a stub source's (absolute) media path came from."""
    for source in [*params.sources, *params.extra_sources]:
        if source.path == media or os.path.abspath(source.path) == media:
            return source.path
    raise StepFailure("stub_invalid_stub", f"the stub names a file not in the params: {media}", "")


# -- 2. sync ----------------------------------------------------------------------------------


def sync_step(ctx: StepContext) -> StepOutput:
    """``aar.analyze.sync`` of every other source against the reference, as the CLI does."""
    stub = _stub_plan(ctx)
    media = [s for s in stub.sources if s.recording_id == _params(ctx).recording_id]
    if len(media) < 2:
        return StepOutput(
            outputs={"synced": False, "report": None, "reason": "one source: nothing to sync"}
        )
    # The reference camera's other parts are placed by the stub, never synced (S24a): each other
    # camera syncs against the reference's first file. Several-file other cameras are S24b.
    reference = media[0]
    others = [s for s in media[1:] if reference.part is None or s.camera != reference.camera]
    if not others:
        return StepOutput(
            outputs={
                "synced": False,
                "report": None,
                "reason": "one camera: its files are placed by the stub, nothing to sync",
            }
        )
    check_cancelled(ctx)
    fps = Fraction(stub.fps.num, stub.fps.den)
    index = {s.id: i for i, s in enumerate(stub.sources)}
    longest = max((media_seconds(stub, index[s.id]) or 0.0) for s in (reference, *others)) or None
    try:
        report = sync_files(
            reference.media,
            [s.media for s in others],
            fps=fps,
            ref_origin=0,
            settings=SyncSettings(timeout_s=library_timeout(ctx, longest)),
        )
    except AnalyzeError as exc:
        raise _analyze_failure("sync", exc) from None
    pairs = [
        {
            "file": pair.get("file"),
            "status": pair.get("status"),
            "suggested_recording_origin": pair.get("suggested_recording_origin"),
        }
        for pair in report["pairs"]
    ]
    if not report["ok"]:
        bad = [f"{p['file']} ({p['status']})" for p in pairs if p["status"] != "ok"]
        raise StepFailure(
            "sync_not_ok",
            "these files did not sync against the reference: " + ", ".join(bad),
            "check that they hold the same performance (aar analyze sync shows the candidates), "
            "or remove them from the run",
        )
    report_id = _json_artifact(ctx, report, "sync")
    return StepOutput(
        outputs={"synced": True, "report": report_id, "pairs": pairs}, artifact_ids=(report_id,)
    )


# -- 3. transcript ----------------------------------------------------------------------------


def transcript_step(ctx: StepContext) -> StepOutput:
    """The reference source's transcript (:mod:`aar.recipes.ccn.transcript`)."""
    _params(ctx)
    return transcript_mod.transcript_step(ctx, _stub_plan(ctx))


# -- 4. laughs --------------------------------------------------------------------------------


def laughs_step(ctx: StepContext) -> StepOutput:
    """``aar.analyze.laughs`` on the reference, only when the params ask (it calls a paid API)."""
    params = _params(ctx)
    if not params.laughs:
        return StepOutput(outputs={"skipped": "not requested", "map": None})
    stub = _stub_plan(ctx)
    reference = stub.sources[0]
    check_cancelled(ctx)
    folder = op_scratch(ctx, "aar-laughs")
    try:
        out, map_out = folder / "laughs.json", folder / "laughs.map.json"
        try:
            report = _LAUGHS[0](
                reference.media,
                out,
                work_dir=folder / "work",
                allow_paid=True,
                settings=LaughSettings(timeout_s=library_timeout(ctx, media_seconds(stub))),
                offset=offset_from_plan(stub, reference.id),
                recording=params.recording_id,
                map_out=map_out,
            )
        except AnalyzeError as exc:
            raise _analyze_failure("laughs", exc) from None
        laughs_id = ctx.put(out.read_bytes(), mime="application/json", meta={"role": "laughs"})
        raw_map = map_out.read_bytes()
        try:
            count = len(LaughMap.model_validate_json(raw_map).laughs)
        except ValidationError as exc:
            raise StepFailure(
                "laughs_invalid", f"the laugh map does not validate: {exc}", ""
            ) from None
        map_id = ctx.put(raw_map, mime="application/json", meta={"role": "laugh-map"})
    finally:
        drop_scratch(folder)
    summary = {k: report.get(k) for k in ("model", "counts") if k in report}
    return StepOutput(
        outputs={"laughs": laughs_id, "map": map_id, "count": count, **summary},
        artifact_ids=(laughs_id, map_id),
    )


# -- 5. guide ---------------------------------------------------------------------------------


def aar_argv() -> list[str]:
    """The argv that runs the worker's own ``aar``: the script beside this interpreter, else
    this interpreter with ``-m aar``. Never a bare ``aar``: the hub's is not on PATH."""
    script = Path(sys.executable).with_name("aar")
    return [str(script)] if script.is_file() else [sys.executable, "-m", "aar"]


def _cut_attempts(state: Any) -> int:
    definition = state.recipe_def
    return definition.step("cut").max_attempts if definition is not None else 3


def guide_step(ctx: StepContext) -> StepOutput:
    """Write the ``cut`` step's full guide (:mod:`aar.recipes.ccn.guide`) as an artifact, with
    the hub paths this worker runs on, this run's input artifact ids, and the lessons a person
    accepted for every show, this client (the brief's rule profile) and this project. The guide is
    built once per run, so a lesson accepted while a run is past this step applies from the next."""
    state = load_state(ctx.log, ctx.recipe_node, project_id=ctx.project_id)
    db = os.path.abspath(ctx.log.path)
    artifacts = os.path.abspath(ctx.store.root)
    aar = aar_argv()
    lessons = lessons_for_guide(
        ctx.log,
        project_id=ctx.project_id,
        client=ctx.brief.rule_profile if ctx.brief else None,
    )
    text = build_guide(
        db=db,
        artifacts=artifacts,
        project_id=ctx.project_id,
        recipe_node=ctx.recipe_node,
        brief_id=state.recipe_data.brief_id if state.recipe_data is not None else None,
        brief=ctx.brief,
        stub=dict(ctx.needs["stub"]),
        sync=dict(ctx.needs["sync"]),
        transcript=dict(ctx.needs["transcript"]),
        laughs=dict(ctx.needs["laughs"]),
        aar=aar,
        python=sys.executable,
        cut_attempts=_cut_attempts(state),
        lessons=lessons,
    )
    guide_id = ctx.put(text.encode("utf-8"), mime="text/markdown", meta={"role": "cut-guide"})
    read = artifact_get(
        aar, guide_id, "guide.md", db=db, artifacts=artifacts, project_id=ctx.project_id
    )
    return StepOutput(
        outputs={"guide": guide_id, "read_guide": read, "db": db, "artifacts": artifacts},
        artifact_ids=(guide_id,),
    )


# -- the agent's plan, checked ------------------------------------------------------------------


def _dump(value: Any) -> Any:
    return value.model_dump(mode="json") if hasattr(value, "model_dump") else value


def check_plan(ctx: StepContext) -> tuple[str, EditPlan]:
    """The submitted plan, when it matches this run's stub (module docstring); else
    ``plan_not_from_stub`` naming each difference."""
    plan_node = _need(ctx, "cut", "plan_node")
    plan = EditPlan.model_validate_json(ctx.get(_need(ctx, "cut", "plan_sha256")))
    stub = _stub_plan(ctx)
    diffs: list[str] = []
    for name in PLAN_FIELDS:
        got, want = _dump(getattr(plan, name)), _dump(getattr(stub, name))
        if got != want:
            diffs.append(f"{name} is {got!r}, the stub's {want!r}")
    known = stub.source_map()
    for source in plan.sources:
        mine = known.get(source.id)
        if mine is None:
            diffs.append(f"source {source.id!r} is not one of the stub's ({', '.join(known)})")
            continue
        fields = SOURCE_FIELDS + (PART_FIELDS if mine.part_placement is not None else ())
        for name in fields:
            got, want = _dump(getattr(source, name)), _dump(getattr(mine, name))
            if got != want:
                diffs.append(f"source {source.id!r} {name} is {got!r}, the stub's {want!r}")
        try:
            check_hub_file(source.media)
        except ValueError as exc:
            diffs.append(f"source {source.id!r}: {exc}")
        else:
            if os.path.realpath(source.media) != os.path.realpath(mine.media):
                diffs.append(f"source {source.id!r} media resolves to another file")
    if diffs:
        raise StepFailure(
            "plan_not_from_stub",
            "the submitted plan does not match this run's stub: " + "; ".join(diffs[:10]),
            "make the plan with aar plan produce from the stub.json the guide fetches, unedited; "
            "reopen the cut (recipe_reopen cut) and submit it",
            upstream=upstream_failure("plan_not_from_stub"),
        )
    _check_media_unchanged(ctx, plan)
    return plan_node, plan


def _check_media_unchanged(ctx: StepContext, plan: EditPlan) -> None:
    """``media_changed`` naming the file when a plan source's size or mtime_ns is not what the
    stub step recorded (a file replaced at the same path since: the transcript the cut was made
    on is not this file's)."""
    recorded = {s.get("id"): s for s in _need(ctx, "stub", "sources")}
    for source in plan.sources:
        want = recorded.get(source.id) or {}
        try:
            now: dict[str, Any] = input_identity(Path(source.media))
        except OSError as exc:
            now = {"error": str(exc)}
        was = {k: want.get(k) for k in ("size", "mtime_ns")}
        if now != was:
            raise StepFailure(
                "media_changed",
                f"{source.media!r} (source {source.id!r}) changed since the stub step: it was "
                f"{was}, it is {now}",
                "a file was replaced at the same path: cancel this run and start a new one, "
                "which builds its stub and transcript from the file as it is now",
            )


# -- 6. render --------------------------------------------------------------------------------


def review_qa_gate(qa: QAReport) -> GateResult:
    """The review render's QA gate: :data:`REQUIRED_QA`, warnings only in :data:`ALLOW_WARN`."""
    return qa_gate(qa, required=REQUIRED_QA, allow_warn=ALLOW_WARN)


def render_step(ctx: StepContext) -> StepOutput:
    """Render the submitted plan with the review preset on the hub, store the MP4 and its report,
    and gate the render's QA (failing checks named). Idempotent: a re-claimed op starts from an
    emptied scratch folder and stores content-addressed artifacts."""
    params = _params(ctx)
    profile = _profile(ctx)
    plan_node, plan = check_plan(ctx)
    transcript = _transcript(ctx)
    laughs = _laughs(ctx)
    check_cancelled(ctx)
    allowed_templates = [Path(p) for p in params.fusion_templates]
    root = media_root()
    folder = op_scratch(ctx, "aar-render")
    try:
        out = folder / f"{safe_name(_need(ctx, 'stub', 'timeline'))}.review.mp4"
        try:
            result = render_plan(
                plan,
                profile,
                out=out,
                preset="review",
                media_root=Path(root) if root is not None else None,
                fusion_templates=allowed_templates,
                transcript=transcript,
                laughs=laughs,
            )
        except RenderError as exc:
            raise _library_failure("render", exc) from None
        except RenderTerminated as exc:
            # The render's SIGTERM handler killed ffmpeg and removed its work dir; the worker's
            # handler is back now: hand it the signal (it stops claiming) and leave the claim to
            # lapse, so the op is claimed again rather than failed (no attempt is used).
            signal.raise_signal(exc.signum)
            raise StepInterrupted(f"the render was stopped by signal {exc.signum}") from None
        report = result.report
        mp4_id = ctx.put(result.out, mime="video/mp4", meta={"role": "review", "file": out.name})
        report_id = _json_artifact(ctx, report, "render-report")
    finally:
        drop_scratch(folder)
    qa = QAReport.model_validate(report["qa"])
    gate = review_qa_gate(qa)
    if not gate.passed:
        failed = [r for r in gate.reasons if not r.passed]
        failing = [f"{r.name} ({r.detail})" for r in failed]
        stored = f"the render and its report are stored (artifacts {mp4_id}, {report_id})"
        loud = report.get("loudness") or {}
        if encoded_peak_not_held(loud) and ENCODED_PEAK_CHECKS & {r.name for r in failed}:
            encoded = loud["encoded"]
            raise StepFailure(
                "qa_failed",
                "the review render failed QA: " + "; ".join(failing) + "; the render could not "
                f"hold the encoded sound under the true-peak maximum: {encoded.get('note')}",
                f"{stored}; the encoder adds the overshoot, which no change to the cut removes, "
                "so the failure is not put on the cut: raise [render] encoded_peak_passes or "
                "encoded_peak_step_db in the rule profile and retry the render (recipe_retry "
                "render), or export the plan (aar plan export) and render it in Resolve",
            )
        # S19f: the cut's only when every failing check ran on the content and judged it; a
        # check that could not run (a timeout, a MediaError, incomplete) is not the plan's.
        if qa_failure_upstream(qa, [r.name for r in failed]):
            raise StepFailure(
                "qa_failed",
                "the review render failed QA: " + "; ".join(failing),
                f"{stored}; reopen the cut (recipe_reopen cut: recipe_status shows it) and "
                "submit a changed plan",
                upstream=True,
            )
        raise StepFailure(
            "qa_failed",
            "the review render failed QA: " + "; ".join(failing),
            f"{stored}; a QA check could not run or could not check everything (the report "
            "says which and why), so the failure is not put on the cut: retry the render "
            "(recipe_retry render) once the cause is fixed",
        )
    loudness = report.get("loudness") or {}
    return StepOutput(
        outputs={
            "subject_node": plan_node,
            "artifact_ids": [mp4_id],
            # what the gate's review is of: with the rate, the console takes a note's frame
            # from the player (the render plays the timeline frame for frame from 0)
            "review_timeline": _need(ctx, "stub", "timeline"),
            "review_fps": plan.fps.num / plan.fps.den,
            "review_mp4": mp4_id,
            "render_report": report_id,
            "sha256": report["sha256"],
            "size_bytes": report["size_bytes"],
            "duration_s": report["timeline"]["duration_s"],
            "qa_status": qa.status,
            "qa": gate.to_dict(),
            "qa_unchecked": list(qa.unchecked),
            "qa_not_required": QA_NOT_REQUIRED,
            "size_cap": SIZE_CAP_NOTE,
            "loudness": {
                k: loudness.get(k)
                for k in (
                    "target_lufs",
                    "output",
                    "gain_db",
                    "limiter_reduction_db",
                    "warning",
                    "encoded",
                )
                if k in loudness
            },
        },
        artifact_ids=(mp4_id, report_id),
    )


# -- 7. export --------------------------------------------------------------------------------


def export_step(ctx: StepContext) -> StepOutput:
    """Export the submitted plan as FCPXML with the params' media map, store it, its report and
    the handoff notes (:mod:`.handoff`), and copy the review MP4, the notes and the FCPXML to
    ``AAR_EXPORT_DIR/<project>/<timeline>/``, named from the stub step's runner-recorded outputs.
    The copy is the step's purpose: an unset ``AAR_EXPORT_DIR`` fails it before any work."""
    export_root()
    params = _params(ctx)
    profile = _profile(ctx)
    _plan_node, plan = check_plan(ctx)
    check_cancelled(ctx)
    try:
        result = export_fcpxml(
            plan,
            profile,
            media_map=media_map_from_mapping(params.media_map),
            transcript=_transcript(ctx),
            laughs=_laughs(ctx),
            allow_unknown_timecode=params.allow_unknown_timecode,
        )
    except ExportError as exc:
        raise _library_failure("export", exc) from None
    from aar.recipes.ccn.media_check import media_evidence

    result.report["media_evidence"] = media_evidence(result.report["media"])
    fcpxml_id = ctx.put(
        result.fcpxml.encode("utf-8"), mime="application/xml", meta={"role": "fcpxml"}
    )
    review_mp4 = _need(ctx, "render", "review_mp4")
    project, timeline = _need(ctx, "stub", "project"), _need(ctx, "stub", "timeline")
    round_ = _round(ctx)
    loudness = ctx.needs.get("render", {}).get("loudness")
    from aar.recipes.ccn.export_files import _folder

    return_dir = _folder(
        export_root().resolve(),
        ["returns", safe_name(ctx.recipe_node), f"r{round_}", safe_name(ctx.op_node)],
    )
    result.report["return_directory"] = str(return_dir.relative_to(export_root().resolve()))
    report_id = _json_artifact(ctx, result.report, "export-report")
    # S25d: everything the library route does, in one guarded region (library_route): from
    # here on only its finished, plain results are used, so no library fault can fail the step.
    library = library_route(ctx, params, plan, project, round_)
    notes = handoff_notes(
        project=project,
        timeline=timeline,
        round_=round_,
        report=result.report,
        report_id=report_id,
        loudness=loudness if isinstance(loudness, dict) else None,
        library=None if library is None else library.notes,
    )
    notes_id = ctx.put(notes.encode("utf-8"), mime=NOTES_MIME, meta={"role": "handoff-notes"})
    fusion_id: str | None = None
    if "fusion" in result.report:
        fusion_id = _json_artifact(ctx, result.report["fusion"], "fusion-manifest")
    # The FCPXML last: it is in the share only once the video and the notes are (export_files).
    if fusion_id is not None:
        copy = copy_out(
            ctx,
            project,
            timeline,
            round_,
            [
                (".review.mp4", review_mp4),
                (NOTES_SUFFIX, notes_id),
                (".fusion.json", fusion_id),
                (".fcpxml", fcpxml_id),
            ],
        )
        (
            copy["review_mp4"],
            copy["handoff_notes"],
            copy["fusion_manifest"],
            copy["fcpxml"],
        ) = copy.pop("files")
    else:
        copy = copy_out(
            ctx,
            project,
            timeline,
            round_,
            [(".review.mp4", review_mp4), (NOTES_SUFFIX, notes_id), (".fcpxml", fcpxml_id)],
        )
        copy["review_mp4"], copy["handoff_notes"], copy["fcpxml"] = copy.pop("files")
    outputs: dict[str, Any] = {
        "desktop_return": {
            "directory": str(return_dir),
            "request": {
                "recipe_node": ctx.recipe_node,
                "round": round_,
                "plan_sha256": _need(ctx, "cut", "plan_sha256"),
                "media_map": params.media_map,
                "timeline": timeline,
            },
        },
        "fcpxml": fcpxml_id,
        "export_report": report_id,
        "handoff_notes": notes_id,
        # Shown to the reviewer on the gate's review card (the engine's review_attachments).
        "review_attachments": [notes_id],
        "assets": [m.get("src") for m in result.report.get("media", [])][:16],
        "copy": copy,
    }
    artifacts: tuple[str, ...] = (fcpxml_id, report_id, notes_id)
    if fusion_id is not None:
        outputs["fusion_manifest"] = fusion_id
        artifacts = (fcpxml_id, report_id, notes_id, fusion_id)
    if library is not None:
        outputs["library_handoff"] = library.record
        artifacts = (*artifacts, *library.artifacts)
        if library.warnings:
            outputs["warnings"] = [dict(w) for w in library.warnings]
    return StepOutput(outputs=outputs, artifact_ids=artifacts)


@dataclass(frozen=True)
class LibraryRoute:
    """What the export step's library route made (S25d), finished and plain: the record for the
    step's result (``library_handoff``), the notes' section, the warnings and the artifacts. The
    export step only reads these, so nothing it does with them can fail for the library."""

    record: dict[str, Any]
    notes: tuple[str, ...]
    warnings: tuple[dict[str, str], ...] = ()
    artifacts: tuple[str, ...] = ()


#: The fix hint of a library route that failed.
LIBRARY_FAILED_HINT = "report it with the run's id; the FCPXML hand-off is unaffected"


def library_route(
    ctx: StepContext, params: CcnLongformParams, plan: EditPlan, project: str, round_: int
) -> LibraryRoute | None:
    """The library hand-off (:mod:`.library_handoff`), None when the params name no library.

    **One guarded region.** Everything the library route does in the export step runs inside
    this function's one ``try``: reading the inputs and the params' files, the snapshot folder,
    the export, storing its report, the record and the notes' section. No :class:`Exception`
    leaves it (a ``StepFailure`` included): a refusal is the export's typed record, anything
    else the refusal ``library_failed`` with the error's type and message and the stage it
    happened at (and the project's folder if one was already placed). The FCPXML, review video
    and notes are then published as without a library.

    ``KeyboardInterrupt`` and ``SystemExit`` (the worker stopping: ``StepInterrupted`` is a
    ``KeyboardInterrupt``) are not caught: the step records no result, its claim lapses and the
    step is claimed and run again from the start, FCPXML included (DESIGN "Library hand-off and
    pickup (S25d)")."""
    if params.library is None:
        return None
    progress: dict[str, Any] = {"stage": "starting"}
    try:
        return _library_route(ctx, params, plan, project, round_, progress)
    except Exception as exc:  # the rule: a library fault never fails the export step
        return _library_failed(ctx, params, round_, progress, exc)


def _library_route(
    ctx: StepContext,
    params: CcnLongformParams,
    plan: EditPlan,
    project: str,
    round_: int,
    progress: dict[str, Any],
) -> LibraryRoute:
    """The library route's work; called only inside :func:`library_route`'s guard."""
    from aar.recipes.ccn.handoff import library_lines
    from aar.recipes.ccn.library_handoff import hand_over

    lib = params.library
    assert lib is not None
    progress["stage"] = "checking for a stop"
    check_cancelled(ctx)
    progress["stage"] = "reading the run's plan, profile, transcript and laughs"
    plan_sha256 = _need(ctx, "cut", "plan_sha256")
    profile = _profile(ctx)
    transcript = _transcript(ctx)
    laughs = _laughs(ctx)
    progress["stage"] = "writing the library project"
    record, report = hand_over(
        lib,
        plan=plan,
        plan_sha256=plan_sha256,
        profile=profile,
        media_map=params.media_map,
        project=project,
        round_=round_,
        transcript=transcript,
        laughs=laughs,
        progress=progress,
    )
    artifacts: tuple[str, ...] = ()
    if report is not None:
        progress["stage"] = "storing the library export report"
        record["report"] = _json_artifact(ctx, report, "library-export-report")
        artifacts = (record["report"],)
    record["round"] = round_
    record["recipe_node"] = ctx.recipe_node
    record["media_map"] = params.media_map
    progress["stage"] = "writing the notes' library section"
    notes = tuple(library_lines(record))
    progress["stage"] = "checking the hand-off's record"
    json.dumps(record, allow_nan=False)  # a step output: JSON only
    if not all(isinstance(line, str) for line in notes):
        raise TypeError("the notes' library section is not text")
    warnings: tuple[dict[str, str], ...] = ()
    if record["status"] != "placed":
        error = record["error"]
        warnings = (
            {
                "code": f"library_{error['code']}",
                "message": error["message"],
                "fix_hint": error["hint"],
            },
        )
    return LibraryRoute(record=record, notes=notes, warnings=warnings, artifacts=artifacts)


def _library_failed(
    ctx: StepContext,
    params: CcnLongformParams,
    round_: int,
    progress: dict[str, Any],
    exc: Exception,
) -> LibraryRoute:
    """The refusal ``library_failed`` for ``exc``, caught by :func:`library_route`'s guard;
    plain text operations only, and a fixed text if even they fail."""
    from aar.recipes.textutil import safe_str

    kind = type(exc).__name__
    try:
        lib = params.library
        assert lib is not None
        label = lib.label or Path(lib.folder).name
        message = (
            f"the library hand-off failed while {progress.get('stage')} ({kind}: {safe_str(exc)})"
        )[:1500]
        placed = progress.get("placed")
        if placed:
            message += (
                f"; the project {str(placed)[:300]!r} was already placed in the library: it is "
                "not recorded, so its saves are not picked up"
            )
        record: dict[str, Any] = {
            "status": "refused",
            "library": lib.folder,
            "label": label,
            "error": {"code": "library_failed", "message": message, "hint": LIBRARY_FAILED_HINT},
            "round": round_,
            "recipe_node": ctx.recipe_node,
            "media_map": dict(params.media_map),
        }
        notes = tuple(refusal_lines(label, "library_failed", message, LIBRARY_FAILED_HINT))
    except Exception as again:  # the last resort: fixed text naming both errors' types
        message = (
            f"the library hand-off failed ({kind}), and so did describing it "
            f"({type(again).__name__})"
        )
        record = {
            "status": "refused",
            "error": {"code": "library_failed", "message": message, "hint": LIBRARY_FAILED_HINT},
        }
        notes = (
            "",
            "LIBRARY PROJECT: NOT WRITTEN",
            f"  {message} [library_failed]",
            "  Nothing is lost: import the FCPXML beside this file as usual (IMPORT above).",
        )
    warning = {
        "code": "library_library_failed",
        "message": message,
        "fix_hint": LIBRARY_FAILED_HINT,
    }
    return LibraryRoute(record=record, notes=notes, warnings=(warning,))


__all__ = [
    "ALLOW_WARN",
    "LIBRARY_FAILED_HINT",
    "REQUIRED_QA",
    "LibraryRoute",
    "aar_argv",
    "check_plan",
    "export_step",
    "guide_step",
    "laughs_step",
    "library_route",
    "render_step",
    "review_qa_gate",
    "safe_name",
    "set_laughs_runner",
    "set_transcriber",
    "stub_step",
    "sync_step",
    "transcript_cache_key",
    "transcript_step",
    "whisper_settings",
]

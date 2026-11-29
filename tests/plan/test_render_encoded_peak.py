"""The encoded sound's true peak, held (render step 5): a lossy AAC encode can overshoot the
processed peak by more than ``[render] true_peak_margin_db`` (1.3 and 1.9 dB on a long live
recording with room microphones), so the render measures the encoded file as QA does and, while
it is over ``[qa] true_peak_max_dbtp`` or clips, limits the sound lower and encodes only the sound
again, at most ``[render] encoded_peak_passes`` times; when that is not enough it says so."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest
from export_support import permissive
from pydantic import ValidationError
from render_support import FFMPEG, Spec, fast, make_media

from aar.plan import render
from aar.plan.cli import _encoded_peak_lines
from aar.plan.model import EditPlan
from aar.plan.profile import Profile, QATargets, RenderSettings, load_profile
from aar.plan.render import RenderResult, render_plan
from aar.plan.render.loudness import encoded_within, next_ceiling

SIZE = (320, 180)
#: Applause-like claps every 0.9 s over a quiet tone: the gain to -22 LUFS pushes them deep into
#: the limiter, and the AAC encode of the limited claps overshoots the ceiling by about 1.4 dB.
CLAPS = Spec("red", 440, 240, tone_dbfs=-30.0, claps=tuple(0.4 + 0.9 * k for k in range(11)))


def _plan(path: Path, **extra: Any) -> EditPlan:
    body = {
        "project": "P",
        "timeline": "T",
        "kind": "longform",
        "fps": "24000/1001",
        "resolution": {"width": SIZE[0], "height": SIZE[1]},
        "profile": "test",
        "sources": [
            {"id": "s", "media": str(path), "duration": CLAPS.frames, "frame_size": list(SIZE)}
        ],
        "segments": [{"source": "s", "src_in": 0, "src_out": CLAPS.frames}],
        **extra,
    }
    return EditPlan.model_validate(body)


def _profile(**render_settings: Any) -> Profile:
    profile = fast(permissive())
    return profile.model_copy(update={"render": profile.render.model_copy(update=render_settings)})


def _video_packets(path: Path) -> list[str]:
    """Every video packet's timestamps, size and hash (the picture as stored, not decoded)."""
    args = ["-hide_banner", "-v", "error", "-i", str(path), "-map", "0:v:0"]
    out = subprocess.run(
        [FFMPEG, *args, "-c", "copy", "-f", "framemd5", "-"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return [line for line in out.splitlines() if line and not line.startswith("#")]


def _checks(result: RenderResult) -> dict[str, dict[str, Any]]:
    return {c["id"]: c for c in result.report["qa"]["checks"]}


@pytest.fixture(scope="module")
def claps(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return make_media(tmp_path_factory.mktemp("claps") / "claps.mov", CLAPS)


@pytest.fixture(scope="module")
def held(claps: Path, tmp_path_factory: pytest.TempPathFactory) -> tuple[RenderResult, list]:
    """The claps rendered with the default passes, and the stage of every ffmpeg the render's
    own module ran (the chunk encodes, the join, the sound's new encodes)."""
    stages: list[str] = []
    real = render.run_ffmpeg

    def spy(args: list[str], stage: str, timeout_s: float, cwd: Path) -> str:
        stages.append(stage)
        return real(args, stage, timeout_s, cwd)

    patch = pytest.MonkeyPatch()
    patch.setattr(render, "run_ffmpeg", spy)
    try:
        out = tmp_path_factory.mktemp("held") / "held.mp4"
        result = render_plan(_plan(claps), _profile(), out=out)
    finally:
        patch.undo()
    return result, stages


@pytest.fixture(scope="module")
def gave_up(claps: Path, tmp_path_factory: pytest.TempPathFactory) -> RenderResult:
    """The same plan with one encode allowed: the overshoot is measured and kept."""
    out = tmp_path_factory.mktemp("gave_up") / "once.mp4"
    return render_plan(_plan(claps), _profile(encoded_peak_passes=1), out=out)


@pytest.mark.slow
def test_an_encode_over_the_true_peak_is_limited_lower_and_its_sound_encoded_again(held) -> None:
    result, stages = held
    loud = result.report["loudness"]
    encoded = loud["encoded"]
    first, last = encoded["passes"][0], encoded["passes"][-1]
    qa = permissive().qa
    # The fixed margin was not enough: processed to -1.5 dBTP, the AAC came out over -1.
    assert first["ceiling_dbtp"] == -1.5
    assert first["true_peak_dbtp"] > qa.true_peak_max_dbtp + 0.3
    # Each new encode's ceiling is the last one less the overshoot and the safety step.
    for before, after in zip(encoded["passes"], encoded["passes"][1:], strict=False):
        assert after["ceiling_dbtp"] == pytest.approx(
            before["ceiling_dbtp"]
            - (before["true_peak_dbtp"] - qa.true_peak_max_dbtp)
            - RenderSettings().encoded_peak_step_db
        )
    assert encoded["met"] is True and 2 <= encoded["encodes"] <= 3
    assert last["true_peak_dbtp"] <= qa.true_peak_max_dbtp and last["clipped_samples"] == 0
    assert encoded["ceiling_dbtp"] == last["ceiling_dbtp"] == loud["process_true_peak_dbtp"]
    # QA measures the placed file the same way, and passes it, the loudness still on target.
    checks = _checks(result)
    assert checks["loudness"]["status"] == "pass", checks["loudness"]["message"]
    assert checks["clipping"]["status"] == "pass"
    assert checks["loudness"]["measured"]["true_peak_dbtp"] == round(last["true_peak_dbtp"], 1)
    assert abs(loud["output"]["integrated_lufs"] - qa.longform_lufs) <= qa.lufs_tolerance
    assert checks["duration"]["status"] == "pass"
    # The picture was encoded once; only the sound was encoded again (into the joined picture).
    assert stages.count("encode") == 1 and stages.count("join") == 1
    assert [s for s in stages if s.startswith("sound encode")] == [
        f"sound encode {n}" for n in range(2, encoded["encodes"] + 1)
    ]
    assert not any(n["feature"] == "true_peak" for n in result.report["notes"])


@pytest.mark.slow
def test_the_new_sound_encode_copies_the_picture_packet_for_packet(held, gave_up) -> None:
    result, _ = held
    assert result.report["loudness"]["encoded"]["encodes"] >= 2  # its sound was encoded again
    assert _video_packets(result.out) == _video_packets(gave_up.out)
    assert result.report["timeline"]["audio_samples"] == gave_up.report["timeline"]["audio_samples"]


@pytest.mark.slow
def test_past_the_passes_the_render_says_it_could_not_hold_the_peak(gave_up) -> None:
    loud = gave_up.report["loudness"]
    encoded = loud["encoded"]
    assert encoded["met"] is False and encoded["encodes"] == 1
    peak = encoded["true_peak_dbtp"]
    assert peak > -1.0 and encoded["ceiling_dbtp"] == loud["process_true_peak_dbtp"] == -1.5
    assert f"{peak:.2f} dBTP" in encoded["note"] and "1 encode(s)" in encoded["note"]
    note = next(n for n in gave_up.report["notes"] if n["feature"] == "true_peak")
    assert note["detail"] == encoded["note"] and "encoded_peak_passes" in note["action"]
    # The file is still placed with its report, and QA fails it on what the render measured.
    checks = _checks(gave_up)
    assert gave_up.out.exists() and not gave_up.qa_ok
    assert checks["loudness"]["status"] == "fail"
    assert checks["loudness"]["measured"]["true_peak_dbtp"] == round(peak, 1)


@pytest.mark.slow
def test_a_silent_mix_has_no_peaks_to_hold(claps: Path, tmp_path: Path) -> None:
    plan = _plan(claps, audio_tracks=[{"name": "A1", "mute": True}])
    result = render_plan(plan, _profile(), out=tmp_path / "silent.mp4")
    encoded = result.report["loudness"]["encoded"]
    assert encoded["met"] is None and encoded["encodes"] == 0 and "silent" in encoded["note"]


def test_the_next_ceiling_takes_off_the_overshoot_and_the_step() -> None:
    qa = load_profile("ccn").qa
    settings = RenderSettings()
    # The two runs of the long live recording: -0.2 and +0.4 dBTP encoded from -1.5.
    run1 = {"true_peak_dbtp": -0.2, "sample_peak_dbfs": -0.5, "clipped_samples": 0}
    run2 = {"true_peak_dbtp": 0.4, "sample_peak_dbfs": 0.0, "clipped_samples": 2}
    assert next_ceiling(-1.5, run1, qa, settings) == pytest.approx(-1.5 - 0.8 - 0.3)
    assert next_ceiling(-1.5, run2, qa, settings) == pytest.approx(-1.5 - 1.4 - 0.3)
    assert not encoded_within(run1, qa) and not encoded_within(run2, qa)
    # Clipped samples under a true peak QA would pass still fail, and lower the ceiling by the
    # sample peak's excess over the clip level.
    loose = QATargets.model_validate({**qa.model_dump(), "true_peak_max_dbtp": 0.0})
    clipped = {"true_peak_dbtp": -0.005, "sample_peak_dbfs": -0.004, "clipped_samples": 3}
    assert not encoded_within(clipped, loose)
    assert next_ceiling(-1.0, clipped, loose, settings) == pytest.approx(-1.0 - 0.006 - 0.3)
    within = {"true_peak_dbtp": -1.0, "sample_peak_dbfs": -1.3, "clipped_samples": 0}
    assert encoded_within(within, qa)  # at the maximum is within it, as QA says
    assert not encoded_within({**within, "true_peak_dbtp": None}, qa)  # unmeasured: not shown


def test_the_encoded_peak_settings_and_their_bounds() -> None:
    defaults = RenderSettings()
    assert (defaults.encoded_peak_passes, defaults.encoded_peak_step_db) == (3, 0.3)
    ccn = load_profile("ccn").render
    assert (ccn.encoded_peak_passes, ccn.encoded_peak_step_db) == (3, 0.3)
    for bad in (
        {"encoded_peak_passes": 0},
        {"encoded_peak_passes": 7},
        {"encoded_peak_passes": 2.5},
        {"encoded_peak_step_db": -0.1},
        {"encoded_peak_step_db": 3.5},
        {"encoded_peak_step_db": float("nan")},
    ):
        with pytest.raises(ValidationError):
            RenderSettings.model_validate(bad)


def test_the_cli_summary_gives_the_encoded_peak() -> None:
    held = {"met": True, "encodes": 2, "max_dbtp": -1.0, "true_peak_dbtp": -1.31}
    assert _encoded_peak_lines({**held, "ceiling_dbtp": -2.7}) == [
        "true peak: encoded -1.31 dBTP (max -1), held after 2 encode(s), limiter ceiling -2.7 dBTP"
    ]
    over = {**held, "met": False, "encodes": 1, "true_peak_dbtp": 0.4, "ceiling_dbtp": -1.5}
    assert "NOT held after 1 encode(s)" in _encoded_peak_lines(over)[0]
    assert _encoded_peak_lines({"met": None, "encodes": 0}) == []  # a silent mix
    assert _encoded_peak_lines(None) == []

"""Loudness of a render's mix, to the profile's ``[qa]`` target (S18b, R6 decision, round 2).

Both kinds get the same treatment, with their own target (``[qa] short_lufs`` or
``longform_lufs``): the mix is measured, brought there by **one linear gain** (``target -
integrated``), and a true-peak limiter (``alimiter`` at 192 kHz, so its sample peak follows the
true peak, latency compensated) holds the peaks at ``[qa] true_peak_max_dbtp`` less ``[render]
true_peak_margin_db`` (so the AAC encode stays at or under the maximum). Nothing compresses the
programme: loudnorm's dynamic mode flattened the laugh range on shorts and missed the target on
quiet long-forms with sharp peaks, so it is not used for either kind. The result is measured
again and the gain corrected (at most twice) while it lands more than ``[render]
gain_tolerance_lu`` from the target, since limiting loud peaks lowers the loudness.

The report gives the achieved loudness and the limiter's gain reduction (the true peak the gain
alone would give, less the true peak measured after the limiter), and a warning when that is more
than ``[render] limiter_warn_db`` (3 dB): the material needs a louder recording or a manual
limiter, not more of this one. The exact sample length is kept (``apad`` + ``atrim``: the
resamplers must not pad the tail), and checked. A silent mix is not normalized (there is no
loudness to measure); the report says so and QA's loudness check fails it.

The margin is only a first guess: a lossy encode (AAC) can overshoot the processed peak by more
than it (by 1.3 and 1.9 dB on a long live recording with room microphones). So the render
measures the **encoded** sound as QA does (:func:`measure_encoded`: ebur128's true peak and the
clipped samples) and, while it is over ``[qa] true_peak_max_dbtp`` or clips, lowers the
limiter's ceiling by the measured overshoot plus ``[render] encoded_peak_step_db``
(:func:`next_ceiling`) and processes the sound again (:func:`normalize` with that ``peak``, from
the first pass's output, so the gain loop keeps the loudness on target), at most ``[render]
encoded_peak_passes`` encodes in all. :class:`EncodedPeak` records every pass for the report.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from aar.media import (
    MediaError,
    MediaTimeout,
    count_clipped,
    input_url,
    measure_audio,
    probe,
)
from aar.plan.profile import QATargets, RenderSettings
from aar.plan.render.errors import RenderError
from aar.plan.render.runner import run_ffmpeg

Method = Literal["gain-limiter", "none"]
#: Below this integrated loudness (or -inf) the mix is treated as silent.
SILENT_LUFS = -70.0
#: The mix is rendered at most this many times: the gain, then up to two corrections.
GAIN_PASSES = 3
#: QA's comparison slack for the true peak (``aar.qa.check.evaluate_loudness``).
PEAK_EPS = 1e-9


@dataclass
class EncodedPeak:
    """The encoded sound's peaks, measured after each encode as QA measures them, and whether
    the last encode is at or under ``max_dbtp`` with no clipped sample (``met``; ``None`` when
    it was not checked: a silent mix)."""

    max_dbtp: float
    clip_level_dbfs: float
    passes: list[dict[str, float | int | None]] = field(default_factory=list)
    met: bool | None = None
    note: str | None = None

    def as_dict(self) -> dict[str, Any]:
        last = self.passes[-1] if self.passes else {}
        return {
            "met": self.met,
            "max_dbtp": self.max_dbtp,
            "clip_level_dbfs": self.clip_level_dbfs,
            "encodes": len(self.passes),
            "ceiling_dbtp": last.get("ceiling_dbtp"),
            "true_peak_dbtp": last.get("true_peak_dbtp"),
            "sample_peak_dbfs": last.get("sample_peak_dbfs"),
            "clipped_samples": last.get("clipped_samples"),
            "passes": [dict(p) for p in self.passes],
            "note": self.note,
        }


@dataclass
class LoudnessResult:
    method: Method
    target_lufs: float
    process_true_peak_dbtp: float
    mix: dict[str, float | None]
    output: dict[str, float | None] = field(default_factory=dict)
    gain_db: float | None = None
    passes: int = 0
    limiter_reduction_db: float | None = None
    output_samples: int | None = None
    warning: str | None = None
    note: str | None = None
    encoded: EncodedPeak | None = None
    #: The first pass's gain (from the mix), kept while the sound is processed again.
    first_gain_db: float | None = field(default=None, repr=False)

    def as_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "target_lufs": self.target_lufs,
            "process_true_peak_dbtp": self.process_true_peak_dbtp,
            "mix": self.mix,
            "output": self.output,
            "gain_db": self.gain_db,
            "passes": self.passes,
            "limiter_reduction_db": self.limiter_reduction_db,
            "output_samples": self.output_samples,
            "warning": self.warning,
            "note": self.note,
            "encoded": None if self.encoded is None else self.encoded.as_dict(),
        }

    def retried(self, again: LoudnessResult, settings: RenderSettings) -> None:
        """Take ``again`` (the first pass's output processed once more, to a lower ceiling) as
        the sound: its ceiling, output and gain passes; the gain is the first pass's plus its
        own (so it is still from the mix), and the limiter's reduction and warning are worked out
        again against the mix."""
        if self.first_gain_db is None:
            self.first_gain_db = self.gain_db
        self.process_true_peak_dbtp = again.process_true_peak_dbtp
        self.output = again.output
        self.passes = again.passes
        self.output_samples = again.output_samples
        if self.first_gain_db is not None and again.gain_db is not None:
            self.gain_db = round(self.first_gain_db + again.gain_db, 4)
        self._limiter_report(settings)

    def _limiter_report(self, settings: RenderSettings) -> None:
        self.limiter_reduction_db = None
        self.warning = None
        mix_peak, out_peak = self.mix["true_peak_dbtp"], self.output.get("true_peak_dbtp")
        if mix_peak is None or out_peak is None or self.gain_db is None:
            return
        self.limiter_reduction_db = round(max(0.0, mix_peak + self.gain_db - out_peak), 2)
        if self.limiter_reduction_db > settings.limiter_warn_db:
            self.warning = (
                f"the limiter took {self.limiter_reduction_db:g} dB off the peaks to reach "
                f"{self.target_lufs:g} LUFS (more than {settings.limiter_warn_db:g} dB): the "
                "peaks are far above the programme; check the transients, or limit them by hand"
            )


def _finite(value: float | None) -> float | None:
    return value if value is not None and math.isfinite(value) else None


def _measure_failed(exc: MediaError, what: str, path: Path, stage: str) -> RenderError:
    if isinstance(exc, MediaTimeout):
        return RenderError(
            "render_timeout",
            f"measuring the {what} of {path.name} ran past {exc.timeout_s:g} s",
            "raise [render] timeout_per_media_s or timeout_base_s for this machine",
            stage=stage,
            timeout_s=exc.timeout_s,
        )
    return RenderError(
        "render_failed",
        f"measuring the {what} of {path.name} failed: {exc.summary()}",
        "check ffmpeg; the render's work dir is removed, so rerun to reproduce",
        stage=stage,
    )


def _measure(path: Path, qa: QATargets, timeout_s: float) -> dict[str, float | None]:
    try:
        m = measure_audio(
            path, silence_db=qa.silence_db, silence_min_s=qa.silence_min_s, timeout_s=timeout_s
        )
    except MediaError as exc:
        raise _measure_failed(exc, "loudness", path, "loudness-measure") from None
    return {
        "integrated_lufs": _finite(m.loudness.integrated_lufs),
        "true_peak_dbtp": _finite(m.loudness.true_peak_dbtp),
        "lra_lu": _finite(m.loudness.lra_lu),
    }


def _exact_length(samples: int) -> str:
    return f"apad=whole_len={samples},atrim=end_sample={samples}"


def _write(mix: Path, out: Path, chain: str, stage: str, timeout_s: float, cwd: Path) -> str:
    return run_ffmpeg(
        [
            *("-v", "info", "-y", "-i", input_url(mix), "-map", "0:a:0", "-af", chain),
            *("-c:a", "pcm_f32le", "-rf64", "auto", "-f", "wav", input_url(out)),
        ],
        stage,
        timeout_s,
        cwd,
    )


def _samples(path: Path) -> int | None:
    """The sample count of a written WAV (its duration at 48 kHz)."""
    try:
        info = probe(path)
    except MediaError:
        return None
    stream = info.audio
    duration = None if stream is None else stream.duration_s
    return None if duration is None else round(duration * 48000)


def normalize(
    mix: Path,
    out: Path,
    *,
    kind: str,
    qa: QATargets,
    settings: RenderSettings,
    samples: int,
    timeout_s: float,
    cwd: Path,
    peak: float | None = None,
) -> LoudnessResult:
    """Write ``out``: the mix brought to the kind's loudness target (module docstring), its
    peaks limited to ``peak`` dBTP (default: ``[qa] true_peak_max_dbtp`` less ``[render]
    true_peak_margin_db``)."""
    target = qa.short_lufs if kind == "short" else qa.longform_lufs
    if peak is None:
        peak = qa.true_peak_max_dbtp - settings.true_peak_margin_db
    measured = _measure(mix, qa, timeout_s)
    result = LoudnessResult("gain-limiter", target, peak, measured)
    level = measured["integrated_lufs"]
    if level is None or level <= SILENT_LUFS:
        _write(mix, out, _exact_length(samples), "copy", timeout_s, cwd)
        result.method = "none"
        result.note = "the mix is silent: nothing to measure, so it is not normalized"
        result.output = _measure(out, qa, timeout_s)
        result.output_samples = _samples(out)
        return result
    gain = target - level
    limit = 10 ** (peak / 20)
    for attempt in range(1, GAIN_PASSES + 1):
        chain = (
            f"volume=volume={gain:.4f}dB,aresample=192000,"
            f"alimiter=limit={limit:.6f}:attack={settings.limiter_attack_ms:g}"
            f":release={settings.limiter_release_ms:g}:level=0:latency=1,"
            f"aresample=48000,{_exact_length(samples)}"
        )
        _write(mix, out, chain, "gain-limiter", timeout_s, cwd)
        result.output = _measure(out, qa, timeout_s)
        result.gain_db = round(gain, 4)
        result.passes = attempt
        got = result.output["integrated_lufs"]
        if got is None or abs(got - target) <= settings.gain_tolerance_lu:
            break
        gain += target - got
    result._limiter_report(settings)
    result.output_samples = _samples(out)
    return result


def measure_encoded(path: Path, qa: QATargets, timeout_s: float) -> dict[str, float | int | None]:
    """The encoded sound's peaks, measured as QA's ``loudness`` and ``clipping`` checks measure
    them (``aar.qa.check``): ebur128's true peak and astats' sample peak in one decode, then the
    decoded samples at or above ``[qa] clip_level_dbfs`` counted when the sample peak reaches it."""
    try:
        m = measure_audio(
            path, silence_db=qa.silence_db, silence_min_s=qa.silence_min_s, timeout_s=timeout_s
        )
    except MediaError as exc:
        raise _measure_failed(exc, "encoded peaks", path, "encoded-peak") from None
    true_peak = _finite(m.loudness.true_peak_dbtp)
    sample_peak = _finite(m.stats.peak_level_dbfs)
    clipped = 0
    if sample_peak is not None and sample_peak >= qa.clip_level_dbfs:
        try:
            clipped = count_clipped(
                path, level=10.0 ** (qa.clip_level_dbfs / 20.0), timeout_s=timeout_s
            ).clipped
        except MediaError as exc:
            raise _measure_failed(exc, "clipped samples", path, "encoded-peak") from None
    return {
        "true_peak_dbtp": true_peak,
        "sample_peak_dbfs": sample_peak,
        "clipped_samples": clipped,
    }


def encoded_within(measured: dict[str, float | int | None], qa: QATargets) -> bool:
    """Whether QA's ``loudness`` true-peak test and its ``clipping`` check pass on ``measured``."""
    peak = measured["true_peak_dbtp"]
    return (
        peak is not None
        and peak <= qa.true_peak_max_dbtp + PEAK_EPS
        and not measured["clipped_samples"]
    )


def next_ceiling(
    ceiling: float, measured: dict[str, float | int | None], qa: QATargets, settings: RenderSettings
) -> float:
    """The limiter ceiling for the next encode: ``ceiling`` less what the encode overshot (its
    true peak over ``[qa] true_peak_max_dbtp``, or its sample peak over the clip level when it
    clipped) and ``[render] encoded_peak_step_db``."""
    over = 0.0
    peak = measured["true_peak_dbtp"]
    if isinstance(peak, (int, float)):
        over = max(over, peak - qa.true_peak_max_dbtp)
    sample = measured["sample_peak_dbfs"]
    if measured["clipped_samples"] and isinstance(sample, (int, float)):
        over = max(over, sample - qa.clip_level_dbfs)
    return round(ceiling - over - settings.encoded_peak_step_db, 4)

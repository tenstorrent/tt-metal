# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Metrics: reference-free ones on one output, comparison ones on a test and a reference output.

Names are `<group>.<name>`. Groups: `time` (seconds, always collected), `sanity` (cheap checks that a
video is not blank, frozen or stuck), `quality` (CLIP, VBench, colour statistics; against a reference,
drift: PSNR, SSIM, LPIPS), `artifact` (detectors for flicker, softening and seams; see `video_metrics`),
`acc` (tensor accuracy against a reference). `quality.text.*` scores the text a clip renders against the
words its prompt asks for (`text_fidelity`; only clips whose prompt has `text_targets`). Video metrics
are computed per clip (one clip per seed) and averaged; a `_worst` metric is the worst frame of any clip
(for `quality.text.*`, the worst clip).

Every metric is timed (`EvalTimer`); the harness reports the seconds in result.json as
`eval_timings_s`, so a metric that makes evaluation slow is visible.

`quality.clip` and `quality.vbench.*` are "scored" metrics: `models.tt_dit.vbench_tt.scorer` computes
them from the clips written as MP4, on a Tenstorrent mesh of its own (backend `tt`) or on the CPU
(backend `cpu`, VBench's own models). They are kept apart from the host metrics because the device
scorer cannot share the model's mesh, so the harness decides when they can run (see `harness`).

Heavy dependencies (torch, open_clip, vbench, ttnn) are imported only when a scored metric runs.
"""

from __future__ import annotations

import fnmatch
import math
import os
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from models.tt_dit.utils import video_checks

from . import text_fidelity as tf
from . import video_metrics as vm
from .output import Output
from .spec import ReferenceFreeModelPerfSpec
from .video import write_video

# The VBench dimensions the scorer implements (vbench_tt.scorer.VBENCH_METRICS); `quality.vbench.*`
# with no bounded dimension means all of them.
VBENCH_DIMENSIONS = (
    "subject_consistency",
    "background_consistency",
    "motion_smoothness",
    "dynamic_degree",
    "imaging_quality",
    "temporal_flickering",
    "aesthetic_quality",
    "overall_consistency",
    # VBench's prompt suite: each scores only clips made from that dimension's VBench prompts.
    "object_class",
    "multiple_objects",
    "color",
    "spatial_relationship",
    "human_action",
)
SAMPLED_FRAMES = 8  # frames per clip for colour statistics, evenly spaced
CLIP = "quality.clip"
VBENCH_PREFIX = "quality.vbench."
SCORER_BACKENDS = ("tt", "cpu")


class MetricError(RuntimeError):
    pass


class EvalTimer:
    """Wall seconds spent per metric (or step), summed over clips. Timers nest, and each counts only its
    own time: a step timed inside a metric is not counted twice, so the seconds add up to the total."""

    def __init__(self) -> None:
        self.seconds: dict[str, float] = {}
        self._inner: list[float] = []  # per open timer, the seconds its nested timers took

    @contextmanager
    def __call__(self, name: str) -> Iterator[None]:
        started = time.perf_counter()
        self._inner.append(0.0)
        try:
            yield
        finally:
            elapsed = time.perf_counter() - started
            self.seconds[name] = self.seconds.get(name, 0.0) + elapsed - self._inner.pop()
            if self._inner:
                self._inner[-1] += elapsed

    def rounded(self) -> dict[str, float]:
        out = {name: round(seconds, 3) for name, seconds in sorted(self.seconds.items(), key=lambda kv: -kv[1])}
        out["total"] = round(sum(self.seconds.values()), 3)
        return out


def _wanted(name: str, patterns: Iterable[str]) -> bool:
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns)


def _frames(clip: Any) -> np.ndarray:
    clip = np.asarray(clip)
    return clip[None] if clip.ndim == 3 else clip  # an image is a one-frame clip


# ----------------------------------------------------------------------------- timing


def timing_metrics(timings: dict[str, float]) -> dict[str, float]:
    """Section seconds as `time.<section>_s`; the whole call ("run") is `time.total_s`."""
    return {("time.total_s" if name == "run" else f"time.{name}_s"): seconds for name, seconds in timings.items()}


# ----------------------------------------------------------------------------- frame helpers


def _sample(clip: np.ndarray, count: int = SAMPLED_FRAMES) -> np.ndarray:
    if clip.ndim == 3:  # an image
        return clip[None]
    indices = np.linspace(0, clip.shape[0] - 1, min(count, clip.shape[0]), dtype=int)
    return clip[indices]


def colorfulness(frames: np.ndarray) -> float:
    """Hasler and Suesstrunk colourfulness, the mean over frames. Grey is 0; vivid video is 50 to 100."""
    rgb = frames.astype(np.float64)
    rg = rgb[..., 0] - rgb[..., 1]
    yb = 0.5 * (rgb[..., 0] + rgb[..., 1]) - rgb[..., 2]
    axes = tuple(range(1, rg.ndim))
    std = np.sqrt(rg.std(axis=axes) ** 2 + yb.std(axis=axes) ** 2)
    mean = np.sqrt(rg.mean(axis=axes) ** 2 + yb.mean(axis=axes) ** 2)
    return float(np.mean(std + 0.3 * mean))


def lab_b(frames: np.ndarray) -> float:
    """Mean CIELAB b* (D65). Negative is blue, positive is yellow; a colour cast moves it."""
    rgb = frames.astype(np.float64) / 255.0
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    y = linear @ np.array([0.2126729, 0.7151522, 0.0721750])
    z = linear @ np.array([0.0193339, 0.1191920, 0.9503041]) / 1.08883

    def f(t: np.ndarray) -> np.ndarray:
        return np.where(t > (6 / 29) ** 3, np.cbrt(t), t / (3 * (6 / 29) ** 2) + 4 / 29)

    return float(np.mean(200.0 * (f(y) - f(z))))


def pcc(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def psnr_uint8(reference: np.ndarray, test: np.ndarray) -> float:
    mse = float(np.mean((reference.astype(np.float64) - test.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else 10.0 * math.log10(255.0**2 / mse)


# ----------------------------------------------------------------------------- reference-free registry


def _per_clip(fn: Callable[[np.ndarray], float | None]) -> Callable[[Output, dict], float | None]:
    def metric(output: Output, ctx: dict) -> float | None:
        values = [fn(np.asarray(clip)) for clip in output.clips]
        values = [v for v in values if v is not None]
        return float(np.mean(values)) if values else None

    return metric


def _shape_ok(output: Output, ctx: dict) -> float | None:
    expected = output.extra.get("expected_shape")
    if expected is None:
        return None
    return float(all(tuple(np.asarray(c).shape) == tuple(expected) for c in output.clips))


def _lumas(output: Output, ctx: dict) -> list[np.ndarray]:
    """Luma of every clip, computed once per output and shared by the metrics below."""
    if "luma" not in ctx:
        with ctx["timer"]("luma"):
            ctx["luma"] = [vm.luma(_frames(clip)) for clip in output.clips]
    return ctx["luma"]


def _per_luma(fn: Callable[[np.ndarray], float]) -> Callable[[Output, dict], float | None]:
    def metric(output: Output, ctx: dict) -> float | None:
        values = [fn(y) for y in _lumas(output, ctx)]
        return float(np.mean(values)) if values else None

    return metric


def _seed_similarity(output: Output, ctx: dict) -> float | None:
    return vm.seed_similarity(_lumas(output, ctx))


def _first_frame_pcc(output: Output, ctx: dict) -> float | None:
    seed_image = output.extra.get("seed_image")  # the PIL image the I2V pipeline was conditioned on
    if seed_image is None:
        return None
    return float(np.mean([video_checks.first_frame_pcc(clip, seed_image) for clip in output.clips]))


def text_scores(clips: list[Any], targets: list[list[str] | None], fps: float) -> list[dict[str, Any] | None]:
    """`text_fidelity.score_clip` of every clip with text targets; None for the others."""
    return [tf.score_clip(_frames(clip), t, fps) if t else None for clip, t in zip(clips, targets)]


def _text_scores(output: Output, ctx: dict) -> list[dict[str, Any] | None]:
    """Text fidelity of every clip, computed once per output (OCR is the cost) and shared below."""
    if "text" not in ctx:
        with ctx["timer"]("quality.text (OCR)"):
            ctx["text"] = text_scores(output.clips, output.clip_text_targets(), output.fps)
    return ctx["text"]


def _text_metric(key: str, reduce: Callable[[list[float]], Any] = np.mean) -> Callable[[Output, dict], float | None]:
    def metric(output: Output, ctx: dict) -> float | None:
        if not any(output.clip_text_targets()):
            return None
        values = [s[key] for s in _text_scores(output, ctx) if s is not None]
        return float(reduce(values)) if values else None

    return metric


REFERENCE_FREE: dict[str, Callable[[Output, dict], float | None]] = {
    # The statistics the Wan2.2 tests assert on (tests/models/wan2_2/common.py).
    "sanity.std": _per_clip(video_checks.frame_std),
    "sanity.mean_frame_delta": _per_clip(video_checks.mean_frame_delta),
    "sanity.shape_ok": _shape_ok,
    "sanity.first_frame_pcc": _first_frame_pcc,
    "sanity.frozen_fraction": _per_luma(vm.frozen_fraction),
    "sanity.blank_fraction": _per_luma(vm.blank_fraction),
    "sanity.seed_similarity": _seed_similarity,
    "quality.colorfulness": _per_clip(lambda clip: colorfulness(_sample(clip))),
    "quality.lab_b": _per_clip(lambda clip: lab_b(_sample(clip))),
    "artifact.flicker": _per_luma(vm.flicker),
    "artifact.sharpness": _per_luma(vm.sharpness),
    "artifact.spatial_seam": _per_luma(vm.spatial_seam),
    "artifact.temporal_seam": _per_luma(vm.temporal_seam),
    # Rendered text, 0 to 100 (`text_fidelity`): case ignored, and with case; `_worst` is the lowest clip.
    "quality.text.score": _text_metric("score"),
    "quality.text.score_worst": _text_metric("score", np.min),
    "quality.text.score_case": _text_metric("score_case"),
    "quality.text.spatial": _text_metric("spatial"),
    "quality.text.temporal": _text_metric("temporal"),
    "quality.text.extra": _text_metric("extra"),  # share of OCR'd text that is no target; lower is better
}


# ----------------------------------------------------------------------------- scored metrics


def scorer_backend(machine_spec: dict[str, Any]) -> str:
    """`VBENCH_SCORER` if set (as for the Wan2.2 tests), else `tt` on Blackhole and `cpu` elsewhere.

    The device scorer is validated against CPU VBench on Blackhole only
    (models/tt_dit/tests/unit/test_vbench_tt_parity.py), so Wormhole and torch specs score on the CPU.
    """
    backend = os.environ.get("VBENCH_SCORER") or ("tt" if machine_spec.get("arch") == "blackhole" else "cpu")
    if backend not in SCORER_BACKENDS:
        raise MetricError(f"VBENCH_SCORER must be one of {SCORER_BACKENDS}, got {backend!r}")
    return backend


def scored_dimensions(spec: ReferenceFreeModelPerfSpec) -> list[str]:
    """The scorer metrics `output_spec["metrics"]` asks for: VBench dimensions, plus `clip_score` for
    `quality.clip`. `quality.vbench.*` means the dimensions bounded in perf_spec, else all of them."""
    requested = list(spec.output_spec.get("metrics", []))
    dimensions = {
        name[len(VBENCH_PREFIX) :] for name in requested if name.startswith(VBENCH_PREFIX) and "*" not in name
    }
    if any(name.startswith(VBENCH_PREFIX) and "*" in name for name in requested):
        bounded = {name[len(VBENCH_PREFIX) :] for name in spec.perf_spec if name.startswith(VBENCH_PREFIX)}
        dimensions |= bounded or set(VBENCH_DIMENSIONS)
    unknown = dimensions - set(VBENCH_DIMENSIONS)
    if unknown:
        raise MetricError(f"unknown VBench dimensions {sorted(unknown)}; known: {list(VBENCH_DIMENSIONS)}")
    ordered = [dim for dim in VBENCH_DIMENSIONS if dim in dimensions]
    if any(fnmatch.fnmatchcase(CLIP, pattern) for pattern in requested):
        ordered.append("clip_score")
    return ordered


def scored_metric_name(dimension: str) -> str:
    return CLIP if dimension == "clip_score" else VBENCH_PREFIX + dimension


def export_clips(output: Output, workdir: Path) -> list[Path]:
    """The clips as the MP4 files the scorer reads, `<workdir>/scored_<index>.mp4`."""
    if output.kind != "video":
        raise MetricError(f"VBench and CLIP metrics need video output, not {output.kind}")
    workdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, clip in enumerate(output.clips):
        path = workdir / f"scored_{index}.mp4"
        write_video(clip, path, output.fps)  # encoded as the Wan2.2 tests encode their VBench clips
        paths.append(path)
    return paths


def score(
    clips: list[Path],
    prompts: str | None | list[str | None],
    dimensions: list[str],
    backend: str,
    vbench_info: list[dict[str, Any] | None] | None = None,
    per_clip: list[dict[str, float]] | None = None,
    reference_clips: list[Path] | None = None,
) -> dict[str, float]:
    """Score every clip and average each dimension over the clips that have a score for it: a VBench
    prompt-suite dimension (color, human_action, ...) scores only clips made from that dimension's
    prompts, so a dimension no clip scores is left out. `prompts` is one prompt for every clip or one
    per clip; `vbench_info` is each clip's VBench prompt entry, against whose short `prompt_en` VBench
    scores the clip. Each clip's scores are appended to `per_clip` when given.

    With `reference_clips` (the reference's clips, paired with `clips` by index) it also returns the
    paired embedding metrics `EMBEDDING_METRICS`, which need the same models, under their comparison names.

    With backend `tt` the scorer opens a mesh of its own on this host's chips, so the model's mesh must
    already be closed; it is closed again before returning."""
    from models.tt_dit.vbench_tt.scorer import close_scorer, get_scorer, score_clip

    prompts = prompts if isinstance(prompts, list) else [prompts] * len(clips)
    infos = vbench_info or [None] * len(clips)
    if not all(prompts) and not all(infos):
        raise MetricError("VBench and CLIP metrics need the prompt the clips were made from")
    try:
        scores = []
        for path, prompt, info in zip(clips, prompts, infos):
            scores.append(score_clip(str(path), prompt=prompt, dimensions=dimensions, backend=backend, info=info))
        pairs = []
        if reference_clips is not None:
            if len(reference_clips) != len(clips):
                raise MetricError(f"{len(reference_clips)} reference clips for {len(clips)} test clips")
            scorer = get_scorer(backend)
            pairs = [(scorer.embed(str(r)), scorer.embed(str(t))) for r, t in zip(reference_clips, clips)]
    finally:
        close_scorer(backend)
    if per_clip is not None:
        per_clip.extend(scores)
    out = {}
    for dim in dimensions:
        values = [s[dim] for s in scores if dim in s]
        if values:
            out[scored_metric_name(dim)] = float(np.mean(values))
    if pairs:
        out.update(embedding_similarity(pairs, per_clip))
    return out


# Paired embedding similarity: how close each test clip sits to its reference twin in a learned feature
# space, as cosine similarity (1 = the same features). ViCLIP embeds the whole clip (VBench's 8 middle
# frames); CLIP ViT-L/14 embeds every frame, compared frame by frame. `_worst` is the lowest clip (ViCLIP)
# or frame (CLIP) over all clips. Computed by `score`, which has the models loaded.
EMBEDDING_METRICS = ("quality.viclip_cos", "quality.viclip_cos_worst", "quality.clip_cos", "quality.clip_cos_worst")


def embedding_similarity(pairs, per_clip: list[dict[str, float]] | None = None) -> dict[str, float]:
    """`EMBEDDING_METRICS` from (reference, test) pairs of `Scorer.embed` results."""
    import torch.nn.functional as F

    video, frames = [], []
    for index, (ref, test) in enumerate(pairs):
        v = float(F.cosine_similarity(ref["viclip"], test["viclip"], dim=-1))
        f = F.cosine_similarity(ref["clip"], test["clip"], dim=-1).tolist()
        video.append(v)
        frames.extend(f)
        if per_clip is not None and index < len(per_clip):
            per_clip[index].update({"viclip_cos": v, "clip_cos": float(np.mean(f))})
    return {
        "quality.viclip_cos": float(np.mean(video)),
        "quality.viclip_cos_worst": float(np.min(video)),
        "quality.clip_cos": float(np.mean(frames)),
        "quality.clip_cos_worst": float(np.min(frames)),
    }


def reference_free(
    spec: ReferenceFreeModelPerfSpec,
    output: Output,
    timer: EvalTimer | None = None,
    skip: Iterable[str] = (),
    info: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Timing plus every host metric `output_spec["metrics"]` asks for, except those in `skip`; the
    scored metrics come from `score`. Wildcards such as `sanity.*` expand to the registered metrics that
    apply to this output; a metric named exactly but not applicable is left out, so a bound on it
    reports `missing`. When text fidelity ran, `info["text_per_clip"]` gets each clip's scores and reads."""
    values = timing_metrics(output.timings)
    requested = list(spec.output_spec.get("metrics", []))
    ctx: dict[str, Any] = {"timer": timer or EvalTimer()}
    skip = set(skip)
    for name, fn in REFERENCE_FREE.items():
        if _wanted(name, requested) and name not in skip:
            with ctx["timer"](name):
                value = fn(output, ctx)
            if value is not None:
                values[name] = value
    if info is not None and ctx.get("text"):
        info["text_per_clip"] = text_per_clip(ctx["text"], output.clip_text_targets())
    check_requested(spec)
    return values


def text_per_clip(scores: list[dict[str, Any] | None], targets: list[list[str] | None]) -> list[dict[str, Any]]:
    """For result.json: each scored clip's targets, what it wrote for each, and its scores."""
    out = []
    for index, (s, t) in enumerate(zip(scores, targets)):
        if s is not None:
            row = {k: round(v, 4) for k, v in s.items() if k != "reads"}
            out.append({"clip": index, "targets": t, "reads": s["reads"], **row})
    return out


def check_requested(spec: ReferenceFreeModelPerfSpec) -> None:
    """Raise `MetricError` for a requested metric pattern that matches nothing this harness computes."""
    requested = list(spec.output_spec.get("metrics", []))
    known = [*REFERENCE_FREE, CLIP]
    unknown = [
        pattern
        for pattern in requested
        if not pattern.startswith(VBENCH_PREFIX) and not any(fnmatch.fnmatchcase(name, pattern) for name in known)
    ]
    if unknown:
        raise MetricError(f"unknown metrics requested: {unknown}")
    scored_dimensions(spec)


# ----------------------------------------------------------------------------- comparison


def tensor_comparison(reference: Any, test: Any) -> dict[str, float]:
    """PCC, CCC and RMSE relative to the reference's standard deviation, as `utils/check.py` computes them."""
    a = np.asarray(_to_numpy(reference), dtype=np.float64).ravel()
    b = np.asarray(_to_numpy(test), dtype=np.float64).ravel()
    if a.size != b.size:
        raise MetricError(f"reference has {a.size} elements, test has {b.size}")
    std_a, std_b = a.std(ddof=1), b.std(ddof=1)
    cov = float(np.cov(np.stack([a, b]))[0, 1])
    pcc_value = cov / (std_a * std_b) if std_a and std_b else float("nan")
    ccc = 2 * cov / (std_a**2 + std_b**2 + (a.mean() - b.mean()) ** 2)
    rmse_rel = float(np.sqrt(np.mean((a - b) ** 2)) / std_a) if std_a else float("nan")
    return {"acc.pcc": float(pcc_value), "acc.ccc": float(ccc), "acc.rmse_rel": rmse_rel}


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):  # torch.Tensor, without importing torch
        return value.detach().to("cpu").float().numpy()
    return np.asarray(value)


# Drift metrics that run a network: computed only when the reference perf_spec names them (or their
# `_worst`), since they cost seconds per clip where everything else costs tenths.
LEARNED_DRIFT: dict[str, tuple[Callable[[np.ndarray, np.ndarray], np.ndarray], int]] = {
    "quality.lpips": (vm.lpips_per_frame, -1),  # -1: lower is better, so the worst frame is the max
    "quality.dists": (vm.dists_per_frame, -1),
}
# Artifact detectors reported against the reference as test / reference: 1 is "as the reference".
ARTIFACT_RATIOS = {
    "artifact.flicker_ratio": vm.flicker,
    "artifact.sharpness_ratio": vm.sharpness,
    "artifact.spatial_seam_ratio": vm.spatial_seam,
    "artifact.temporal_seam_ratio": vm.temporal_seam,
}


def clip_comparison(
    reference: list[Any], test: list[Any], requested: Iterable[str] = (), timer: EvalTimer | None = None
) -> dict[str, float]:
    """Paired drift and artifact metrics, per clip pair and averaged; `_worst` is the worst frame of any
    clip. `requested` (the reference perf_spec's metric names, wildcards allowed) opts in to
    `LEARNED_DRIFT`."""
    if len(reference) != len(test):
        raise MetricError(f"reference has {len(reference)} clips, test has {len(test)}")
    timer = timer or EvalTimer()
    requested = list(requested)
    learned = {
        name: entry
        for name, entry in LEARNED_DRIFT.items()
        if _wanted(name, requested) or _wanted(f"{name}_worst", requested)
    }
    rows, frames = [], {"quality.psnr": [], "quality.ssim": [], **{name: [] for name in learned}}
    for ref_clip, test_clip in zip(reference, test):
        ref_clip, test_clip = _frames(ref_clip), _frames(test_clip)
        if ref_clip.shape != test_clip.shape:
            raise MetricError(f"reference clip shape {ref_clip.shape} != test clip shape {test_clip.shape}")
        row = {}
        with timer("quality.psnr"):
            mse = vm.mse_per_frame(ref_clip, test_clip)
            row["quality.psnr"] = float(vm.psnr_from_mse(mse.mean()))  # = psnr_uint8 of the whole clip
            frames["quality.psnr"].append(vm.psnr_from_mse(mse))
        with timer("quality.pcc"):
            row["quality.pcc"] = (
                vm.pcc_uint8(ref_clip, test_clip) if ref_clip.dtype == np.uint8 else pcc(ref_clip, test_clip)
            )
        with timer("quality.colour_deltas"):
            row["quality.lab_b_delta"] = lab_b(_sample(test_clip)) - lab_b(_sample(ref_clip))
            row["quality.colorfulness_delta"] = colorfulness(_sample(test_clip)) - colorfulness(_sample(ref_clip))
        with timer("luma"):
            ref_y, test_y = vm.luma(ref_clip), vm.luma(test_clip)
        with timer("quality.ssim"):
            frames["quality.ssim"].append(vm.ssim_per_frame(ref_y, test_y))
            row["quality.ssim"] = float(frames["quality.ssim"][-1].mean())
        with timer("quality.temporal_drift"):
            row["quality.temporal_drift"] = vm.temporal_drift(ref_y, test_y)
        for name, fn in ARTIFACT_RATIOS.items():
            with timer(name):
                ref_value = fn(ref_y)
                row[name] = fn(test_y) / ref_value if ref_value else float("nan")
        for name, (fn, _) in learned.items():
            with timer(name):
                frames[name].append(fn(ref_clip, test_clip))
                row[name] = float(frames[name][-1].mean())
        rows.append(row)
    values = {name: float(np.mean([row[name] for row in rows])) for name in rows[0]}
    signs = {"quality.psnr": 1, "quality.ssim": 1, **{name: sign for name, (_, sign) in learned.items()}}
    for name, per_clip in frames.items():
        every = np.concatenate(per_clip)
        values[f"{name}_worst"] = float(every.min() if signs[name] > 0 else every.max())
    return values


def speedups(reference_timings: dict[str, float], test_timings: dict[str, float]) -> dict[str, float]:
    """Reference time over test time per shared section; `time.speedup` is for the whole call."""
    out = {}
    for name in sorted(set(reference_timings) & set(test_timings)):
        if test_timings[name] > 0:
            key = "time.speedup" if name == "run" else f"time.speedup_{name}"
            out[key] = reference_timings[name] / test_timings[name]
    return out


# Text fidelity of the test clip minus its reference twin's, scored against the test's text targets:
# what an optimization cost in rendered text. Computed only when `requested` names one (OCR of both
# sides costs ~2 s per clip). Negative is worse; `_worst` is the clip that lost most.
TEXT_DELTA = ("quality.text.score_delta", "quality.text.score_delta_worst")


def text_delta(reference: Output, test: Output, timer: EvalTimer | None = None) -> dict[str, float]:
    timer = timer or EvalTimer()
    targets = test.clip_text_targets()
    if not any(targets):
        return {}
    if len(reference.clips) != len(test.clips):
        raise MetricError(f"reference has {len(reference.clips)} clips, test has {len(test.clips)}")
    with timer("quality.text_delta (OCR)"):
        ref, tst = text_scores(reference.clips, targets, test.fps), text_scores(test.clips, targets, test.fps)
    deltas = [t["score"] - r["score"] for r, t in zip(ref, tst) if t is not None]
    return {"quality.text.score_delta": float(np.mean(deltas)), "quality.text.score_delta_worst": float(min(deltas))}


def comparison(
    reference: Output, test: Output, requested: Iterable[str] = (), timer: EvalTimer | None = None
) -> dict[str, float]:
    """Speedups plus tensor accuracy or paired video metrics; see `clip_comparison` and `TEXT_DELTA`
    for `requested`."""
    timer = timer or EvalTimer()
    requested = list(requested)
    values = speedups(reference.timings, test.timings)
    if test.kind == "tensor":
        with timer("acc"):
            values.update(tensor_comparison(reference.tensor, test.tensor))
    else:
        values.update(clip_comparison(reference.clips, test.clips, requested, timer))
        if any(_wanted(name, requested) for name in TEXT_DELTA):
            values.update(text_delta(reference, test, timer))
    return values

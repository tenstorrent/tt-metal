# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Metrics: reference-free ones on one output, comparison ones on a test and a reference output.

Names are `<group>.<name>`. Groups: `time` (seconds, always collected), `sanity` (cheap checks that a
video is not blank or frozen), `quality` (CLIP, VBench, colour statistics), `acc` (tensor accuracy
against a reference). Video metrics are computed per clip (one clip per seed) and averaged.

Heavy dependencies (open_clip, vbench) are imported only when their metric is requested.
"""

from __future__ import annotations

import fnmatch
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from .output import Output
from .spec import ReferenceFreeModelPerfSpec

DEFAULT_VBENCH_DIMENSIONS = (
    "subject_consistency",
    "background_consistency",
    "motion_smoothness",
    "dynamic_degree",
    "imaging_quality",
)
SAMPLED_FRAMES = 8  # frames per clip for CLIP and colour statistics, evenly spaced


class MetricError(RuntimeError):
    pass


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


def _std(clip: np.ndarray) -> float:
    return float(clip.std())


def _mean_frame_delta(clip: np.ndarray) -> float | None:
    if clip.ndim != 4 or clip.shape[0] < 2:
        return None
    return float(np.abs(np.diff(clip.astype(np.int16), axis=0)).mean())


def _shape_ok(output: Output, ctx: dict) -> float | None:
    expected = output.extra.get("expected_shape")
    if expected is None:
        return None
    return float(all(tuple(np.asarray(c).shape) == tuple(expected) for c in output.clips))


def _first_frame_pcc(output: Output, ctx: dict) -> float | None:
    seed_image = output.extra.get("seed_image")  # uint8 (H, W, 3), already cropped to the output size
    if seed_image is None:
        return None
    return float(np.mean([pcc(np.asarray(clip)[0], seed_image) for clip in output.clips]))


def _clip_score(output: Output, ctx: dict) -> float | None:
    if not output.prompt:
        return None
    from PIL import Image

    from models.tt_dit.tests.dataset_eval.clip_encoder import CLIPEncoder

    encoder = ctx.get("clip_encoder") or CLIPEncoder()
    ctx["clip_encoder"] = encoder
    scores = [
        encoder.get_clip_score(output.prompt, Image.fromarray(frame.astype(np.uint8))).item() * 100.0
        for clip in output.clips
        for frame in _sample(np.asarray(clip))
    ]
    return float(np.mean(scores))


REFERENCE_FREE: dict[str, Callable[[Output, dict], float | None]] = {
    "sanity.std": _per_clip(_std),
    "sanity.mean_frame_delta": _per_clip(_mean_frame_delta),
    "sanity.shape_ok": _shape_ok,
    "sanity.first_frame_pcc": _first_frame_pcc,
    "quality.clip": _clip_score,
    "quality.colorfulness": _per_clip(lambda clip: colorfulness(_sample(clip))),
    "quality.lab_b": _per_clip(lambda clip: lab_b(_sample(clip))),
}


def _vbench_dimensions(requested: list[str], perf_spec: dict[str, Any]) -> list[str]:
    """VBench dimensions: those named explicitly or bounded in perf_spec, else the default five for `.*`."""
    prefix = "quality.vbench."
    explicit = {name[len(prefix) :] for name in requested if name.startswith(prefix) and "*" not in name}
    if any(name.startswith(prefix) and "*" in name for name in requested):
        bounded = {name[len(prefix) :] for name in perf_spec if name.startswith(prefix)}
        explicit |= bounded or set(DEFAULT_VBENCH_DIMENSIONS)
    return sorted(explicit)


def _vbench(output: Output, dimensions: list[str], workdir: Path) -> dict[str, float]:
    from models.tt_dit.utils.vbench import score_vbench
    from models.tt_dit.utils.video import export_to_video

    if not output.prompt:
        raise MetricError("VBench needs the prompt the clips were made from")
    per_clip: list[dict[str, float]] = []
    for index, clip in enumerate(output.clips):
        path = workdir / f"vbench_{index}.mp4"
        export_to_video(np.asarray(clip), str(path), fps=output.fps)
        per_clip.append(score_vbench(str(path), prompt=output.prompt, dimensions=dimensions))
    return {
        f"quality.vbench.{dim}": float(np.mean([scores[dim] for scores in per_clip if dim in scores]))
        for dim in dimensions
        if any(dim in scores for scores in per_clip)
    }


def reference_free(spec: ReferenceFreeModelPerfSpec, output: Output, workdir: Path) -> dict[str, float]:
    """Timing plus every metric `output_spec["metrics"]` asks for. Wildcards such as `sanity.*` expand
    to the registered metrics that apply to this output; a metric named exactly but not applicable is
    left out, so a bound on it reports `missing`."""
    values = timing_metrics(output.timings)
    requested = list(spec.output_spec.get("metrics", []))
    ctx: dict[str, Any] = {}
    for name, fn in REFERENCE_FREE.items():
        if any(fnmatch.fnmatchcase(name, pattern) for pattern in requested):
            value = fn(output, ctx)
            if value is not None:
                values[name] = value
    dimensions = _vbench_dimensions(requested, spec.perf_spec)
    if dimensions:
        workdir.mkdir(parents=True, exist_ok=True)
        values.update(_vbench(output, dimensions, workdir))
    unknown = [
        pattern
        for pattern in requested
        if not pattern.startswith("quality.vbench.")
        and not any(fnmatch.fnmatchcase(name, pattern) for name in REFERENCE_FREE)
    ]
    if unknown:
        raise MetricError(f"unknown metrics requested: {unknown}")
    return values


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


def clip_comparison(reference: list[Any], test: list[Any]) -> dict[str, float]:
    if len(reference) != len(test):
        raise MetricError(f"reference has {len(reference)} clips, test has {len(test)}")
    rows = []
    for ref_clip, test_clip in zip(reference, test):
        ref_clip, test_clip = np.asarray(ref_clip), np.asarray(test_clip)
        if ref_clip.shape != test_clip.shape:
            raise MetricError(f"reference clip shape {ref_clip.shape} != test clip shape {test_clip.shape}")
        rows.append(
            {
                "quality.psnr": psnr_uint8(ref_clip, test_clip),
                "quality.pcc": pcc(ref_clip, test_clip),
                "quality.lab_b_delta": lab_b(_sample(test_clip)) - lab_b(_sample(ref_clip)),
                "quality.colorfulness_delta": colorfulness(_sample(test_clip)) - colorfulness(_sample(ref_clip)),
            }
        )
    return {name: float(np.mean([row[name] for row in rows])) for name in rows[0]}


def speedups(reference_timings: dict[str, float], test_timings: dict[str, float]) -> dict[str, float]:
    """Reference time over test time per shared section; `time.speedup` is for the whole call."""
    out = {}
    for name in sorted(set(reference_timings) & set(test_timings)):
        if test_timings[name] > 0:
            key = "time.speedup" if name == "run" else f"time.speedup_{name}"
            out[key] = reference_timings[name] / test_timings[name]
    return out


def comparison(reference: Output, test: Output) -> dict[str, float]:
    values = speedups(reference.timings, test.timings)
    if test.kind == "tensor":
        values.update(tensor_comparison(reference.tensor, test.tensor))
    else:
        values.update(clip_comparison(reference.clips, test.clips))
    return values

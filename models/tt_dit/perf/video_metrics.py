# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Per-frame drift metrics and artifact detectors for video, on the host.

Drift metrics compare a test clip with the reference clip made from the same prompt and seed: how far
the optimization moved the output, not how good it is. Artifact detectors are cheap signals matched to
the ways lossy optimizations fail:

- flicker: the temporal second difference, |y[t+1] - 2 y[t] + y[t-1]|. Smooth motion keeps it small;
  frame-to-frame jitter (step-skipping caches, unstable quantization) raises it.
- sharpness: variance of the Laplacian. Lower fidelity or precision tends to soften detail.
- spatial seams: gradient energy on the model's token grid (VAE 8x times patch 2 = 16 px) against the
  energy elsewhere; tiling and sharded attention leave edges on that grid. H.264 also codes 16 px
  macroblocks, so read it against the reference, which carries the same codec loss.
- temporal seams: frame-change energy across the VAE's 4-frame latent groups against within them.

Everything works on luma (BT.601) in 0-255. Only LPIPS and DISTS need torch; they are imported when
they run, and their networks are loaded once per process.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

LUMA_WEIGHTS = np.array([0.299, 0.587, 0.114], dtype=np.float32)
SEAM_PERIOD_PX = 16  # Wan2.2: VAE stride 8 x patch size 2
SEAM_PERIOD_FRAMES = 4  # Wan2.2 VAE temporal stride: frame 0 alone, then groups of 4
BLANK_LEVEL = 16  # luma at or below 16 or at or above 239 counts as black or white
BLANK_SHARE = 0.95  # a frame this much black or white is blank. Not dit-evals' 0.5: a dark stage
# scene is 2/3 near-black (the t2v-480p-vbench prompt)
FLAT_STD = 1.0  # as video_checks.MIN_STD
FROZEN_DELTA = 0.5  # as video_checks.MIN_MEAN_FRAME_DELTA
THUMBNAIL = 64
LEARNED_BATCH = 9


def luma(clip: np.ndarray) -> np.ndarray:
    """(T, H, W) float32 luma of a (T, H, W, 3) uint8 clip."""
    return np.asarray(clip, dtype=np.float32) @ LUMA_WEIGHTS


# ----------------------------------------------------------------------------- drift (paired)


def mse_per_frame(reference: np.ndarray, test: np.ndarray) -> np.ndarray:
    """Mean squared error per frame of two uint8 clips, exact (integer sums)."""
    out = np.empty(len(reference))
    for t, (x, y) in enumerate(zip(reference, test)):
        diff = x.astype(np.int32) - y
        out[t] = int((diff * diff).sum(dtype=np.int64)) / diff.size  # np.dot would sum in 32 bits
    return out


def psnr_from_mse(mse: np.ndarray | float) -> np.ndarray:
    mse = np.asarray(mse, dtype=np.float64)
    with np.errstate(divide="ignore"):
        return np.where(mse == 0, math.inf, 10.0 * np.log10(255.0**2 / np.maximum(mse, 1e-30)))


def psnr_per_frame(reference: np.ndarray, test: np.ndarray) -> np.ndarray:
    return psnr_from_mse(mse_per_frame(reference, test))


def pcc_uint8(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation of two uint8 arrays from exact integer sums: the float64 result of
    `np.corrcoef` (to ~1e-12) in about a fifth of the time, without float copies of the whole clip."""
    a, b = a.reshape(len(a), -1), b.reshape(len(b), -1)
    n = a.size
    sa, sb = int(a.sum(dtype=np.uint64)), int(b.sum(dtype=np.uint64))
    saa = sbb = sab = 0
    for x, y in zip(a, b):
        x, y = x.astype(np.uint32), y.astype(np.uint32)
        saa += int((x * x).sum(dtype=np.uint64))  # products fit in 32 bits; sums need 64
        sbb += int((y * y).sum(dtype=np.uint64))
        sab += int((x * y).sum(dtype=np.uint64))
    var_a, var_b = saa - sa * sa / n, sbb - sb * sb / n
    if var_a <= 0 or var_b <= 0:
        return float("nan")
    return float((sab - sa * sb / n) / math.sqrt(var_a * var_b))


def ssim_per_frame(reference_y: np.ndarray, test_y: np.ndarray) -> np.ndarray:
    """SSIM on luma, Wang et al. 2004: 11-tap Gaussian window, sigma 1.5, K1 0.01, K2 0.03, L 255.

    Within 0.01 of pyiqa's `ssim`, which uses studio-range Y; this is ~10x faster than it on the CPU."""
    import cv2

    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2

    def blur(x: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(x, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT)

    out = np.empty(len(reference_y))
    edge = 5 if min(reference_y.shape[1:]) > 20 else 0  # drop the border the window only half covers
    for t, (x, y) in enumerate(zip(reference_y, test_y)):
        mx, my = blur(x), blur(y)
        sxx, syy, sxy = blur(x * x) - mx * mx, blur(y * y) - my * my, blur(x * y) - mx * my
        ssim_map = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
        out[t] = float(ssim_map[edge : ssim_map.shape[0] - edge, edge : ssim_map.shape[1] - edge].mean())
    return out


def temporal_drift(reference_y: np.ndarray, test_y: np.ndarray) -> float:
    """Mean |change(test) - change(reference)| between consecutive frames, in luma levels. 0 when the
    test moves exactly as the reference does; flicker or different motion raises it."""
    if len(reference_y) < 2:
        return 0.0
    return float(np.abs(np.diff(test_y, axis=0) - np.diff(reference_y, axis=0)).mean(dtype=np.float64))


class _Learned:
    """A pyiqa full-reference network, loaded once per process."""

    _models: dict[str, Any] = {}

    @classmethod
    def per_frame(cls, name: str, reference: np.ndarray, test: np.ndarray) -> np.ndarray:
        import pyiqa
        import torch

        if name not in cls._models:
            cls._models[name] = pyiqa.create_metric(name, device="cpu", as_loss=False)
        model = cls._models[name]

        def frames(clip: np.ndarray, lo: int, hi: int) -> torch.Tensor:
            return torch.from_numpy(np.ascontiguousarray(clip[lo:hi])).permute(0, 3, 1, 2).float() / 255.0

        out = []
        with torch.inference_mode():
            for lo in range(0, len(test), LEARNED_BATCH):
                hi = lo + LEARNED_BATCH
                out.append(model(frames(test, lo, hi), frames(reference, lo, hi)).flatten().double().numpy())
        return np.concatenate(out)


def lpips_per_frame(reference: np.ndarray, test: np.ndarray) -> np.ndarray:
    """LPIPS (AlexNet, v0.1) per frame: 0 is identical; ~0.1 is a visible but small change."""
    return _Learned.per_frame("lpips", reference, test)


def dists_per_frame(reference: np.ndarray, test: np.ndarray) -> np.ndarray:
    """DISTS per frame (VGG16; about 15x the cost of LPIPS on the CPU, so opt-in)."""
    return _Learned.per_frame("dists", reference, test)


# ----------------------------------------------------------------------------- artifact detectors


def flicker(y: np.ndarray) -> float:
    """Mean |y[t+1] - 2 y[t] + y[t-1]| in luma levels; 0 for fewer than three frames."""
    if len(y) < 3:
        return 0.0
    return float(np.abs(y[2:] - 2 * y[1:-1] + y[:-2]).mean(dtype=np.float64))


def sharpness(y: np.ndarray) -> float:
    """Mean over frames of the variance of the 3x3 Laplacian."""
    import cv2

    return float(np.mean([cv2.Laplacian(frame, cv2.CV_32F).var() for frame in y]))


def spatial_seam(y: np.ndarray, period: int = SEAM_PERIOD_PX) -> float:
    """Mean gradient across the period-px grid lines over the mean gradient elsewhere; 1 is no seam."""
    gx = np.abs(np.diff(y, axis=2))  # gx[..., j] is the step between columns j and j + 1
    gy = np.abs(np.diff(y, axis=1))
    on_x = (np.arange(gx.shape[2]) + 1) % period == 0
    on_y = (np.arange(gy.shape[1]) + 1) % period == 0
    on = gx[..., on_x].mean(dtype=np.float64) + gy[:, on_y, :].mean(dtype=np.float64)
    off = gx[..., ~on_x].mean(dtype=np.float64) + gy[:, ~on_y, :].mean(dtype=np.float64)
    return float(on / off) if off > 0 else 1.0


def temporal_seam(y: np.ndarray, period: int = SEAM_PERIOD_FRAMES) -> float:
    """Mean frame change across latent-group boundaries (frame t to t + 1 with t % period == 0) over
    the mean change within groups; 1 is no seam. 1.0 for clips too short to have both."""
    change = np.abs(np.diff(y, axis=0)).mean(axis=(1, 2), dtype=np.float64)
    boundary = np.arange(len(change)) % period == 0
    if not boundary.any() or boundary.all() or change[~boundary].mean() == 0:
        return 1.0
    return float(change[boundary].mean() / change[~boundary].mean())


# ----------------------------------------------------------------------------- sanity


def frozen_fraction(y: np.ndarray) -> float:
    """Share of consecutive frame pairs that are near-identical; 0 for a single frame."""
    if len(y) < 2:
        return 0.0
    change = np.abs(np.diff(y, axis=0)).mean(axis=(1, 2))
    return float(np.mean(change < FROZEN_DELTA))


def blank_fraction(y: np.ndarray) -> float:
    """Share of frames that are flat or almost entirely pure black or white."""
    extreme = ((y <= BLANK_LEVEL) | (y >= 255 - BLANK_LEVEL)).mean(axis=(1, 2))
    flat = y.std(axis=(1, 2)) < FLAT_STD
    return float(np.mean((extreme > BLANK_SHARE) | flat))


def thumbnail(y: np.ndarray) -> np.ndarray:
    """The clip's mean frame at 64 x 64: enough to tell copies apart from different videos."""
    import cv2

    return cv2.resize(y.mean(axis=0), (THUMBNAIL, THUMBNAIL), interpolation=cv2.INTER_AREA).ravel()


def seed_similarity(lumas: list[np.ndarray]) -> float | None:
    """The highest correlation between two clips' thumbnails. Different seeds give different videos;
    near 1 means the pipeline is returning the same output whatever the seed. None for one clip."""
    if len(lumas) < 2:
        return None
    thumbs = [thumbnail(y) for y in lumas]
    best = -1.0
    for i in range(len(thumbs)):
        for j in range(i + 1, len(thumbs)):
            a, b = thumbs[i], thumbs[j]
            if a.std() == 0 or b.std() == 0:
                return 1.0
            best = max(best, float(np.corrcoef(a, b)[0, 1]))
    return best

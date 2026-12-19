# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Temporal statistics of a decoded video and its difference to a reference video of the same prompt and seed (the
low-precision configuration against the lossless one): per output frame and per latent frame mean brightness and
colour, frame-to-frame changes (flicker), and absolute pixel differences. Test-only (test_performance_openvdn.py,
OPENVDN_FRAMES_SAVE / OPENVDN_FRAMES_REF)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

LUMA = np.array([0.299, 0.587, 0.114])  # Rec. 601


def _latent_groups(num_frames: int, num_latents: int) -> list[tuple[int, int]]:
    """Output frames per latent frame, spread evenly (the VAE's exact temporal mapping is not modelled)."""
    edges = np.linspace(0, num_frames, num_latents + 1).round().astype(int)
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:])]


def frame_stats(frames: np.ndarray, num_latents: int) -> dict:
    """frames: (F, H, W, 3) uint8. Per-frame mean RGB and luma, mean |frame - previous frame|, per-latent means."""
    rgb = frames.reshape(frames.shape[0], -1, 3).mean(axis=1)  # (F, 3)
    luma = rgb @ LUMA
    step = np.array([0.0] + [np.abs(frames[i].astype(np.int16) - frames[i - 1]).mean() for i in range(1, len(frames))])
    groups = _latent_groups(len(frames), num_latents)
    return {
        "mean_rgb": rgb.round(3).tolist(),
        "mean_luma": luma.round(3).tolist(),
        "frame_step_mean_abs": step.round(3).tolist(),
        "latent_mean_luma": [round(float(luma[a:b].mean()), 3) for a, b in groups],
        "latent_step_mean_abs": [round(float(step[max(a, 1) : b].mean()) if b > max(a, 1) else 0.0, 3) for a, b in groups],
    }


def compare(frames: np.ndarray, ref: np.ndarray, num_latents: int, out_dir: Path, stem: str) -> dict:
    """Statistics of both videos and of |frames - ref|; side-by-side PNGs (ref | frames | 4 |diff|) at 4 frames."""
    assert frames.shape == ref.shape, (frames.shape, ref.shape)
    hist = np.zeros(256, dtype=np.int64)
    per_frame_mean, per_frame_max, per_frame_p99 = [], [], []
    for a, b in zip(frames, ref):
        d = np.abs(a.astype(np.int16) - b).astype(np.uint8)
        h = np.bincount(d.reshape(-1), minlength=256)
        hist += h
        c = np.cumsum(h)
        per_frame_mean.append(float(d.mean()))
        per_frame_max.append(int(d.max()))
        per_frame_p99.append(int(np.searchsorted(c, 0.99 * c[-1])))
    c = np.cumsum(hist)
    pct = {f"p{q}": int(np.searchsorted(c, q / 100 * c[-1])) for q in (50, 90, 99, 99.9, 99.99)}
    s, r = frame_stats(frames, num_latents), frame_stats(ref, num_latents)
    step_delta = np.abs(np.array(s["frame_step_mean_abs"]) - np.array(r["frame_step_mean_abs"]))
    luma_delta = np.abs(np.array(s["mean_luma"]) - np.array(r["mean_luma"]))
    rgb_delta = np.abs(np.array(s["mean_rgb"]) - np.array(r["mean_rgb"]))
    for i in np.linspace(0, len(frames) - 1, 4).astype(int):
        diff = np.clip(np.abs(frames[i].astype(np.int16) - ref[i]) * 4, 0, 255).astype(np.uint8)
        row = np.concatenate([ref[i], frames[i], diff], axis=1)[::2, ::2]
        Image.fromarray(row).save(out_dir / f"{stem}_side_by_side_{i:03d}.png")
    return {
        "abs_diff": {"mean": float(hist @ np.arange(256) / c[-1]), "max": int(np.nonzero(hist)[0].max()), **pct},
        "abs_diff_per_frame": {"mean": np.round(per_frame_mean, 3).tolist(), "max": per_frame_max, "p99": per_frame_p99},
        "mean_luma_delta": {"max": float(luma_delta.max()), "mean": float(luma_delta.mean())},
        "mean_rgb_delta_max": rgb_delta.max(axis=0).round(3).tolist(),
        "frame_step_delta": {"max": float(step_delta.max()), "mean": float(step_delta.mean())},
        "frame_step_max": {"video": max(s["frame_step_mean_abs"]), "ref": max(r["frame_step_mean_abs"])},
        "video": s,
        "ref": r,
    }

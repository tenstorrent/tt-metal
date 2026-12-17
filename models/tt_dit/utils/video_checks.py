# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Cheap, reference-free statistics that catch a video pipeline emitting broken output.

They catch blank, frozen or unconditioned video, not quality. The Wan2.2 tests assert on them
(`tests/models/wan2_2/common.py`) and the perf harness reports them as `sanity.*` metrics; the floors
below sit well under any real video, so they only fire on genuinely broken output.
"""

from __future__ import annotations

from typing import Any

import numpy as np

MIN_STD = 1.0  # below this the frames are a flat buffer (all black, or one colour)
MIN_MEAN_FRAME_DELTA = 0.5  # below this consecutive frames are near-identical: the video is frozen
MIN_FIRST_FRAME_PCC = 0.3  # below this an I2V frame 0 does not resemble its seed image


def as_frames(frames: Any) -> np.ndarray:
    """A numpy (T, H, W, 3) array from a numpy array or a torch tensor, without importing torch."""
    if hasattr(frames, "detach"):
        frames = frames.detach().cpu().numpy()
    return np.asarray(frames)


def frame_std(frames: Any) -> float:
    """Standard deviation over every pixel of every frame."""
    return float(as_frames(frames).std())


def mean_frame_delta(frames: Any) -> float | None:
    """Mean absolute difference between consecutive frames; None for fewer than two frames."""
    frames = as_frames(frames)
    if frames.ndim != 4 or frames.shape[0] < 2:
        return None
    return float(np.abs(np.diff(frames.astype(np.int16), axis=0)).mean())  # int16: no uint8 wraparound


def seed_frame(seed_image, width: int, height: int) -> np.ndarray:
    """The seed image as the I2V pipeline conditions frame 0 on it: center-cropped to the output's aspect
    ratio and resized to it."""
    from models.tt_dit.pipelines.wan.pipeline_wan_i2v import center_crop_to_aspect

    seed = center_crop_to_aspect(seed_image.convert("RGB"), width, height).resize((width, height))
    return np.asarray(seed)


def first_frame_pcc(frames: Any, seed_image) -> float:
    """Pearson correlation of decoded frame 0 with the seed image (see `seed_frame`)."""
    first = as_frames(frames)[0].astype(np.float64)
    height, width = first.shape[:2]
    seed = seed_frame(seed_image, width, height).astype(np.float64)
    if first.shape != seed.shape:
        raise ValueError(f"frame-0 shape {first.shape} != seed shape {seed.shape}")
    return float(np.corrcoef(first.ravel(), seed.ravel())[0, 1])

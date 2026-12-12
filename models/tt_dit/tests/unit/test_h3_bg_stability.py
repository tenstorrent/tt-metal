# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host checks for the background-stability measure (tests/models/ltx/tools/h3_bg_stability.py): a synthetic panning scene."""

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

pytest.importorskip("cv2")
from models.tt_dit.tests.models.ltx.tools import h3_bg_stability as bg  # noqa: E402

H, W, N, SHIFT = 384, 672, 28, 2


def pan(wobble=0.0):
    """A textured canvas seen through a window that moves SHIFT px a frame; wobble>0 adds a per-frame sinusoidal
    swim of the right half only (a background that moves on its own)."""
    rng = np.random.default_rng(0)
    canvas = gaussian_filter(rng.normal(0, 1, (H + 8, W + SHIFT * N + 8)), 3)
    canvas = (128 + 40 * canvas / canvas.std()).clip(0, 255)
    out = []
    for t in range(N):
        f = canvas[4 : 4 + H, 4 + SHIFT * t : 4 + SHIFT * t + W].copy()
        if wobble:
            dx = int(round(wobble * np.sin(t)))
            f[:, W // 2 :] = np.roll(f, dx, axis=1)[:, W // 2 :]
        out.append(f.astype(np.uint8))
    return out


def measure(frames):
    an = bg.analyze("synthetic", bg.STRIDES[0], frames)
    return bg.stats(an, np.ones(an["tex"].shape[1:], bool))


def test_rigid_pan_has_no_swim():
    row = measure(pan())
    assert row["valid"] and row["swim_mean"] < 0.3 and row["no_fit"] == 0
    assert 0.5 * SHIFT < row["cam_px"] < 2 * SHIFT * bg.STRIDES[0]  # the camera fit sees the pan, not a swim


def test_own_motion_of_the_background_counts_as_swim():
    still, swim = measure(pan()), measure(pan(wobble=6))
    assert swim["swim_mean"] > 2 * still["swim_mean"]


def test_seed_of_clip_name():
    assert bg.seed_of("/x/hf-s44.mp4") == "44" and bg.seed_of("/x/clip.mp4") == "clip.mp4"

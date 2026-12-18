# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import numpy as np

from ....pipelines.minimax_h3.anchor_fade import AnchorFade
from ....pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from ....pipelines.minimax_h3.policy import ANCHOR_FADE_ENV


def test_the_anchor_fade_key_evens_out_the_step_of_still_pixels_and_leaves_motion_as_decoded(monkeypatch):
    """Unset, the decode gets the request's own `on_frames`. Set, a still texture that changes at each 17-frame mark,
    by way of the anchor frame's own, changes by a quarter of that step a frame instead; blocks that move, the blocks
    beside them and the frames further than one from a mark stay as decoded, and each frame is handed on once, final."""
    height, width = 64, 96
    rng = np.random.default_rng(0)
    group, anchor = rng.integers(96, 112, (2, 3, height * 3 // 2, width), dtype=np.uint8)
    decoded = np.stack([(anchor if at % 17 == 0 else group)[at // 17] for at in range(39)])
    decoded[:, :32] = rng.integers(0, 256, (39, 32, width))  # the top half of the picture moves
    still = np.r_[48:64, 76:80, 92:96]  # the frame's rows of the luma, U and V blocks with no moving block beside them

    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    pipeline.vae_config, pipeline.vae_output_type = SimpleNamespace(spatial_compression_ratio=16), "yuv420"
    pipeline._tile_overlap_weights = lambda: None
    handed = []
    job = (lambda frames: handed.append(frames.copy()), None, (), 3, height // 16, width // 16, None, None)
    monkeypatch.delenv(ANCHOR_FADE_ENV, raising=False)
    assert pipeline._decode_on_frames(*job) is job[0]
    monkeypatch.setenv(ANCHOR_FADE_ENV, "1")
    fade = pipeline._decode_on_frames(*job)
    assert isinstance(fade, AnchorFade)

    clip = decoded.copy()
    for start, stop in ((0, 5), (5, 17), (17, 39)):
        frames = clip[start:stop]
        frames.flags.writeable = False  # as the VAE hands them out
        fade(frames)
    assert np.array_equal(np.concatenate(handed), clip)
    near = [16, 17, 18, 33, 34, 35]
    assert np.array_equal(np.delete(clip, near, axis=0), np.delete(decoded, near, axis=0))
    assert np.array_equal(np.delete(clip, still, axis=1), np.delete(decoded, still, axis=1))
    for mark in (17, 34):
        around = slice(mark - 2, mark + 3)
        steps = [np.abs(np.diff(frames[around, still].astype(int), axis=0)).max() for frames in (decoded, clip)]
        assert steps[0] > 12 and steps[1] <= 4, steps

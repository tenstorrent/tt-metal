# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Device: the full `TT_MoonViT_Vision_Model` (patch embed, all 27 encoder blocks, final norm, patch merger,
projector) with the checkpoint's weights against the reference `KimiK3VisionModel` in fp32 (`goldens.to_fp32`), on
small images.
Not the bf16 reference: its own rounding is larger than the device's error. `test_full_size.py`
runs it on a full-size image against the saved fp32 outputs. Each grid runs in every bucket that holds it, one after
the other on the same weights, each against the reference.

`test_vision_model_video` runs small video chunks of 2 to 4 frames: the time embedding, RoPE repeated per frame,
attention over every frame of the chunk and the merger's mean over frames.

`test_vision_model_small_image` is the CI end-to-end check: images of 28x32 and 48x48 patches (392x448 and
672x672 px), so the CPU reference takes seconds. The config and kernels stay at production size.

`test_replay_alternates_buckets` replays the traces of every bucket in turn and checks that none changes another's
output."""

from __future__ import annotations

import copy

import pytest
import torch

import ttnn

from models.experimental.kimi_k3_moonvit_v2.tests.common import (
    CI,
    REAL,
    assert_quality_parts,
    RING,
    RING_TRACE,
    ModelTraces,
    assert_same_as_untraced,
    build_model,
    random_patches,
)
from models.experimental.kimi_k3_moonvit_v2.tests.goldens import to_fp32, use_chunked_attention
from models.experimental.kimi_k3_moonvit_v2.tests.grids import (
    ATTENTION_GRIDS,
    MODEL_SMALL_IMAGE_GRIDS,
    MODEL_VIDEO_GRIDS,
    alternating_grids,
    grid_id,
)
from models.experimental.kimi_k3_moonvit_v2.tt.bucket_config import BUCKETS


PCC = 0.99
RELATIVE_RMSE = 0.07


def check_vision_model(mesh_device, config, reference, grid) -> None:
    """The model on the ring on random patches of `grid`, in every bucket that holds it, against the fp32 reference
    computed here. Every bucket runs and is logged before any failure is raised."""
    tt = build_model(mesh_device, config, reference)
    pixels, grid_thws = random_patches(config, grid)
    with torch.no_grad(), use_chunked_attention():
        (golden,) = to_fp32(copy.deepcopy(reference))(pixels.float(), grid_thws)
    (grid_row,) = grid
    parts = [
        (f"in {bucket.padded_length} rows", golden, tt.run(pixels, grid_thws, bucket))
        for bucket in tt.buckets
        if bucket.bucket_config.holds(*grid_row)
    ]
    assert parts
    assert_quality_parts(parts, PCC, RELATIVE_RMSE, grid_id(grid))


@RING
@REAL
@ATTENTION_GRIDS
def test_vision_model(mesh_device, config, reference, grid):
    check_vision_model(mesh_device, config, reference, grid)


@CI
@RING
@REAL
@pytest.mark.timeout(450)
@MODEL_VIDEO_GRIDS
def test_vision_model_video(mesh_device, config, reference, grid):
    check_vision_model(mesh_device, config, reference, grid)


@CI
@RING
@REAL
@MODEL_SMALL_IMAGE_GRIDS
def test_vision_model_small_image(mesh_device, config, reference, grid):
    check_vision_model(mesh_device, config, reference, grid)


# The buckets `test_replay_alternates_buckets` replays, by index: all in order, then all in reverse.
ALTERNATING_TURNS = [*range(len(BUCKETS)), *reversed(range(len(BUCKETS)))]


@CI
@RING_TRACE
@REAL
def test_replay_alternates_buckets(mesh_device, config, reference):
    """Replays of the buckets in turn, with the inputs of each written once before them: every replay must give
    that grid's untraced output exactly, so no replay writes over another bucket's inputs, gather buffers or traces.
    """
    tt = build_model(mesh_device, config, reference)
    cases = []
    for grids in alternating_grids():
        case = []
        for bucket_config, (t, h, w) in zip(BUCKETS, grids, strict=True):
            pixels, grid_thws = random_patches(config, [(t, h, w)], seed=t)
            bucket, frames = tt.prepare_inputs(pixels, grid_thws)
            assert (bucket.padded_length, frames) == (bucket_config.padded_length, t)
            out = tt(bucket, frames)
            merged_n = h * w // config.merge_area
            case.append((pixels, grid_thws, merged_n, tt.gather_output(out, logical_n=merged_n)))
            ttnn.deallocate(out)
        cases.append(case)

    with ModelTraces(tt) as traces:
        for case in cases:
            prepared = [tt.prepare_inputs(pixels, grid_thws) for pixels, grid_thws, _, _ in case]
            for turn in ALTERNATING_TURNS:
                bucket, frames = prepared[turn]
                *_, merged_n, untraced = case[turn]
                out = tt.gather_output(traces.replay(bucket, frames), logical_n=merged_n)
                assert_same_as_untraced(untraced, out, f"{bucket.padded_length} rows, {frames} frames")

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Device: `TT_Patch_Merger` on window-ordered rows against the reference `tpool_patch_merger` on raster
rows: still images (a reshape, exact) and video chunks of t frames (the mean over frames)."""

from __future__ import annotations

import torch

from models.experimental.kimi_k3_moonvit_v2.tests import host_prep
from models.experimental.kimi_k3_moonvit_v2.reference.modeling_kimi_k3 import tpool_patch_merger
from models.experimental.kimi_k3_moonvit_v2.tests.common import (
    random_tensor,
    assert_quality,
    one_chip_config,
    ChipRows,
    P150,
    SIMULATOR,
)
from models.experimental.kimi_k3_moonvit_v2.tests.grids import (
    BUCKET_IMAGES,
    BUCKET_VIDEOS,
    SIMULATOR_BUCKET,
    SIMULATOR_GRID,
    bucket_grid,
)
from models.experimental.kimi_k3_moonvit_v2.tt.patch_merger import TT_Patch_Merger


def check_patch_merger(mesh_device, config, bucket, grid) -> None:
    """An image or a chunk of t frames padded to the bucket's length; one chip runs its quarter (`ChipRows`). Each
    chip's share is whole windows of 4t rows, so the merged tokens on the mesh are those of its patch rows."""
    tt = TT_Patch_Merger(one_chip_config(config))

    ((t, h, w),) = grid
    x = random_tensor(t * h * w, config.hidden_size)
    # The mean of the bf16 values in fp32, rounded once, as the device does.
    (golden,) = tpool_patch_merger(x.float(), torch.tensor(grid), merge_kernel_size=config.merge_kernel_size)
    golden = golden.reshape(-1, config.merged_dim).bfloat16()

    rows = ChipRows(t * h * w, bucket.padded_length)
    merged = ChipRows(h * w // config.merge_area, bucket.padded_length // (config.merge_area * t))
    out = tt(rows.shard(host_prep.to_window_order(x, t, h, w, config.merge_kernel_size), mesh_device), t)
    golden, actual = merged.real_rows(golden), merged.gather(out, mesh_device)
    assert_quality(golden, actual)
    if t == 1:
        assert torch.equal(golden, actual)  # a pure copy


@P150
@BUCKET_IMAGES
def test_patch_merger(mesh_device, config, bucket, size):
    check_patch_merger(mesh_device, config, bucket, bucket_grid(bucket, size))


@P150
@BUCKET_VIDEOS
def test_patch_merger_video(mesh_device, config, bucket, t, size):
    check_patch_merger(mesh_device, config, bucket, bucket_grid(bucket, size, t))


@SIMULATOR
def test_patch_merger_small(mesh_device, config):
    """Sized for ttsim: one chip's quarter of SIMULATOR_BUCKET."""
    check_patch_merger(mesh_device, config, SIMULATOR_BUCKET, SIMULATOR_GRID)

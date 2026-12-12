# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Device: `TT_Patch_Merger` on window-ordered rows against the reference `tpool_patch_merger` on raster
rows: still images (a reshape, exact) and video chunks of t frames (the mean over frames)."""

from __future__ import annotations

import pytest
import torch

from models.experimental.kimi_k3_moonvit_v2.tt import host_prep
from models.experimental.kimi_k3_moonvit_v2.reference.modeling_kimi_k3 import tpool_patch_merger
from models.experimental.kimi_k3_moonvit_v2.tests.common import (
    random_tensor,
    assert_quality,
    device_config,
    padding_layout_grid,
    PADDING_LAYOUT_GRIDS,
    MeshRows,
    P150,
    SIMULATOR_GRID,
    SIMULATOR,
    simulator_config,
)
from models.experimental.kimi_k3_moonvit_v2.tt.patch_merger import TT_Patch_Merger


def check_patch_merger(mesh_device, sp_axis, config, grid) -> None:
    """`grid` padded to `config.max_patches`, the ring's length; one chip runs its quarter (`MeshRows`)."""
    tt = TT_Patch_Merger(device_config(config, sp_axis))

    _, h, w = grid[0]
    x = random_tensor(h * w, config.hidden_size)
    (golden,) = tpool_patch_merger(x, torch.tensor(grid), merge_kernel_size=config.merge_kernel_size)
    golden = golden.reshape(-1, config.merged_dim)

    # A window is 4 consecutive rows and each chip's share is whole windows, so the merged tokens on
    # the mesh are those of its patch rows.
    rows = MeshRows(h * w, config.max_patches, sp_axis)
    merged = MeshRows(h * w // config.merge_area, config.max_patches // config.merge_area, sp_axis)
    out = tt(rows.shard(host_prep.to_window_order(x, h, w, config.merge_kernel_size), mesh_device))
    # A pure copy: the result must match exactly.
    golden, actual = merged.real_rows(golden), merged.gather(out, mesh_device)
    assert_quality(golden, actual)
    assert torch.equal(golden, actual)


@P150
@PADDING_LAYOUT_GRIDS
def test_patch_merger(mesh_device, sp_axis, num_links, config, size):
    check_patch_merger(mesh_device, sp_axis, config, padding_layout_grid(size))


# Video chunks (t, h, w) at the production padded length; one P150 runs the last ring chip with real rows:
#   2x192x192: two frames that fill the padded length exactly
#   3x156x156: three frames, ending inside the last chip
#   4x496x36:  four frames of the largest frame grid, the largest chunk (MAX_CHUNK_PATCHES)
#   2x8x12:    a small chunk, almost all padding
VIDEO_MERGER_GRIDS = {
    "2x192x192": (2, 192, 192),
    "3x156x156": (3, 156, 156),
    "4x496x36": (4, 496, 36),
    "2x8x12": (2, 8, 12),
}


def check_video_patch_merger(mesh_device, sp_axis, config, grid) -> None:
    """A chunk of t frames padded to `config.max_patches`; one chip runs its quarter (`MeshRows`). Each chip's share
    is whole windows of 4t rows, so the merged tokens on the mesh are those of its patch rows."""
    tt = TT_Patch_Merger(device_config(config, sp_axis))

    t, h, w = grid
    x = random_tensor(t * h * w, config.hidden_size)
    # The mean of the bf16 values in fp32, rounded once, as the device does.
    (golden,) = tpool_patch_merger(x.float(), torch.tensor([grid]), merge_kernel_size=config.merge_kernel_size)
    golden = golden.reshape(-1, config.merged_dim).bfloat16()

    rows = MeshRows(t * h * w, config.max_patches, sp_axis)
    merged = MeshRows(h * w // config.merge_area, config.max_patches // (config.merge_area * t), sp_axis)
    out = tt(rows.shard(host_prep.to_window_order(x, h, w, config.merge_kernel_size, t), mesh_device), t)
    golden, actual = merged.real_rows(golden), merged.gather(out, mesh_device)
    assert_quality(golden, actual)


@P150
@pytest.mark.parametrize("grid", VIDEO_MERGER_GRIDS.values(), ids=VIDEO_MERGER_GRIDS.keys())
def test_patch_merger_video(mesh_device, sp_axis, num_links, config, grid):
    check_video_patch_merger(mesh_device, sp_axis, config, grid)


@SIMULATOR
def test_patch_merger_small(mesh_device, sp_axis, num_links, config):
    """Sized for ttsim: one chip's quarter of a ring padded to SIMULATOR_ROWS."""
    check_patch_merger(mesh_device, sp_axis, simulator_config(config), SIMULATOR_GRID)

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""
L1 HEIGHT_SHARDED input and COL_MAJOR shard orientation, bf16, weight / bias bf16 RM.

The planner maps every shard grid onto one logical grid (gx channel slices x gy row slices) and places the shards
through core_of(lx, ly): HEIGHT_SHARDED is gx = 1 with the shards in the orientation's core order; BLOCK_SHARDED
COL_MAJOR transposes the grid's axes. These tests pin the topologies the map produces:

  * a HEIGHT_SHARDED statistic unit that wraps a grid row (N = 2 on 4x3: 6-core bands; the stats multicast group is
    not a rectangle, the helper splits it);
  * HEIGHT_SHARDED shards straddling images inside a core (two image segments per core, one band of every core);
  * HEIGHT_SHARDED with COL_MAJOR orientation (the shards run down the grid's columns; a band wraps a column);
  * BLOCK_SHARDED COL_MAJOR with groups straddling core rows (the unit is band columns x every row: a ColumnMajor
    multicast group, pilot sources off the root's physical row);
plus the COL_MAJOR output spec, the program cache with a fresh shard address, an offset-heavy input (the
shifted-moment variance on HEIGHT_SHARDED) and the sparse-grid refusal.
"""

import pytest
import torch
import ttnn

from tests.ttnn.unit_tests.operations.fused.group_norm.group_norm_test_utils import (
    BF16_SHARDED_TOLERANCE,
    EPS,
    check_output,
    create_ttnn_input_tensor,
    run_group_norm,
    shard_config,
    shard_memory_config,
    torch_group_norm,
)

pytestmark = pytest.mark.use_module_device

AXES = dict(
    dtype=ttnn.bfloat16,
    affine="gamma_beta",
    affine_dtype=ttnn.bfloat16,
    affine_layout=ttnn.ROW_MAJOR_LAYOUT,
)

LAYOUTS = [pytest.param(ttnn.TILE_LAYOUT, id="tile"), pytest.param(ttnn.ROW_MAJOR_LAYOUT, id="rm")]
INPLACE = [pytest.param(False, id="oop"), pytest.param(True, id="inplace")]

# `inputs` entries (shard_memory_config builds them).
TOPOLOGY_CASES = [
    # N = 2 on a 4x3 grid: each image is 6 shards, so a unit's cores wrap from grid row 0 into row 1.
    pytest.param(((2, 1, 384, 64), 8, (4, 3), "HS"), id="hs_2x384x64_4x3_band_wraps_row"),
    # 192 rows over 2 cores (96 each): core 0 holds image 0 and the first third of image 1 (two segments).
    pytest.param(((3, 1, 64, 64), 4, (2, 1), "HS"), id="hs_3x64x64_2x1_images_straddle_core"),
    # BLOCK_SHARDED COL_MAJOR, 1280 channels over 7 core rows (192-wide shards, Cg = 40): groups straddle core rows,
    # the last row is padded.
    pytest.param(((1, 1, 1024, 1280), 32, (8, 7), "COL"), id="bscol_1024x1280_8x7_groups_straddle_rows"),
]


@pytest.mark.parametrize("inplace", INPLACE)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("inputs", TOPOLOGY_CASES)
def test_topology(device, inputs, layout, inplace):
    torch.manual_seed(0)
    run_group_norm(inputs, device=device, layout=layout, inplace=inplace, **AXES)


def _run_direct(device, torch_input, G, cfg, layout, *, inplace, gamma=True, beta=True):
    """Run the op on an explicitly configured sharded input; check values and the output contract."""
    C = torch_input.shape[-1]
    torch_gamma = torch.randn(1, 1, 1, C, dtype=torch.float32).to(torch.bfloat16) if gamma else None
    torch_beta = torch.randn(1, 1, 1, C, dtype=torch.float32).to(torch.bfloat16) if beta else None
    expected = torch_group_norm(torch_input, G, gamma=torch_gamma, beta=torch_beta, eps=EPS)
    tt_in = create_ttnn_input_tensor(torch_input, device, dtype=ttnn.bfloat16, layout=layout, memory_config=cfg)
    tt_g = (
        create_ttnn_input_tensor(torch_gamma, device, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
        if gamma
        else None
    )
    tt_b = (
        create_ttnn_input_tensor(torch_beta, device, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
        if beta
        else None
    )
    in_addr = tt_in.buffer_address()
    out = ttnn.group_norm(tt_in, G, weight=tt_g, bias=tt_b, epsilon=EPS, inplace=inplace)
    out_cfg = out.memory_config()
    assert out_cfg.memory_layout == cfg.memory_layout
    assert out_cfg.buffer_type == ttnn.BufferType.L1
    assert list(out_cfg.shard_spec.shape) == list(cfg.shard_spec.shape)
    assert out_cfg.shard_spec.grid == cfg.shard_spec.grid
    assert out_cfg.shard_spec.orientation == cfg.shard_spec.orientation
    if inplace:
        assert out.buffer_address() == in_addr, "inplace=True must return the input's own buffer"
    check_output(
        out,
        expected,
        shape=list(torch_input.shape),
        dtype=ttnn.bfloat16,
        expected_layout=layout,
        tolerance=BF16_SHARDED_TOLERANCE,
    )
    return out


@pytest.mark.parametrize("inplace", INPLACE)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_hs_col_major_orientation(device, layout, inplace):
    """HEIGHT_SHARDED, COL_MAJOR: shard i on the i-th core in column-major order. N = 2 on a 3x4 grid: each image is
    6 shards, so a unit's cores wrap from grid column 0 into column 1 (a ColumnMajor multicast run)."""
    torch.manual_seed(3)
    shape, G = (2, 1, 384, 64), 8
    cfg = shard_config(
        (64, 64),
        (3, 4),
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        layout=layout,
        dtype=ttnn.bfloat16,
        orientation=ttnn.ShardOrientation.COL_MAJOR,
        device=device,
    )
    torch_input = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    _run_direct(device, torch_input, G, cfg, layout, inplace=inplace)


@pytest.mark.parametrize(
    "layout, inplace",
    [
        pytest.param(ttnn.TILE_LAYOUT, False, id="tile-oop"),
        pytest.param(ttnn.ROW_MAJOR_LAYOUT, True, id="rm-inplace"),
        pytest.param(ttnn.TILE_LAYOUT, True, id="tile-inplace"),
        pytest.param(ttnn.ROW_MAJOR_LAYOUT, False, id="rm-oop"),
    ],
)
def test_bs_col_major_output_spec(device, layout, inplace):
    """BLOCK_SHARDED COL_MAJOR (the OFT bn32 shape, 5x4): the output keeps the input's shard spec, orientation
    included; in place returns the input's buffer."""
    torch.manual_seed(4)
    inputs = ((1, 1, 480, 256), 16, (5, 4), "COL")
    cfg = shard_memory_config(inputs, layout=layout, dtype=ttnn.bfloat16, device=device)
    assert cfg.shard_spec.orientation == ttnn.ShardOrientation.COL_MAJOR
    torch_input = torch.randn(inputs[0], dtype=torch.float32).to(torch.bfloat16)
    _run_direct(device, torch_input, inputs[1], cfg, layout, inplace=inplace)


HS_REPR = ((1, 1, 2048, 128), 16, (8, 8), "HS")  # unet_3d 32x128 shards, one 64-core statistic unit


@pytest.mark.parametrize(
    "layout, inplace",
    [
        pytest.param(ttnn.ROW_MAJOR_LAYOUT, True, id="rm-inplace"),
        pytest.param(ttnn.TILE_LAYOUT, False, id="tile-oop"),
    ],
)
def test_hs_program_cache_fresh_address(device, layout, inplace):
    """A cached program must re-bind its shard-backed CBs to a fresh input (and output) address: run, shift the
    allocator with a spacer shard, run again; both calls are checked against torch."""
    torch.manual_seed(1)
    run_group_norm(HS_REPR, device=device, layout=layout, inplace=inplace, **AXES)
    spacer_inputs = ((1, 1, 1024, 128), 16, (8, 8), "HS")
    spacer = ttnn.from_torch(
        torch.zeros(spacer_inputs[0], dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=shard_memory_config(
            spacer_inputs, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, device=device
        ),
    )
    torch.manual_seed(2)
    run_group_norm(HS_REPR, device=device, layout=layout, inplace=inplace, **AXES)
    spacer.deallocate()


@pytest.mark.parametrize("offset", [5.0, 10.0], ids=["mean5", "mean10"])
@pytest.mark.parametrize("inplace", INPLACE)
def test_hs_offset_heavy(device, offset, inplace):
    """mean >> std on HEIGHT_SHARDED RM (the unet_3d stem geometry): the shifted-moment variance must hold the bf16
    sharded tolerance."""
    torch.manual_seed(42)
    inputs = ((1, 1, 16384, 64), 8, (8, 8), "HS")
    cfg = shard_memory_config(inputs, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, device=device)
    torch_input = (torch.randn(inputs[0], dtype=torch.float32) + offset).to(torch.bfloat16)
    _run_direct(device, torch_input, inputs[1], cfg, ttnn.ROW_MAJOR_LAYOUT, inplace=inplace)


def test_hs_sparse_grid_refused(device, expect_error):
    """More cores than shards (a 10x7 grid for 64 shards on Blackhole): a refusal with a clear message, never a silent
    misplacement."""
    grid = device.compute_with_storage_grid_size()
    if grid.x >= 10 and grid.y >= 7:
        shape, shard, sgrid = (1, 1, 131072, 32), (2048, 32), (10, 7)  # 64 shards on 70 cores
    else:
        shape, shard, sgrid = (1, 1, 4096, 32), (1024, 32), (4, 2)  # 4 shards on 8 cores
    cfg = shard_config(
        shard,
        sgrid,
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        dtype=ttnn.bfloat16,
    )
    tt_in = create_ttnn_input_tensor(
        torch.randn(shape, dtype=torch.float32).to(torch.bfloat16),
        device,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=cfg,
    )
    with expect_error(NotImplementedError, "sparse grid"):
        ttnn.group_norm(tt_in, 8, epsilon=EPS, inplace=True)

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Regime-pinned plan tests (op_design.md, Work Distribution): the acceptance shapes land in the regime they are
meant to exercise. Host-side only (plan() builds no program); the numerics of the same shapes are covered by
test_g1_minimal_matmul.py. The plans are derived from the device grid, so the assertions are the regime predicates,
not grid dimensions."""

from __future__ import annotations

import pytest
import torch
import ttnn

from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul_program_descriptor as pd


def _plan(device, a_shapes, b_shape, epilogue="none", weight_dtype=ttnn.bfloat16, fidelity=ttnn.MathFidelity.HiFi4):
    segs = [
        ttnn.from_torch(torch.zeros(s), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device) for s in a_shapes
    ]
    b = ttnn.from_torch(torch.zeros(b_shape), dtype=weight_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    n = b_shape[-1] // 2 if epilogue == "swiglu" else b_shape[-1]
    out_shape = list(a_shapes[0][:-1]) + [n]
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(out_shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    a = segs if len(segs) > 1 else segs[0]
    geom, grid, blk, _ = pd.plan(a, b, out, True, device, epilogue=epilogue, math_fidelity=fidelity)
    return geom, grid, blk


@pytest.fixture(autouse=True)
def _grid_at_least_8x8(device):
    g = device.compute_with_storage_grid_size()
    if g.x < 8 or g.y < 8:
        pytest.skip("the pinned plans assume a grid >= 8x8")


def test_r1a_two_d_multi_k_block(device):
    """2-D split with line multicast and a multi-K-block walk (cb_partials)."""
    geom, grid, blk = _plan(device, [(1, 512, 2048)], (2048, 1024))
    assert pd.operand_mode(geom, grid, blk) == 1
    assert grid.grid_m > 1 and grid.grid_n > 1
    assert blk.num_k_blocks > 1 and blk.use_partials


def test_r1a_fixed_and_split_lines_both_reached(device):
    """The acceptance 2-D shapes exercise both R1a sub-modes: fixed (staggered) injectors and the split lines."""
    split_modes = set()
    for a_shape, b_shape in [
        ((1, 512, 2048), (2048, 1024)),
        ((1, 200, 512), (512, 384)),
        ((2, 3, 64, 256), (256, 512)),
        ((3, 100, 256), (1, 1, 256, 192)),
        ((1, 64, 8192), (8192, 256)),
    ]:
        geom, grid, blk = _plan(device, [a_shape], b_shape)
        if pd.operand_mode(geom, grid, blk) == 1:
            split_modes.add(pd.r1a_split(geom, grid, blk))
    assert split_modes == {True, False}


def test_r1b_one_tile_row_wide_n(device):
    """One tile row, wide N: the 1-D N split with the A broadcast on the writer (R1b; bank placement where B is in
    bank runs)."""
    geom, grid, blk = _plan(device, [(1, 32, 4096)], (4096, 2048))
    assert pd.operand_mode(geom, grid, blk) == 2
    assert grid.grid_m == 1 and grid.grid_n > 1


def test_r1b_bank_swiglu_exchange(device):
    """swiglu on one tile row: the R1b-bank split with the (gate, up) partner exchange."""
    geom, grid, blk = _plan(device, [(1, 32, 1024)], (1024, 2048), epilogue="swiglu")
    assert geom.xchg and grid.placement == "bank"
    assert pd.operand_mode(geom, grid, blk) == 2


def test_r1e_tall_narrow_one_k_block(device):
    """Tall and narrow: the M-only split with B resident and multicast per rectangle (R1e); one K-block, no
    accumulator (S1)."""
    geom, grid, blk = _plan(device, [(1, 4096, 128)], (128, 64))
    assert grid.grid_n == 1 and grid.grid_m > 1
    assert pd.r1_b_mcast(geom, grid, blk) and blk.weight_resident
    assert blk.num_k_blocks == 1 and not blk.use_partials


def test_concat_seam_inside_a_k_block(device):
    """A = [prefix, suffix]: the seam (kt_prefix = 2 tiles) lies strictly inside the first K-block, so the reader
    splits that K-block's rows per segment."""
    geom, grid, blk = _plan(device, [(1, 100, 64), (1, 100, 160)], (256, 256))
    kt_prefix = 2
    assert geom.tensor_k_tiles == 7
    assert blk.block_k_tiles > kt_prefix  # K-block 0 = [0, block_k) holds prefix and suffix tiles


def test_folded_leading_dims_pad_each_image(device):
    """Leading dims fold into M with every image tile-padded on its own: 3 x ceil(100 / 32) = 12 tile rows."""
    geom, _, _ = _plan(device, [(3, 100, 256)], (1, 1, 256, 192))
    assert geom.tensor_m_tiles == 12

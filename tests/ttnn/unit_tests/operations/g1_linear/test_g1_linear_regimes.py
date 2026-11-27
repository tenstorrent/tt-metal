# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Regime pins for g1_linear (op_design.md, Work Distribution: "Regime-pinned tests").

The acceptance test is a correctness floor: every shape passes on the plain per-core R1 walk too, so it cannot see
whether the planner still lands each shape in the regime the design built for it (A / B multicast, the bank-local
weight stream, the B broadcast of a tall split, the dram_sharded bank workers) or how much of the grid it fills.
These tests run the host planner only (plan() / plan_dram_sharded() + select_regime()) on device tensors; no kernel
is dispatched.
"""

from __future__ import annotations

import math

import pytest
import torch
import ttnn

from ttnn.operations.g1_linear.g1_linear_program_descriptor import (
    TILE,
    plan,
    plan_dram_sharded,
    select_regime,
)

BF16, BFP8, BFP4 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b
_ML = ttnn.TensorMemoryLayout


def _dev(t, device, dtype, mem=ttnn.DRAM_MEMORY_CONFIG):
    x = ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    return ttnn.to_memory_config(x, mem) if mem != ttnn.DRAM_MEMORY_CONFIG else x


def _plan(
    device,
    a_shape,
    b_shape,
    *,
    a_dtype=BF16,
    b_dtype=BF16,
    a_mem=ttnn.DRAM_MEMORY_CONFIG,
    b_mem=ttnn.DRAM_MEMORY_CONFIG,
    fidelity=ttnn.MathFidelity.HiFi4,
):
    a = _dev(torch.randn(a_shape), device, a_dtype, a_mem)
    b = _dev(torch.randn(b_shape), device, b_dtype, b_mem)
    out_shape = list(a_shape)[:-1] + [b_shape[-1]]
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(out_shape), BF16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
    geom, grid, blk, _ = plan(a, b, out, True, device, math_fidelity=fidelity)
    cores = grid.grid_b * grid.grid_m * grid.grid_n
    return select_regime("interleaved", geom, grid, blk), cores, blk


def _num_cores(device):
    g = device.compute_with_storage_grid_size()
    return g.x * g.y


def _need_grid(device, x=8, y=8):
    g = device.compute_with_storage_grid_size()
    if g.x < x or g.y < y:
        pytest.skip(f"regime pins assume a grid >= {x}x{y}, got {g.x}x{g.y}")


@pytest.mark.parametrize(
    "a_shape,b_shape,a_buf,b_dtype,fidelity,want",
    [
        # 2-D split with row / column multicast (A and B comparable).
        pytest.param(
            (1, 1024, 1024), (1024, 1024), "dram", BF16, ttnn.MathFidelity.HiFi4, {"R1a", "R1a-split"}, id="2d_mcast"
        ),
        # Qwen3.8 prefill M = 128 and decode-shaped M = 32: the bank-local weight stream + A broadcast.
        pytest.param(
            (1, 128, 1536), (1536, 1024), "l1", BFP4, ttnn.MathFidelity.LoFi, {"R1b-bank"}, id="prefill128_bank"
        ),
        # (the bank candidate competes on split_cost with the flat A broadcast; at M = 32 the flat one may win)
        pytest.param(
            (1, 1, 32, 1024),
            (1024, 2048),
            "dram",
            BFP4,
            ttnn.MathFidelity.LoFi,
            {"R1b-bank", "R1b"},
            id="decode32_a_broadcast",
        ),
        # Tall, narrow: M-only split, B broadcast.
        pytest.param((1, 4096, 256), (256, 128), "dram", BF16, ttnn.MathFidelity.HiFi4, {"R1e"}, id="tall_narrow"),
        # FLUX.2 guidance linear_1 (bf16, K = 256): a 16 KB A K-block. The wide-split gate relaxation
        # (ACT_STREAM_WIDE_MIN_KBLOCK_BYTES) keeps it on the A broadcast over the grid (verifier: 24 cores / 14.4 us
        # on plain R1 before, 110 cores / 9.5 us after; stock 10.8 us).
        pytest.param(
            (1, 256), (256, 6144), "dram", BF16, ttnn.MathFidelity.HiFi2, {"R1b-bank", "R1b"}, id="flux_guidance_l1"
        ),
    ],
)
def test_interleaved_regime(device, a_shape, b_shape, a_buf, b_dtype, fidelity, want):
    _need_grid(device)
    a_mem = ttnn.L1_MEMORY_CONFIG if a_buf == "l1" else ttnn.DRAM_MEMORY_CONFIG
    regime, cores, _ = _plan(device, a_shape, b_shape, b_dtype=b_dtype, a_mem=a_mem, fidelity=fidelity)
    assert regime in want, f"{a_shape} x {b_shape}: planned {regime}, design wants {want}"
    # Every design regime here fills at least half the grid (the planner's whole point).
    assert cores >= _num_cores(device) // 2, f"{regime} on {cores} of {_num_cores(device)} cores"


def test_weight_in_l1_is_not_bank_local(device):
    """B interleaved in L1: bank runs do not exist, so the flat A broadcast (or R1) serves it, never R1b-bank."""
    _need_grid(device)
    regime, _, _ = _plan(device, (1, 1, 32, 512), (512, 1024), b_mem=ttnn.L1_MEMORY_CONFIG)
    assert regime in {"R1b", "R1"}, regime


@pytest.mark.parametrize(
    "a_shape,b_shape",
    [((1, 4, 64, 128), (1, 4, 128, 256)), ((2, 64, 256), (2, 256, 128)), ((3, 96, 64), (3, 64, 160))],
)
def test_batched_weight_regime(device, a_shape, b_shape):
    _need_grid(device)
    regime, cores, blk = _plan(device, a_shape, b_shape)
    assert regime == "R1d", regime
    assert cores > 1


def test_deep_k_walks_k_blocks(device):
    """K = 8192 does not fit one resident K-block beside the operands: the K-walk takes several K-blocks."""
    _need_grid(device)
    _, _, blk = _plan(device, (1, 1, 32, 8192), (8192, 256))
    assert blk.num_k_blocks > 1 and blk.use_partials


@pytest.mark.parametrize("m,k,n,cores", [(1, 1024, 2048, 8), (32, 1024, 2048, 8), (1, 2560, 4608, 10)])
def test_dram_sharded_regime(device, m, k, n, cores):
    _need_grid(device)
    grid = device.compute_with_storage_grid_size()
    crs = ttnn.num_cores_to_corerangeset(cores, grid, True)
    m_pad = -(-m // TILE) * TILE
    a_mc = ttnn.MemoryConfig(
        _ML.WIDTH_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(crs, [m_pad, k // cores], ttnn.ShardOrientation.ROW_MAJOR)
    )
    banks = device.dram_grid_size().x
    width = -(-n // (TILE * banks)) * TILE
    bgrid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))})
    b_mc = ttnn.MemoryConfig(
        _ML.WIDTH_SHARDED, ttnn.BufferType.DRAM, ttnn.ShardSpec(bgrid, [k, width], ttnn.ShardOrientation.ROW_MAJOR)
    )
    a = _dev(torch.randn(1, 1, m, k), device, BF16, a_mc)
    b = _dev(torch.randn(k, n) / math.sqrt(k), device, BFP4, b_mc)
    from ttnn.operations.g1_linear.g1_linear_program_descriptor import dram_sharded_output_memory_config

    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, m, n]), BF16, ttnn.TILE_LAYOUT, device, dram_sharded_output_memory_config(a, b)
    )
    geom, topo, blk = plan_dram_sharded(a, b, out, True, math_fidelity=ttnn.MathFidelity.LoFi)
    assert select_regime("dram_sharded", geom, None, blk) == "R4"
    # One or more workers per used bank (the cores_per_bank split), every K shard a round.
    assert len(topo.workers) >= len(topo.primaries) == -(-(-(-n // TILE)) // topo.bank_n_tiles)
    assert blk.num_k_blocks % topo.num_shards == 0


# ---------------------------------------------------------------------------
# Refinement 1: transposes on every interleaved regime (op_design.md, Transposes)
# ---------------------------------------------------------------------------


def _plan_t(device, a_shape, b_shape, transpose, *, b_dtype=BF16, a_mem=ttnn.DRAM_MEMORY_CONFIG, fidelity=None):
    """The planner on STORED shapes with transpose "a" / "b" (logical geometry, transposed page maps)."""
    ta, tb = "a" in transpose, "b" in transpose
    a = _dev(torch.randn(a_shape), device, BF16, a_mem)
    b = _dev(torch.randn(b_shape), device, b_dtype)
    m = a_shape[-1] if ta else a_shape[-2]
    n = b_shape[-2] if tb else b_shape[-1]
    out_shape = list(a_shape)[:-2] + [m, n]
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(out_shape), BF16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
    geom, grid, blk, _ = plan(
        a, b, out, True, device, math_fidelity=fidelity or ttnn.MathFidelity.HiFi4, transpose_a=ta, transpose_b=tb
    )
    return select_regime("interleaved", geom, grid, blk), grid.grid_b * grid.grid_m * grid.grid_n, geom, blk


@pytest.mark.parametrize(
    "a_shape,b_shape,transpose,a_buf,b_dtype,fidelity,want",
    [
        # transpose_a keeps every regime (A is read through its page map either way), incl. the bank-local split.
        pytest.param((1, 1024, 1024), (1024, 1024), "a", "dram", BF16, None, {"R1a", "R1a-split"}, id="ta_2d_mcast"),
        pytest.param((1, 1536, 128), (1536, 1024), "a", "l1", BFP4, "lofi", {"R1b-bank"}, id="ta_prefill128_bank"),
        pytest.param((1, 256, 4096), (256, 128), "a", "dram", BF16, None, {"R1e"}, id="ta_tall_narrow"),
        # transpose_b: no bank runs (stored (N, K)), so the 1-D A broadcast is the flat one.
        pytest.param((1, 1024, 1024), (1024, 1024), "b", "dram", BF16, None, {"R1a", "R1a-split"}, id="tb_2d_mcast"),
        pytest.param((1, 1, 32, 1024), (2048, 1024), "b", "dram", BFP4, "lofi", {"R1b"}, id="tb_decode32_flat"),
        pytest.param((1, 256), (6144, 256), "b", "dram", BF16, None, {"R1b"}, id="tb_flux_guidance_flat"),
        pytest.param((1, 4096, 256), (128, 256), "b", "dram", BF16, None, {"R1e"}, id="tb_tall_narrow"),
    ],
)
def test_transpose_regime(device, a_shape, b_shape, transpose, a_buf, b_dtype, fidelity, want):
    _need_grid(device)
    a_mem = ttnn.L1_MEMORY_CONFIG if a_buf == "l1" else ttnn.DRAM_MEMORY_CONFIG
    fid = ttnn.MathFidelity.LoFi if fidelity == "lofi" else None
    regime, cores, geom, blk = _plan_t(device, a_shape, b_shape, transpose, b_dtype=b_dtype, a_mem=a_mem, fidelity=fid)
    assert regime in want, f"{transpose}: {a_shape} x {b_shape}: planned {regime}, want {want}"
    assert cores >= _num_cores(device) // 2, f"{regime} on {cores} cores"
    if "a" in transpose:
        assert not blk.act_resident and geom.at_tile_bytes == ttnn.tile_size(BF16)

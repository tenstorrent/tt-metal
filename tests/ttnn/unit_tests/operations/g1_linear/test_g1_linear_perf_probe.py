# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Perf probe for g1_linear: a few model calls from eval/golden_tests/g1_linear/feature_spec.py (LOOSE_CASES), one
dispatch each, for `scripts/run_safe_pytest.sh --profile --no-py-zones` (read DEVICE KERNEL DURATION of the
GenericOpDeviceOperation rows). Correctness is only sanity-checked (PCC); the acceptance test owns correctness.
Stock ttnn.linear times (achievable_ns, p300c @ 1350 MHz) are in the ids for reference."""

from __future__ import annotations

import math

import pytest
import torch
import ttnn

from ttnn.operations.g1_linear import g1_linear

TILE = 32
BF16, BFP4, FP32 = ttnn.bfloat16, ttnn.bfloat4_b, ttnn.float32
_ML = ttnn.TensorMemoryLayout


def _pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def _cfg(fidelity):
    return ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True, math_approx_mode=False)


@pytest.mark.parametrize(
    "m,k,n,a_l1",
    [
        pytest.param(128, 5120, 8704, True, id="qwen_prefill_gate_up_l1_stock105us"),
        pytest.param(128, 1536, 5120, True, id="qwen_prefill_out_proj_l1_stock27us"),
        pytest.param(128, 5120, 3584, False, id="qwen_prefill_qkvg_dram_stock53us"),
    ],
)
def test_prefill(device, m, k, n, a_l1):
    torch.manual_seed(0)
    A = torch.randn(1, m, k)
    B = torch.randn(k, n) / math.sqrt(k)
    a = ttnn.from_torch(A, dtype=BF16, layout=ttnn.TILE_LAYOUT, device=device)
    if a_l1:
        a = ttnn.to_memory_config(a, ttnn.L1_MEMORY_CONFIG)
    b = ttnn.from_torch(B, dtype=BFP4, layout=ttnn.TILE_LAYOUT, device=device)
    out = g1_linear(a, b, dtype=BF16, compute_kernel_config=_cfg(ttnn.MathFidelity.LoFi))
    ref = A.float() @ ttnn.to_torch(b).float()
    assert _pcc(ttnn.to_torch(out).float(), ref) > 0.99


@pytest.mark.parametrize(
    "m,k,n,cores",
    [
        pytest.param(1, 4352, 5120, 8, id="qwen_decode_mlp_down_stock37us"),
        pytest.param(1, 5120, 4608, 10, id="qwen_decode_gdn_in_proj_stock37us"),
        pytest.param(1, 1536, 5120, 8, id="qwen_decode_out_proj_stock15us"),
    ],
)
def test_decode_dram_sharded(device, m, k, n, cores):
    torch.manual_seed(0)
    grid = device.compute_with_storage_grid_size()
    crs = ttnn.num_cores_to_corerangeset(cores, grid, True)
    a_mc = ttnn.MemoryConfig(
        _ML.WIDTH_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(crs, [TILE, k // cores], ttnn.ShardOrientation.ROW_MAJOR)
    )
    banks = device.dram_grid_size().x
    width = -(-n // (TILE * banks)) * TILE
    bgrid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))})
    b_mc = ttnn.MemoryConfig(
        _ML.WIDTH_SHARDED, ttnn.BufferType.DRAM, ttnn.ShardSpec(bgrid, [k, width], ttnn.ShardOrientation.ROW_MAJOR)
    )
    A = torch.randn(1, 1, m, k)
    B = torch.randn(k, n) / math.sqrt(k)
    a = ttnn.to_memory_config(ttnn.from_torch(A, dtype=BF16, layout=ttnn.TILE_LAYOUT, device=device), a_mc)
    b = ttnn.to_memory_config(ttnn.from_torch(B, dtype=BFP4, layout=ttnn.TILE_LAYOUT, device=device), b_mc)
    out = g1_linear(
        a,
        b,
        dtype=BF16,
        memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
        compute_kernel_config=_cfg(ttnn.MathFidelity.LoFi),
    )
    ref = A.float() @ ttnn.to_torch(b).float()
    assert _pcc(ttnn.to_torch(out).float(), ref) > 0.99


def test_flux_timestep_linear_1(device):
    """FLUX.2 timestep linear_1: fp32 (1, 256) x bf16 (256, 6144) -> fp32, HiFi2 (stock 12.8 us)."""
    torch.manual_seed(0)
    A = torch.randn(1, 256)
    B = torch.randn(256, 6144) / 16
    a = ttnn.from_torch(A, dtype=FP32, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(B, dtype=BF16, layout=ttnn.TILE_LAYOUT, device=device)
    out = g1_linear(a, b, compute_kernel_config=_cfg(ttnn.MathFidelity.HiFi2))
    ref = A.float() @ ttnn.to_torch(b).float()
    assert _pcc(ttnn.to_torch(out).float(), ref) > 0.999

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Precision baseline for g1_linear (verifier, Phase 0).

One shape per built regime family and precision corner: small single tile, mid-size 2-D (R1a), the same with a
row bias, a 16-bit-DEST bfloat8_b cell, the FLUX.2 fp32 timestep MLP (HiFi2), the PERF FOCUS 1 prefill shape
(bf16 x bfp4, LoFi, A in L1, R1b-bank) and the PERF FOCUS 2 decode shape (dram_sharded, R4).

The reference multiplies the operands as the device stores them (bfp8 / bfp4 block quantization applied), in
fp32, so the numbers measure the op, not the storage format. Gate: PCC and relative RMS (RMS error / reference
std) together, at the golden suite's limits (eval/golden_tests/g1_linear/helpers.py TOLERANCES at HiFi4,
LOW_FIDELITY_TOLERANCES at HiFi2 / LoFi).

Printed per shape (run with -s): PCC, max / mean abs error, relative RMS, ULP p99 at the output dtype, and the
got / true ratio spread (median, p5, p95) -- the scale-bug detector: a tight cluster around a constant != 1
is a structural scale error, a broad spread around 1.0 is rounding noise.
"""

from __future__ import annotations

import math
import re

import pytest
import torch
import ttnn

from eval.golden_tests.g1_linear.helpers import LOW_FIDELITY_TOLERANCES, TOLERANCES
from models.common.utility_functions import comp_allclose, comp_pcc
from ttnn.operations.g1_linear import g1_linear

TILE = 32
BF16, BFP8, BFP4, FP32 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.float32
HIFI4, HIFI2, LOFI = ttnn.MathFidelity.HiFi4, ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.LoFi
_ML = ttnn.TensorMemoryLayout


def _stored(t, dtype):
    """The values a `dtype` TILE tensor stores for `t`."""
    if dtype in (BFP8, BFP4):
        return ttnn.to_torch(ttnn.from_torch(t.float(), dtype=dtype, layout=ttnn.TILE_LAYOUT)).float()
    if dtype == FP32:
        return t.float()
    return t.to(torch.bfloat16).float()


def _ulp(ref, dtype):
    """One unit in the last place of `ref` at the output dtype (bf16: 8 mantissa bits incl. hidden; fp32: 24)."""
    bits = 24 if dtype == FP32 else 8
    e = torch.floor(torch.log2(ref.abs().clamp_min(torch.finfo(torch.float32).tiny)))
    return torch.pow(2.0, e - (bits - 1))


def _metrics(got, ref, out_dtype):
    got, ref = got.float().flatten(), ref.float().flatten()
    _, pcc = comp_pcc(ref, got)
    _, allclose_msg = comp_allclose(ref, got)
    max_abs = float(re.search(r"Max ATOL Delta: ([0-9.eE+-]+|nan|inf)", allclose_msg).group(1))
    err = got - ref
    mean_abs = err.abs().mean().item()
    rel_rms = (err.pow(2).mean().sqrt() / ref.std()).item()
    ulp_p99 = torch.quantile((err.abs() / _ulp(ref, out_dtype)).double(), 0.99).item()
    mask = ref.abs() > 1e-3 * ref.abs().max()
    ratio = (got[mask] / ref[mask]).double()
    r_med = ratio.median().item()
    r_p5, r_p95 = torch.quantile(ratio, 0.05).item(), torch.quantile(ratio, 0.95).item()
    return dict(
        pcc=float(pcc),
        max_abs=max_abs,
        mean_abs=mean_abs,
        rel_rms=rel_rms,
        ulp_p99=ulp_p99,
        ratio=(r_med, r_p5, r_p95),
    )


def _cfg(fidelity, acc):
    return ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=acc, math_approx_mode=False)


def _tolerance(out_dtype, acc, fidelity):
    table = TOLERANCES if fidelity == HIFI4 else LOW_FIDELITY_TOLERANCES
    return table[(out_dtype, acc)]


# (id, A shape, B shape, A dtype, B dtype, fidelity, fp32_dest_acc_en, bias, A in L1)
INTERLEAVED = [
    ("single_tile", (1, 1, 32, 32), (32, 32), BF16, BF16, HIFI4, True, False, False),
    ("mid_2d", (1, 384, 1024), (1024, 1024), BF16, BF16, HIFI4, True, False, False),
    ("mid_2d_bias", (1, 384, 1024), (1024, 1024), BF16, BF16, HIFI4, True, True, False),
    ("bfp8_dest16", (1, 256, 2048), (2048, 1024), BFP8, BFP8, HIFI4, False, False, False),
    ("flux_timestep_fp32", (1, 256), (256, 6144), FP32, BF16, HIFI2, True, False, False),
    ("qwen_prefill_gate_up_l1", (1, 128, 5120), (5120, 8704), BF16, BFP4, LOFI, True, False, True),
]


@pytest.mark.parametrize(
    "a_shape,b_shape,a_dtype,b_dtype,fidelity,acc,with_bias,a_l1",
    [p[1:] for p in INTERLEAVED],
    ids=[p[0] for p in INTERLEAVED],
)
def test_precision_interleaved(device, a_shape, b_shape, a_dtype, b_dtype, fidelity, acc, with_bias, a_l1):
    torch.manual_seed(0)
    k, n = b_shape
    A = _stored(torch.randn(*a_shape), a_dtype)
    B = _stored(torch.randn(*b_shape) / math.sqrt(k), b_dtype)
    a = ttnn.from_torch(A, dtype=a_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    if a_l1:
        a = ttnn.to_memory_config(a, ttnn.L1_MEMORY_CONFIG)
    b = ttnn.from_torch(B, dtype=b_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    bias_t, ref = None, A @ B
    if with_bias:
        bias = _stored(torch.randn(1, n), BF16)
        bias_t = ttnn.from_torch(bias, dtype=BF16, layout=ttnn.TILE_LAYOUT, device=device)
        ref = ref + bias
    out = g1_linear(a, b, bias=bias_t, compute_kernel_config=_cfg(fidelity, acc))
    got = ttnn.to_torch(out).float().reshape(ref.shape)
    m = _metrics(got, ref, a_dtype)
    print(f"\nPRECISION {a_shape}x{b_shape} {a_dtype}x{b_dtype} {fidelity} acc={acc} bias={with_bias}: {m}")
    pcc_min, rms_max = _tolerance(a_dtype, acc, fidelity)
    assert m["pcc"] >= pcc_min and m["rel_rms"] <= rms_max, m


def test_precision_dram_sharded(device):
    """PERF FOCUS 2: Qwen3.8 decode MLP down, (1, 1, 1, 4352) x (4352, 5120) bf16 x bfp4, LoFi, R4."""
    torch.manual_seed(0)
    m_rows, k, n, cores = 1, 4352, 5120, 8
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
    A = _stored(torch.randn(1, 1, m_rows, k), BF16)
    B = _stored(torch.randn(k, n) / math.sqrt(k), BFP4)
    a = ttnn.to_memory_config(ttnn.from_torch(A, dtype=BF16, layout=ttnn.TILE_LAYOUT, device=device), a_mc)
    b = ttnn.to_memory_config(ttnn.from_torch(B, dtype=BFP4, layout=ttnn.TILE_LAYOUT, device=device), b_mc)
    out = g1_linear(
        a, b, dtype=BF16, memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG, compute_kernel_config=_cfg(LOFI, True)
    )
    ref = A @ B
    got = ttnn.to_torch(out).float().reshape(ref.shape)
    m = _metrics(got, ref, BF16)
    print(f"\nPRECISION dram_sharded (1,1,1,{k})x({k},{n}) bf16xbfp4 LoFi acc=True: {m}")
    pcc_min, rms_max = _tolerance(BF16, True, LOFI)
    assert m["pcc"] >= pcc_min and m["rel_rms"] <= rms_max, m

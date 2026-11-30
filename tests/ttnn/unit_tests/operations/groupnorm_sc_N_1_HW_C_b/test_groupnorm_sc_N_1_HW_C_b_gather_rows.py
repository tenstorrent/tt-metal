# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 13 debug: the exact moment combine (hi / lo gathered rows) and its L1 fallback.

The collapse and the root's sender sum are matmuls whose fp32 operands reach the FPU as tf32. With a pilot k far from
its group mean (a tail sample), var = Q2/n - mean'^2 cancels and amplifies that truncation: the golden
1x1x32x128 G4 fp32 cell regressed past its 0.01 relative-RMS bar. Each moment lane therefore crosses both matmuls as
hi (tf32-exact) + lo, which takes 2 gathered rows per unit core (plan.gather_rows = 2). Where the extra rows leave no
feasible L1 plan (bfloat8_b at W >= 65 channel tiles), the plan falls back to 1 row: lo folds back into the sums row
and only the root's sender sum truncates.

- test_tail_pilot_fp32_exact_combine: fp32, mean 0, every group's pilot at +3 sigma. The default plan (2 rows) is
  held to an absolute bar and to <= 0.8x the forced 1-row fallback's error on the same input (measured on BH:
  0.0039 vs 0.0056, 0.0012 vs 0.0022, 0.0017 vs 0.0026).
- test_folded_gather_fallback: the forced 1-row path on interleaved / sharded / RM / in place, the golden tolerances.
- test_gather_rows_choice: the planner keeps 2 rows on ordinary shapes and falls back on the L1-bound one.
"""

import pytest
import torch
import ttnn

from eval.golden_tests.groupnorm_sc_N_1_HW_C_b.helpers import (
    TOLERANCES,
    block_shard_memory_config,
    pytorch_groupnorm_sc_N_1_HW_C,
)
from ttnn.operations.groupnorm_sc_N_1_HW_C_b import TUNING_OVERRIDES, groupnorm_sc_N_1_HW_C_b
from ttnn.operations.groupnorm_sc_N_1_HW_C_b.groupnorm_sc_N_1_HW_C_b_program_descriptor import (
    formats_of,
    plan_or_raise,
)

BF16, F32, B8 = ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
DRAM = ttnn.DRAM_MEMORY_CONFIG
EPS = 1e-5


def _rel_rms(actual, expected):
    d = actual.double() - expected.double()
    return (d.pow(2).mean().sqrt() / expected.double().std()).item()


def _pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return (a @ b / (a.norm() * b.norm())).item()


class _Tuning:
    def __init__(self, **kw):
        self.kw = kw

    def __enter__(self):
        self.saved = dict(TUNING_OVERRIDES)
        TUNING_OVERRIDES.update(self.kw)

    def __exit__(self, *exc):
        TUNING_OVERRIDES.clear()
        TUNING_OVERRIDES.update(self.saved)


def _tail_pilot_input(shape, G, sigma=3.0):
    """N(0, 1) with every group's pilot sample (image row 0, the group's first channel) at +sigma."""
    N, _, _, C = shape
    Cg = C // G
    torch.manual_seed(1)
    x = torch.randn(shape)
    for n in range(N):
        for g in range(G):
            x[n, 0, 0, g * Cg] = sigma
    return x


def _run(device, x, G, *, dtype, layout, grid=None, in_place=False, gamma=None, beta=None, gather_rows=None):
    mem = DRAM if grid is None else block_shard_memory_config(tuple(x.shape), grid, layout=layout, dtype=dtype)
    x_tt = ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, memory_config=mem)
    with _Tuning(gather_rows=gather_rows):
        plan = plan_or_raise(
            x_tt, G, has_gamma=gamma is not None, has_beta=beta is not None, in_place=in_place, fmt=formats_of(x_tt, gamma, beta)
        )
        out = groupnorm_sc_N_1_HW_C_b(x_tt, G, gamma=gamma, beta=beta, eps=EPS, in_place=in_place)
    return plan, ttnn.to_torch(out).float()


@pytest.mark.parametrize(
    "shape, G, layout, bar",
    [
        ((1, 1, 32, 128), 4, TILE, 0.005),  # the regressed golden cell's geometry: one core per unit, R = 1
        ((1, 1, 4096, 320), 32, TILE, 0.002),  # 55 unit cores: 4 gathered pairs (2 rows each), the last partial
        ((2, 1, 1024, 640), 32, RM, 0.0025),  # RM, 13 unit cores
    ],
)
def test_tail_pilot_fp32_exact_combine(device, shape, G, layout, bar):
    x = _tail_pilot_input(shape, G)
    ref = pytorch_groupnorm_sc_N_1_HW_C(x.double(), G, eps=EPS, compute_dtype=torch.float64)
    plan2, out2 = _run(device, x, G, dtype=F32, layout=layout)
    plan1, out1 = _run(device, x, G, dtype=F32, layout=layout, gather_rows=1)
    assert plan2.gather_rows == 2 and plan1.gather_rows == 1
    assert plan2.R == -(-2 * plan2.cpi // 32) and plan1.R == -(-plan1.cpi // 32)
    e2, e1 = _rel_rms(out2, ref), _rel_rms(out1, ref)
    assert e2 <= bar, f"hi/lo combine: relative RMS {e2:.6f} > {bar}"
    assert e2 <= 0.8 * e1, f"hi/lo combine {e2:.6f} is not below 0.8x the folded combine {e1:.6f}"


FALLBACK_CASES = [
    # id, shape, G, dtype, layout, grid, in_place
    ("dram_tile_bf16_cpi55", (1, 1, 4096, 320), 32, BF16, TILE, None, False),
    ("dram_tile_fp32_cpi1", (1, 1, 32, 128), 4, F32, TILE, None, False),
    ("dram_rm_fp32_cpi13", (2, 1, 1024, 640), 32, F32, RM, None, False),
    ("dram_tile_bf8b_gx", (2, 1, 2048, 960), 32, B8, TILE, None, False),
    ("sharded_tile_bf16_8x8", (1, 1, 2048, 1024), 32, BF16, TILE, (8, 8), False),
    ("sharded_rm_bf16_inplace_4x8", (1, 1, 4096, 640), 32, BF16, RM, (4, 8), True),
    ("sharded_tile_bf16_rowmajor_mcast", (2, 1, 1024, 512), 32, BF16, TILE, (8, 4), False),
]


@pytest.mark.parametrize(
    "shape, G, dtype, layout, grid, in_place", [c[1:] for c in FALLBACK_CASES], ids=[c[0] for c in FALLBACK_CASES]
)
def test_folded_gather_fallback(device, shape, G, dtype, layout, grid, in_place):
    torch.manual_seed(0)
    C = shape[-1]
    x = torch.randn(shape) * 2.0 + 0.5
    g = torch.randn(1, 1, 1, C).bfloat16()
    b = torch.randn(1, 1, 1, C).bfloat16()
    tg = ttnn.from_torch(g, dtype=BF16, layout=RM, device=device, memory_config=DRAM)
    tb = ttnn.from_torch(b, dtype=BF16, layout=RM, device=device, memory_config=DRAM)
    xq = ttnn.to_torch(ttnn.from_torch(x, dtype=dtype, layout=TILE)).float()  # the device-quantized input
    ref = pytorch_groupnorm_sc_N_1_HW_C(xq.double(), G, gamma=g.double(), beta=b.double(), eps=EPS, compute_dtype=torch.float64)
    plan, out = _run(device, x, G, dtype=dtype, layout=layout, grid=grid, in_place=in_place, gamma=tg, beta=tb, gather_rows=1)
    assert plan.gather_rows == 1
    pcc_min, rms_max = TOLERANCES[dtype]
    pcc, rms = _pcc(out, ref), _rel_rms(out, ref)
    assert pcc >= pcc_min and rms <= rms_max, f"pcc {pcc:.6f} (>= {pcc_min}), rel rms {rms:.6f} (<= {rms_max})"


def test_gather_rows_choice(device):
    def plan_for(shape, G, dtype, aff_dtype):
        C = shape[-1]
        x = ttnn.from_torch(torch.zeros(shape), dtype=dtype, layout=TILE, device=device, memory_config=DRAM)
        g = ttnn.from_torch(torch.zeros(1, 1, 1, C), dtype=aff_dtype, layout=TILE, device=device, memory_config=DRAM)
        return plan_or_raise(x, G, has_gamma=True, has_beta=True, fmt=formats_of(x, g, g))

    for shape, G, dtype in [((1, 1, 32, 128), 4, F32), ((1, 1, 4096, 320), 32, BF16), ((2, 1, 1024, 2080), 4, B8)]:
        assert plan_for(shape, G, dtype, dtype).gather_rows == 2, shape
    # 66 channel tiles on one core, bfloat8_b everything: the hi / lo pair's 2 * R extra Float32 tiles leave no plan.
    p = plan_for((2, 1, 4096, 2112), 1, B8, B8)
    assert p.gather_rows == 1 and p.W == 66

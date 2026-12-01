# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 13 debug: the exact moment combine (hi / lo moments, plan exact_moments) and its L1 fallback.

The collapse and the root's sender sum are matmuls whose fp32 operands reach the FPU as tf32. With a pilot k far from
its group mean (a tail sample), var = Q2/n - mean'^2 cancels and amplifies that truncation: the golden
1x1x32x128 G4 fp32 cell regressed past its 0.01 relative-RMS bar. On a Float32 input each moment lane therefore
crosses both matmuls as hi (tf32-exact) + lo, which takes 2 gathered rows per unit core (plan gather_rows = 2). Where
the extra rows leave no feasible L1 plan the plan falls back to 1 row: lo folds back into the sums row and only the
root's sender sum truncates. bf16 / bfloat8_b inputs keep the plain combine (1 row, no split: their own output
rounding dominates, and the splits cost the short sharded perf cases).

The plan is read through validate() (the C++ planner the op runs).

- test_tail_pilot_fp32_exact_combine: fp32, mean 0, every group's pilot at +3 sigma, held to an absolute bar (measured
  on BH with the hi / lo combine: 0.0039, 0.0012, 0.0017; the folded and plain combines measured 0.0056 / 0.0056,
  0.0022 / 0.0037, 0.0026 / 0.0042 on the same inputs).
- test_exact_paths: the exact combine on the Float32 input paths (DRAM / L1 interleaved, TILE / RM, one and many unit
  cores) at the golden tolerances.
- test_gather_rows_choice: Float32 -> exact, 2 rows; bf16 / bfloat8_b -> plain, 1 row.
- test_gather_rows_fallback: a Float32 slice too wide for the hi / lo pair -> exact, 1 row.
"""

import pytest
import torch
import ttnn

from eval.golden_tests.groupnorm_sc_N_1_HW_C_b.helpers import TOLERANCES, pytorch_groupnorm_sc_N_1_HW_C
from ttnn.operations.groupnorm_sc_N_1_HW_C_b import groupnorm_sc_N_1_HW_C_b, validate

BF16, F32, B8 = ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
EPS = 1e-5


def _rel_rms(actual, expected):
    d = actual.double() - expected.double()
    return (d.pow(2).mean().sqrt() / expected.double().std()).item()


def _pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return (a @ b / (a.norm() * b.norm())).item()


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


def _run(device, x, G, *, dtype, layout, mem=DRAM, gamma=None, beta=None):
    x_tt = ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, memory_config=mem)
    plan = validate(x_tt, G, gamma=gamma, beta=beta, eps=EPS)
    out = groupnorm_sc_N_1_HW_C_b(x_tt, G, gamma=gamma, beta=beta, eps=EPS)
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
    plan, out = _run(device, x, G, dtype=F32, layout=layout)
    assert (plan["exact_moments"], plan["gather_rows"]) == (True, 2)
    assert plan["R"] == -(-2 * plan["cpi"] // 32)
    err = _rel_rms(out, ref)
    print(f"\nrel RMS: exact hi/lo {err:.6f}")
    assert err <= bar, f"hi/lo combine: relative RMS {err:.6f} > {bar}"


EXACT_PATH_CASES = [
    # id, shape, G, layout, input memory
    ("dram_tile_cpi55", (1, 1, 4096, 320), 32, TILE, DRAM),
    ("dram_tile_cpi1", (1, 1, 32, 128), 4, TILE, DRAM),
    ("dram_rm_cpi13", (2, 1, 1024, 640), 32, RM, DRAM),
    ("l1_tile", (1, 1, 1024, 512), 32, TILE, L1),
    ("l1_rm", (1, 1, 1024, 512), 32, RM, L1),
]


@pytest.mark.parametrize(
    "shape, G, layout, mem", [c[1:] for c in EXACT_PATH_CASES], ids=[c[0] for c in EXACT_PATH_CASES]
)
def test_exact_paths(device, shape, G, layout, mem):
    torch.manual_seed(0)
    C = shape[-1]
    x = torch.randn(shape) * 2.0 + 0.5
    g = torch.randn(1, 1, 1, C)
    b = torch.randn(1, 1, 1, C)
    tg = ttnn.from_torch(g, dtype=F32, layout=RM, device=device, memory_config=DRAM)
    tb = ttnn.from_torch(b, dtype=F32, layout=RM, device=device, memory_config=DRAM)
    ref = pytorch_groupnorm_sc_N_1_HW_C(
        x.double(), G, gamma=g.double(), beta=b.double(), eps=EPS, compute_dtype=torch.float64
    )
    plan, out = _run(device, x, G, dtype=F32, layout=layout, mem=mem, gamma=tg, beta=tb)
    assert plan["exact_moments"]
    pcc_min, rms_max = TOLERANCES[F32]
    pcc, rms = _pcc(out, ref), _rel_rms(out, ref)
    assert pcc >= pcc_min and rms <= rms_max, f"pcc {pcc:.6f} (>= {pcc_min}), rel rms {rms:.6f} (<= {rms_max})"


def _plan_for(device, shape, G, dtype, aff_dtype, *, n_affine=2):
    """The plan's (exact_moments, gather_rows, W) for uninitialized tensors (no host transfer). n_affine: 0 (none),
    1 (gamma) or 2 (gamma and beta)."""
    C = shape[-1]
    x = ttnn.allocate_tensor_on_device(ttnn.Shape(list(shape)), dtype, TILE, device, DRAM)
    g = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, C]), aff_dtype, TILE, device, DRAM)
    try:
        p = validate(x, G, gamma=g if n_affine >= 1 else None, beta=g if n_affine == 2 else None)
    finally:
        x.deallocate()
        g.deallocate()
    return p["exact_moments"], p["gather_rows"], p["W"]


def test_gather_rows_choice(device, expect_error):
    for shape, G in [((1, 1, 32, 128), 4), ((1, 1, 4096, 320), 32), ((2, 1, 1024, 640), 32)]:
        assert _plan_for(device, shape, G, F32, F32)[:2] == (True, 2), shape
    wormhole = device.arch() == ttnn.device.Arch.WORMHOLE_B0
    wide_b8 = ((2, 1, 1024, 2048), 4) if wormhole else ((2, 1, 1024, 2080), 4)
    for shape, G, dtype in [((1, 1, 4096, 320), 32, BF16), (*wide_b8, B8)]:
        assert _plan_for(device, shape, G, dtype, dtype)[:2] == (False, 1), shape
    if wormhole:
        # Wormhole's smaller L1 leaves no column-slice plan for 65+ channel tiles on one core: the op refuses.
        for shape, G in [((2, 1, 1024, 2080), 4), ((2, 1, 4096, 2112), 1)]:
            with expect_error(NotImplementedError, r"no feasible column-slice count"):
                _plan_for(device, shape, G, B8, B8)
        return
    assert _plan_for(device, (2, 1, 4096, 2112), 1, B8, B8) == (False, 1, 66)


def test_gather_rows_fallback(device):
    """G = 1 puts all C on one column slice. Widening it one tile at a time until the planner refuses, the last width
    that plans fits the 1-row footprint and may or may not also fit the 2-row one: the hi / lo pair costs 2 * dR
    Float32 tiles (16 KiB at N = 2, 55 unit cores; 24 KiB at N = 1, 110), less than one channel tile's worth of CBs
    (28-37 KiB). Whether a width lands in that window depends on the free L1, so the sweep runs over N and the affine
    count, which shift the per-width footprint; on a Blackhole p150 L1 several of them land."""
    folded = []
    for N in (1, 2):
        for n_affine in (0, 1, 2):
            for wt in range(16, 129):
                try:
                    exact, rows, _ = _plan_for(device, (N, 1, 4096, 32 * wt), 1, F32, F32, n_affine=n_affine)
                except NotImplementedError:
                    break
                assert exact, (N, n_affine, wt)
                if rows == 1:
                    folded.append((N, n_affine, wt))
    assert folded, "no Float32 width fell back to 1 gathered row before the refusal"

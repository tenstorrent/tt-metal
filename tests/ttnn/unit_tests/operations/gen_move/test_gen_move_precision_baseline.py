# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Precision baseline for gen_move (verifier).

gen_move is a byte move: the contract is bit equality (helpers.TOLERANCES = ("exact", None)).
BB-22 restricts tests to the production case c1, so the "shapes" axis of a usual baseline is
replaced by the storage setups that select the kernel regime (d = 0 / disjoint / overlapping /
input lowest in L1) and by input distributions that stress the bfloat8_b shared exponent.
Measured: PCC, max / mean abs error, relative RMS (RMS err / std(ref)), max ULP (bit distance
of the decoded values) and the got/true ratio spread (scale-bug detector). Gate: exact.
"""

import pytest
import torch
import ttnn

from models.common.utility_functions import comp_allclose, comp_pcc

from eval.golden_tests.gen_move.helpers import build_setup, expected_address
from ttnn.operations.gen_move import gen_move, last_plan

C1 = (1, 1, 2048, 256)
DTYPE = ttnn.bfloat8_b
LAYOUT = ttnn.TILE_LAYOUT


def _input(dist):
    x = torch.randn(C1, dtype=torch.float32)
    if dist == "wide_range":
        x = x * torch.pow(10.0, torch.randint(-4, 5, C1).to(torch.float32))
    elif dist == "uniform_pos":
        x = torch.rand(C1, dtype=torch.float32) * 100.0
    return x.to(torch.bfloat16)


@pytest.mark.parametrize(
    "hole,dist",
    [
        ("none", "randn"),  # d = 0, no program
        ("above_full", "randn"),  # disjoint_copy
        ("above_half", "randn"),  # ordered_copy, the perf-flagged regime
        ("lowest", "randn"),  # input lowest in L1
        ("above_half", "wide_range"),  # shared-exponent stress, overlapping
        ("above_full", "uniform_pos"),
    ],
)
def test_gen_move_precision_baseline(device, hole, dist):
    torch.manual_seed(7)
    _, out_addr = expected_address(hole, C1, device, dtype=DTYPE, layout=LAYOUT)
    x, keep = build_setup(hole, _input(dist), device, dtype=DTYPE, layout=LAYOUT)
    expected = ttnn.to_torch(x).to(torch.float32)  # host rendering of the STORED input
    out = gen_move(x)
    try:
        assert out.buffer_address() == out_addr
        got = ttnn.to_torch(out).to(torch.float32)
        _, pcc = comp_pcc(expected, got, 0.0)
        _, allclose_msg = comp_allclose(expected, got)
        err = (got - expected).abs()
        rel_rms = float(torch.sqrt(((got - expected) ** 2).mean()) / expected.std())
        ulp = int((got.view(torch.int32).to(torch.int64) - expected.view(torch.int32).to(torch.int64)).abs().max())
        nz = (expected != 0) & torch.isfinite(expected)
        ratio = got[nz] / expected[nz]
        plan = last_plan()
        print(
            f"\nBASELINE hole={hole} dist={dist} plan={plan['plan']} regime={plan['regime']} d={plan['d']} "
            f"pcc={pcc} max_abs={float(err.max()):.3e} mean_abs={float(err.mean()):.3e} rel_rms={rel_rms:.3e} "
            f"max_ulp={ulp} ratio_median={float(ratio.median()):.6f} "
            f"ratio_p5/p95={float(ratio.quantile(0.05)):.6f}/{float(ratio.quantile(0.95)):.6f} [{allclose_msg}]"
        )
        assert ulp == 0 and float(err.max()) == 0.0, "gen_move must be bit-exact"
        assert rel_rms == 0.0
    finally:
        if out.is_allocated():
            ttnn.deallocate(out)
        for t in keep:
            ttnn.deallocate(t)

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 5 pins: the bank-local split's response-path placement (BANK_LOCAL_REQ_AWARE "p") and minimal fill
(BANK_LOCAL_FILL_MIN), plus correctness of the parked B request pacing (BANK_B_PACE, GM_B_PACE in the reader) and the
rotating injector's per-poll turn start (writer)."""

from __future__ import annotations

import math

import pytest
import torch
import ttnn

from ttnn.operations.g1_linear import g1_linear
from ttnn.operations.g1_linear import g1_linear_program_descriptor as pd

BF16, BFP4 = ttnn.bfloat16, ttnn.bfloat4_b
LOFI = ttnn.MathFidelity.LoFi


def _plan(device, m, k, n, a_l1=True):
    a = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, m, k]), BF16, ttnn.TILE_LAYOUT, device, ttnn.L1_MEMORY_CONFIG if a_l1 else None
    )
    b = ttnn.allocate_tensor_on_device(ttnn.Shape([k, n]), BFP4, ttnn.TILE_LAYOUT, device)
    o = ttnn.allocate_tensor_on_device(ttnn.Shape([1, m, n]), BF16, ttnn.TILE_LAYOUT, device)
    return pd.plan(a, b, o, True, device, math_fidelity=LOFI)


@pytest.mark.parametrize(
    "m,k,n,fill",
    [
        pytest.param(128, 5120, 8704, "min", id="gate_up_multi_unit"),  # PERF FOCUS 1: 3 units on the busiest core
        pytest.param(32, 15360, 3072, True, id="one_unit_per_core"),  # one unit per core keeps the full pool
    ],
)
def test_bank_fill_plan(device, m, k, n, fill):
    geom, grid, blk, _ = _plan(device, m, k, n)
    assert grid.placement == "bank"
    assert pd.bank_fill(geom, grid) == fill
    gx = device.compute_with_storage_grid_size().x
    rows = grid.grid_n // gx
    full = pd.bank_layout(geom, gx, rows, fill=True)
    used = pd.bank_layout(geom, gx, rows, fill=pd.bank_fill(geom, grid))
    # The busiest core's units (the K-walk's compute, the split's core_n) never grow; every unit is placed once.
    assert max(w for _, _, w in used.values()) == max(w for _, _, w in full.values())
    assert sum(w for _, _, w in used.values()) == sum(w for _, _, w in full.values())
    if fill == "min":
        assert sum(1 for *_, w in used.values() if w) < sum(1 for *_, w in full.values() if w)
    # No working core sits on the +y seam wrap one row above its bank's home row ("p": response-path hops).
    unit, U, _ = pd.bank_classes(geom)
    for (x, y), (u, _, w) in used.items():
        if w:
            homes = [geom.bank_home[unit * u + i] for i in range(unit)]
            assert min((y - hy) % rows for _, hy in homes) != rows - 1, (x, y, u)


@pytest.mark.parametrize(
    "pace",
    [pytest.param(False, id="unpaced"), pytest.param("12000/0", id="home_paced"), pytest.param(9000, id="all_paced")],
)
def test_bank_pace_correct(device, monkeypatch, pace):
    """The parked B request pacing (GM_B_PACE) and the default walk produce the same bits."""
    torch.manual_seed(0)
    m, k, n = 128, 5120, 8704
    A = torch.randn(1, m, k)
    B = torch.randn(k, n) / math.sqrt(k)
    a = ttnn.from_torch(A, dtype=BF16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG)
    b = ttnn.from_torch(B, dtype=BFP4, layout=ttnn.TILE_LAYOUT, device=device)
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=LOFI, fp32_dest_acc_en=True, math_approx_mode=False)
    base = ttnn.to_torch(g1_linear(a, b, dtype=BF16, compute_kernel_config=cfg))
    monkeypatch.setattr(pd, "BANK_B_PACE", pace)
    got = ttnn.to_torch(g1_linear(a, b, dtype=BF16, compute_kernel_config=cfg))
    assert torch.equal(got, base)
    ref = A.float() @ ttnn.to_torch(b).float()
    g, r = got.flatten().double(), ref.flatten().double()
    assert torch.corrcoef(torch.stack([g, r]))[0, 1].item() >= 0.9995

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""automatmul's 1D strip door time is non-increasing in AICLK cycles as the clock falls (PLN, DESIGN.md 2.50; FIT's
trace 2026-12-17). The NoC links carry LINK_B per AICLK cycle at every clock and a DRAM channel serves more bytes per
AICLK cycle at a lower clock, so a strip read whose coupled doors bind (door_kresp) can only take as many cycles or
fewer at a lower clock. Before the fix the door factor rose faster than the clock fell (a door-bound 1D config's price
in cycles went up 0.5-1.4 % per step from 1.35 to 0.8 GHz).

Forced 1D configurations whose strip doors couple and bind (blind placement, 3 columns per core), each priced at pinned
clocks of 1350 / 1200 / 1000 / 900 / 800 MHz (amm.set_clock): t_us x MHz must not rise as the clock falls."""
import math

import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole

pytestmark = pytest.mark.skipif(not is_blackhole(), reason="automatmul targets Blackhole")

amm = ttnn.experimental.automatmul
CLOCKS = [1350, 1200, 1000, 900, 800]


@pytest.mark.parametrize("M, K, N", [(64, 4096, 4096), (128, 4096, 4096), (64, 2048, 4096)])
@pytest.mark.parametrize("ibw", [8, 16])
def test_door_cycles_nonincreasing(device, monkeypatch, M, K, N, ibw):
    monkeypatch.setenv("AMM_1D_PLACE", "blind")
    monkeypatch.setenv("AMM_1D_PCN", "3")
    monkeypatch.setenv("AMM_1D_IBW", str(ibw))
    torch.manual_seed(0)
    w = amm.prepare_weight(device, torch.randn(K, N) / math.sqrt(K), dtype=ttnn.bfloat8_b, math_fidelity="HiFi2")
    cyc = []
    try:
        for mhz in CLOCKS:
            amm.set_clock(device, mhz)
            p, _ = w.plan(M, force="1D")
            assert p.mode == "1D"
            cyc.append(p.t_us * mhz)
    finally:
        amm.set_clock(device, None)
    for hi, lo, a, b in zip(CLOCKS, CLOCKS[1:], cyc, cyc[1:]):
        assert b <= a * (1 + 1e-9), f"{hi} -> {lo} MHz: {a:.0f} -> {b:.0f} cycles (all: {[round(c) for c in cyc]})"

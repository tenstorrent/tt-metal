# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""automatmul's 1D strip door time is non-increasing in AICLK cycles as the clock falls (PLN, DESIGN.md 2.50; FIT's
trace 2026-12-17). The NoC links carry LINK_B per AICLK cycle at every clock and a DRAM channel serves more bytes per
AICLK cycle at a lower clock, so a strip read whose coupled doors bind (door_kresp) can only take as many cycles or
fewer at a lower clock. Before the fix the door factor rose faster than the clock fell (a door-bound 1D config's price
in cycles went up 0.5-1.4 % per step from 1.35 to 0.8 GHz).

Forced 1D configurations whose strip doors couple and bind (blind placement, 3 columns per core), each priced at pinned
clocks from 1350 down to 800 MHz in 25 MHz steps (amm.set_clock): t_us x MHz must not rise as the clock falls. PLN2
(DESIGN.md 2.51): the 25 MHz steps cover the clocks between door_kresp's 0.1 GHz grid points (the door factor of the
grid point below, capped by the door time of the grid point above), and test_trb_inplace_cycles_nonincreasing the
in-place [N, K] weight's 1D read (trb_m32: il_starve's column-queue capacity at the served rate, and its schedule's
feasibility bound over the clock grid; before: +7.4 % from 0.9 to 0.8 GHz)."""
import math

import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole

pytestmark = pytest.mark.skipif(not is_blackhole(), reason="automatmul targets Blackhole")

amm = ttnn.experimental.automatmul
CLOCKS_FINE = list(range(1350, 799, -25))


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
        for mhz in CLOCKS_FINE:  # PLN3 (DESIGN.md 2.61): 1D_KGRID landed, so every clock, not only the grid points
            amm.set_clock(device, mhz)
            p, _ = w.plan(M, force="1D")
            assert p.mode == "1D"
            cyc.append(p.t_us * mhz)
    finally:
        amm.set_clock(device, None)
    for hi, lo, a, b in zip(CLOCKS_FINE, CLOCKS_FINE[1:], cyc, cyc[1:]):
        assert b <= a * (1 + 1e-9), f"{hi} -> {lo} MHz: {a:.0f} -> {b:.0f} cycles (all: {[round(c) for c in cyc]})"


TRB_FORCED = [
    {},  # the planner's own 1D pick at each clock
    {"AMM_1D_PCN": "1", "AMM_1D_IBW": "32", "AMM_1D_IN0": "tt", "AMM_1D_PLACE": "blind", "AMM_1D_CORNER": "1"},
    {"AMM_1D_PCN": "1", "AMM_1D_IBW": "16", "AMM_1D_IN0": "amm", "AMM_1D_PLACE": "blind", "AMM_1D_CORNER": "1"},
]


@pytest.mark.parametrize("forced", range(len(TRB_FORCED)))
def test_trb_inplace_cycles_nonincreasing(device, monkeypatch, forced):
    """trb_m32 (M 32, K 7168, N 1536, a DRAM-interleaved [N, K] bf8 weight read in place with transpose_b): the 1D
    price in AICLK cycles must not rise as the pinned clock falls (PLN-3)."""
    for k, v in TRB_FORCED[forced].items():
        monkeypatch.setenv(k, v)
    K, N = 7168, 1536
    torch.manual_seed(0)
    t = ttnn.from_torch(torch.randn(N, K) / math.sqrt(K), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG)
    w = amm._raw_weight(t, "HiFi2", True)
    cyc = []
    try:
        for mhz in CLOCKS_FINE:
            amm.set_clock(device, mhz)
            p, _ = w.plan(32, force="1D")
            assert p.mode == "1D"
            cyc.append(p.t_us * mhz)
    finally:
        amm.set_clock(device, None)
    for hi, lo, a, b in zip(CLOCKS_FINE, CLOCKS_FINE[1:], cyc, cyc[1:]):
        assert b <= a * (1 + 1e-9), f"{hi} -> {lo} MHz: {a:.0f} -> {b:.0f} cycles (all: {[round(c) for c in cyc]})"

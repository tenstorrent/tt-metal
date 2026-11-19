# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DRAM read rate of one chip's routed experts while computing (fused/moe/program.py): the program captured as a
trace and replayed 20 times back to back with one synchronize, for unions of 1 to 64 experts (TP) and 1 to 6 whole
experts (EP), with the reader placement varied. Weights are random (the time does not depend on them).

Per case the log has one HY4_MK5 line: ms per replay, bytes of expert weights read, GB/s of the whole program, and
the marginal GB/s between the smallest and the largest union of the sweep (which leaves out the program's fixed
cost: launch, the x multicast, the tail).

Variants (HY4_RATE_VARIANT, comma separated):  noread  the streamers issue no DRAM reads (compute on stale tiles)
                                               nomath  the matmuls are skipped (reads only)
Board only. HY4_RATE_CASES selects sweeps by name (comma separated)."""

import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.moe import layout as L
from models.experimental.hy4_preview.fused.moe.program import MOCK, RoutedExperts

REPLAYS = 20
TRACE_REGION = 64 << 20
PEAK_GBS, TTNN_GBS, OTHER_GBS = 512.0, 200.0, 455.0

# name: (share, experts in DRAM, unions, RoutedExperts kwargs)
SWEEPS = {
    "tp32": ("tp32", 64, [1, 8, 16, 32, 64], {}),
    "tp8": ("tp8", 64, [1, 8, 16, 32, 64], {}),
    "ep": ("ep", 8, [1, 2, 3, 4, 5, 6], {"max_slots": 8}),
    # placement: cores per bank, which banks
    "tp32_g4d6": ("tp32", 64, [8, 64], {"gate_up_per_bank": 4}),
    "tp32_g5d6": ("tp32", 64, [8, 64], {"gate_up_per_bank": 5}),
    "tp32_g6d3": ("tp32", 64, [8, 64], {"down_per_bank": 3}),
    "tp32_g8d3": ("tp32", 64, [8, 64], {"gate_up_per_bank": 8, "down_per_bank": 3}),
    "tp32_row": ("tp32", 64, [8, 64], {"mode": "row"}),
    "tp32_any": ("tp32", 64, [8, 64], {"mode": "any"}),
    "tp32_west": ("tp32", 64, [8, 64], {"banks": [0, 1, 2, 3]}),
    "tp32_east": ("tp32", 64, [8, 64], {"banks": [4, 5, 6, 7]}),
    "tp32_bank0": ("tp32", 64, [8, 64], {"banks": [0]}),
    "tp32_bank5": ("tp32", 64, [8, 64], {"banks": [5]}),
    "tp32_ring42": ("tp32", 64, [8, 64], {"gate_up_ring": (4, 2)}),
    "tp32_ring63": ("tp32", 64, [8, 64], {"gate_up_ring": (6, 3)}),
}
SHARES = {"tp32": L.tp_share(32), "tp8": L.tp_share(8), "ep": L.ep_share()}
VARIANTS = {"noread": ("HY4_NO_READ", "1"), "nomath": ("HY4_NO_MATH", "1"), "timing": ("HY4_TIMING", "1")}
CYCLE_NS = 1e3 / 1350  # the wall clock counts AICLK cycles (1350 MHz)

_selected = [s for s in os.environ.get("HY4_RATE_CASES", "tp32,tp8,ep").split(",") if s]
_variant = [v for v in os.environ.get("HY4_RATE_VARIANT", "").split(",") if v]


def _streams(device, share, experts):
    g = torch.Generator().manual_seed(0)
    I = share.channels
    gate = torch.randn(experts, I, L.HIDDEN, generator=g) * 0.006
    up = torch.randn(experts, I, L.HIDDEN, generator=g) * 0.006
    down = torch.randn(experts, L.HIDDEN, I, generator=g) * 0.006
    return (
        L.to_device_stream(device, L.gate_up_stream(gate, up, share)),
        L.to_device_stream(device, L.down_stream(down, share)),
    )


def replay_ms(device, fn, replays=REPLAYS):
    """ms per replay of fn() captured as a trace: `replays` replays back to back, one synchronize."""
    fn()  # compile, and the program cache
    ttnn.synchronize_device(device)
    trace_id = ttnn.begin_trace_capture(device, cq_id=0)
    fn()
    ttnn.end_trace_capture(device, trace_id, cq_id=0)
    ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
    ttnn.synchronize_device(device)
    start = time.perf_counter()
    for _ in range(replays):
        ttnn.execute_trace(device, trace_id, cq_id=0, blocking=False)
    ttnn.synchronize_device(device)
    ms = (time.perf_counter() - start) * 1e3 / replays
    ttnn.release_trace(device, trace_id)
    return ms


@pytest.mark.parametrize("device_params", [{"trace_region_size": TRACE_REGION}], indirect=True)
@pytest.mark.parametrize("sweep", _selected)
def test_rate(device, sweep):
    if MOCK:
        pytest.skip("timing needs the board")
    share_name, experts, unions, kwargs = SWEEPS[sweep]
    share = SHARES[share_name]
    defines = [VARIANTS[v] for v in _variant]
    op = RoutedExperts(device, share, defines=defines, **kwargs)
    w_gu, w_dn = _streams(device, share, experts)
    g = torch.Generator().manual_seed(1)
    x = torch.randn(L.ROWS, L.HIDDEN, generator=g)
    tag = f"{sweep}{'+' + '+'.join(_variant) if _variant else ''}"
    logger.info(f"HY4_MK5 rate {tag} placement {op.placement.describe()} hub {op.hub} finishers {op.fin}")
    points = []
    for U in unions:
        ids = torch.randperm(experts, generator=g)[:U].tolist()
        w = torch.full((L.ROWS, U), 2.827 / 8)
        op.set_inputs(x, ids, w)
        ms = replay_ms(device, lambda: op(w_gu, w_dn))
        _, status = op.read_output()
        nbytes = op.bytes_read(U)
        gbs = nbytes / (ms * 1e-3) / 1e9
        points.append((U, ms, nbytes))
        logger.info(
            f"HY4_MK5 rate {tag} U={U}: {ms * 1e3:.1f} us per replay, {nbytes / 1e6:.2f} MB read, "
            f"{gbs:.1f} GB/s whole program, status {[hex(v) for v in status[1:4]]}"
        )
        assert status[1:4] == [0, 0, 0], f"a core timed out: {[hex(v) for v in status[:4]]}"
        if "timing" in _variant:
            t = op.read_timing()
            us = lambda cycles: cycles * CYCLE_NS / 1e3
            for role in ("gate_up", "down"):
                per_bank = {b: f"{us(max(c[3] for c in cores)):.0f}" for b, cores in t[role].items()}
                first = {b: f"{us(min(c[2] for c in cores)):.0f}" for b, cores in t[role].items()}
                logger.info(f"HY4_MK5 timing {tag} U={U} {role}: us to the end, slowest core per bank {per_bank}")
                logger.info(f"HY4_MK5 timing {tag} U={U} {role}: us to the first hand-over, fastest per bank {first}")
            logger.info(
                f"HY4_MK5 timing {tag} U={U} finishers: us to first / end "
                f"{[(round(us(c[2])), round(us(c[3]))) for c in t['finish']]}; hub cycles {t['hub']}"
            )
            worst = max((c[3], role, b, c[0], c[1]) for role in ("gate_up", "down") for b in t[role] for c in t[role][b])
            logger.info(f"HY4_MK5 timing {tag} U={U}: last core {worst[1]} bank {worst[2]} at {worst[3:]}: {us(worst[0]):.0f} us")
    (u0, ms0, b0), (u1, ms1, b1) = points[0], points[-1]
    if ms1 > ms0:
        marginal = (b1 - b0) / ((ms1 - ms0) * 1e-3) / 1e9
        logger.info(
            f"HY4_MK5 rate {tag} marginal U={u0}->{u1}: {marginal:.1f} GB/s "
            f"({(ms1 - ms0) * 1e3 / (u1 - u0):.2f} us per extra expert; chip peak {PEAK_GBS:.0f}, "
            f"ttnn matmul {TTNN_GBS:.0f}, other framework {OTHER_GBS:.0f} GB/s)"
        )

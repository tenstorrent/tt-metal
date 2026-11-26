# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The expert stream of one chip (a 1/8 share, the routing given, matmuls at "p02", rectangular placement: the layer's
form without its router) against the number of reader cores: what the expert phase costs when part of the chip's
cores belong to another row group's attention half (goal50/overlap NOTES).

    HY4_MOCK=1 pytest <this file>                                             (every case compiled, nothing runs)
    HY4_MOE_BOARD=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=15 pytest <this file> -x -k "<case>"

Cases (HY4_OVR_CASES selects, comma separated): gate|up + down reader cores a chip
    g6d4          48 + 32   the layer's placement (tests/test_rate.py tp8_rect)
    g4d4          32 + 32
    g2d4          16 + 32
    g6d4_noread   the layer's placement without DRAM reads (HY4_NO_READ: what the cores alone would take)
    g2d4_noread
Per case and union (1, 8, 16, 24 slots): us per replay (a trace of one launch, 20 replays behind one synchronize),
the bytes read, and from the timing build every core's cycles from the release to its end, per role. Lines start
with HY4_OVR.
"""

import os
import statistics

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.moe import layout as L
from models.experimental.hy4_preview.fused.moe.program import MOCK, RoutedExperts
from models.experimental.hy4_preview.fused.moe.tests.test_rate import CYCLE_NS, TRACE_REGION, _streams, replay_ms

RECT = dict(mode="rect", fidelity="p02")
CASES = {
    "g6d4": (dict(RECT, down_per_bank=4), ()),
    "g4d4": (dict(RECT, gate_up_per_bank=4, down_per_bank=4), ()),
    "g2d4": (dict(RECT, gate_up_per_bank=2, down_per_bank=4), ()),
    "g6d4_noread": (dict(RECT, down_per_bank=4), (("HY4_NO_READ", "1"),)),
    "g2d4_noread": (dict(RECT, gate_up_per_bank=2, down_per_bank=4), (("HY4_NO_READ", "1"),)),
}
UNIONS = [int(v) for v in os.environ.get("HY4_OVR_UNIONS", "1,8,16,24").split(",")]
EXPERTS = 32
_selected = [s for s in os.environ.get("HY4_OVR_CASES", ",".join(CASES)).split(",") if s]


@pytest.mark.parametrize("device_params", [{"trace_region_size": TRACE_REGION}], indirect=True)
@pytest.mark.parametrize("case", _selected)
def test_overlap_rate(device, case):
    kwargs, defines = CASES[case]
    share = L.tp_share(8)
    op = RoutedExperts(device, share, defines=[("HY4_TIMING", "1")] + list(defines), **kwargs)
    w_gu, w_dn = _streams(device, share, EXPERTS if not MOCK else 2)
    g = torch.Generator().manual_seed(1)
    x = torch.randn(L.ROWS, L.HIDDEN, generator=g)
    label = f"expert stream [{case}: {len(op.all_g)} gate|up + {len(op.all_d)} down cores, {len(op.fin)} finishers]"
    logger.info(
        f"HY4_OVR {label}: gate|up {sorted({(c.x, c.y) for c in op.all_g})}, down "
        f"{sorted({(c.x, c.y) for c in op.all_d})}, hub {(op.hub.x, op.hub.y)}, finishers "
        f"{[(c.x, c.y) for c in op.fin]}"
    )
    if MOCK:
        op.set_inputs(x, [0, 1], torch.full((L.ROWS, 2), 2.827 / 8))
        op(w_gu, w_dn)
        logger.info(f"HY4_OVR {label}: compiled on the mock")
        return
    points = []
    us = lambda cycles: cycles * CYCLE_NS / 1e3
    for U in UNIONS:
        ids = torch.randperm(EXPERTS, generator=g)[:U].tolist()
        op.set_inputs(x, ids, torch.full((L.ROWS, U), 2.827 / 8))
        ms = replay_ms(device, lambda: op(w_gu, w_dn))
        _, status = op.read_output()
        assert status[1:6] == [0, 0, 0, 0, 0], f"a core timed out: {[hex(v) for v in status[:6]]}"
        nbytes = op.bytes_read(U)
        t = op.read_timing()
        roles = {
            "gate|up": [c[3] for cores in t["gate_up"].values() for c in cores],
            "down": [c[3] for cores in t["down"].values() for c in cores],
            "finisher": [c[3] for c in t["finish"]],
        }
        points.append((U, ms, nbytes))
        logger.info(
            f"HY4_OVR {label} U={U}: {ms * 1e3:.1f} us per replay, {nbytes / 1e6:.2f} MB read "
            f"({nbytes / (ms * 1e-3) / 1e9:.0f} GB/s over the whole program); cores' ends after the release, us: "
            + "; ".join(
                f"{role} median {us(statistics.median(v)):.1f} max {us(max(v)):.1f}" for role, v in roles.items()
            )
            + f"; hub cycles {t['hub']}"
        )
    (u0, ms0, b0), (u1, ms1, b1) = points[0], points[-1]
    logger.info(
        f"HY4_OVR {label} marginal U={u0}->{u1}: {(ms1 - ms0) * 1e3 / (u1 - u0):.2f} us per slot, "
        f"{(b1 - b0) / ((ms1 - ms0) * 1e-3) / 1e9:.0f} GB/s; per reader core "
        f"{(b1 - b0) / ((ms1 - ms0) * 1e-3) / 1e9 / (len(op.all_g) + len(op.all_d)):.2f} GB/s"
    )

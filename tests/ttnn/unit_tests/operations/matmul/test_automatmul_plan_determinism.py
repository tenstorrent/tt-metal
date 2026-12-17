# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""automatmul's planning is deterministic (PLN, DESIGN.md 2.47): the same weight and call plan to the same mode and
configuration at a bit-identical price, whatever was planned before, in whichever order, and on whichever thread. Every
price is a closed form (no sampling, no seeded draws, no simulation); the planner's memos are per thread, so a fresh
thread plans with every memo cold and must land on the same bits as a warm one.

The shapes cover the planner's modes and the 1D strip read whose coupled DRAM doors door_kresp prices (the release
cells whose picks moved when its sampled form was replaced): decode (BANDS / 1D strips), M = 128 (1D) and prefill
(2D), DRAM and L1 I/O."""
import math
import threading

import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole

pytestmark = pytest.mark.skipif(not is_blackhole(), reason="automatmul targets Blackhole")

amm = ttnn.experimental.automatmul

# (K, N, [(M, io)])
SHAPES = [
    (2048, 2048, [(32, "dram"), (64, "dram"), (128, "l1")]),
    (5120, 4160, [(32, "dram"), (128, "dram"), (1024, "dram")]),
    (5120, 5120, [(128, "l1"), (256, "l1")]),
    (2880, 4096, [(32, "dram"), (1024, "dram")]),
]


def _sig(p):
    # the plan and its price to the bit (float.hex)
    return (p.mode, float(p.t_us).hex(), p.tile_h, p.Mt, p.blocks, p.P, p.cs, p.ks)


def _plan_all(ws, order):
    out = {}
    for i, M, io in order:
        pick, cands = ws[i].plan(M, io=io)
        out[(i, M, io)] = (_sig(pick), tuple(sorted(_sig(c) for c in cands)))
    return out


def _on_fresh_thread(fn, *args):
    res, err = {}, []

    def body():
        try:
            res["v"] = fn(*args)
        except BaseException as e:  # re-raised on the test's thread
            err.append(e)

    t = threading.Thread(target=body)
    t.start()
    t.join()
    if err:
        raise err[0]
    return res["v"]


def test_plan_deterministic(device):
    torch.manual_seed(0)
    ws = [
        amm.prepare_weight(device, torch.randn(K, N) / math.sqrt(K), dtype=ttnn.bfloat8_b, math_fidelity="HiFi2")
        for K, N, _ in SHAPES
    ]
    order = [(i, M, io) for i, (_, _, ms) in enumerate(SHAPES) for M, io in ms]
    first = _plan_all(ws, order)  # cold
    again = _plan_all(ws, order)  # warm, same thread
    assert again == first
    rev = _on_fresh_thread(_plan_all, ws, list(reversed(order)))  # cold memos, the other order
    assert rev == first
    inter = _on_fresh_thread(_plan_all, ws, order[1::2] + order[0::2])  # interleaved
    assert inter == first

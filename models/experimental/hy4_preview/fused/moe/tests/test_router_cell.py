# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""One chip of the decode MoE program in the SERVING form's options (layer_mlp/program.py moe_defaults: the router on
the chip, 1/8 share, the group's 64 experts and the plain slot): the picks, their weights and the chip's partial
against a SAVED run in every bit, and the time of the program as a trace.

    test_router_cell   one device session:
        the build of record (no timing words): the cases of HY4_RT_CELL_CASES (mixed / full / empty: the eye router
            on crafted rows; random: a random router weight and bias on random rows), each with every row decoding
            and with the row mask 0x5A: status words empty; picks (ids), weights (BF16 bits) and the partial (bits)
            == the saved run's (``<HY4_RT_CELL_GOLDEN>/router_cell_<case>_<mask>.pt``; written only with
            HY4_RT_CELL_SAVE=1 by a run of the kernels to compare with);
        the timing build (HY4_TIMING: the hub's words), case "random", every row decoding
            (HY4_RT_CELL_REPLAYS > 0 only): the same comparison, then the program captured as one trace:
            HY4_RT_CELL_SINGLES blocking replays with the hub's words read after each (x sent, scores in, release
            sent: us after the hub's start; for the record), then HY4_RT_CELL_SAMPLES samples of
            HY4_RT_CELL_REPLAYS replays behind one wait each: us a replay; the comparison once more after the
            replays.

Lines start with HY4_RT_CELL; the last ones are, per sample, ``HY4_RT_CELL sample us=<value>`` and once
``HY4_RT_CELL chip us=<the median sample>``. On the mock both builds are compiled and placed; nothing runs.
"""

from __future__ import annotations

import os
import statistics
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.layer_mlp.program import moe_defaults
from models.experimental.hy4_preview.fused.moe import layout as L
from models.experimental.hy4_preview.fused.moe.program import MOCK, RoutedExperts
from models.experimental.hy4_preview.fused.moe.tests.test_group_chip import COUNT, E, SHARE, crafted_x
from models.experimental.hy4_preview.fused.moe.tests.test_rate import CYCLE_NS
from models.experimental.hy4_preview.fused.moe.tests.test_routed import random_share_weights

CASES = [v for v in os.environ.get("HY4_RT_CELL_CASES", "mixed,full,empty,random").split(",") if v]
REPLAYS = int(os.environ.get("HY4_RT_CELL_REPLAYS", "20"))
SAMPLES = int(os.environ.get("HY4_RT_CELL_SAMPLES", "9"))
SINGLES = int(os.environ.get("HY4_RT_CELL_SINGLES", "16"))
GOLDEN = os.environ.get("HY4_RT_CELL_GOLDEN", "")
SAVE = os.environ.get("HY4_RT_CELL_SAVE", "0") == "1"
BASE = 192  # the chip's group: experts 192 .. 255
MASKS = (0xFF, 0x5A)


def build(device, timing):
    """The chip program as the layer builds it on a chip (moe_defaults), its weights and the two routers."""
    op = RoutedExperts(
        device,
        SHARE,
        router=True,
        num_experts=E,
        expert_base=BASE,
        expert_count=COUNT,
        n_plain=1,
        plain_id0=COUNT,
        plain_terms=2,
        router_candidates=True,
        mode="rect",
        down_per_bank=4,
        fidelity="p02",
        defines=[("HY4_TIMING", "1")] if timing else [],
        **moe_defaults(True),
    )
    gate, up, down = random_share_weights(SHARE, COUNT + 1)  # entry 64: the shared expert (stored as two terms)
    terms = lambda w: torch.cat((w[:COUNT], L.two_terms(w[COUNT:])), dim=0)  # noqa: E731
    w_gu = L.to_device_stream(device, L.gate_up_stream(terms(gate), terms(up), SHARE), host_round=True)
    w_dn = L.to_device_stream(device, L.down_stream(terms(down), SHARE), host_round=True)
    return op, w_gu, w_dn


def routers():
    """name -> (weight [E, HIDDEN], bias [E]): the eye router of the crafted cases and a random one."""
    g = torch.Generator().manual_seed(11)
    return {
        "eye": (torch.eye(E, L.HIDDEN), torch.zeros(E)),
        "random": (torch.randn(E, L.HIDDEN, generator=g) * 0.02, torch.randn(E, generator=g) * 0.3),
    }


def case_x(case):
    if case == "random":
        g = torch.Generator().manual_seed(17)
        return torch.randn(L.ROWS, L.HIDDEN, generator=g).to(torch.bfloat16).float()
    return crafted_x(case, BASE)


def launch(device, op, w_gu, w_dn, mask):
    """One launch with the rows of ``mask`` decoding, the output's rows stale before it: (ids, weights, out)."""
    op.set_rows(mask)
    stale = ttnn.from_torch(
        torch.full((L.K_TILES, 2 * 16 * L.ROWS), 3.0), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT
    )
    ttnn.copy_host_to_device_tensor(stale, op.out)
    op(w_gu, w_dn)
    if MOCK:
        return None
    ttnn.synchronize_device(device)
    return result(op)


def result(op):
    out, status = op.read_output()
    assert status[1:6] == [0, 0, 0, 0, 0], f"a core reported: {[hex(v) for v in status[:6]]}"
    _, ids, weights = op.read_router()
    return {
        "ids": ids.to(torch.int32).contiguous(),
        "weights": weights.to(torch.bfloat16).contiguous(),
        "out": out.float().contiguous(),
    }


def against_saved(label, name, got):
    """True when the picks, the weights and the partial are the saved run's in every bit (or were saved now)."""
    assert GOLDEN, "HY4_RT_CELL_GOLDEN is not set"
    path = os.path.join(GOLDEN, f"{name}.pt")
    if not os.path.exists(path):
        assert SAVE, f"{path}: no saved run (HY4_RT_CELL_SAVE=1 writes one)"
        os.makedirs(GOLDEN, exist_ok=True)
        torch.save(got, path)
        logger.info(f"HY4_RT_CELL {label}: picks, weights and the partial saved to {path}")
        return True
    ref = torch.load(path)
    ids = int((ref["ids"] != got["ids"]).sum())
    w = int((ref["weights"].view(torch.int16) != got["weights"].view(torch.int16)).sum())
    o = int((ref["out"].view(torch.int32) != got["out"].view(torch.int32)).sum())
    logger.info(
        f"HY4_RT_CELL {label}: {ids} of {ref['ids'].numel()} picks, {w} of {ref['weights'].numel()} weights, "
        f"{o} of {ref['out'].numel()} values of the partial differ in a bit from the saved run's "
        f"({int((got['ids'] >= BASE).sum())} picks in the chip's group)"
    )
    return ids == 0 and w == 0 and o == 0


@pytest.mark.parametrize("device_params", [{"trace_region_size": 32 << 20}], indirect=True)
def test_router_cell(device):
    ok = True
    router = routers()
    # the build of record
    op, w_gu, w_dn = build(device, timing=False)
    current = None
    for case in CASES:
        name = "random" if case == "random" else "eye"
        if name != current:
            op.set_router(*router[name])
            current = name
        op.set_x(case_x(case))
        for mask in MASKS:
            got = launch(device, op, w_gu, w_dn, mask)
            if MOCK:
                break
            ok = against_saved(f"{case} mask {mask:#04x}", f"router_cell_{case}_{mask:02x}", got) and ok
    if MOCK:
        logger.info("HY4_RT_CELL the build of record compiled and placed on the mock")
    if not REPLAYS:
        assert ok, "the picks, the weights or the partial are not the saved run's in every bit"
        return
    # the timing build: the same values, the hub's words, the program as a trace
    top, t_gu, t_dn = build(device, timing=True)
    top.set_router(*router["random"])
    top.set_x(case_x("random"))
    got = launch(device, top, t_gu, t_dn, 0xFF)
    if MOCK:
        logger.info("HY4_RT_CELL the timing build compiled and placed on the mock")
        return
    ok = against_saved("timing build, random mask 0xff, first launch", "router_cell_random_ff", got) and ok
    trace_id = ttnn.begin_trace_capture(device, cq_id=0)
    try:
        try:
            top(t_gu, t_dn)
        finally:
            ttnn.end_trace_capture(device, trace_id, cq_id=0)
    except BaseException:
        ttnn.release_trace(device, trace_id)
        raise
    us = lambda cycles: (int(cycles) & 0xFFFFFFFF) * CYCLE_NS / 1e3  # noqa: E731
    try:
        hub, whole = [], []
        for _ in range(SINGLES):
            ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
            ttnn.synchronize_device(device)
            t = top.read_timing()
            hub.append([us(v) for v in t["hub"]])
            whole.append(us(t["hub"][2]) + max(us(c[3]) for cores in t["down"].values() for c in cores))
        times = []
        for _ in range(SAMPLES):
            t0 = time.perf_counter()
            for _ in range(REPLAYS):
                ttnn.execute_trace(device, trace_id, cq_id=0, blocking=False)
            ttnn.synchronize_device(device)
            times.append(1e6 * (time.perf_counter() - t0) / REPLAYS)
        ok = (
            against_saved("timing build, random mask 0xff, after the replays", "router_cell_random_ff", result(top))
            and ok
        )
    finally:
        ttnn.release_trace(device, trace_id)
    med = lambda values: statistics.median(values)  # noqa: E731
    x_sent, scores, release = (med([h[i] for h in hub]) for i in range(3))
    logger.info(
        f"HY4_RT_CELL hub, us after its start (median of {SINGLES} single replays): x sent {x_sent:.2f}, scores in "
        f"{scores:.2f}, release sent {release:.2f} (min {min(h[2] for h in hub):.2f}, max {max(h[2] for h in hub):.2f}); "
        f"hub start to the last down core {med(whole):.2f}"
    )
    assert ok, "the picks, the weights or the partial are not the saved run's in every bit"
    for value in times:
        logger.info(f"HY4_RT_CELL sample us={value:.3f}")
    logger.info(f"HY4_RT_CELL chip us={med(times):.3f}")

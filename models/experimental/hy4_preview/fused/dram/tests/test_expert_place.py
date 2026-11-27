# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""One chip's routed experts WITH the compute, in the form the model runs on a chip of a group (fused/moe
RoutedExperts as moe/tests/test_g50_chip.py builds it: a share of 1 / 8, the router over 256 experts on the chip,
"p02", the layer program's time options): microseconds per union slot against the readers' placement and the cores
a bank. An eye router and a crafted x give unions of 8 / 16 / 32 experts of the chip's group; per union the program
is traced and replayed 20 times behind one synchronize; the slot time is the slope between the smallest and the
largest union (the router phase and the launch drop out). One HY4_DRAM line a case.

    rect / route      fused/moe place_rect as it is / with the "route" rule (HY4_MOE_PLACE=route), 6 gate|up + 4
                      down cores a bank; *_b: the same again later in the job (the sitting's drift)
    gXdY              X gate|up and Y down cores a bank (rect): how many cores a bank needs
    *_timing          HY4_TIMING: when the gate|up and the down cores of each bank end (untraced stamps)
HY4_DRAM_CASES selects by name. Checked per union: status words empty, the picks are the crafted ones, the partial
against the golden on the BFP4-rounded weights. Board for the figures (HY4_MOE_BOARD=1); the mock compiles."""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.moe import layout as L
from models.experimental.hy4_preview.fused.moe import program as MP
from models.experimental.hy4_preview.fused.moe.tests.test_group_chip import COUNT, E, SHARE
from models.experimental.hy4_preview.fused.moe.tests.test_rate import CYCLE_NS, replay_ms
from models.experimental.hy4_preview.fused.moe.tests.test_routed import ROUNDED_PCC, check, random_share_weights

TRACE_REGION = 64 << 20
BASE = 192
UNIONS = (8, 16, 32)
# the layer program's time options (layer_mlp/program.py moe_defaults, the arena form)
MODEL = dict(
    router_mm="hifi4_plain",
    router_prefetch=128,
    router_rows=True,
    router_cut2=True,
    router_scan=True,
    fin_count="relay",
    row_mask=True,
)
# name: (route, RoutedExperts kwargs, defines)
CASES = {
    "rect": (False, {}, ()),
    "route": (True, {}, ()),
    "rect_b": (False, {}, ()),
    "route_b": (True, {}, ()),
    "g4d4": (False, {"gate_up_per_bank": 4}, ()),
    "g2d4": (False, {"gate_up_per_bank": 2}, ()),
    "g4d6": (False, {"gate_up_per_bank": 4, "down_per_bank": 6}, ()),
    "route_g4d4": (True, {"gate_up_per_bank": 4}, ()),
    "rect_timing": (False, {}, (("HY4_TIMING", "1"),)),
    "route_timing": (True, {}, (("HY4_TIMING", "1"),)),
}
_selected = [s for s in os.environ.get("HY4_DRAM_CASES", ",".join(CASES)).split(",") if s]


def union_x(union, seed=3):
    """x [8, 6144] for the eye router: row r picks the 8 experts BASE + 8 * (r % (union / 8)) + 0..7."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(L.ROWS, L.HIDDEN, generator=g)
    x[:, :E] = -4.0
    for r in range(L.ROWS):
        first = BASE + 8 * (r % (union // 8))
        x[r, first : first + 8] = 4.0
    return x.to(torch.bfloat16).float()


@pytest.fixture(scope="module")
def weights():
    gate, up, down = random_share_weights(SHARE, COUNT + 1)
    terms = lambda w: torch.cat((w[:COUNT], L.two_terms(w[COUNT:])), dim=0)
    value = lambda w: torch.cat((L.bfp4_round(w[:COUNT].transpose(1, 2)).transpose(1, 2), L.two_terms_value(w[COUNT:])), dim=0)
    streams = (L.gate_up_stream(terms(gate), terms(up), SHARE), L.down_stream(terms(down), SHARE))
    return streams, (value(gate), value(up), value(down))


@pytest.mark.parametrize("device_params", [{"trace_region_size": TRACE_REGION}], indirect=True)
@pytest.mark.parametrize("case", _selected)
def test_expert_place(device, weights, case, monkeypatch):
    route, kwargs, defines = CASES[case]
    monkeypatch.setattr(MP, "PLACE_ROUTE", route)
    (s_gu, s_dn), (gate, up, down) = weights
    kw = dict(MODEL, mode="rect", down_per_bank=4, fidelity="p02", defines=list(defines))
    kw.update(kwargs)
    op = MP.RoutedExperts(
        device, SHARE, router=True, num_experts=E, expert_base=BASE, expert_count=COUNT, n_plain=1, plain_id0=COUNT,
        plain_terms=2, router_candidates=True, **kw,
    )  # fmt: skip
    op.n_plain = 0
    w_gu = L.to_device_stream(device, s_gu, host_round=True)
    w_dn = L.to_device_stream(device, s_dn, host_round=True)
    weight, bias = torch.eye(E, L.HIDDEN), torch.zeros(E)
    op.set_router(weight, bias)
    op.set_rows((1 << L.ROWS) - 1)
    logger.info(f"HY4_DRAM experts {case}: readers {op.placement.describe()}")
    points = []
    for U in UNIONS:
        x = union_x(U)
        op.set_x(x)
        if MP.MOCK:
            op(w_gu, w_dn)
            logger.info(f"HY4_DRAM experts {case}: compiled (mock)")
            return
        if defines:  # stamps: one untraced launch after a warm one
            op(w_gu, w_dn)
            op(w_gu, w_dn)
            ttnn.synchronize_device(device)
        else:
            ms = replay_ms(device, lambda: op(w_gu, w_dn))
        out, status = op.read_output()
        assert status[1:6] == [0, 0, 0, 0, 0], f"{case} U={U}: a core reported: {[hex(v) for v in status[:6]]}"
        _, ids, w = op.read_router()
        _, r_ids, _ = L.route_golden(x, weight, bias)
        same = sum(set(ids[r].tolist()) == set(r_ids[r].tolist()) for r in range(L.ROWS))
        union, uw = L.union_of(ids.long(), w, expert_base=BASE, expert_count=COUNT)
        assert same == L.ROWS and len(union) == U, f"{case} U={U}: picks {ids.tolist()}"
        check(f"{case} U={U} vs golden with BFP4-rounded weights", L.partial_golden(x, union, uw, gate, up, down), out, ROUNDED_PCC)
        if defines:
            t = op.read_timing()
            us = lambda cycles: cycles * CYCLE_NS / 1e3
            for role in ("gate_up", "down"):
                end = {b: round(us(max(c[3] for c in cores)), 1) for b, cores in t[role].items()}
                logger.info(f"HY4_DRAM experts {case} U={U} {role}: us from the release to the bank's last core's end {end}")
            logger.info(
                f"HY4_DRAM experts {case} U={U}: gate|up ends {us(max(c[3] for cs in t['gate_up'].values() for c in cs)):.1f}, "
                f"finishers {[round(us(c[3]), 1) for c in t['finish']]}, down ends "
                f"{us(max(c[3] for cs in t['down'].values() for c in cs)):.1f} us after the release"
            )
            continue
        nbytes = op.bytes_read(U)
        points.append((U, ms, nbytes))
        logger.info(f"HY4_DRAM experts {case} U={U}: {ms * 1e3:.1f} us a replay, {nbytes / 1e6:.2f} MB of experts")
    if len(points) > 1:
        (u0, ms0, b0), (u1, ms1, b1) = points[0], points[-1]
        slot = (ms1 - ms0) * 1e3 / (u1 - u0)
        logger.info(
            f"HY4_DRAM experts {case}: {slot:.3f} us a slot of 1 / 8 ({(b1 - b0) / (u1 - u0) / 1e6:.3f} MB) = "
            f"{slot / 4:.3f} us a 1 / 32 slot = {(b1 - b0) / ((ms1 - ms0) * 1e-3) / 1e9:.1f} GB/s marginal; "
            f"replays {[round(p[1] * 1e3, 1) for p in points]} us at unions {[p[0] for p in points]}"
        )

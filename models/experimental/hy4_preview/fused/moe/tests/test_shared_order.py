# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The decode MoE's gate|up reader on the SHARED expert order (layout.py order "shared", the define
HY4_GATE_UP_SHARED; goal50/SHARED_EXPERTS.md step 1 a), next to the present order, on one chip of the 8-chip-group
layout as the MLP half builds it (tests/test_group_chip.py: 1/8 share, router over 256 experts, the group's 64, the
shared expert as a two-term plain slot, rectangular placement, 4 down cores a bank).

The gate|up tensor of the shared order is created DRAM-INTERLEAVED ([1, 1, 66 * 12288, 256]: what the prefill op's
views need); the down stream is the present one in both forms. Random weights, packed on the host in both orders, so
both hold the same BFP4 tiles and the two programs must give the same partial bit for bit.

    test_shared_order          a union of U of the group's experts (+ the plain slot): status words, the picks,
                               the partial of the shared order against the present order's (equal) and the golden
    test_shared_order_latency  both programs as traces, 20 replays each, alternating, at 16 / 33 / 64 slots

    HY4_MOCK=1 ... (compiles both programs)
    HY4_MOE_BOARD=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=15 ... -x
Fidelity: HY4_MOE_FIDELITY (default here "p02", the decode model's). Log lines start with HY4_G50S."""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.moe import layout as L
from models.experimental.hy4_preview.fused.moe.program import MOCK, RoutedExperts
from models.experimental.hy4_preview.fused.moe.tests.test_rate import TRACE_REGION, replay_ms
from models.experimental.hy4_preview.fused.moe.tests.test_routed import ROUNDED_PCC, check, random_share_weights

E = 256
COUNT = 64
BASE = 128  # the chip's group: experts [128, 192)
SHARE = L.tp_share(8)
FID = os.environ.get("HY4_MOE_FIDELITY", "p02")
# paired: the present order; shared: gate | up in the shared order (step 1 a); shared_all: down as well (step 4:
# the define HY4_DOWN_SHARED, the down stream an interleaved [66 * 256, 6144] tensor)
ORDERS = tuple(os.environ.get("HY4_SHARE_ORDERS", "paired,shared,shared_all").split(","))
DEFINES = {
    "paired": [],
    "shared": [("HY4_GATE_UP_SHARED", "1")],
    "shared_all": [("HY4_GATE_UP_SHARED", "1"), ("HY4_DOWN_SHARED", "1")],
}
SLOTS = [16, 33, 64]  # with the plain slot
# HY4_SHARE_EARLY ("": as it was; "early": RoutedExperts(plain_early=True); "pre6": pre_slots=6 with guesses of which
# local expert 63 is never picked, 62 only at 64 slots and 20 not at 16: hits and dead guesses on both orders)
EARLY = os.environ.get("HY4_SHARE_EARLY", "")
PRE_IDS = [0, 63, 5, 62, 20, 1]
TAG = FID + (" " + EARLY if EARLY else "")


def crafted(U, base=BASE, seed=3):
    """x [8, 6144] (BF16-exact) whose channels 0..255 make the eye router's rows pick exactly U of the group's
    experts between them: row r the 8 experts from base + round(r (U - 8) / 7) on."""
    assert 8 <= U <= COUNT
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(L.ROWS, L.HIDDEN, generator=g)
    x[:, :E] = -4.0
    for r in range(L.ROWS):
        first = base + round(r * (U - 8) / 7)
        x[r, first : first + 8] = 4.0
    return x.to(torch.bfloat16).float()


def build(device, order):
    defines = DEFINES[order]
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
        defines=defines,
        **({"plain_early": True} if EARLY == "early" else {}),
        **({"pre_slots": int(EARLY[3:])} if EARLY.startswith("pre") else {}),
        **({} if FID == "custom_mm" else {"fidelity": FID}),
    )
    if EARLY.startswith("pre"):
        op.pre_ids = list(PRE_IDS)
    op.set_router(torch.eye(E, L.HIDDEN), torch.zeros(E))
    return op


def streams(device, gate, up, down):
    """{order: (gate|up tensor, down tensor)} of the same weights: 64 routed entries and the plain slot's two
    terms. The down stream is the present one for both."""
    q1 = lambda w: L.bfp4_round(w.transpose(1, 2)).transpose(1, 2)
    terms = lambda w: torch.cat((w[:COUNT], q1(w[COUNT:]), q1(w[COUNT:] - q1(w[COUNT:]))), dim=0)
    g, u, d = terms(gate), terms(up), terms(down)
    w_dn = L.to_device_stream(device, L.down_stream(d, SHARE), host_round=True)
    paired = L.to_device_stream(device, L.gate_up_stream(g, u, SHARE), host_round=True)
    shared = L.to_device_shared(device, L.gate_up_stream(g, u, SHARE, order="shared"))
    assert shared.memory_config() == ttnn.DRAM_MEMORY_CONFIG and tuple(shared.shape)[-2:] == (66 * 2 * L.HIDDEN, 256)
    shared_dn = L.to_device_shared(device, L.down_stream(d, SHARE, order="shared"))
    assert tuple(shared_dn.shape)[-2:] == (66 * 256, L.HIDDEN)
    return {"paired": (paired, w_dn), "shared": (shared, w_dn), "shared_all": (shared, shared_dn)}


def golden(x, ids, weights, gate, up, down):
    value = lambda w: torch.cat(
        (L.bfp4_round(w[:COUNT].transpose(1, 2)).transpose(1, 2), L.two_terms_value(w[COUNT:])), dim=0
    )
    union, w = L.union_of(ids.long(), weights, expert_base=BASE, expert_count=COUNT)
    union, w = union + [COUNT], torch.cat((w, torch.ones(L.ROWS, 1)), dim=1)
    return union, L.partial_golden(x, union, w, value(gate), value(up), value(down), n_plain=1)


@pytest.mark.parametrize("slots", SLOTS, ids=lambda s: f"slots{s}")
def test_shared_order(device, slots):
    gate, up, down = random_share_weights(SHARE, COUNT + 1)
    w = streams(device, gate, up, down)
    x = crafted(slots - 1)
    outs = {}
    for order in ORDERS:
        op = build(device, order)
        op.set_x(x)
        op(*w[order])
        if MOCK:
            logger.info(f"HY4_G50S order {order} slots {slots} [{TAG}]: compiled (mock)")
            continue
        out, status = op.read_output()
        assert status[1:6] == [0, 0, 0, 0, 0], f"{order}: a core timed out: {[hex(v) for v in status[:6]]}"
        _, ids, weights = op.read_router()
        union, want = golden(x, ids, weights, gate, up, down)
        assert len(union) == slots, (order, len(union))
        check(f"order {order} slots {slots} [{TAG}] vs golden with BFP4-rounded weights", want, out, ROUNDED_PCC)
        outs[order] = out
    if MOCK:
        return
    for order in ORDERS[1:]:
        diff = (outs[ORDERS[0]] - outs[order]).abs()
        logger.info(
            f"HY4_G50S order {order} against {ORDERS[0]}, slots {slots} [{FID}]: {int((diff != 0).sum())} of "
            f"{diff.numel()} elements differ, max {diff.max().item():.3e}"
        )
        assert torch.equal(outs[ORDERS[0]], outs[order]), "the orders hold the same tiles: the partials must be equal"


@pytest.mark.parametrize("slots", SLOTS, ids=lambda s: f"slots{s}")
def test_early_equal(device, slots):
    """What the early slots do to a chip's partial: the same union, x and weights through the program without them,
    with the plain slot early and with 6 early slots (hits and dead guesses), the present order: how many elements
    of the three partials differ and by how much (the same products summed in another slot order in the down cores'
    Float32 DEST, rounded to BFloat16 once)."""
    global EARLY
    gate, up, down = random_share_weights(SHARE, COUNT + 1)
    w = streams(device, gate, up, down)["paired"]
    x = crafted(slots - 1)
    outs, keep = {}, EARLY
    try:
        for form in ("", "early", "pre6"):
            EARLY = form
            op = build(device, "paired")
            op.set_x(x)
            op(*w)
            if MOCK:
                continue
            out, status = op.read_output()
            assert status[1:6] == [0, 0, 0, 0, 0], f"{form}: a core timed out: {[hex(v) for v in status[:6]]}"
            outs[form or "off"] = out
    finally:
        EARLY = keep
    if MOCK:
        return
    ref = outs["off"]
    for form in ("early", "pre6"):
        diff = (ref - outs[form]).abs()
        n = int((diff != 0).sum())
        step = torch.where(ref != 0, diff / ref.abs(), torch.zeros_like(diff))
        logger.info(
            f"HY4_G50S early slots, slots {slots} [{FID}]: {form} against off: {n} of {diff.numel()} elements differ "
            f"({100 * n / diff.numel():.2f} %), max abs {diff.max().item():.3e} (rms of the partial {ref.pow(2).mean().sqrt().item():.3e}), "
            f"largest relative step {step.max().item():.2e}, rms of the difference {diff.pow(2).mean().sqrt().item():.3e}"
        )


@pytest.mark.parametrize("device_params", [{"trace_region_size": TRACE_REGION}], indirect=True)
def test_shared_order_latency(device):
    if MOCK:
        pytest.skip("timing needs the board")
    gate, up, down = random_share_weights(SHARE, COUNT + 1)
    w = streams(device, gate, up, down)
    ops = {order: build(device, order) for order in ORDERS}
    rounds = int(os.environ.get("HY4_SHARE_ROUNDS", "3"))
    for slots in SLOTS:
        x = crafted(slots - 1)
        ms = {order: [] for order in ORDERS}
        outs = {}
        for _ in range(rounds):
            for order in ORDERS:
                op = ops[order]
                op.set_x(x)
                ms[order].append(replay_ms(device, lambda: op(*w[order])))
                out, status = op.read_output()
                assert status[1:6] == [0, 0, 0, 0, 0], f"{order}: a core timed out: {[hex(v) for v in status[:6]]}"
                outs[order] = out
        assert all(torch.equal(outs[ORDERS[0]], outs[o]) for o in ORDERS)
        us = {o: [round(v * 1e3, 1) for v in ms[o]] for o in ORDERS}
        best = {o: min(us[o]) for o in ORDERS}
        logger.info(
            f"HY4_G50S latency chip tp8 group [{FID}] slots {slots}: "
            + ", ".join(f"{o} {best[o]:.1f} us ({best[o] - best[ORDERS[0]]:+.1f})" for o in ORDERS)
            + f" (min of {rounds} traces of 20 replays, alternating: {us}); partials equal"
        )

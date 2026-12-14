# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""RoutedExperts(row_mask=True) on one chip: rows that do not decode in a pass pick nothing and cost nothing.

    TT_METAL_MOCK_CLUSTER_DESC_PATH=<blackhole_galaxy.yaml> pytest <this file>
    HY4_MOE_BOARD=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=15 run_in_ktree.sh mlpt_mask_chip <this file> -x -k chip
    ... mlpt_mask_none <this file> -x -k none      (no row decodes: its own job, the last one)

The chip program of tests/test_moe_chip.py (router on the chip, routed experts + the shared expert as two BFP4 terms,
random weights, rectangular placement) with the mask word set to MASKS in turn, x the same random rows every time
(the rows that are masked out hold data: the mask alone must take them out). Per mask:
  picks    a decoding row has the reference router's 8 experts in its order and weights (as with the mask off); a
           masked row reads ROW_IDLE with weight 0
  union    the experts the decoding rows picked, nothing of the masked rows
  output   decoding rows against the golden of the device's picks with BFP4-rounded weights (the threshold of
           test_moe_chip.py) and against the same rows of the run with every row decoding; masked rows exactly zero
``args``: "sync" the default form, "launch" stream addresses and bias as runtime arguments of the launch
(stream_rt, bias_rt). Log lines start with HY4_MLPT."""

import pytest
import torch
from loguru import logger

from models.experimental.hy4_preview.fused.moe import layout as L
from models.experimental.hy4_preview.fused.moe.program import MOCK, ROW_IDLE, RoutedExperts
from models.experimental.hy4_preview.fused.moe.tests.test_moe_chip import random_router
from models.experimental.hy4_preview.fused.moe.tests.test_routed import (
    FID,
    FID_KW,
    HOST_ROUND,
    ROUNDED_PCC,
    random_share_weights,
)
from models.experimental.hy4_preview.tests.common import pcc

E = 256
MASKS = [0xFF, 0x0F, 0xA5, 0x80, 0xFF]  # (all rows again at the end: the word is state, not a latch)
# No row decodes: the union is the plain slot alone (U = 1) with weight 0 on every row. A case of its own, run last
# and alone (test_row_mask_none): U = 1 has run on the board in the given-routing build only.
NONE = [0xFF, 0x00, 0xFF]


def expect(x, mask, ids, weights, gate, up, down):
    """The golden partial output for the device's picks of the decoding rows: (union size, output [8, 6144])."""
    rows = [r for r in range(L.ROWS) if (mask >> r) & 1]
    union = sorted({int(e) for r in rows for e in ids[r].tolist()})
    slot = {e: i for i, e in enumerate(union)}
    w = torch.zeros(L.ROWS, len(union) + 1)
    for r in rows:
        for e, v in zip(ids[r].tolist(), weights[r].tolist()):
            w[r, slot[int(e)]] = v
        w[r, len(union)] = 1.0  # the shared expert
    return len(union), L.partial_golden(x, union + [E], w, gate, up, down, n_plain=1)


@pytest.mark.parametrize("args", ["sync", "launch"])
def test_row_mask_chip(device, args):
    run_masks(device, args, MASKS)


@pytest.mark.parametrize("args", ["sync", "launch"])
def test_row_mask_none(device, args):
    run_masks(device, args, NONE)


def run_masks(device, args, masks):
    launch = args == "launch"
    sh = L.tp_share(32)
    gate, up, down = random_share_weights(sh, E + 1)  # the shared expert: stream entries E and E + 1 (two terms)
    weight, bias = random_router()
    op = RoutedExperts(
        device, sh, router=True, num_experts=E, n_plain=1, plain_id0=E, plain_terms=2, router_candidates=True,
        mode="rect", down_per_bank=4, stream_rt=launch, bias_rt=launch, row_mask=True, **FID_KW,
    )  # fmt: skip
    terms = lambda w: torch.cat((w[:E], L.two_terms(w[E:])), dim=0)
    if HOST_ROUND:  # (tests/test_latency.py: the two terms as their own BFP4 values, packed on the host)
        q1 = lambda w: L.bfp4_round(w.transpose(1, 2)).transpose(1, 2)
        terms = lambda w: torch.cat((w[:E], q1(w[E:]), q1(w[E:] - q1(w[E:]))), dim=0)
    w_gu = L.to_device_stream(device, L.gate_up_stream(terms(gate), terms(up), sh), host_round=HOST_ROUND)
    w_dn = L.to_device_stream(device, L.down_stream(terms(down), sh), host_round=HOST_ROUND)
    op.set_router(weight, bias)
    x = torch.randn(L.ROWS, L.HIDDEN, generator=torch.Generator().manual_seed(3)).to(torch.bfloat16).float()
    op.set_x(x)
    value = lambda w: torch.cat((L.bfp4_round(w[:E].transpose(1, 2)).transpose(1, 2), L.two_terms_value(w[E:])), dim=0)
    g_gate, g_up, g_down = (value(gate), value(up), value(down)) if not MOCK else (None, None, None)
    r_scores, r_ids, r_w = L.route_golden(x, weight, bias)
    full = None
    for n, mask in enumerate(masks):
        op.set_rows(mask)
        op(w_gu, w_dn)
        if MOCK:
            continue
        out, status = op.read_output()
        assert status[1:6] == [0, 0, 0, 0, 0], f"mask {mask:#04x}: a core timed out: {[hex(v) for v in status[:6]]}"
        _, ids, weights = op.read_router()
        failed = []
        w_err, ordered = 0.0, 0
        for r in range(L.ROWS):
            if (mask >> r) & 1:
                if set(ids[r].tolist()) != set(r_ids[r].tolist()):
                    failed.append(f"row {r}: picks {ids[r].tolist()}, reference {r_ids[r].tolist()}")
                    continue
                ordered += ids[r].tolist() == r_ids[r].tolist()
                ref = dict(zip(r_ids[r].tolist(), r_w[r].tolist()))
                w_err = max(w_err, max(abs(v - ref[e]) / ref[e] for e, v in zip(ids[r].tolist(), weights[r].tolist())))
            elif ids[r].tolist() != [ROW_IDLE] * 8 or weights[r].abs().max().item() != 0:
                failed.append(f"masked row {r}: picks {ids[r].tolist()} weights {weights[r].tolist()}")
        active = [r for r in range(L.ROWS) if (mask >> r) & 1]
        idle = [r for r in range(L.ROWS) if not (mask >> r) & 1]
        if failed:
            assert not failed, f"mask {mask:#04x}: {failed}"
        U, golden = expect(x, mask, ids, weights, g_gate, g_up, g_down)
        score = pcc(golden[active], out[active]) if active else 1.0
        idle_max = out[idle].abs().max().item() if idle else 0.0
        if mask == 0xFF and full is None:
            full = out.clone()
        same = (out[active] - full[active]).abs().max().item() if active else 0.0
        logger.info(
            f"HY4_MLPT row mask chip {args} [{FID}] #{n} mask {mask:#04x}: {len(active)} rows decode, union of {U} routed "
            f"experts; the decoding rows have the reference router's 8 picks ({ordered} of them in its order); weights within "
            f"{w_err:.2e}; decoding rows vs golden with BFP4-rounded weights pcc={score:.5f}; vs the same rows with every "
            f"row decoding max_abs={same:.3e} (rms of those rows {full[active].pow(2).mean().sqrt().item() if active else 0:.3e}); "
            f"masked rows max_abs={idle_max:.1e}"
        )
        assert w_err < 6e-3
        assert score >= ROUNDED_PCC, f"mask {mask:#04x}: pcc {score}"
        assert idle_max == 0.0, f"mask {mask:#04x}: a masked row's output is not zero ({idle_max})"
        if active:
            assert pcc(full[active], out[active]) > 0.99999

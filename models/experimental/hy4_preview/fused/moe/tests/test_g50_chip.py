# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""One chip of the "8 chips per group" layout (tests/test_group_chip.py: a 1/8 share, the router over all 256 experts,
the union restricted to the chip's group, the plain slot, expert matmuls at "p02") with the time options of
program.py, as the first board rung of an option set in this share.

    HY4_MOCK=1 pytest <this file>
    HY4_MOE_BOARD=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=15 pytest <this file> -x -k "<opt> and mixed"

OPTIONS as layer_mlp/tests/test_g50.py; HY4_G50_SPIN=<n> sets the bound of every wait (HY4_SPIN_LIMIT; a short one
ends a broken hand-over in milliseconds with its status code instead of running into the operation timeout),
HY4_G50_PROBES=<a,b> adds probes. Cases: test_group_chip's (mixed / empty / full picks), each launched LAUNCHES
times; with a row mask the last launches run with only MASK decoding. Checked per launch: status words empty, picks
against the reference router, the partial against the golden on the BFP4-rounded weights for the device's own picks
(masked rows: picks ROW_IDLE, output rows zero). Log lines start with HY4_G50."""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.moe import layout as L
from models.experimental.hy4_preview.fused.moe.program import MOCK, ROW_IDLE, RoutedExperts
from models.experimental.hy4_preview.fused.moe.tests import l1_dump
from models.experimental.hy4_preview.fused.moe.tests.test_group_chip import COUNT, E, SHARE, crafted_x
from models.experimental.hy4_preview.fused.moe.tests.test_routed import ROUNDED_PCC, check, random_share_weights

_ROWS = dict(router_mm="hifi4_plain", router_prefetch=144, router_rows=True)
OPTIONS = {
    "base": {},
    "mask": dict(row_mask=True),
    "relay": dict(fin_count="relay"),
    "rows": dict(_ROWS),
    "router": dict(_ROWS, router_cut2=True),
    "maskrouter": dict(_ROWS, router_cut2=True, row_mask=True),
    "all": dict(_ROWS, row_mask=True, fin_count="relay"),
    "fast": dict(_ROWS, router_cut2=True, fin_count="relay"),
    "full": dict(_ROWS, router_cut2=True, fin_count="relay", row_mask=True),
    "scale": dict(_ROWS, router_cut2=True, fin_count="relay", row_mask=True, fin_scale_early=True),
    "hubgo": dict(_ROWS, router_cut2=True, fin_count="relay", row_mask=True, hub_go="write"),
    "both": dict(_ROWS, router_cut2=True, fin_count="relay", row_mask=True, fin_scale_early=True, hub_go="write"),
    "scan": dict(_ROWS, router_cut2=True, fin_count="relay", row_mask=True, router_scan=True),
    "p128": dict(_ROWS, router_cut2=True, fin_count="relay", row_mask=True, router_prefetch=128),
    "three": dict(
        _ROWS,
        router_cut2=True,
        fin_count="relay",
        row_mask=True,
        fin_scale_early=True,
        hub_go="write",
        router_scan=True,
        router_prefetch=128,
    ),
}
# goal50/mlp2: the set "three" (the layer program's defaults but for the scale tile and the start word) with the
# plain slot, and with guessed experts (the group's first ones: all picked in the case "full", none in "empty"),
# as the union's first slots, worked on before the release
_THREE = dict(_ROWS, router_cut2=True, fin_count="relay", row_mask=True, router_scan=True, router_prefetch=128)
OPTIONS["early"] = dict(_THREE, plain_early=True)
OPTIONS["pre4"] = dict(_THREE, pre_slots=4)
OPTIONS["pre6"] = dict(_THREE, pre_slots=6)
MASK = 0x5A
LAUNCHES = int(os.environ.get("HY4_G50_LAUNCHES", "4"))


def option_kwargs(opt):
    kw = dict(OPTIONS[opt])
    probes = tuple(filter(None, os.environ.get("HY4_G50_PROBES", "").split(",")))
    if probes:
        kw["probes"] = probes
    if os.environ.get("HY4_G50_SPIN"):
        kw["spin_limit"] = int(os.environ["HY4_G50_SPIN"])
    for item in filter(None, os.environ.get("HY4_G50_EXTRA", "").split(",")):
        k, v = item.split("=")
        kw[k] = {"True": True, "False": False}.get(v, int(v) if v.lstrip("-").isdigit() else v)
    return kw


@pytest.mark.parametrize("plain", [1, 0], ids=["plain", "routed"])
@pytest.mark.parametrize("case", ["mixed", "full", "empty"])
@pytest.mark.parametrize("opt", list(OPTIONS))
def test_chip(device, opt, case, plain):
    base = 192
    gate, up, down = random_share_weights(SHARE, COUNT + 1)
    op = RoutedExperts(
        device,
        SHARE,
        router=True,
        num_experts=E,
        expert_base=base,
        expert_count=COUNT,
        n_plain=1,
        plain_id0=COUNT,
        plain_terms=2,
        router_candidates=True,
        mode="rect",
        down_per_bank=4,
        fidelity="p02",
        **option_kwargs(opt),
    )
    op.n_plain = plain
    terms = lambda w: torch.cat((w[:COUNT], L.two_terms(w[COUNT:])), dim=0)
    w_gu = L.to_device_stream(device, L.gate_up_stream(terms(gate), terms(up), SHARE), host_round=True)
    w_dn = L.to_device_stream(device, L.down_stream(terms(down), SHARE), host_round=True)
    weight, bias = torch.eye(E, L.HIDDEN), torch.zeros(E)
    op.set_router(weight, bias)
    x = crafted_x(case, base)
    op.set_x(x)
    value = lambda w: torch.cat(
        (L.bfp4_round(w[:COUNT].transpose(1, 2)).transpose(1, 2), L.two_terms_value(w[COUNT:])), dim=0
    )
    r_scores, r_ids, _ = L.route_golden(x, weight, bias)
    cut = r_scores.topk(8, dim=-1).values[:, -1]
    label = f"chip {opt} {case} plain {plain}"
    if "trail" in op.probes and not MOCK:
        l1_dump.leave(f"chip_{opt}_{case}_{plain}", op, op.placement.grid)
    for launch in range(LAUNCHES):
        mask = MASK if op.row_mask and launch >= LAUNCHES // 2 else (1 << L.ROWS) - 1
        if op.row_mask:
            op.set_rows(mask)
        stale = ttnn.from_torch(
            torch.full((L.K_TILES, 2 * 16 * L.ROWS), 3.0), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT
        )
        ttnn.copy_host_to_device_tensor(stale, op.out)
        op(w_gu, w_dn)
        if MOCK:
            logger.info(f"HY4_G50 {label}: compiled (mock)")
            return
        out, status = op.read_output()
        logger.info(f"HY4_G50 {label} launch {launch} mask {mask:#04x}: status {[hex(v) for v in status[:6]]}")
        assert status[1:6] == [0, 0, 0, 0, 0], f"{label}: a core reported: {[hex(v) for v in status[:6]]}"
        _, ids, weights = op.read_router()
        live = [r for r in range(L.ROWS) if (mask >> r) & 1]
        dead = [r for r in range(L.ROWS) if not (mask >> r) & 1]
        assert all(ids[r].tolist() == [ROW_IDLE] * 8 for r in dead), f"{label}: a masked row has picks {ids.tolist()}"
        same = sum(set(ids[r].tolist()) == set(r_ids[r].tolist()) for r in live)
        below = (cut[live] - r_scores[live].gather(1, ids[live].long()).min(dim=-1).values).max().item()
        assert below <= 2e-3 and (same == len(live) or case == "mixed"), f"{label}: picks {ids.tolist()}"
        # the golden on the device's own picks: masked rows pick nothing and have weight 0 on every slot
        union, w = L.union_of(ids.long()[live], weights[live], expert_base=base, expert_count=COUNT)
        full_w = torch.zeros(L.ROWS, len(union))
        full_w[live] = w
        if plain:
            ones = torch.zeros(L.ROWS, 1)
            ones[live] = 1.0
            union, full_w = union + [COUNT], torch.cat((full_w, ones), dim=1)
        logger.info(
            f"HY4_G50 {label} launch {launch}: rows with the reference's picks {same}/{len(live)} (worst {below:.1e} "
            f"below the cut); {len(union)} slots"
        )
        if dead:
            assert out[dead].abs().max().item() == 0.0, f"{label}: a masked output row is not zero"
        if not union:
            assert int((out != 0).sum()) == 0, f"{label}: an empty union left a partial that is not zero"
            continue
        rounded = L.partial_golden(x, union, full_w, value(gate), value(up), value(down), n_plain=plain)
        check(f"{label} launch {launch} vs golden with BFP4-rounded weights", rounded, out, ROUNDED_PCC)
    if not MOCK and os.environ.get("HY4_TIMING_WORDS"):
        logger.info(f"HY4_G50 {label}: timing {op.read_timing()}")


def test_dump(device):
    """After a launch that did not end (the same job, no -x): what it left in L1 (tests/l1_dump.py)."""
    l1_dump.run_dump(device)

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""One chip of the "8 chips per group" layout (tests/test_g50_chip.py's program: a 1/8 share, the router over all 256
experts, the union of the chip's group, the plain slot, expert matmuls at "p02", the time options the MLP half runs
with) in the two forms of program.py that 16 token rows need:

    role8    8 rows, RoutedExperts(role_buffers=True): x, the activation buffer and the finishers' partial buffer each
             on the cores that read it, at one address (the relay's multicasts confined to the down rectangles)
    rows16   16 rows, RoutedExperts(rows=16): [16, 32] row tiles through hifi_mm16, one pass of the weights for the 16
             rows, router core c finishing rows c and c + 8
    split16  the same with out_split: the output buffer as two 8-row payloads of [8, 32] row tiles

    HY4_MOCK=1 pytest <this file>
    HY4_MOE_BOARD=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=15 pytest <this file> -x -k "role8 and mixed and plain"

Cases: mixed (random x), full (every expert of the group picked), empty (none); each launched LAUNCHES times, the
later launches with only MASKS[form] decoding. Checked per launch: status words empty, the rows' picks against the
reference router, the partial against the golden on the BFP4-rounded weights for the device's own picks, masked rows
ROW_IDLE and zero. With the probe "trail" (HY4_G50_PROBES=trail): every role's large buffer starts at ONE address.
HY4_G50_SPIN, HY4_G50_PROBES, HY4_G50_EXTRA as test_g50_chip.py. Log lines start with HY4_R16."""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.moe import layout as L
from models.experimental.hy4_preview.fused.moe.program import MOCK, ROW_IDLE, RoutedExperts
from models.experimental.hy4_preview.fused.moe.tests import l1_dump
from models.experimental.hy4_preview.fused.moe.tests.test_g50_chip import option_kwargs
from models.experimental.hy4_preview.fused.moe.tests.test_group_chip import COUNT, E, SHARE
from models.experimental.hy4_preview.fused.moe.tests.test_routed import ROUNDED_PCC, check, random_share_weights

FORMS = {"role8": dict(rows=8, role_buffers=True), "rows16": dict(rows=16), "split16": dict(rows=16, out_split=True)}
# the masks of the later launches: 8 rows as test_g50_chip.py; 16 rows: 9 live rows (the smallest pass that needs the
# 16-row program), then alternate rows of both blocks
MASKS = {"role8": [0x5A], "rows16": [0x01FF, 0xA55A], "split16": [0x01FF, 0xA55A]}
LAUNCHES = int(os.environ.get("HY4_G50_LAUNCHES", "4"))
BASE = 192


def crafted_x(case, rows, seed=3):
    """x [rows, 6144] whose channels 0..255 make the eye router pick what the case wants (rows 8.. of "full" pick the
    group's experts shifted by 4: other sets of 8, the same union)."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, L.HIDDEN, generator=g)
    if case == "mixed":
        return x.to(torch.bfloat16).float()
    x[:, :E] = -4.0
    for r in range(rows):
        for j in range(8):
            k = (8 * r + 4 * (r // 8) + j) % COUNT
            x[r, (BASE + k) if case == "full" else (BASE + COUNT + k) % E] = 4.0  # empty: the next group's experts
    return x.to(torch.bfloat16).float()


def build(device, form, plain):
    kw = option_kwargs("scan")
    kw["router_prefetch"] = 128
    kw.update(FORMS[form])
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
        **kw,
    )
    op.n_plain = plain
    return op


def check_bases(op, label):
    """Probe "trail": word 3 of every core that ran a MoE data-movement kernel is the start of its role's large
    buffer (x on gate|up and router cores, the activation buffer on down cores and the hub, the partial buffer on the
    finishers): one address."""
    words = ttnn.to_torch(op.trail).reshape(-1, 16).to(torch.int64) & 0xFFFFFFFF
    gx = op.placement.grid[0]
    at = lambda c: int(words[c.y * gx + c.x, 3])
    roles = {
        "hub": [op.hub],
        "gate|up": op.g_kernel_cores,
        "down": op.d_kernel_cores,
        "finisher": op.fin,
        "router": op.r_cores,
    }
    seen = {name: sorted({at(c) for c in cores}) for name, cores in roles.items()}
    logger.info(
        f"HY4_R16 {label}: large buffer bases by role {dict((k, [hex(a) for a in v]) for k, v in seen.items())}"
    )
    bases = {a for v in seen.values() for a in v}
    assert len(bases) == 1 and 0 not in bases, f"{label}: the roles' large buffers do not start at one address: {seen}"


@pytest.mark.parametrize("plain", [1, 0], ids=["plain", "routed"])
@pytest.mark.parametrize("case", ["mixed", "full", "empty"])
@pytest.mark.parametrize("form", list(FORMS))
def test_chip(device, form, case, plain):
    gate, up, down = random_share_weights(SHARE, COUNT + 1)
    op = build(device, form, plain)
    rows = op.n_rows
    terms = lambda w: torch.cat((w[:COUNT], L.two_terms(w[COUNT:])), dim=0)
    w_gu = L.to_device_stream(device, L.gate_up_stream(terms(gate), terms(up), SHARE), host_round=True)
    w_dn = L.to_device_stream(device, L.down_stream(terms(down), SHARE), host_round=True)
    weight, bias = torch.eye(E, L.HIDDEN), torch.zeros(E)
    op.set_router(weight, bias)
    x = crafted_x(case, rows)
    op.set_x(x)
    value = lambda w: torch.cat(
        (L.bfp4_round(w[:COUNT].transpose(1, 2)).transpose(1, 2), L.two_terms_value(w[COUNT:])), dim=0
    )
    r_scores, r_ids, _ = L.route_golden(x, weight, bias)
    cut = r_scores.topk(8, dim=-1).values[:, -1]
    label = f"chip {form} {case} plain {plain}"
    if "trail" in op.probes and not MOCK:
        l1_dump.leave(f"r16_{form}_{case}_{plain}", op, op.placement.grid)
    masks = [(1 << rows) - 1] * (LAUNCHES - len(MASKS[form])) + MASKS[form]
    for launch, mask in enumerate(masks[-LAUNCHES:]):
        op.set_rows(mask)
        stale = ttnn.from_torch(  # (what the output buffer holds before the run: a zero partial is one the chip wrote)
            torch.full((L.K_TILES, 2 * 16 * rows), 3.0), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT
        )
        ttnn.copy_host_to_device_tensor(stale, op.out)
        op(w_gu, w_dn)
        if MOCK:
            program, _ = op.descriptor(w_gu, w_dn)
            sizes = {}
            for cb in program.cbs:
                for c in ttnn.corerange_to_cores(cb.core_ranges):
                    sizes[(c.x, c.y)] = sizes.get((c.x, c.y), 0) + cb.total_size
            role = lambda cores: sorted({sizes[(c.x, c.y)] for c in cores})
            logger.info(
                f"HY4_R16 {label}: compiled (mock); circular buffers per core, B: hub {role([op.hub])}, gate|up "
                f"{role(op.g_kernel_cores)}, down {role(op.d_kernel_cores)}, finisher {role(op.fin)}, router "
                f"{role(op.r_cores)}, largest {max(sizes.values())}; down rectangles {op.act_rects}"
            )
            return
        out, status = op.read_output()
        logger.info(f"HY4_R16 {label} launch {launch} mask {mask:#06x}: status {[hex(v) for v in status[:6]]}")
        assert status[1:6] == [0, 0, 0, 0, 0], f"{label}: a core reported: {[hex(v) for v in status[:6]]}"
        if "trail" in op.probes:
            check_bases(op, f"{label} launch {launch}")
        _, ids, weights = op.read_router()
        live = [r for r in range(rows) if (mask >> r) & 1]
        dead = [r for r in range(rows) if not (mask >> r) & 1]
        assert all(ids[r].tolist() == [ROW_IDLE] * 8 for r in dead), f"{label}: a masked row has picks {ids.tolist()}"
        same = sum(set(ids[r].tolist()) == set(r_ids[r].tolist()) for r in live)
        below = (cut[live] - r_scores[live].gather(1, ids[live].long()).min(dim=-1).values).max().item()
        assert below <= 2e-3 and (same == len(live) or case == "mixed"), f"{label}: picks {ids.tolist()}"
        # the golden on the device's own picks: masked rows pick nothing and have weight 0 on every slot
        union, w = L.union_of(ids.long()[live], weights[live], expert_base=BASE, expert_count=COUNT)
        full_w = torch.zeros(rows, len(union))
        full_w[live] = w
        if plain:
            ones = torch.zeros(rows, 1)
            ones[live] = 1.0
            union, full_w = union + [COUNT], torch.cat((full_w, ones), dim=1)
        logger.info(
            f"HY4_R16 {label} launch {launch}: rows with the reference's picks {same}/{len(live)} (worst {below:.1e} "
            f"below the cut); {len(union)} slots"
        )
        if dead:
            assert out[dead].abs().max().item() == 0.0, f"{label}: a masked output row is not zero"
        if not union:
            assert int((out != 0).sum()) == 0, f"{label}: an empty union left a partial that is not zero"
            continue
        rounded = L.partial_golden(x, union, full_w, value(gate), value(up), value(down), n_plain=plain)
        check(f"{label} launch {launch} vs golden with BFP4-rounded weights", rounded, out, ROUNDED_PCC)
        for name, block in (("rows 0..7", slice(0, 8)), ("rows 8..15", slice(8, 16))):
            if rows == 16 and rounded[block].abs().max() > 0:
                check(f"{label} launch {launch} {name}", rounded[block], out[block], ROUNDED_PCC)
    if not MOCK and os.environ.get("HY4_TIMING_WORDS"):
        logger.info(f"HY4_R16 {label}: timing {op.read_timing()}")


def test_dump(device):
    """After a launch that did not end (the same job, no -x): what it left in L1 (tests/l1_dump.py)."""
    l1_dump.run_dump(device)

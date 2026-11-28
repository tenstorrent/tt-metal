# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Program P2 with X4 cut to the rows in use (AttnLayer(live=True); kernels/attn_live.hpp), run alone: the rungs and
the checks of test_p2.py (its Case2 and check_p2: the words at rest, the partials, ctx of every LIVE row against the
merge of the device partials of the chips that land on it, the post partial, F against the two-stage sum), per live
mask. A row that is not live keeps the test's selection (rows are read for it), so its attention core leaves a
partial that is not empty: nothing of it may reach a live row.

    HY4_MOCK=1 ... pytest <this file> -k mock
    TT_METAL_OPERATION_TIMEOUT_SECONDS=15 pytest <this file> -x -k "rung and solo_x4"     (one chip, no fabric)
    then "rung and pair_col", "rung and col8", "rung and galaxy"
    HY4_P2_LIVE_MASKS="all,four" picks the masks (default: every one of MASKS)

Also checked here: per chip and sender op the hand-overs the sender closed (one each), and on the one-chip rung
with virtual partners the bytes of the last column op as they were sent: the live rows' partials in row order.
test_equal: the 32-chip P2 with every row live against the same P2 built without ``live``: F equal in every bit.

With HY4_LINK2=1 | 2 in the environment the same rungs run the live form over the fabric's two links (the second
sender core with its own hand-over words and coordinator; at 2 the row op as two ops of the sent rows of 4 users
each): the second sender's hand-overs are checked as the first's, and on the one-chip rung (where its ops are own
copies into core VIRT) the last column op of each sender. test_equal's other form is then the P2 without ``live``
AND without the second link.
Lines start with HY4_SHAPE.
"""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.layer_attn import program as A
from models.experimental.hy4_preview.fused.layer_attn.tests.test_p1 import galaxy
from models.experimental.hy4_preview.fused.layer_attn.tests.test_p2 import RUNGS, Case2, check_p2, stage_times
from models.experimental.hy4_preview.fused.projections import layout as L

MASKS = {"all": 0xFF, "four": 0x0F, "sparse": 0xA5, "two": 0x03, "one": 0x10, "none": 0x00}
PICK = [m for m in os.environ.get("HY4_P2_LIVE_MASKS", ",".join(MASKS)).split(",") if m]
LIVE_RUNGS = ["solo", "solo_x4", "pair_col", "pair_row", "square", "col8", "row4", "galaxy"]


class LiveCase(Case2):
    """``true_mask``: the pass's live rows (what set_live gets, and whose rows check_p2 looks at); ``mask``: the rows
    whose partials travel (row 0 when no row is live): what the virtual partners land and what check_p2 counts the
    payloads by."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.set(self.mask)

    def set(self, mask):
        self.true_mask, self.mask = mask, mask or 1

    def live(self, user) -> bool:
        return bool((self.true_mask >> user) & 1)

    def prefill(self):
        super().prefill()
        self.a.set_live(self.true_mask)


def sent_rows(mask):
    rows = [u for u in range(L.ROWS) if (mask >> u) & 1]
    return rows or [0]


def check_live(case, label):
    """The senders' counts of closed hand-overs per op; the last column op's bytes on the virtual core."""
    a, failed = case.a, []
    words = a.read_words()
    sent = sent_rows(case.true_mask)
    half = L.ROWS // 2
    for core, table in ((A.SENDER, a.hand_overs), (A.SENDER2, a.hand_overs2)):
        sender = core[1] * a.grid[0] + core[0]
        for coord, asked in table.items():
            closed = [int(words[coord][sender][A.W_HAND + 4 * k + 3]) for k in range(len(asked))]
            if closed != asked:
                failed.append(f"chip {coord} sender {core}: closed {closed} hand-overs per op, asked {asked}")
            heads = [int(words[coord][sender][A.W_HAND + 4 * k]) for k in range(len(asked))]
            want = {0, (1 << 31) | (len(sent) * A.PART)}
            if a.p2_second(coord)[1]:  # (the row op of a sender core: the sent rows of its half, one at the least)
                want |= {(1 << 31) | (max(sum(1 for u in sent if u // half == h), 1) * A.PART) for h in range(2)}
            if any(h not in want for h in heads):
                failed.append(f"chip {coord} sender {core}: hand-over words {[hex(h) for h in heads]}, wanted {want}")
    if case.virtual is not None and case.virtual[0]:
        (coord,) = a.topo.chips
        image = a.read_arena(coord)
        v = a.read_p2(coord, image)
        tiles = A.PART // A.ROW_TILE
        # (the last column op of each sender core, where its own copy landed on core VIRT)
        for groups, offset in zip(a.col_groups[coord], (0, A.VIRT_COL2)):
            if not groups:
                continue
            g = groups[-1]
            landed = a.arena_bytes(image, A.VIRT, offset, A.GROUP_BYTES)
            same = True
            for k, u in enumerate(sent):
                part = L.from_row_tiles(A.bytes_bf16(landed[k * A.PART : (k + 1) * A.PART], (tiles, A.ROW_TILE // 2)))
                heads = slice(8 * g, 8 * g + 8)
                same &= torch.equal(part[:, 0], v["max"][u, heads]) and torch.equal(part[:, 1], v["sum"][u, heads])
                same &= torch.equal(part[:, L.TILE :], v["o"][u, heads])
            if not same:
                failed.append(f"the payload of the column op for group {g} is not the sent rows' partials in row order")
    logger.info(
        f"HY4_SHAPE {label}: rows sent {sent}; hand-overs closed as asked on {len(a.hand_overs)} chips"
        f"{f' and by the second sender of {len(a.hand_overs2)}' if a.hand_overs2 else ''}: "
        f"{not any('hand-overs' in f for f in failed)}; column ops by sender core on the first chip "
        f"{next(iter(a.col_groups.values()), None)}; failures {failed or 'none'}"
    )
    assert not failed, f"{label}: " + "; ".join(failed[:6])


def make(mesh_device, rung, mask, **kw):
    chips, stage = RUNGS[rung]
    if rung == "solo_x4":
        kw["virtual"] = (list(range(1, 8)), [1, 2, 3])
    case = LiveCase(mesh_device, chips=chips, live=True, mask=MASKS[mask], sink_args=True, fixed_order=True, **kw)
    assert case.a.live
    return case, stage


@galaxy
def test_mock(mesh_device):
    """The 32-chip P2 in the live form compiles (the coordinator and the merge cores with HY4A_LIVE, the sender with
    its hand-over words)."""
    case, stage = make(mesh_device, "galaxy", "four")
    case.prefill()
    case.a.run_p2(stage)
    logger.info(f"HY4_SHAPE p2 live: the 32-chip P2 built; hand-overs per op {sorted(set(map(tuple, case.a.hand_overs.values())))}")


@galaxy
@pytest.mark.parametrize("mask", PICK)
@pytest.mark.parametrize("rung", LIVE_RUNGS)
def test_rung(mesh_device, rung, mask):
    timing = bool(os.environ.get("HY4_ATTN_TIMING"))
    case, stage = make(mesh_device, rung, mask, timing=timing)
    a = case.a
    for step in ("", " step 2"):  # the second step: the same inputs through the same words, landings and stagings
        case.prefill()
        ttnn.synchronize_device(mesh_device)
        a.run_p2(stage)
        if A.is_mock():
            return
        ttnn.synchronize_device(mesh_device)
        label = f"p2 live {rung} mask {mask}{step}"
        check_live(case, label)
        check_p2(case, stage, label)
        if timing and stage == "all" and not step:
            stage_times(case, label)


@galaxy
def test_equal(mesh_device):
    """Every row live: F of the live form against F of the form without it, on the same inputs (one mesh, the two
    layers one after the other)."""
    out = {}
    for live in (False, True):
        chips, stage = RUNGS[os.environ.get("HY4_P2_LIVE_EQUAL", "galaxy")]
        cls = LiveCase if live else Case2
        kw = dict(live=True) if live else dict(live=False, link2=0)
        case = cls(mesh_device, chips=chips, sink_args=True, fixed_order=True, **kw)
        case.prefill()
        ttnn.synchronize_device(mesh_device)
        case.a.run_p2(stage)
        if not A.is_mock():
            ttnn.synchronize_device(mesh_device)
            check_p2(case, stage, f"p2 {'live form' if live else 'as it was'}")
            out[live] = case.a.read_root()["f"]
        ttnn.deallocate(case.kv)
        ttnn.deallocate(case.sel)
        case.a.release()
    if A.is_mock():
        return
    wrong = int((out[True] != out[False]).sum())
    logger.info(f"HY4_SHAPE p2 live against the form without it, every row live: F differs in {wrong} of {out[True].numel()}")
    assert wrong == 0


LIVE = {"8": 0xFF, "6": 0x3F, "4": 0x0F, "3": 0x07, "2": 0x03, "1": 0x01}


@galaxy
def test_latency(mesh_device):
    """P2 ALONE as a trace on 32 chips (test_p2.py test_latency16's method: AttnLayer(p2_alone=True), 8 launches a
    trace, 2,048 picks of every live row spread over the chips, none for a row that is not live), by the rows in
    use: the P2 as it is and the live form, in one job; without stamps, then (HY4_P2_LIVE_STAMPS=1) with them."""
    from models.experimental.hy4_preview.fused.common import tracing
    from models.experimental.hy4_preview.fused.layer_attn.tests.test_p2 import spread_selection

    out = {}
    stamps = (False, True) if os.environ.get("HY4_P2_LIVE_STAMPS") == "1" else (False,)
    for live_form in (False, True):
        for timing in stamps:
            cls = LiveCase if live_form else Case2
            kw = dict(live=True) if live_form else {}
            case = cls(
                mesh_device, counts=[64] * L.ROWS, timing=timing, keep_out=False, sink_args=True, fixed_order=True,
                p2_alone=True, **kw,
            )  # fmt: skip
            a = case.a
            for name, mask in LIVE.items():
                lo, hi, mean = spread_selection(case, mask)
                if live_form:
                    case.set(mask)
                case.prefill()
                ttnn.synchronize_device(mesh_device)
                a.run_p2()
                if A.is_mock():
                    continue
                ttnn.synchronize_device(mesh_device)
                status = a.status()
                assert not status, f"live form {live_form}, {name} rows: words not at rest after a launch: {status}"
                r = tracing.traced_ms(mesh_device, a.run_p2, calls=8)
                out[(live_form, name, timing)] = r["replay_ms"] * 1e3
                status = a.status()
                assert not status, f"live form {live_form}, {name} rows: words not at rest after the traces: {status}"
                logger.info(
                    f"HY4_SHAPE p2 latency, {'X4 by the rows in use' if live_form else 'as it is'}, {name} row(s) in "
                    f"use, timing={timing}: {r['replay_ms'] * 1e3:.1f} us a launch (rounds "
                    f"{[round(v * 1e3, 1) for v in r['rounds_ms']]}); selected rows a chip and live row {lo} to {hi}"
                )
                if timing:
                    stage_times(case, f"p2 live latency, live form {live_form}, {name} rows")
            ttnn.deallocate(case.kv)
            ttnn.deallocate(case.sel)
            a.release()
    if out:
        logger.info(
            "HY4_SHAPE p2 latency SUMMARY (us a launch, no stamps), rows in use: as it is / X4 by the rows in use: "
            + "; ".join(
                f"{name}: {out[(False, name, False)]:.1f} / {out[(True, name, False)]:.1f}" for name in LIVE
            )
        )

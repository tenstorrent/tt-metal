# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The draft's ids by the LAYOUT of a pass: one text, its drafts at every position made in one-row passes (the
reference of this test), and the same text again as verify blocks in other layouts, the drafts of every row of
every pass compared with the reference's at the same position. A row's draft is a function of its conversation
alone, so every layout must give the reference's ids, at every depth (the fill's and the two steps').

One model (fused/mtp SpecDecodeModel with the draft form on the device: fill + 2 steps, range form, chain "rows"),
DecodeModel alone, through ``decode_blocks`` (the serving loop's call). The text: HY4_DL_PROMPT tokens of a recording
forced, then HY4_DL_GEN tokens the model chooses in the reference run (one row, free running: the device's own ids
and positions); the layouts replay it: prompt rows forced (the fill takes the next token from the host), rows
behind the prompt run the text's tokens as drafts that are all right ("oracle": a block of w rows advances w a pass
on the device, no page is written) or right on the first m only, m changing from pass to pass ("mixed": the host
writes the pages, rejected rows stay in the store and are rewritten).

  ref        1 row (row 0), 7 idle
  1x4        one block of 4 on rows 0..3, rows 4..7 idle        (4 of 8 rows live: the serving loop's lone conversation)
  1x4hi      one block of 4 on rows 4..7, rows 0..3 idle
  1x4sc      one block of 4 on rows 1, 3, 4, 6
  1x3, 1x2   one block of 3 / 2 rows on rows 0.., the rest idle
  2x4        two blocks of 4 (the text on two slots)
  4x2        four blocks of 2
  8x1        8 rows of one row each (the text on 8 slots)
  1x4mixed, 2x4mixed   the mixed walk
Reported per layout: the model's own tokens against the reference's, and by depth (drafts equal, drafts compared),
split by the row's place in its block and by whether the pass took its positions from the chips' own pages; the
first rows that differ. Asserted: every draft equal (HY4_DL_ASSERT=0: reported only).

    HY4_MOCK=1 ... pytest <this file>      (builds, compiles a pass of each kind)
    HY4_DL_LAYERS (6) HY4_DL_SPLIT (tp8g4) HY4_DL_REC (C) HY4_DL_PROMPT (64) HY4_DL_GEN (96) HY4_DL_LAYOUTS (all)
    HY4_DL_SHARDED (0) HY4_DL_ORDER (present)
Lines start with HY4_DL.
"""

import os
import time
from typing import NamedTuple

import pytest
import torch
from loguru import logger

from models.experimental.hy4_preview.fused.model.decode_model import ring_worker_l1
from models.experimental.hy4_preview.fused.model.program import DEFAULT_WORKER_L1, ROWS, is_mock, worker_l1_size
from models.experimental.hy4_preview.fused.mtp.spec_model import HIDDEN, SpecDecodeModel
from models.experimental.hy4_preview.tt import prefill_bridge as pb

LAYERS = int(os.environ.get("HY4_DL_LAYERS", "6"))
SPLIT = os.environ.get("HY4_DL_SPLIT", "tp8g4")
NAME = os.environ.get("HY4_DL_REC", "C")
PROMPT = int(os.environ.get("HY4_DL_PROMPT", "64"))
GEN = int(os.environ.get("HY4_DL_GEN", "96"))
SHARDED = os.environ.get("HY4_DL_SHARDED", "0") == "1"
ORDER = os.environ.get("HY4_DL_ORDER", "present")
ASSERT = os.environ.get("HY4_DL_ASSERT", "1") == "1"
REC = os.environ.get("HY4_MTP_REC", "/mnt/data/zni/hy4/kernel/goal50/mtp/rec")
WEIGHTS = os.environ.get("HY4_MTP_TABLE_DIR", "/mnt/data/zni/hy4/kernel/weights/mtp")
ALL = "1x4,1x4hi,1x4sc,1x3,1x2,2x4,4x2,8x1,1x4mixed,2x4mixed"
LAYOUTS = [v for v in os.environ.get("HY4_DL_LAYOUTS", ALL).split(",") if v]
GROUPS = {  # the blocks' rows, one tuple a conversation (each on a slot of its own)
    "1x4": [(0, 1, 2, 3)],
    "1x4hi": [(4, 5, 6, 7)],
    "1x4sc": [(1, 3, 4, 6)],
    "1x3": [(0, 1, 2)],
    "1x2": [(0, 1)],
    "2x4": [(0, 1, 2, 3), (4, 5, 6, 7)],
    "4x2": [(0, 1), (2, 3), (4, 5), (6, 7)],
    "8x1": [(r,) for r in range(8)],
    "1x4mixed": [(0, 1, 2, 3)],
    "2x4mixed": [(0, 1, 2, 3), (4, 5, 6, 7)],
}
# HY4_DL_RING: bytes the kernel config ring is longer than the device's default (default: the draft form's 16,256;
# 16384 with HY4_MLP_ROLE_BUFFERS=1 is the serving life's configuration of 2026-11-26 23:26)
RING = os.environ.get("HY4_DL_RING", "")
WORKER_L1 = worker_l1_size(int(RING)) if RING else ring_worker_l1(draft=True)
galaxy = pytest.mark.parametrize(
    "device_params, mesh_device",
    [(dict(pb.device_params(), trace_region_size=64 << 20, worker_l1_size=WORKER_L1), (8, 4))],
    indirect=True,
    ids=["8x4"],
)


class Block(NamedTuple):
    rows: tuple
    token: int
    position: int
    drafts: tuple = ()
    want: int = 0
    start: int = 0
    forced: tuple = ()


def a_pass(model, blocks, dm=None):
    """decode_blocks, then every live row's (the model's own token, its drafts: the fill's and the steps'). dm: the
    DecodeModel behind ``model`` (a PrefillDecodeModel's ``dm``; default: ``model`` is one)."""
    model.decode_blocks(blocks)
    dm = model if dm is None else dm
    ids, d1, steps = list(dm._last), dm.read_drafts(), dm.read_draft_steps()
    out = {}
    for b in blocks:
        for r in b.rows:
            out[r] = (int(ids[r]), (int(d1[r]),) + tuple(int(s[r]) for s in steps if s[r] is not None))
    return out


def replay(model, text, groups, mixed, prompt, first=0, start=0, dm=None, between=None):
    """The text on every group of rows from position ``first`` (0; a conversation whose rows below it are in its
    frames: from there, the MTP layer's entries from ``start`` on). -> {group: {position: (own token, drafts, row's
    place in its block, the pass took its positions from the chips' pages)}}; rows above a mixed pass's accepted
    ones are left out. between(passes) -> bool: called before every pass (a test puts other work between passes;
    True: it did)."""
    at, got, wrong = [first] * len(groups), [dict() for _ in groups], 1
    vocab = (model if dm is None else dm).vocab
    held = None  # the positions the chips' pages hold for the next pass, as the model advanced them
    passes = 0
    while any(p < len(text) - 1 for p in at):
        blocks, keep = [], []
        for g, rows in enumerate(groups):
            p = at[g]
            w = min(len(rows), len(text) - 1 - p)
            if w <= 0:
                continue
            m = w - 1  # drafts that are right
            if mixed and p >= prompt:
                m, wrong = (wrong * 5 + 3) % 4, wrong + 1
                m = min(m, w - 1)
            drafts = [text[p + j] for j in range(1, w)]
            for j in range(m + 1, w):
                drafts[j - 1] = (drafts[j - 1] + 1 + j) % vocab  # (a wrong draft: another token)
            # (prompt rows: the token behind the row is the text's, not the model's)
            forced = tuple(text[p + j + 1] if p + j < prompt - 1 else None for j in range(w))
            blocks.append(Block(tuple(rows[:w]), text[p], p, tuple(drafts), model.max_block - 1, start, forced))
            keep.append((g, p, w, m))
        want = {r: b.position + j for b in blocks for j, r in enumerate(b.rows)}
        free = held is not None and all(held.get(r) == q for r, q in want.items()) and set(held) == set(want)
        if between is not None and between(passes):
            free = False  # (other work ran on the device since the pass before)
        out = a_pass(model, blocks, dm)
        passes += 1
        held = {}
        for (g, p, w, m), b in zip(keep, blocks):
            for j, r in enumerate(b.rows):
                if j <= m:
                    got[g][p + j] = (*out[r], j, free)
                held[r] = p + j + w  # (the rows of a block advance by its width on the device)
            at[g] = p + m + 1
    return got, passes


def against(got, ref, text, prompt):
    """A replay's rows against the reference's: ([own tokens equal, compared], by depth [(equal, compared)], the
    cells (depth, the row's place in its block, whose pages, prompt | text) that are not all equal, the first rows
    that differ)."""
    tokens, depth, differ = [0, 0], {}, []
    for g, rows in enumerate(got):
        for q, (own, drafts, j, free) in sorted(rows.items()):
            if q >= prompt - 1 and q + 1 < len(text):
                tokens[0] += int(own == text[q + 1])
                tokens[1] += 1
            for d in range(min(len(drafts), len(ref[q][1]))):
                key = (d + 1, j, "chips' pages" if free else "host's pages", "prompt" if q < prompt - 1 else "text")
                e = depth.setdefault(key, [0, 0])
                e[0] += int(drafts[d] == ref[q][1][d])
                e[1] += 1
                if drafts[d] != ref[q][1][d] and len(differ) < 12:
                    differ.append((g, q, j, d + 1, "free" if free else "written", drafts, ref[q][1]))
    by_depth = [
        (sum(v[0] for k, v in depth.items() if k[0] == d), sum(v[1] for k, v in depth.items() if k[0] == d))
        for d in (1, 2, 3)
    ]
    unequal = {k: tuple(v) for k, v in sorted(depth.items()) if v[0] != v[1]}
    return tokens, by_depth, unequal, differ


@galaxy
@pytest.mark.timeout(0)
def test_draft_layouts(mesh_device):
    from models.experimental.hy4_preview.fused.mtp import block_input as BI
    from models.experimental.hy4_preview.fused.projections import prepare as PP

    label = (
        f"[{LAYERS} layers + the MTP layer, {SPLIT}, recording {NAME}: {PROMPT} forced + {GEN} chosen, fill + 2 steps, range "
        f"form, chain rows{', tables sharded' if SHARDED else ''}{', shared order' if ORDER != 'present' else ''}, ring + "
        f"{DEFAULT_WORKER_L1 - WORKER_L1} B{', per-role buffers' if os.environ.get('HY4_MLP_ROLE_BUFFERS') == '1' else ''}]"
    )
    seq = torch.load(f"{REC}/{NAME}/seq0_greedy.pt", weights_only=False)
    ids = [int(v) for v in seq["input_ids"][:PROMPT]]
    model = SpecDecodeModel(
        mesh_device,
        layers=LAYERS,
        max_positions=8192,
        trace=True,
        keep_logits=False,
        mlp_split=SPLIT,
        feed=True,
        check_every=0,
        expert_order=ORDER,
        shard_tables=SHARDED,
    )
    parts = BI.Parts()
    if is_mock():
        table = torch.zeros(model.vocab, HIDDEN, dtype=torch.bfloat16)
    else:
        table = BI.token_table(parts, PP.checkpoint_tensors(["model.embed_tokens.weight"])[0], WEIGHTS)
    model.set_draft_input(BI.DeviceBlockInput(model, parts, table), steps=2, ranges=True, chain="rows")
    model.set_draft_starts([0] * ROWS)
    bind = lambda groups: model.set_tables(
        [next((model.identity_frames(g) for g, rows in enumerate(groups) if r in rows), None) for r in range(ROWS)]
    )
    if is_mock():
        text = ids[:12] + [0] * 12
        for name in ("1x4", "2x4mixed", "8x1"):
            bind(GROUPS[name])
            replay(model, text, GROUPS[name], name.endswith("mixed"), 12)
        logger.info(f"HY4_DL {label}: built and compiled on the mock (forced, oracle and mixed block passes)")
        return
    # the reference: one row, the prompt forced, then the model's own tokens (free running)
    t0 = time.perf_counter()
    bind([(0,)])
    ref, token = {}, ids[0]
    for q in range(PROMPT + GEN - 1):
        forced = (ids[q + 1],) if q < PROMPT - 1 else ()
        out = a_pass(model, [Block((0,), token, q, (), model.max_block - 1, 0, forced)])[0]
        ref[q] = out
        token = ids[q + 1] if q < PROMPT - 1 else out[0]
        if q >= PROMPT - 1:
            ids.append(out[0])
    text = ids  # PROMPT + GEN tokens: positions 0 .. PROMPT + GEN - 1; text[q + 1] follows position q
    status = model.status()
    logger.info(
        f"HY4_DL {label} ref: {len(ref)} one-row passes in {time.perf_counter() - t0:.0f} s; drafts of the fill equal to the "
        f"token two behind (right drafts) at {sum(ref[q][1][0] == text[q + 2] for q in ref if q + 2 < len(text))} of "
        f"{sum(q + 2 < len(text) for q in ref)} positions; status {status or 'at rest'}"
    )
    assert not status, status
    bad = {}
    for name in LAYOUTS:
        groups, mixed = GROUPS[name], name.endswith("mixed")
        bind(groups)
        t0 = time.perf_counter()
        got, passes = replay(model, text, groups, mixed, PROMPT)
        status = model.status()
        tokens, by_depth, unequal, differ = against(got, ref, text, PROMPT)
        logger.info(
            f"HY4_DL {label} {name} (rows {groups}{', mixed' if mixed else ''}): {passes} passes in "
            f"{time.perf_counter() - t0:.0f} s; the model's own tokens = the text's at {tokens[0]} of {tokens[1]} rows behind the "
            f"prompt; drafts equal to the reference's by depth 1 / 2 / 3 (equal, compared): {by_depth}; the cells that are not "
            f"all equal (depth, the row's place in its block, whose pages, where): {unequal or 'none'}; first rows that "
            f"differ (group, position, place, depth, pages, here, the reference): {differ or 'none'}; status {status or 'at rest'}"
        )
        assert not status, status
        if unequal or tokens[0] != tokens[1]:
            bad[name] = (by_depth, tokens)
    assert not ASSERT or not bad, f"layouts whose drafts are not the reference's: {bad}"

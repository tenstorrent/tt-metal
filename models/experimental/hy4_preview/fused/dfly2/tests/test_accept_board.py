# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""WP9's board part on the Hy4 backbone, decode-only (hy4_specs/hy4_backbone_decode_spec.md section 8, B9; ruling D7:
a FIRST READING, the history rows the decode model's own appends, not the prefill stack's): acceptance of the
drafter on the device by draft position, prompt by prompt, against the plain greedy text of the same model.

    mock (the model built, every program of the passes compiled on short prompts; nothing runs or is compared):
        HY4_FAMILY=hy4 HY4_MOCK=1 pytest <this file>
    board (the lead's; NOT run without HY4_DFLY2_BOARD=1):
        HY4_FAMILY=hy4 HY4_DFLY2_BOARD=1 [HY4_DF9_LAYERS=78] [HY4_DF9_SETS=S1,S2,S3] pytest <this file>
    Both need HY4_DFLY_SHARD, HY4_DFLY2_WEIGHTS (the drafter's conversion, tables included), HY4_HF_MODEL (tencent/Hy4)
    and its expert streams (HY4_MOE_STREAMS): HY4_FAMILY=hy4 sets them.

  test_accept   the bench form of test_correction_board.py (build: DecodeModel(dfly=True, walk=True,
        drafter=Drafter()), the drafter's state, D-in and the correction attached, untraced, its device passes queued
        ahead without a trace, the drafts the device's), max_positions 8,192 (16,384 with S4), built once. Per prompt
        of N tokens (8.2):
          1. the plain greedy text: positions 0 .. N - 2 by prompt-forced blocks of 7 rows (host-written, never queued
             ahead: test_dfly_board.py test_block_of_forced_rows), then the last prompt token and the text one row a
             pass (G = T + 6 tokens: no drafted block of a walk is cut by the text's end); the last pass's logits
             kept (the poison's proof);
          2. for each width 7, then 6: row 0 rewound to N - 1 (reset_row), positions N - 1 .. N - 2 + G overwritten by
             prompt-forced blocks of one fixed wrong token (a missed append of the walk then reads a wrong row, not the
             greedy one step 1 left); the poison's proof: the text's last pass again (its token at N - 2 + G, one
             row) must NOT give the kept logits bit for bit (the rows below it are the poison's now), then that
             position poisoned again; rewound to N - 1; then verify blocks from N - 1 (the first block the last
             prompt token alone, every later block drafted from the row of the pass before) until at least T tokens
             are committed. Recorded per drafted block: width, accepted a, position, the drafts (the fed page's
             DRAFT rows) and the verify's ids; per run the walk driver's counters, the drop counter, the status, the
             drafter state's halves;
          3. no probes;
          4. the feed's control (HY4_DF9_CONTROL: the first prompt; "all"; "0" none), behind the walks: positions
             0 .. M - 1 (M = min(N - 1, HY4_DF9_CONTROL_POSITIONS 63)) one row a pass on slot 1's frames, then
             position M on slot 1 and on slot 0 (prompt-forced): the two passes' logits bit-equal (spec 8.2: the
             feed bit-equal to one token a pass, B6; this form has the section, D-in and the correction);
          5. S1: the plain greedy text against the P31 decode golden of the job's depth (input_ids[31:63]): the equal
             prefix reported, a first token that differs fails (the device is BF16; not on the mock).
        Metrics (8.3) per prompt, per set and over all prompts, at widths 7 and 6: tau, acceptance by draft position
        (reference/dfly2.py SpecResult.by_depth), E(2, 4, 6, 7), tokens a second a user from the pass-time table (i)
        (fused/dfly2/accept.py PASS_MS_PREVIEW_SERVING) against no drafts at 1 x 1 and 8 x 1.
        Asserted (8.5.1): on every prompt and width the committed tokens are the plain greedy text, walk mismatches 0,
        fallbacks 0 (unless the prompt and width are listed in HY4_DF9_FALLBACKS), drop counter 0, status and the
        drafter state's halves at rest. On the board also that the run measured what it says: at least one drafted
        block, every drafted block not cut a device pass queued ahead at the walk's width, host passes 1 + the
        fallbacks, device passes the rest, no host write of a DRAFT page (host_draft, ahead_writes 0), the DRAFT rows
        the blocks' drafts, a text of at least DIVERSITY_FLOOR distinct tokens (T >= 128); the poison's proof, the
        feed's control and S1's reference as in 2, 4, 5. 8.5.4 is a logged alarm, not asserted. A prompt whose source
        is not as 8.1 says fails the job before the mesh opens (the sources are read by a fixture ahead of the
        mesh's); HY4_DF9_ALLOW_SKIPS=1 runs the rest and records the skipped ones.
        The record: JSON in HY4_DF9_OUT (default generated/hy4_preview/logs/wp9, the logs' wp9 directory),
        <HY4_DF9_JOB>.json, rewritten behind every prompt.

    HY4_DF9_LAYERS (6) HY4_DF9_SETS (S1; any of S1,S2,S3,S4) HY4_DF9_TOKENS (T of every prompt; default 8.1's)
    HY4_DF9_HEAD (bf16) HY4_DF9_SPLIT (tp8g4) HY4_DF9_FALLBACKS ("<set>/<name>@<width>,..") HY4_DF9_ALLOW_SKIPS (0)
    HY4_DF9_CONTROL (first) HY4_DF9_CONTROL_POSITIONS (63) HY4_DF9_OUT HY4_DF9_JOB;
    the sources: HY4_DF9_GOLDEN_DIR HY4_DF9_MTP_DIR HY4_DF9_BODIES HY4_DF9_HEAPQ (accept.py)
    The mock cuts every prompt to HY4_DF9_MOCK_PROMPT (16) tokens and T to HY4_DF9_MOCK_TOKENS (8).
Lines start with HY4_DF9.
"""

import os
import time

import pytest
import torch
from loguru import logger

from models.experimental.hy4_preview.fused.dfly2 import accept as A
from models.experimental.hy4_preview.fused.dfly2 import correction as CO
from models.experimental.hy4_preview.fused.dfly2 import section as SE
from models.experimental.hy4_preview.fused.dfly2.tests import test_correction_board as TC
from models.experimental.hy4_preview.fused.model import walk as W
from models.experimental.hy4_preview.fused.model.program import ROWS, is_mock

LAYERS = int(os.environ.get("HY4_DF9_LAYERS", "6"))
SPLIT = os.environ.get("HY4_DF9_SPLIT", "tp8g4")
SETS = [s.strip() for s in os.environ.get("HY4_DF9_SETS", "S1").split(",") if s.strip()]
TOKENS = int(os.environ["HY4_DF9_TOKENS"]) if os.environ.get("HY4_DF9_TOKENS") else None
HEAD = os.environ.get("HY4_DF9_HEAD", "bf16")
FALLBACKS = {s.strip() for s in os.environ.get("HY4_DF9_FALLBACKS", "").split(",") if s.strip()}
ALLOW_SKIPS = os.environ.get("HY4_DF9_ALLOW_SKIPS") == "1"
CONTROL = os.environ.get("HY4_DF9_CONTROL", "first")
CONTROL_POSITIONS = int(os.environ.get("HY4_DF9_CONTROL_POSITIONS", "63"))
DIVERSITY_FLOOR, DIVERSITY_FROM = 8, 128  # a text of T >= 128 tokens holds at least 8 distinct ones
OUT = os.environ.get("HY4_DF9_OUT", "generated/hy4_preview/logs/wp9")
JOB = os.environ.get("HY4_DF9_JOB") or f"df9_L{LAYERS}_{'-'.join(SETS)}_{time.strftime('%Y%m%d_%H%M%S')}"
MOCK_PROMPT = int(os.environ.get("HY4_DF9_MOCK_PROMPT", "16"))
MOCK_TOKENS = int(os.environ.get("HY4_DF9_MOCK_TOKENS", "8"))
MAX_WIDTH = max(A.WIDTHS)


class DBlock:
    """A block in the terms of DecodeModel.decode_blocks (a prompt-forced block) and of DflyWalkDriver (walk.py)."""

    def __init__(self, rows, token, position, want=0, last=-1, src=-1, forced=()):
        self.rows, self.token, self.position = tuple(rows), int(token), int(position)
        self.want, self.last, self.src, self.start = int(want), int(last), src, 0
        self.drafts, self.forced = (), tuple(int(v) for v in forced)


def build(mesh_device, monkeypatch, max_positions):
    """test_correction_board.build at this file's depth and max_positions: the bench form with the draft section, the
    drafter's state, D-in and the correction (steps: the widest block - 1); untraced, its device passes queued ahead
    without a trace; the drafts the device's. Returns (model, ds, corr)."""
    from models.experimental.hy4_preview.fused.dfly2.tests.test_d_in_board import attach
    from models.experimental.hy4_preview.fused.model.decode_model import DecodeModel

    monkeypatch.setenv("HY4_DM_PACK", "1")
    model = DecodeModel(
        mesh_device,
        layers=LAYERS,
        max_positions=max_positions,
        trace=False,
        mlp_split=SPLIT,
        tables=True,
        shard_tables=True,
        dfly=True,
        walk=True,
        keep_logits=True,
        drafter=SE.Drafter(),
    )
    ds, _, _, _ = attach(model, mesh_device)
    tables = None if is_mock() else TC.host_weights()[1]
    corr = CO.Correction(model, head=HEAD, record=False, keep_logits=True, tables=tables)
    model.drafter.attach_correction(corr, steps=MAX_WIDTH - 1)
    model.ahead_untraced = True
    model.wd.drafter = None  # (the drafts are the device's: no host write of the DRAFT page)
    return model, ds, corr


class Took:
    """The pass a decode_blocks_walk call used (the driver's ``_took``, as test_correction_board.py PassRecord): the
    verify's ids, the tokens every row ran (a DRAFT row's: the fed page, i.e. the device's draft), the host's mirror
    (positions, kinds) and whether the pass was host-written."""

    def __init__(self, wd):
        self.last, took = None, wd._took

        def recording(got, flight):
            ran = took(got, flight)
            self.last = {
                "ids": [int(v) for v in got.ids[0:ROWS]],
                "ran": [int(v) for v in ran],
                "positions": [int(p) for p in flight["fed"][1]],
                "kinds": [int(k) for k in flight["fed"][2]],
                "host": bool(flight["host"]),
            }
            return ran

        wd._took = recording


# ---------------------------------------------------------------------------------------------------------------
# the steps of 8.2
# ---------------------------------------------------------------------------------------------------------------
def forced(model, conv, plan, tokens_at) -> int:
    """Prompt-forced blocks of 7 rows on rows 0 .. 6 of one conversation, each a host-written pass
    (DecodeModel.decode_blocks; test_dfly_board.py test_block_of_forced_rows): plan [(position, rows)], tokens_at(p)
    the token at position p. Returns the passes."""
    model.set_tables([conv] * A.FEED_WIDTH + [None] * (ROWS - A.FEED_WIDTH))
    for p, rows in plan:
        block = DBlock(range(rows), tokens_at(p), p, forced=[tokens_at(p + j) for j in range(1, rows)])
        # (the result is walk.py forced_result's: rows - 1 accepted by construction, nothing to check; the feed is
        # checked by the poison's proof, the feed's control and S1's reference)
        model.decode_blocks([block])
    return len(plan)


def feed(model, conv, ids) -> int:
    """8.2 step 1, the prompt: positions 0 .. N - 2 by prompt-forced blocks."""
    return forced(model, conv, A.feed_plan(len(ids)), lambda p: ids[p])


def one_row(model, token, position) -> int:
    """One pass of one row (row 0, as bound by the tables) at ``position``: the model's id."""
    model.bind_row(0, position)
    return int(model.step([int(token)] + [None] * (ROWS - 1), [int(position)] + [0] * (ROWS - 1))[0])


def row0_logits(model):
    """Row 0's logits of the last pass (host fp32), None on the mock (nothing ran)."""
    return None if is_mock() else model.read_logits()[0].clone()


def greedy_from(model, conv, start, first, n) -> tuple:
    """8.2 step 1, the text (test_correction_board.py greedy from ``start``): ``first`` at ``start`` and the model's
    tokens behind it, one row a pass on row 0. Returns (the n tokens the passes chose (the token of position
    start + 1 ..), row 0's logits of the last pass: position start + n - 1, None on the mock)."""
    model.set_tables([conv] + [None] * (ROWS - 1))
    out, token = [], int(first)
    for k in range(n):
        token = one_row(model, token, start + k)
        out.append(token)
    return out, row0_logits(model)


def poison(model, conv, start, n_text, token, again, kept) -> tuple:
    """8.2 step 2: row 0 rewound to ``start`` (N - 1), positions start .. start + n_text - 1 overwritten by
    prompt-forced blocks of ``token`` (a wrong one), rewound to ``start`` again. The proof that the poison landed:
    the plain text's last pass again (``again``, the token it ran at ``end`` = start + n_text - 1, one row) reads the
    rows start .. end - 1; with the poison's rows there its logits are not ``kept`` (that pass's in step 1) bit for
    bit. (A poison none of whose appends landed leaves step 1's rows: the same logits. One that landed only in part
    is not seen.) The row of ``end`` is then poisoned again (one more pass of ``token``). Returns (passes, the proof:
    {position, bit_equal, max_abs_diff}, None on the mock)."""
    model.reset_row(0, keep=start)
    passes = forced(model, conv, A.poison_plan(start + 1, n_text), lambda p: token)
    end = start + n_text - 1
    model.set_tables([conv] + [None] * (ROWS - 1))  # (the tables of step 1's passes)
    one_row(model, again, end)
    got, proof = row0_logits(model), None
    if got is not None and kept is not None:
        proof = {
            "position": end,
            "bit_equal": bool(torch.equal(got, kept)),
            "max_abs_diff": float((got - kept).abs().max()),
        }
    one_row(model, token, end)
    model.reset_row(0, keep=start)
    return passes + 2, proof


def feed_control(model, conv, ids, positions) -> tuple:
    """8.2's claim on the feed, checked in this form (step 4 of the module docstring): positions 0 .. M - 1 of the
    prompt one row a pass on slot 1's frames, then position M (its prompt token) on slot 1 and on slot 0, whose
    positions 0 .. M - 1 the prompt-forced blocks wrote. Slot 0's row M is rewritten (the prompt's own token; the
    prompt is done with). Returns (passes, {positions, ids, bit_equal, max_abs_diff}; the logits' part None on the
    mock)."""
    M = min(len(ids) - 1, int(positions))
    assert M >= 1, (len(ids), positions)
    model.set_tables([model.identity_frames(1)] + [None] * (ROWS - 1))
    for p in range(M):
        one_row(model, ids[p], p)
    alone = one_row(model, ids[M], M)
    la = row0_logits(model)
    model.set_tables([conv] + [None] * (ROWS - 1))
    fed = one_row(model, ids[M], M)
    lb = row0_logits(model)
    out = {"positions": M, "ids": [fed, alone], "bit_equal": None, "max_abs_diff": None}
    if la is not None:
        out.update(bit_equal=bool(torch.equal(la, lb)), max_abs_diff=float((la - lb).abs().max()))
    return M + 2, out


def equal_prefix(text, reference) -> int:
    """The leading tokens of ``text`` equal to ``reference``'s."""
    n = 0
    for x, y in zip(text, reference):
        if int(x) != int(y):
            break
        n += 1
    return n


def positive(label, width, T, calls, c, blocks) -> list:
    """The board's positive checks of one walk (the module docstring): what it measured is what it says. Returns
    the failures."""
    bad = []
    full = [b for b in blocks if not b["cut"]]
    if not full:
        bad.append(f"{label}: no drafted block that was not cut")
    if c.get("host") != 1 + c.get("fallback", 0) or c.get("device") != calls - c.get("host", 0):
        bad.append(
            f"{label}: passes host {c.get('host')} device {c.get('device')} of {calls} calls (fallbacks "
            f"{c.get('fallback')}: host 1 + fallbacks, device the rest)"
        )
    if c.get("ahead_writes", 0) or c.get("host_draft", 0):
        bad.append(
            f"{label}: host writes of drafts: ahead_writes {c.get('ahead_writes')} host_draft " f"{c.get('host_draft')}"
        )
    rows = sum(b["width"] - 1 for b in blocks)
    if c.get("draft_rows") != rows:
        bad.append(f"{label}: the driver ran {c.get('draft_rows')} DRAFT rows, the blocks hold {rows}")
    odd = [(b["position"], b["width"], b["host"]) for b in full if b["host"] or b["width"] != width]
    if odd:
        bad.append(f"{label}: drafted blocks host-written or not {width} rows wide (position, width, host): {odd[:4]}")
    return bad


def walk_from(model, took, conv, start, first, n_text, width, stop_at):
    """8.2 step 2, the walk (test_correction_board.py walk_loop from ``start``): rows 0 .. width - 1 of the
    conversation by verify blocks, the first one the token at ``start`` alone (it leaves the draft state), every later
    one drafted from the row of the pass before, every device pass queued ahead, until ``stop_at`` tokens are
    committed. The request's last position is start + n_text - 1 (the text's end: no block before ``stop_at`` is cut
    by it). The pass queued ahead behind the last block is dropped. Returns (committed tokens, drafted blocks
    [{width, a, position, drafts, ids, host, cut}], calls)."""
    model.set_tables([conv] * width + [None] * (ROWS - width))
    model.drafter.steps = width - 1  # (the correction's steps: the block's DRAFT rows, as test_correction's WIDTH - 1)
    P, token, src, out, blocks, calls = start, int(first), -1, [], [], 0
    while len(out) < stop_at:
        rows = min(width if src >= 0 else 1, start + n_text - P)
        assert rows >= 1, (P, start, n_text)
        block = DBlock(range(rows), token, P, want=width - 1, last=start + n_text - 1, src=src)
        took.last = None
        ((a, tokens, _),) = model.decode_blocks_walk([block], ahead=True)
        t = took.last
        assert t is not None, "the driver took no pass"
        out += list(tokens)
        calls += 1
        if rows > 1:
            # (behind a fallback the driver ran the block cut to its first row: a = 0, no DRAFT row; recorded as cut)
            draft_rows = [r for r in block.rows[1:] if t["kinds"][r] == W.KIND_DRAFT]
            ran = 1 + len(draft_rows)
            blocks.append(
                {
                    "width": ran,
                    "a": int(a),
                    "position": P,
                    "drafts": [t["ran"][r] for r in draft_rows],
                    "ids": [t["ids"][r] for r in block.rows[:ran]],
                    "host": t["host"],
                    "cut": ran != rows,
                }
            )
        P, token, src = P + a + 1, tokens[-1], block.rows[0] + a
    if model.in_flight:
        model.drop_flight()
    return out, blocks, calls


def run_prompt(model, ds, took, conv, prompt, rec, failed, control) -> None:
    """8.2's steps for one prompt on the model as built (row 0's frames: slot 0), filling ``rec`` (in the job's
    record already: a prompt that raises leaves what it measured); every failed gate goes to ``failed``."""
    dr = model.drafter
    board = not is_mock()
    ids = list(prompt.ids)
    T = prompt.tokens
    if not board:
        ids, T = ids[:MOCK_PROMPT], min(T, MOCK_TOKENS)
    N, G = len(ids), A.text_length(T)
    start = N - 1
    rec.update(set=prompt.set, name=prompt.name, source=prompt.source, n_prompt=N, T=T, G=G, ids=ids, runs={})
    seconds, passes = {}, {}
    rec.update(passes=passes, seconds=seconds)
    t0 = time.perf_counter()
    dr.steps = MAX_WIDTH - 1
    passes["feed"] = feed(model, conv, ids)
    seconds["feed"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    text, kept = greedy_from(model, conv, start, ids[-1], G)
    passes["plain"], seconds["plain"] = G, time.perf_counter() - t0
    bad = A.poison_token([ids[-1]] + text, vocab=model.vocab)
    rec.update(text=text, poison_token=bad)
    distinct = len(set(text[:T]))
    if board and T >= DIVERSITY_FROM and distinct < DIVERSITY_FLOOR:
        failed.append(f"{prompt.label}: the plain greedy text holds {distinct} distinct tokens in {T}")
    # (S1: the golden's continuation at this depth; the mock's prompt is cut, its text is no continuation)
    ref = None
    if board and prompt.reference:
        n = equal_prefix(text, prompt.reference)
        ref = {"source": prompt.reference_source, "tokens": len(prompt.reference), "equal_prefix": n}
        logger.info(
            f"HY4_DF9 {prompt.label} reference: the plain greedy text equals {prompt.reference_source} on its first "
            f"{n} of {len(prompt.reference)} tokens"
        )
        if n == 0:
            failed.append(
                f"{prompt.label}: the plain greedy text's first token {text[0]} is not the golden's "
                f"{prompt.reference[0]} ({prompt.reference_source})"
            )
    elif board and prompt.name == "P31":
        logger.warning(f"HY4_DF9 {prompt.label} reference: none ({prompt.reference_source or 'not looked up'})")
    rec["reference"] = ref if ref else {"source": prompt.reference_source or None}
    for width in A.WIDTHS:
        label = f"{prompt.label}@{width}"
        t0 = time.perf_counter()
        dr.steps = MAX_WIDTH - 1
        passes[f"poison{width}"], proof = poison(model, conv, start, G, bad, text[G - 2], kept)
        seconds[f"poison{width}"] = time.perf_counter() - t0
        if proof is not None and proof["bit_equal"]:
            failed.append(
                f"{label}: the poison's proof: the text's last pass at {proof['position']} gives the plain "
                "text's logits bit for bit (the poison's rows did not land)"
            )
        t0 = time.perf_counter()
        before = model.walk_stats()
        out, blocks, calls = walk_from(model, took, conv, start, ids[-1], G, width, T)
        c = A.counter_delta(before, model.walk_stats())
        seconds[f"walk{width}"] = time.perf_counter() - t0
        passes[f"walk{width}"] = calls
        equal, diff = A.compare_text(out, text)
        if board:
            drops, status, halves = dr.drops(), model.status(), ds.keep.read_status()
        else:
            drops, status, halves = None, None, None
        full = [b for b in blocks if not b["cut"]]
        m = A.metrics([b["a"] for b in full], width)
        rec["runs"][str(width)] = {
            "committed": len(out),
            "equal": equal,
            "first_difference": diff,
            "poison_proof": proof,
            "blocks": blocks,
            "calls": calls,
            "counters": c,
            "drops": drops,
            "status": str(status)[:400] if status else "",
            "halves": str(halves)[:400] if halves else "",
            "metrics": m,
        }
        if not equal or len(out) < T:
            failed.append(
                f"{label}: {len(out)} tokens committed (T {T}), == plain greedy {equal}, first difference {diff}"
            )
        if c.get("mismatch", 0):
            failed.append(f"{label}: walk mismatches {c['mismatch']}")
        if c.get("fallback", 0) and label not in FALLBACKS:
            failed.append(f"{label}: fallbacks {c['fallback']} (not listed in HY4_DF9_FALLBACKS)")
        if board and (any(drops) or status or halves):
            failed.append(f"{label}: drop counter {drops}, status {str(status)[:200]}, halves {str(halves)[:200]}")
        if board:
            failed += positive(label, width, T, calls, c, blocks)
        said = "-" if proof is None else ("FAILED" if proof["bit_equal"] else f"max |diff| {proof['max_abs_diff']:.3g}")
        logger.info(
            f"HY4_DF9 {label}: {len(out)} tokens committed (T {T}) == plain greedy {equal}; "
            f"{A.fmt_metrics(m)}; cut blocks {len(blocks) - len(full)}; walk passes {calls} {c}; poison proof "
            f"{said}"
            f"; drop counter {'-' if drops is None else ('0' if not any(drops) else drops)}; status "
            f"{'-' if status is None else (str(status)[:200] or 'at rest')}; halves "
            f"{'-' if halves is None else (str(halves)[:200] or 'at rest')}"
        )
    common, same = A.same_anchor_drafts(rec["runs"]["7"]["blocks"], rec["runs"]["6"]["blocks"])
    rec["same_anchor_drafts"] = {"common": common, "equal": same}
    ctl = None
    if control:
        t0 = time.perf_counter()
        passes["control"], ctl = feed_control(model, conv, ids, CONTROL_POSITIONS)
        seconds["control"] = time.perf_counter() - t0
        rec["control"] = ctl
        if board and (not ctl["bit_equal"] or ctl["ids"][0] != ctl["ids"][1]):
            failed.append(
                f"{prompt.label}: the feed's control at position {ctl['positions']}: logits bit-equal "
                f"{ctl['bit_equal']} (max |diff| {ctl['max_abs_diff']}), ids (fed, alone) {ctl['ids']}"
            )
    logger.info(
        f"HY4_DF9 {prompt.label} passes: feed {passes['feed']} (prompt-forced, {N - 1} positions), plain {G}, poison "
        f"{passes['poison7']} + {passes['poison6']}, walk {passes['walk7']} (width 7) + {passes['walk6']} (width 6)"
        f"{'' if ctl is None else ', control ' + str(passes['control'])}; seconds "
        f"{', '.join(f'{k} {v:.1f}' for k, v in seconds.items())}; poison token {bad}; drafted blocks at the same "
        f"position in both walks {common}, their first 5 drafts equal on {same}; feed's control "
        f"{'-' if ctl is None else ctl}"
    )


def summary(prompts_runs, set_names) -> dict:
    """8.3 per set and over all prompts (the drafted blocks pooled), widths 7 and 6; the 8.5.4 alarms logged."""
    out = {}
    for key, recs in [(s, [r for r in prompts_runs if r["set"] == s]) for s in set_names] + [("all", prompts_runs)]:
        if not recs:
            continue
        out[key] = {}
        for width in A.WIDTHS:
            m = A.metrics(A.pooled(recs, width), width)
            out[key][str(width)] = m
            logger.info(f"HY4_DF9 {'set ' + key if key != 'all' else 'all prompts'} width {width}: {A.fmt_metrics(m)}")
            why = A.alarm(key, m)
            if why:
                logger.warning(f"HY4_DF9 ALARM (8.5.4, not a pass mark): {why}")
    return out


# ---------------------------------------------------------------------------------------------------------------
@pytest.fixture
def df9_sources():
    """The job's prompts, read BEFORE the mesh opens (the test asks for this fixture ahead of ``mesh_device``; S4
    tokenises every recorded body, about a minute): (checkpoint, prompts, skipped, seconds). A checkpoint that is not
    Hy4 skips on the mock and fails on the board; a prompt whose source is not as 8.1 says fails here, before the
    mesh opens, unless HY4_DF9_ALLOW_SKIPS=1."""
    from models.experimental.hy4_preview.checkpoint import checkpoint

    ck = checkpoint()
    if ck.family != "hy4":
        why = f"WP9 on the Hy4 backbone: the checkpoint is {ck.name} (HY4_FAMILY=hy4)"
        if is_mock():
            pytest.skip(why)
        pytest.fail(why, pytrace=False)
    t0 = time.perf_counter()
    prompts, skipped = A.Sources(ck.root).load(SETS, TOKENS, ck, layers=LAYERS)
    for p in prompts:
        logger.info(f"HY4_DF9 prompt {p.label}: {len(p.ids)} tokens, T {p.tokens}; {p.source}")
    for s in skipped:
        logger.warning(f"HY4_DF9 SKIPPED {s.label}: {s.reason}")
    if skipped and not ALLOW_SKIPS:
        pytest.fail(
            f"HY4_DF9 {len(skipped)} prompts of {SETS} not as 8.1 says (HY4_DF9_ALLOW_SKIPS=1 runs the rest): "
            f"{[(s.label, s.reason) for s in skipped]}",
            pytrace=False,
        )
    if not prompts:
        pytest.fail(f"HY4_DF9 no prompt of {SETS} could be read", pytrace=False)
    return ck, prompts, skipped, time.perf_counter() - t0


@TC.galaxy
@TC.board_or_mock
@TC.weights
@pytest.mark.timeout(0)
def test_accept(df9_sources, mesh_device, monkeypatch):
    ck, prompts, skipped, t_sources = df9_sources
    expected = A.expected_count(SETS)
    max_positions = 16384 if "S4" in SETS else 8192
    for p in prompts:
        assert len(p.ids) + A.text_length(p.tokens) <= max_positions, (p.label, len(p.ids), p.tokens, max_positions)
    t0 = time.perf_counter()
    model, ds, corr = build(mesh_device, monkeypatch, max_positions)
    t_build = time.perf_counter() - t0
    took = Took(model.wd)
    conv = model.identity_frames(0)
    label = f"[{LAYERS} layers, {model.drafter.n} draft layers, {HEAD} head, sets {','.join(SETS)}]"
    path = os.path.join(OUT, f"{JOB}.json")
    record = {
        "job": JOB,
        "reading": "decode-only, first reading (spec 8, ruling D7): history rows the decode model's own appends",
        "layers": LAYERS,
        "sets": SETS,
        "checkpoint": ck.stamp(),
        "head": HEAD,
        "mock": is_mock(),
        "max_positions": max_positions,
        "pass_ms_table_i": A.PASS_MS_PREVIEW_SERVING,
        "pass_ms_source": "hy4_specs/dfly2_device_spec.md 10.1 (preview backbone, serving form), spec 8.3 (i)",
        "expected_prompts": expected,
        "skipped": [{"set": s.set, "name": s.name, "reason": s.reason} for s in skipped],
        "seconds": {"sources": t_sources, "build": t_build},
        "prompts": [],
    }
    failed = []
    logger.info(
        f"HY4_DF9 {label}: {len(prompts)} of {expected} prompts, {len(skipped)} skipped; built in {t_build:.0f} s; "
        f"the record {path}"
    )
    try:
        for i, p in enumerate(prompts):
            rec = {}
            record["prompts"].append(rec)  # (filled in place: a prompt that raises leaves what it measured)
            control = CONTROL == "all" or (CONTROL == "first" and i == 0)
            run_prompt(model, ds, took, conv, p, rec, failed, control)
            A.write_record(path, record)
    except BaseException as e:
        record["error"] = repr(e)[:4000]
        failed.append(f"the job stopped in prompt {len(record['prompts'])}: {repr(e)[:300]}")
        raise
    finally:
        record["failed"] = failed
        try:
            record["summary"] = summary(record["prompts"], SETS)
        except Exception as e:  # (a summary of a partial record must not hide the error that stopped the job)
            record["summary_error"] = repr(e)[:1000]
        A.write_record(path, record)
        TC.close(model)
    logger.info(
        f"HY4_DF9 {label}: {len(record['prompts'])} of {expected} prompts measured"
        f"{' on the mock (nothing ran)' if is_mock() else ''}, skipped {[s.label for s in skipped] or 'none'}; gate "
        f"8.5.1 {'passed' if not failed else 'FAILED'}; the record {path}"
    )
    assert not failed, "; ".join(failed[:12])

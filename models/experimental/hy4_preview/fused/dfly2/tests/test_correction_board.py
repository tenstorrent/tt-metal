# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The correction on the device (fused/dfly2/correction.py; the WP7 row of hy4_specs/dfly2_device_spec.md): Z's RS-stat,
A and B, the S serial steps (the gathers of TG / TU with the prev wiring of form 5, the elementwise stage, D, c = z + D
m, the step head), the drafts written to the DRAFT page that the verify's IN (form 4) reads. The mechanical
configuration (the preview backbone, Hy4's drafter; the tables made of the preview's embedding). Every pass runs the
draft section with D-in, the correction and the drafter's state; the drafts are the device's (the driver's
``drafter`` hook is off).

    mock (the models built, every program of the passes compiled, L1 reported; nothing runs or is compared):
        HY4_MOCK=1 pytest <this file>
    board (the lead's; NOT run without HY4_DFLY2_BOARD=1):
        HY4_DFLY2_BOARD=1 [HY4_DF7_LAYERS=78] pytest <this file>
    Both need HY4_DFLY_SHARD (shard 245), HY4_DFLY2_WEIGHTS (the mechanical conversion, tables included),
    HY4_HF_MODEL (the preview), HY4_MOE_STREAMS (its expert streams).

  test_correction[bf16 | bfp8]   the bench form (DecodeModel(dfly=True, walk=True), untraced, its device passes queued
        ahead without a trace) on the draft ring, the step head's stream BF16 or BFP8. First the plain greedy text of
        one conversation (row 0, a pass a token, 3 x HY4_DF7_BLOCKS tokens); then the same conversation by verify
        blocks of up to HY4_DF7_WIDTH rows (7) until that text is committed or HY4_DF7_BLOCKS drafted blocks (200) ran
        (walk_loop: the request's last position the text's last, so the device idles the rows the loop cuts at its
        end), every pass probed (DecodeModel.walk_probe). Asserted:
          - the committed tokens are the plain greedy text, as far as committed (the verify is exact: E2 on one
            conversation; the plain text comes from the same model, so E1 is test_e1's);
          - L1: the correction allocated nothing (spec R6);
          - behind Z and B: the 8 RS scalars = rsqrt(mean(z^2) + 1e-5) of z as the hub took it (1e-5 relative); A
            and B against the host control on the device's z (fused/dfly2 control.py device_halves: the 32 BF16
            partials of the stored G_h' / U_h', r(z), BF16) with the row's own scalar, PCC >= 0.9999 every row;
          - every step s, every live row: m and x (= bf16(c r(c)), what the step head read) against the control on
            the device's z, A, B and prev (control.device_step; prev = walk.py dfly_prev of FED as D-in left it and
            the DRAFT page as step s - 1 left it), x PCC >= 0.999 (c), m PCC >= 0.999; the step's ids equal the
            control's except where the control's top-1 / top-2 gap is below twice the row's largest logit error
            (device logits against the control's; both of x, the norm's scale);
          - over the blocks: the DRAFT rows' final drafts (the slots) equal the control's on >= 99 % of slots, every
            difference explained as above (also reported: at a gap below ONE logit error, and the control's free
            running chain from the same z, A, B);
          - rows final after their step: row first + j of a block holds the same draft from step j on (the DRAFT page
            read behind every step head), and the verify's IN fed every DRAFT row the DRAFT page's final word (FED
            behind IN);
          - drop counter 0 on every chip, status at rest (the HEAD's canary covers the step head: they share its
            sync words), the hidden halves' units at rest.
  test_fallback        the ordered fault WP1 could not run on the board (HY4_WALK_FAULT=last:1 with the device's drafts:
        no host write in front of a device pass re-imposes the walk page any more): the first host-written pass
        leaves a wrong limit word on the device, the device pass behind it idles its rows, the driver finds the
        mismatch, drops the pass and runs the blocks again host-written (a drafted block on its first row, src
        NONE); asserted: faults 1, mismatch 1, fallback 1, the committed tokens the plain greedy text (30), drops 0,
        status at rest.
  test_e1              E1 with the correction attached: the model with the section, the state, D-in and the correction
        (the device's drafts) against the same bench form WITHOUT a drafter, built after it, its DRAFT page
        host-written with the drafts the device ran at the same positions; one conversation, HY4_DF7_E1_TOKENS (64)
        tokens by blocks of up to 7; asserted: the same passes and fed pages, the verify's logits of the live rows
        bit-equal pass by pass (read behind HEAD), the same committed tokens, no mismatch / fallback, drops 0, status at
        rest.
  test_timing          t_z (Z with its RS-stat, A, B) and t_step (one step, BF16 head and BFP8 head) as traces of their
        programs replayed 20 times; the section's own time beside them. HY4_DF7 t_z / t_step lines (spec 3.9: t_z ~0.15
        ms, t_step ~0.35 ms).
  test_serving         the serving form (PrefillDecodeModel, workbench + pool, the default ring) with D-in and the
        correction attached inside its build: on the mock its warm-up and every program compiled, L1 reported (spec
        R6: the correction adds 0 B); on the board 8 rows on 8 conversations, two plain passes, a prefill pass and
        two KV copies, then a host-written pass with DRAFT rows on a new layout: the verify's IN fed the DRAFT rows the
        DRAFT page's words, drops 0, status at rest (the committed tokens are reported, not compared: E1 is test_e1's).

    HY4_DF7_LAYERS (6) HY4_DF7_SPLIT (tp8g4) HY4_DF7_BLOCKS (200) HY4_DF7_WIDTH (7) HY4_DF7_PROMPT (16)
    HY4_DF7_E1_TOKENS (64)
Lines start with HY4_DF7.
"""

import gc
import os

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.dfly2 import control as C
from models.experimental.hy4_preview.fused.dfly2 import correction as CO
from models.experimental.hy4_preview.fused.dfly2 import section as SE
from models.experimental.hy4_preview.fused.dfly2 import state as S
from models.experimental.hy4_preview.fused.dfly2 import weights as WT
from models.experimental.hy4_preview.fused.dfly2.tests import l1_budget as LB
from models.experimental.hy4_preview.fused.model import walk as W
from models.experimental.hy4_preview.fused.model.program import ROWS, is_mock, worker_l1_size
from models.experimental.hy4_preview.tt import prefill_bridge as pb

MESH = (8, 4)
LAYERS = int(os.environ.get("HY4_DF7_LAYERS", "6"))
SPLIT = os.environ.get("HY4_DF7_SPLIT", "tp8g4")
BLOCKS = int(os.environ.get("HY4_DF7_BLOCKS", "200"))
WIDTH = int(os.environ.get("HY4_DF7_WIDTH", "7"))
PROMPT = int(os.environ.get("HY4_DF7_PROMPT", "16"))
E1_TOKENS = int(os.environ.get("HY4_DF7_E1_TOKENS", "64"))
BOARD = os.environ.get("HY4_DFLY2_BOARD") == "1"
TRACE_REGION = 64 << 20
MAX_POSITIONS = 8192
EPS = 1e-5
galaxy = pytest.mark.parametrize(
    "device_params, mesh_device",
    [(dict(pb.device_params(), trace_region_size=TRACE_REGION, worker_l1_size=S.worker_l1()), MESH)],
    indirect=True,
    ids=["8x4"],
)
board_or_mock = pytest.mark.skipif(not (is_mock() or BOARD), reason="mock (HY4_MOCK=1) or HY4_DFLY2_BOARD=1")
board_only = pytest.mark.skipif(is_mock() or not BOARD, reason="the board only, with HY4_DFLY2_BOARD=1")


def _have_weights():
    out = os.environ.get("HY4_DFLY2_WEIGHTS")
    if not (out and os.path.isfile(os.path.join(out, WT.STAMP_FILE)) and os.environ.get("HY4_DFLY_SHARD")):
        return False
    import json

    parts = json.loads(open(os.path.join(out, WT.STAMP_FILE)).read()).get("parts", ())
    return all(p in parts for p in ("halves", "tables"))


weights = pytest.mark.skipif(
    not _have_weights(), reason="HY4_DFLY2_WEIGHTS (a conversion with its halves and tables), HY4_DFLY_SHARD"
)


class DBlock:
    """A block in DflyWalkDriver's terms (fused/model walk.py)."""

    def __init__(self, rows, token, position, want=0, last=-1, src=-1, drafts=(), forced=()):
        self.rows, self.token, self.position = tuple(rows), int(token), int(position)
        self.want, self.last, self.src, self.start = int(want), int(last), src, 0
        self.drafts, self.forced = tuple(drafts), tuple(forced)


def tokens_of(n, seed):
    g = torch.Generator().manual_seed(seed)
    return [int(v) for v in torch.randint(100, 100_000, (n,), generator=g)]


# ---------------------------------------------------------------------------------------------------------------
# the model and the host control's weights
# ---------------------------------------------------------------------------------------------------------------
_HOST = {}


def host_weights(source=None):
    """(stored G_h', stored U_h', stored D) [out, in] in the values the device's streams hold (WP2's prepare_halves:
    BFP8 after folding), and the converted TG / TU tables (torch BF16) of this run's stamp. Read once."""
    if "halves" not in _HOST:
        source = source or WT.Source.from_shard()
        h = WT.Parts(source).halves()
        _HOST["halves"] = tuple(C.stored_right(h[k], "bfp8") for k in ("gate_hidden", "up_hidden", "down"))
        want = WT.run_stamp(source, mechanical=True)
        _HOST["tables"] = WT.load_tables(os.environ["HY4_DFLY2_WEIGHTS"], want, names=("gate", "up"))
    return _HOST["halves"], _HOST["tables"]


def head_matrix(fmt):
    """The LM head [vocab, hidden] fp32 in the values the step head reads (control.head_values), made once a format
    (fp32: 3 GB of host memory; the BFP8 values in slices of the hidden dim)."""
    key = f"head_{fmt}"
    if key not in _HOST:
        from models.experimental.hy4_preview.fused.projections import prepare as PP

        (w,) = PP.checkpoint_tensors(["lm_head.weight"])
        if fmt == "bf16":
            _HOST[key] = w.float()
        else:
            out = torch.empty(w.shape, dtype=torch.float32)
            for k in range(0, w.shape[1], 512):
                out[:, k : k + 512] = C.head_values(w[:, k : k + 512].float(), fmt)
            _HOST[key] = out
    return _HOST[key]


def build(mesh_device, monkeypatch, head="bf16", record=True):
    """The bench form with the draft section, the drafter's state, D-in and the correction (the steps: the width - 1);
    untraced, its device passes queued ahead without a trace. Returns (model, ds, corr, L1 a core: before the state,
    behind the state, behind D-in, behind the correction)."""
    from models.experimental.hy4_preview.fused.dfly2.tests.test_d_in_board import attach
    from models.experimental.hy4_preview.fused.model.decode_model import DecodeModel

    monkeypatch.setenv("HY4_DM_PACK", "1")
    model = DecodeModel(
        mesh_device,
        layers=LAYERS,
        max_positions=MAX_POSITIONS,
        trace=False,
        mlp_split=SPLIT,
        tables=True,
        shard_tables=True,
        dfly=True,
        walk=True,
        keep_logits=True,
        drafter=SE.Drafter(),
    )
    ds, _, _, l1 = attach(model, mesh_device)
    tables = None if is_mock() else host_weights()[1]
    corr = CO.Correction(model, head=head, record=record, keep_logits=True, tables=tables)
    model.drafter.attach_correction(corr, steps=WIDTH - 1)
    l1.append(model.st.l1_bytes())
    model.ahead_untraced = True
    model.wd.drafter = None  # (the drafts are the device's: no host write of the DRAFT page)
    return model, ds, corr, l1


def bare(mesh_device, monkeypatch):
    """The reference of E1: the same bench form WITHOUT a drafter (no draft layers, section, state, D-in or
    correction); untraced, its device passes queued ahead without a trace; the DRAFT page host-written (the driver's
    drafter hook)."""
    from models.experimental.hy4_preview.fused.model.decode_model import DecodeModel

    monkeypatch.setenv("HY4_DM_PACK", "1")
    model = DecodeModel(
        mesh_device,
        layers=LAYERS,
        max_positions=MAX_POSITIONS,
        trace=False,
        mlp_split=SPLIT,
        tables=True,
        shard_tables=True,
        dfly=True,
        walk=True,
        keep_logits=True,
    )
    assert model.drafter is None
    model.ahead_untraced = True
    return model


def close(model):
    if model.drafter is not None:
        model.drafter.release()
    model.close()  # (the mesh is the fixture's)
    gc.collect()


def greedy(model, first, n):
    """Plain greedy of one conversation on row 0 (one row a pass, host-written): [t_0 .. t_n] by position."""
    model.set_tables([model.identity_frames(0)] + [None] * 7)
    out = [int(first)]
    for p in range(n):
        model.bind_row(0, p)
        ids = model.step([out[-1]] + [None] * 7, [p] + [0] * 7)
        out.append(int(ids[0]))
    return out


def walk_loop(model, first, n, width=WIDTH, max_blocks=None, max_passes=None, stop_early=None):
    """One conversation on rows 0 .. width - 1 from position 0 by verify blocks (the first one row wide, then every
    block drafted from the row of the pass before: first + accepted), every device pass queued ahead, until n tokens
    are committed (positions 0 .. n - 1 fed), ``max_blocks`` drafted blocks or ``max_passes`` calls. The request's
    last position is n - 1 (the block's ``last``): the walk on the device and the host's mirror idle the rows past it,
    so a block the loop cuts to n - P rows at the end of the text is the block the device pass queued ahead ran (a
    larger ``last`` lets that pass run rows the loop no longer asks for: a mismatch and a fallback, walk.py _explain).
    stop_early (the mock): stop once that many tokens are committed. Returns (committed tokens, drafted blocks,
    calls); the pass queued ahead is dropped."""
    P, token, src, out, blocks, passes = 0, int(first), -1, [], 0, 0
    while len(out) < n and (max_blocks is None or blocks < max_blocks) and (max_passes is None or passes < max_passes):
        rows = min(width if src >= 0 else 1, n - P)
        block = DBlock(range(rows), token, P, want=width - 1, last=n - 1, src=src)
        ((a, tokens, _),) = model.decode_blocks_walk([block], ahead=True)
        out += list(tokens)
        # (behind a fallback the call returns the cut block's first row: a = 0, the next source its first row)
        P, token, src = P + a + 1, tokens[-1], block.rows[0] + a
        blocks += rows > 1
        passes += 1
        if stop_early is not None and len(out) >= stop_early:
            break
    if model.in_flight:
        model.drop_flight()
    return out, blocks, passes


class PassRecord:
    """Every pass a DflyWalkDriver takes (its ``_took``, as model/tests/test_dfly_board.py's recording): the host's
    mirror (tokens, positions, kinds, sources) and the fed page the device reported (DRAFT rows: the drafts it ran).
    ``drafts`` replays them: the driver's drafter hook of a model without a drafter, the drafts of the pass at the same
    positions (0 for a pass the record does not hold: the runs then differ and the comparison says so)."""

    def __init__(self, wd):
        self.passes, took = [], wd._took

        def recording(got, flight):
            fed = None if got.fed is None else [int(v) for v in got.fed[0:8]]
            self.passes.append((tuple(int(p) for p in flight["fed"][1]), list(flight["fed"][2]), fed))
            return took(got, flight)

        wd._took = recording

    def drafts(self):
        by = {pos: (kinds, fed) for pos, kinds, fed in self.passes}

        def drafter(tokens, positions, kinds, src):
            got = by.get(tuple(int(p) for p in positions))
            if got is None or got[1] is None:
                return [0] * ROWS
            return [got[1][r] if kinds[r] == W.KIND_DRAFT else 0 for r in range(ROWS)]

        return drafter


def pcc(a, b) -> float:
    from models.experimental.hy4_preview.tests.common import pcc as _pcc

    return float(_pcc(a.float(), b.float()))


class Probe:
    """DecodeModel.walk_probe: per pass (a record opens at D-in's gather) FED as D-in left it, z and the RS scalars
    behind Z, A / B and the DRAFT page as the steps find it behind B's RS-scale, behind every step head the DRAFT page,
    x, the logits and m, FED behind the verify's IN."""

    def __init__(self, model, ds, corr):
        self.model, self.ds, self.corr, self.passes = model, ds, corr, []

    def __call__(self, name):
        if is_mock():
            return
        m, corr = self.model, self.corr
        root = m.st.topo.chip(m.st.topo.root)
        if name == "d_in_gather":
            self.passes.append({"steps": [], "fed3": m.rpack.read_slot(1, chip=root, n=16)})
            return
        if not self.passes:
            return
        rec = self.passes[-1]
        if name == "z":
            rec["z"] = m.drafter.read_z()
        elif name == "b_scale":
            rec["A"], rec["B"] = corr.read_ab()
            rec["r"] = self.ds.keep.read_scalars()
            rec["drafts0"] = corr.read_drafts()
        elif name.startswith("head[s"):
            rec["steps"].append(
                {
                    "drafts": corr.read_drafts(),
                    "x": corr.read_x(),
                    "logits": corr.read_logits(),
                    "m": corr.read_m() if corr.m is not None else None,
                }
            )
        elif name == "in":
            rec["fed4"] = m.rpack.read_slot(1, chip=root, n=16)


def kinds_of(fed3):
    """(row -> its index in its block, or None for a TOKEN / idle row) from FED as D-in left it."""
    index, first = {}, None
    for r in range(ROWS):
        w = int(fed3[r])
        pos = int(fed3[8 + r])
        if pos >= W.IDLE_FROM:
            first = None
            continue
        if w & W.DRAFT:
            index[r] = None if first is None else r - first
        else:
            first = r
    return index


def check_pass(rec, fmt, vocab, stats, failed, label):
    """The asserted part of one probed pass with its steps (the module docstring)."""
    (gh, uh, dw), tables = host_weights()
    head = head_matrix(fmt)
    z = rec["z"]
    A, B, r = C.device_halves(z, gh, uh, EPS)
    rel = float(((rec["r"] - r).abs() / r).max())
    stats["r_rel"] = max(stats.get("r_rel", 0.0), rel)
    if rel > 1e-5:
        failed.append(f"{label}: the RS scalars of z {rec['r'].tolist()} against {r.tolist()} ({rel:.2e})")
    for name, dev, ctl in (("A", rec["A"], A), ("B", rec["B"], B)):
        p = min(pcc(dev[k], ctl[k]) for k in range(ROWS))
        stats[f"{name}_pcc"] = min(stats.get(f"{name}_pcc", 1.0), p)
        if p < 0.9999:
            failed.append(f"{label}: {name} against the control PCC {p:.7f}")
    index = kinds_of(rec["fed3"])
    live = [k for k in range(ROWS) if int(rec["fed3"][8 + k]) < W.IDLE_FROM]
    drafts = rec["drafts0"]
    free = list(drafts)
    for s, st in enumerate(rec["steps"]):
        prev = W.dfly_prev(rec["fed3"], drafts, vocab)[:ROWS]
        ids_t = torch.tensor(prev, dtype=torch.long)
        ctl = C.device_step(z, rec["A"], rec["B"], tables["gate"][ids_t].float(), tables["up"][ids_t].float(), dw, head)
        for k in live:
            px = pcc(st["x"][k], ctl["x"][k])
            stats["x_pcc"] = min(stats.get("x_pcc", 1.0), px)
            if px < 0.999:
                failed.append(f"{label} step {s} row {k}: x (c) against the control PCC {px:.6f}")
            if st["m"] is not None:
                pm = pcc(st["m"][k], ctl["m"][k])
                stats["m_pcc"] = min(stats.get("m_pcc", 1.0), pm)
                if pm < 0.999:
                    failed.append(f"{label} step {s} row {k}: m against the control PCC {pm:.6f}")
        got = [int(v) for v in st["drafts"]]
        bad2 = C.explained(
            [got[k] for k in live], [ctl["ids"][k] for k in live], st["logits"][live], ctl["logits"][live], 2.0
        )
        bad1 = C.explained(
            [got[k] for k in live], [ctl["ids"][k] for k in live], st["logits"][live], ctl["logits"][live], 1.0
        )
        stats["rows"] = stats.get("rows", 0) + len(live)
        stats["rows_equal"] = stats.get("rows_equal", 0) + sum(got[k] == ctl["ids"][k] for k in live)
        stats["beyond_1x"] = stats.get("beyond_1x", 0) + len(bad1)
        if bad2:
            failed.append(
                f"{label} step {s}: ids beyond twice the logit error (row, id, control, gap, err): {bad2[:3]}"
            )
        for k, j in index.items():  # (the slot: a DRAFT row's final draft is its id from step j on)
            if j is not None and j == s + 1:
                stats["slots"] = stats.get("slots", 0) + 1
                stats["slots_equal"] = stats.get("slots_equal", 0) + int(got[k] == ctl["ids"][k])
        # (the control's own chain from the same z, A, B: the free-running figure, reported)
        fprev = torch.tensor(W.dfly_prev(rec["fed3"], free, vocab)[:ROWS], dtype=torch.long)
        free = C.device_step(
            z, rec["A"], rec["B"], tables["gate"][fprev].float(), tables["up"][fprev].float(), dw, head
        )["ids"]
        drafts = got
    final = [int(v) for v in drafts]
    for k, j in index.items():
        if j is None:
            continue
        stats["free_slots"] = stats.get("free_slots", 0) + 1
        stats["free_equal"] = stats.get("free_equal", 0) + int(free[k] == final[k])
        seen = [int(st["drafts"][k]) for st in rec["steps"][j - 1 :]]
        if any(v != final[k] for v in seen):
            failed.append(f"{label}: row {k} (index {j}) changed after its step {j}: {seen}")
        if "fed4" in rec and int(rec["fed4"][k]) != final[k]:
            failed.append(f"{label}: the verify's IN fed row {k} {rec['fed4'][k]}, the DRAFT page holds {final[k]}")


# ---------------------------------------------------------------------------------------------------------------
@galaxy
@board_or_mock
@weights
@pytest.mark.timeout(0)
@pytest.mark.parametrize("head", list(CO.HEADS))
def test_correction(mesh_device, monkeypatch, head):
    model, ds, corr, l1 = build(mesh_device, monkeypatch, head=head)
    dr, wd = model.drafter, model.wd
    label = f"[{LAYERS} layers, {dr.n} draft layers, {head} head, blocks of up to {WIDTH}]"
    assert l1[3] == l1[2], f"the correction allocated {l1[3] - l1[2]} B of L1 a core (spec R6)"
    n_tokens = BLOCKS * 3 if not is_mock() else 4
    first = tokens_of(1, 3)[0]
    with LB.ProgramBuffers(tuple(mesh_device.shape)) as buffers:
        text = greedy(model, first, n_tokens if not is_mock() else 2)
        probe = Probe(model, ds, corr)
        model.walk_probe = probe
        model.set_tables([model.identity_frames(7)] * WIDTH + [None] * (ROWS - WIDTH))
        # (up to BLOCKS drafted blocks: with few drafts accepted the loop ends before n_tokens; the tokens are then
        # compared on what was committed)
        out, blocks, _ = walk_loop(
            model, first, n_tokens, max_blocks=None if is_mock() else BLOCKS, stop_early=2 if is_mock() else None
        )
    budget = LB.report(mesh_device, buffers, S.worker_l1())
    c = model.walk_stats()
    if is_mock():
        # (every host read the board path makes, once, for shapes: the mock executes reads of device buffers)
        shapes = [tuple(t.shape) for t in (*corr.read_ab(), corr.read_x(), corr.read_logits(), corr.read_m())]
        drafts = corr.read_drafts()
        logger.info(
            f"HY4_DF7 correction {label}: built and every program of the passes compiled on the mock ({buffers.count} "
            f"programs; A and B {len(corr.ab_programs())}, a step {len(corr.step_programs())}); L1 tensors a core "
            f"{l1[0]} B, with the state {l1[1]} B, with D-in {l1[2]} B, with the correction {l1[3]} B; the bench form "
            f"on the draft ring {budget}; host reads {shapes} drafts {drafts}; passes {c}"
        )
        close(model)
        assert budget["margin"] >= 0, budget
        return
    failed, stats = [], {}
    vocab = model.vocab
    for i, rec in enumerate(probe.passes):
        if "z" not in rec or len(rec["steps"]) != dr.steps:
            failed.append(f"pass {i}: probes {sorted(rec)} with {len(rec['steps'])} steps")
            continue
        check_pass(rec, head, vocab, stats, failed, f"pass {i}")
    same = bool(out) and len(out) <= n_tokens and out == text[1 : len(out) + 1]
    if not same:
        bad = [(k, x, y) for k, (x, y) in enumerate(zip(out, text[1:])) if x != y][:6]
        failed.append(f"the committed tokens ({len(out)} of up to {n_tokens}) are not plain greedy's: {bad}")
    slots = stats.get("slots", 0)
    frac = stats.get("slots_equal", 0) / max(slots, 1)
    if blocks < min(BLOCKS, 10) or frac < 0.99:
        failed.append(f"{blocks} drafted blocks; slots equal to the control's {frac:.4f} of {slots}")
    status, drops = model.status(), dr.drops()
    halves = ds.keep.read_status()
    logger.info(
        f"HY4_DF7 correction {label}: {len(out)} tokens committed (of up to {n_tokens}) == plain greedy {same}; "
        f"{blocks} drafted blocks, {len(probe.passes)} passes probed; RS scalars of z within {stats.get('r_rel', 0):.2e}; "
        f"A / B PCC min {stats.get('A_pcc', 0):.7f} / {stats.get('B_pcc', 0):.7f}; x (c) PCC min "
        f"{stats.get('x_pcc', 0):.6f}, m PCC min {stats.get('m_pcc', 0):.6f}; step rows equal "
        f"{stats.get('rows_equal', 0)} of {stats.get('rows', 0)} ({stats.get('beyond_1x', 0)} differ beyond 1 x the "
        f"logit error, 0 beyond 2 x asserted); slots equal {stats.get('slots_equal', 0)} of {slots} ({frac:.4f}); the "
        f"control free running {stats.get('free_equal', 0)} of {stats.get('free_slots', 0)}; passes {c}; L1 {l1}; "
        f"drop counter {drops}; status {str(status)[:200] or 'at rest'}; halves {halves or 'at rest'}"
    )
    if c["mismatch"] or c["fallback"]:
        failed.append(f"walk {c}")
    if any(drops) or status or halves:
        failed.append(f"drops {drops}, status {str(status)[:200]}, halves {str(halves)[:200]}")
    close(model)
    assert not failed, "; ".join(failed[:12])


# ---------------------------------------------------------------------------------------------------------------
@galaxy
@board_or_mock
@weights
@pytest.mark.timeout(0)
def test_fallback(mesh_device, monkeypatch):
    monkeypatch.setenv("HY4_WALK_FAULT", "last:1")
    model, ds, corr, l1 = build(mesh_device, monkeypatch, record=False)
    dr = model.drafter
    n = 30 if not is_mock() else 3
    first = tokens_of(1, 5)[0]
    text = greedy(model, first, n if not is_mock() else 2)
    model.set_tables([model.identity_frames(7)] * WIDTH + [None] * (ROWS - WIDTH))
    # (last = n - 1: the one mismatch is the fault's; test_correction_host.py test_board_loops shows it at every
    # acceptance level on the emulated device)
    out, _, _ = walk_loop(model, first, n, max_passes=4 * n, stop_early=1 if is_mock() else None)
    c = model.walk_stats()
    label = f"[{LAYERS} layers, HY4_WALK_FAULT=last:1, device drafts]"
    if is_mock():
        logger.info(f"HY4_DF7 fallback {label}: built and compiled on the mock; passes {c}")
        close(model)
        return
    status, drops = model.status(), dr.drops()
    same = len(out) == n and out == text[1 : n + 1]
    logger.info(
        f"HY4_DF7 fallback {label}: {len(out)} tokens committed == plain greedy {same}; passes {c}; drop counter "
        f"{drops}; status {str(status)[:200] or 'at rest'}"
    )
    close(model)
    assert same, [(k, x, y) for k, (x, y) in enumerate(zip(out, text[1:])) if x != y][:6]
    assert c["faults"] == 1 and c["mismatch"] == 1 and c["fallback"] == 1 and c["device"] > 0, c
    assert not any(drops) and not status, (drops, status)


# ---------------------------------------------------------------------------------------------------------------
@galaxy
@board_or_mock
@weights
@pytest.mark.timeout(0)
def test_e1(mesh_device, monkeypatch):
    """E1 with the correction attached: the verify's logits of every pass bit-equal to a model WITHOUT a drafter
    (bare()) fed the same tokens. First the model with everything attached (build(): the section, the state, D-in,
    the correction; the drafts the device's), walk_loop on one conversation, the verify's logits read behind HEAD of
    every pass (walk_probe "head") and every pass the driver took recorded (PassRecord: positions, the fed page);
    then that model dropped and collected and the bare model built, the same loop, its DRAFT page host-written with
    the drafts the device ran at the same positions (PassRecord.drafts). Asserted: the same passes (positions, kinds),
    the same fed pages, the live rows' logits bit-equal pass by pass, the same committed tokens; no mismatch or
    fallback in either run; drops 0 and status at rest behind the probed passes. One model at a time (close() frees
    no tensor: the first is collected before the second is built)."""
    n = E1_TOKENS if not is_mock() else 4
    first = tokens_of(1, 7)[0]
    runs, drafter = {}, None
    for attached in (True, False):
        if attached:
            model, ds, corr, l1 = build(mesh_device, monkeypatch, record=False)
            assert l1[3] == l1[2], f"the correction allocated {l1[3] - l1[2]} B of L1 a core (spec R6)"
        else:
            model, ds, corr = bare(mesh_device, monkeypatch), None, None
            model.wd.drafter = drafter
        heads = []

        def probe(name, model=model, heads=heads):
            if name == "head" and not is_mock():
                heads.append(model.read_logits()[:WIDTH].clone())  # (the conversation's rows: 0 .. WIDTH - 1)

        model.walk_probe = probe
        record = PassRecord(model.wd)
        model.set_tables([model.identity_frames(7)] * WIDTH + [None] * (ROWS - WIDTH))
        out, blocks, _ = walk_loop(model, first, n, stop_early=2 if is_mock() else None)
        c = model.walk_stats()
        if is_mock():
            # (the board path's host read, once, for its shape: the mock executes reads of device buffers)
            shape = tuple(model.read_logits().shape)
            status, drops = None, None
        else:
            shape = None
            status = model.status()
            drops = model.drafter.drops() if attached else ()
        runs[attached] = dict(out=out, blocks=blocks, c=c, passes=record.passes, heads=heads, status=status)
        runs[attached].update(drops=drops, shape=shape)
        if attached:
            drafter = record.drafts()
        close(model)
        # (nothing may keep the first model: its L1 tensors are freed only when it is collected; the probe and the
        # record hold it)
        model.walk_probe = None
        del model, ds, corr, probe, record
        gc.collect()
    label = f"[{LAYERS} layers, {E1_TOKENS if not is_mock() else n} tokens, blocks of up to {WIDTH}]"
    a, b = runs[True], runs[False]
    if is_mock():
        logger.info(
            f"HY4_DF7 E1 {label}: both models built and compiled on the mock (with the correction, then without a "
            f"drafter); logits read {a['shape']} / {b['shape']}; passes {a['c']} / {b['c']}"
        )
        return
    failed = []
    if [p[:2] for p in a["passes"]] != [p[:2] for p in b["passes"]]:
        failed.append(
            f"the two runs ran other passes: {[p[0] for p in a['passes']][:6]} / {[p[0] for p in b['passes']][:6]}"
        )
    if [p[2] for p in a["passes"]] != [p[2] for p in b["passes"]]:
        failed.append("the fed pages differ")
    # (the k-th HEAD probe is the k-th pass taken: one pass in flight at a time, no mismatch; the last one launched may
    # have been dropped by walk_loop)
    same, compared = [], 0
    for k, (pos, kinds, _) in enumerate(a["passes"][: min(len(a["passes"]), len(b["passes"]))]):
        live = [r for r in range(WIDTH) if pos[r] < W.IDLE_FROM]
        if k >= len(a["heads"]) or k >= len(b["heads"]):
            failed.append(f"pass {k}: no logits read")
            break
        same.append(bool(torch.equal(a["heads"][k][live], b["heads"][k][live])))
        compared += len(live)
    if not same or not all(same):
        failed.append(f"logits not bit-equal at passes {[k for k, s in enumerate(same) if not s][:8]} of {len(same)}")
    if a["out"] != b["out"] or len(a["out"]) != n:
        failed.append(f"committed {len(a['out'])} / {len(b['out'])} tokens, equal {a['out'] == b['out']}")
    for name, r in (("with the correction", a), ("without a drafter", b)):
        if r["c"]["mismatch"] or r["c"]["fallback"]:
            failed.append(f"{name}: walk {r['c']}")
        if r["status"] or any(r["drops"]):
            failed.append(f"{name}: drops {r['drops']}, status {str(r['status'])[:200]}")
    drafted = sum(sum(k == W.KIND_DRAFT for k in p[1]) for p in a["passes"])
    logger.info(
        f"HY4_DF7 E1 {label}: the verify's logits bit-equal with the correction attached and without a drafter "
        f"{sum(same)} of {len(same)} passes ({compared} live rows, {drafted} DRAFT rows fed the device's drafts); "
        f"committed {len(a['out'])} tokens, equal {a['out'] == b['out']}; drafted blocks {a['blocks']}; passes "
        f"{a['c']} / {b['c']}; drop counter {a['drops']}; status {str(a['status'])[:100] or 'at rest'} / "
        f"{str(b['status'])[:100] or 'at rest'}"
    )
    assert not failed, "; ".join(failed[:8])


# ---------------------------------------------------------------------------------------------------------------
@galaxy
@board_only
@weights
@pytest.mark.timeout(0)
def test_timing(mesh_device, monkeypatch):
    model, ds, corr, l1 = build(mesh_device, monkeypatch, record=False)
    dr = model.drafter
    # (the BFP8 head's stream and program made now: no device allocation behind a captured trace)
    corr.use_head("bfp8")
    corr.step_programs(0)
    corr.use_head("bf16")
    model.set_tables([model.identity_frames(0)] * ROWS)
    prompt = tokens_of(16, 31)
    for p in range(2):  # (two plain passes with everything attached: the state, z, A, B, the DRAFT page are real)
        for r in range(ROWS):
            model.bind_row(r, 8 * p + r)
        model.step(prompt[8 * p : 8 * p + 8], [8 * p + r for r in range(ROWS)])
    z_prog = [p for p in dr.programs() if p[0] == "z"]
    t_section = dr.time(20, "section")
    t_z = dr.time(20, "t_z", programs=z_prog + corr.ab_programs())
    t_ab = dr.time(20, "t_ab", programs=corr.ab_programs())
    t_step = {}
    for fmt in CO.HEADS:
        corr.use_head(fmt)
        t_step[fmt] = dr.time(20, f"t_step_{fmt}", programs=corr.step_programs(0))
        t_step[fmt + "_head"] = dr.time(20, f"t_head_{fmt}", programs=corr.step_programs(0)[-1:])
    status, drops = model.status(), dr.drops()
    logger.info(
        f"HY4_DF7 t_z / t_step [{LAYERS} layers, {dr.n} draft layers]: the section (5 x layer + Z) {t_section:.4f} ms; "
        f"t_z (Z with RS-stat, A, B) {t_z:.4f} ms (A and B alone {t_ab:.4f} ms); t_step BF16 head {t_step['bf16']:.4f} "
        f"ms (its head {t_step['bf16_head']:.4f} ms), BFP8 head {t_step['bfp8']:.4f} ms (its head "
        f"{t_step['bfp8_head']:.4f} ms); spec 3.9: t_z ~0.15 ms, t_step ~0.35 ms; drop counter {drops}; status "
        f"{str(status)[:200] or 'at rest'}"
    )
    close(model)
    assert not status and not any(drops), f"drops {drops}, status {str(status)[:300]}"


# ---------------------------------------------------------------------------------------------------------------
from models.experimental.hy4_preview.fused.dfly2.tests import test_state_board as _TS  # noqa: E402


@_TS.serving
@board_or_mock
@weights
@pytest.mark.timeout(0)
def test_serving(mesh_device, monkeypatch):
    """The serving form with the walk (HY4_DM_WALK=1, HY4_DM_PACK=1; shard_tables) and D-in and the correction attached
    inside its build (test_d_in_board's hook: in the decode range, before the warm-up captures the step)."""
    from models.experimental.hy4_preview.fused.dfly2.tests.test_d_in_board import attach
    from models.experimental.hy4_preview.fused.model.prefill_decode_model import PrefillDecodeModel

    monkeypatch.setenv("HY4_DM_PACK", "1")
    monkeypatch.setenv("HY4_DM_WALK", "1")
    drafter = SE.Drafter()
    table = drafter.fusion_table()
    tables = None if is_mock() else host_weights()[1]
    made = {}

    def built(pdm):
        made["ds"], _, _, made["l1"] = attach(pdm.dm, mesh_device, table=table)
        made["corr"] = CO.Correction(pdm.dm, tables=tables)
        pdm.dm.drafter.attach_correction(made["corr"], steps=WIDTH - 1)
        made["l1"].append(pdm.dm.st.l1_bytes())

    kw = dict(layers=LAYERS, max_positions=_TS.SERVING_SEQ, dfly=True, keep_logits=True, mlp_split=SPLIT)
    kw.update(shard_tables=True, drafter=drafter)
    if is_mock():
        from models.experimental.hy4_preview.fused.kv_store import device as kv_device
        from models.experimental.hy4_preview.fused.kv_store import frames as fr
        from models.experimental.hy4_preview.fused.projections import prepare as PP

        full = sum(PP.is_full(n) for n in range(LAYERS))
        lat = fr.Kind("latent", LAYERS, fr.LATENT.width, fr.LATENT.shard_bytes, fr.LATENT.row_stride)
        idx = fr.Kind("index", full, fr.INDEX.width, fr.INDEX.shard_bytes, 0)
        kw["stores"] = tuple(
            kv_device.allocate(mesh_device, fr.Store(kind, 1, _TS.SERVING_SEQ // fr.FRAME_TOKENS).geometry, 1)
            for kind in (lat, idx)
        )
        kw["pool_frames"] = 16
    else:
        kw["pool_frames"] = "auto"
        shared = [int(v) for v in os.environ.get("HY4_PDM_SHARED", "").split(",") if v]
        if shared:
            kw["shared_layers"] = shared
    from models.experimental.hy4_preview.fused.model.prefill_decode_model import stack_eps_differs

    if stack_eps_differs():  # (no PrefillDecodeModel while the prefill stack's eps is not the checkpoint's)
        pytest.skip(stack_eps_differs())
    PrefillDecodeModel.on_decode_built = staticmethod(built)
    try:
        with LB.ProgramBuffers(tuple(mesh_device.shape)) as buffers:
            pdm = PrefillDecodeModel(mesh_device, **kw)
    finally:
        PrefillDecodeModel.on_decode_built = None
    model, corr = pdm.dm, made["corr"]
    dr = model.drafter
    model.traced = False  # (its warm-up captured the step with the section; this test's passes run program by program)
    label = f"[{LAYERS} layers, {dr.n} draft layers, the serving form]"
    try:
        budget = LB.report(mesh_device, buffers, worker_l1_size(_TS.SERVING_RING))
        address = int(ttnn.get_device_tensors(corr.tg.table)[0].buffer_address())
        lo, hi = pdm.reserve.address, pdm.reserve.address + pdm.reserve.size
        assert made["l1"][3] == made["l1"][2], f"the correction allocated {made['l1'][3] - made['l1'][2]} B of L1"
        if is_mock():
            logger.info(
                f"HY4_DF7 serving form {label}: built with D-in and the correction (TG at {address}, the decode range "
                f"[{lo}, {hi})); every program of the warm-up compiled ({buffers.count}); L1 {made['l1']}; budget "
                f"{budget}; the drafter's DRAM a chip {dr.dram_added >> 20} MiB (DRAFTER_MB covers the tables)"
            )
            assert lo <= address < hi and budget["margin"] >= 0, (address, lo, hi, budget)
            return
        model.wd.drafter = None
        pdm.set_tables([[1 + r] for r in range(ROWS)])
        for r in range(ROWS):
            model.bind_row(r, 0)
        tokens = tokens_of(ROWS, 5)
        for p in range(2):
            ids = model.step(tokens, [p] * ROWS)
            tokens = [0 if v is None else int(v) for v in ids]
        g = torch.Generator().manual_seed(6)
        prompt = [int(v) for v in torch.randint(100, 100_000, (300,), generator=g)]
        pdm.prefill_bench(prompt, 0, 256)
        pdm.copy_out([(0, 9)])
        pdm.copy_pool([(9, 10)])
        pdm.set_tables([[1 + r] for r in range(3)] + [[1 + 5]] * 4 + [[1 + 7]])
        if pdm._tables_stale:
            pdm.table_s += model.rewrite_tables()
            pdm._tables_stale = False
        seen = {}

        def probe(name):
            if name == "in":
                root = model.st.topo.chip(model.st.topo.root)
                seen["fed4"] = model.rpack.read_slot(1, chip=root, n=16)
                seen["drafts"] = corr.read_drafts()

        model.walk_probe = probe
        block = DBlock(range(3, 7), tokens[5], 2, want=3, last=200, src=5)
        ((a, committed, _),) = model.decode_blocks_walk([block], ahead=False)
        failed = []
        if [int(seen["fed4"][r]) for r in range(4, 7)] != [int(seen["drafts"][r]) for r in range(4, 7)]:
            failed.append(f"the verify's IN fed {seen['fed4'][4:7]}, the DRAFT page holds {seen['drafts'][4:7]}")
        c = model.walk_stats()
        status, drops = model.status(), dr.drops()
        if any(drops) or status:
            failed.append(f"drops {drops}, status {str(status)[:200]}")
        logger.info(
            f"HY4_DF7 serving form {label}: TG in the decode range {lo <= address < hi}; behind a prefill pass and KV "
            f"copies a host-written pass with DRAFT rows (rows 3 .. 6 at 2, src 5): the device's drafts "
            f"{seen['drafts'][4:7]}, fed {seen['fed4'][4:7]}, accepted {a}, committed {committed}; passes {c}; L1 "
            f"{made['l1']}; budget {budget}; drop counter {drops}; status {str(status)[:200] or 'at rest'}"
        )
        assert lo <= address < hi and not failed, "; ".join(failed)
    finally:
        pdm.close()

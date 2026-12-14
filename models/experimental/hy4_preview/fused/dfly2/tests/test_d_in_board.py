# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""D-in on the decode model (fused/dfly2/d_in.py; the WP6 row of hy4_specs/dfly2_device_spec.md): the walk inside the
pass's first IN program (kernels/embed_hub.cpp HY4_IN_WALK == 3) on the drafter's fusion table T', the 128-B broadcast,
every chip's BLOCK page, the post-mix, the restore of the kept rows, draft layer 0's P1 with post = True, and the
verify's IN as the feed form (HY4_IN_WALK == 4). The mechanical configuration (the preview backbone, Hy4's drafter;
T' made of the preview's embedding). Every pass runs with the draft section and the drafter's state (the keep behind
every HEAD).

    mock (the models built, every program of the passes compiled, L1 reported; nothing runs or is compared):
        HY4_MOCK=1 pytest <this file>
    board (the lead's; NOT run without HY4_DFLY2_BOARD=1):
        HY4_DFLY2_BOARD=1 [HY4_DF6_LAYERS=78] pytest <this file>
    Both need HY4_DFLY_SHARD (shard 245), HY4_DFLY2_WEIGHTS (the mechanical conversion, tables included),
    HY4_HF_MODEL (the preview), HY4_MOE_STREAMS (its expert streams).

  test_d_in        the bench form (DecodeModel(dfly=True, walk=True), untraced, its passes queued ahead without a
        trace: DecodeModel.ahead_untraced) on the draft ring. First (board) the ORACLE: the same history on another
        conversation, then plain greedy at P: the token at P + 1. Then a history of HY4_DF6_P positions, the last
        alone on row 0 (the source pass). Then (1) a HOST-WRITTEN pass with DRAFT rows BEHIND A LAYOUT CHANGE: one
        block on rows 1 .. 5 at P whose source row the host writes (row 0 of the pass before); row 2's draft is the
        oracle's token (the others wrong), so that accepted a >= 1; (2) the DEVICE pass the driver queues behind it
        (same layout, its source row first + accepted = 1 + a >= 2 from the walk). Each pass probed
        (DecodeModel.walk_probe) behind D-in's restore, behind draft layer 0's P1, behind the verify's IN, behind
        HEAD and behind the keep. Asserted on each:
          - every chip's BLOCK page = the host model's src | start (walk.py dfly_in_walk on the pass's pages);
          - every chip's positions page = the root's, and on live rows the mirror's positions;
          - FED right behind D-in holds the DRAFT marker on DRAFT rows; after the pass the DRAFT page's words;
          - stream 0 = T'[table id] bit for bit (a first row's token; on DRAFT rows T'[120009] = E[120009], the
            preview embedding's row); F = the kept row of src on the first row, zeros elsewhere, bit for bit against
            the kept rows in DRAM at that moment, which equal the source pass's (read behind it);
          - behind draft layer 0's P1 (post = True): stream 0 = stream 0 + F of the restore probe on all 8 rows (fp32
            sum, within 1 ulp): the post-mix of F on the coefficient page "post = 1 on stream 0" ran;
          - the snapshot rows the draft layers read (the snapshots' row src, from the BLOCK page) equal the source
            pass's (the device pass: the host-written pass's, read behind its HEAD; its kept rows behind its keep);
          - x of the first row (stream 0 behind P1[d0]) against host x = T'[t] + the host control r(h)(h H''^T) on
            the stored H'' (WP3's bound, the row's own scalar), PCC >= 0.9999; reported against the fp32 H'' too;
            x of the DRAFT rows == E[120009];
          - the verify's IN in the feed form (HY4_IN_WALK == 4): behind it F = E[FED word] bit for bit on every live
            row (the preview embedding), FED on first rows = the mirror's token, no DRAFT marker left;
        (3) a block of two rows with no source row (src -1) is refused by the walk's driver, nothing queued.
        Then the drop counter 0 on every chip and the status at rest. (The verify pass's logits are not compared
        here: a >= 1 shows row 1's verify output equals plain greedy; the committed tokens against greedy are WP8's
        E2.)
  test_behind_prefill_and_copies   the serving form (PrefillDecodeModel, workbench + pool, the default ring, the walk
        on) with D-in attached inside its build: 8 rows on 8 conversations, two plain passes (the source pass: every
        row's kept row and snapshots), a prefill pass in the workbench, two KV copies, then a HOST-WRITTEN pass with
        DRAFT rows on a new layout (rows 3 .. 6 one conversation, its source row 5 of the source pass): BLOCK and
        positions pages, F, stream 0, stream 0 behind P1[d0] and the verify IN's F as above; the kept rows and the
        snapshot row 5 the section reads equal the source pass's.
  test_t_in        t_in: D-in's four programs replayed as a trace of their own behind a sticky host-written pass
        (every replay the same rows), and the verify's IN in the feed form; HY4_DF6 t_in line (spec 3.9: ~0.10 ms)

    HY4_DF6_LAYERS (6) HY4_DF6_SPLIT (tp8g4) HY4_DF6_P (40: the history)
Lines start with HY4_DF6.
"""

import gc
import os

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.dfly2 import control as C
from models.experimental.hy4_preview.fused.dfly2 import d_in as DI
from models.experimental.hy4_preview.fused.dfly2 import section as SE
from models.experimental.hy4_preview.fused.dfly2 import state as S
from models.experimental.hy4_preview.fused.dfly2 import weights as WT
from models.experimental.hy4_preview.fused.dfly2.tests import l1_budget as LB
from models.experimental.hy4_preview.fused.model import walk as W
from models.experimental.hy4_preview.fused.model.program import ROWS, is_mock, worker_l1_size
from models.experimental.hy4_preview.tt import prefill_bridge as pb

MESH = (8, 4)
LAYERS = int(os.environ.get("HY4_DF6_LAYERS", "6"))
SPLIT = os.environ.get("HY4_DF6_SPLIT", "tp8g4")
HISTORY = int(os.environ.get("HY4_DF6_P", "40"))
BOARD = os.environ.get("HY4_DFLY2_BOARD") == "1"
TRACE_REGION = 64 << 20
MAX_POSITIONS = 8192
EPS = 1e-5
IDLE = W.IDLE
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

    return "tables" in json.loads(open(os.path.join(out, WT.STAMP_FILE)).read()).get("parts", ())


weights = pytest.mark.skipif(
    not _have_weights(), reason="HY4_DFLY2_WEIGHTS (a conversion with its tables), HY4_DFLY_SHARD"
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


def embedding_row(token: int) -> torch.Tensor:
    """The backbone's embedding row of ``token`` (BF16 values), read by slice from $HY4_HF_MODEL."""
    import json
    from pathlib import Path

    import safetensors

    root = Path(os.environ["HY4_HF_MODEL"])
    name = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"][WT.EMBEDDING]
    with safetensors.safe_open(str(root / name), framework="pt") as f:
        return f.get_slice(WT.EMBEDDING)[token : token + 1].float()[0]


def attach(model, mesh_device, table=None):
    """The drafter's state (snapshots, the keep with the converted H'') and D-in on ``model``. Returns (ds, H'' fp32,
    T' (torch), L1 a core (before the state, behind it, behind D-in))."""
    from models.experimental.hy4_preview.fused.dfly2.tests.test_state_board import fusion_half

    dr = model.drafter
    l1 = [model.st.l1_bytes()]
    stream, w = fusion_half(mesh_device)
    ds = S.DraftState(model, stream)
    assert ds.attach() == list(dr.paired), (dr.paired, model.full)
    l1.append(model.st.l1_bytes())
    table = dr.fusion_table() if table is None else table  # (this drafter's: its out, its run stamp)
    dr.attach_in(ds, table=table)
    l1.append(model.st.l1_bytes())
    return ds, w, table, l1


def build(mesh_device, monkeypatch):
    """The bench form: DecodeModel(dfly=True, walk=True: the packs, the sharded tables, feed) with the draft section,
    the drafter's state and D-in; untraced, its device passes queued ahead without a trace."""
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
    ds, w, table, l1 = attach(model, mesh_device)
    model.ahead_untraced = True
    return model, ds, w, table, l1


def close(model):
    model.drafter.release()
    model.close()  # (the mesh is the fixture's)
    gc.collect()


class Probe:
    """DecodeModel.walk_probe: behind D-in's restore (and right behind its gather) of every pass, what the draft
    section is about to read, as the device holds it; behind draft layer 0's P1 the streams (x); behind the verify's
    IN the FED page and F; behind HEAD the snapshot rows of ``end_rows`` and behind the keep the kept rows (what the
    next pass's D-in reads)."""

    def __init__(self, model, ds):
        self.model, self.ds, self.seen = model, ds, []
        # (the source rows to read the snapshot rows of behind the restore: set before a pass; None: the BLOCK page's
        # sources as the device wrote them)
        self.rows = []
        self.end_rows = []  # (rows whose snapshot rows are read behind HEAD)

    def _snap(self, rows):
        snaps = self.ds.snapshots
        return {s: [snaps.selection(i, row=s) for i in range(len(snaps.layers))] for s in rows}

    def __call__(self, name):
        if is_mock():
            return
        m, st = self.model, self.model.st
        root = st.topo.chip(st.topo.root)
        if name == "d_in_gather":
            # (the host's mirror of the pass: right for a host-written pass; a pass queued ahead runs before the driver
            # hands its mirror over, DecodeModel.walk_mirror, so the caller takes that one behind it)
            self.seen.append({"fed3": m.rpack.read_slot(1, chip=root, n=16), "mirror": [list(v) for v in m._dfly_pass]})
            return
        if not self.seen:
            return
        rec = self.seen[-1]
        if name == "d_in_restore":
            dr = m.drafter
            chips = m.mesh.get_num_devices()
            rec["blocks"] = [dr.d_in.read_block(c) for c in range(chips)]
            rec["positions_all"] = [
                [int(v) & 0xFFFFFFFF for v in ttnn.to_torch(ttnn.get_device_tensors(st.a.positions)[c]).flatten()[:16]]
                for c in range(chips)
            ]
            rec["positions"] = rec["positions_all"][root]
            rec["kept"] = self.ds.keep.read_kept()
            root_site = st.read_root()
            rec["f"] = root_site["f"].clone()
            rec["stream0"] = st.read_streams()[:, 0].clone()
            rows = self.rows
            if rows is None:
                rows = sorted({int(s) for s in rec["blocks"][root][:ROWS] if int(s) < ROWS})
            rec["snap"] = self._snap(rows)
        elif name == "p1[d0]":
            rec["streams_p1"] = st.read_streams().clone()  # (behind draft layer 0's leading post-mix: x on stream 0)
        elif name == "in":
            rec["fed_in"] = m.rpack.read_slot(1, chip=root, n=16)  # (the verify's IN, feed form: FED completed)
            rec["f_in"] = st.read_root()["f"].clone()
        elif name == "head":
            rec["snap_end"] = self._snap(self.end_rows)
        elif name == "keep_scale":
            rec["kept_end"] = self.ds.keep.read_kept()


def expected(page, positions, kinds, tokens, src):
    """(BLOCK page, table ids) of a pass as the host knows it (its walk page's wiring, the mirror's rows)."""
    block = [int(src[r]) for r in range(ROWS)] + W.dfly_starts(page, positions)
    ids = [W.MASK_ID if k == W.KIND_DRAFT else int(t) if k == W.KIND_TOKEN else 0 for t, k in zip(tokens, kinds)]
    return block, ids


def pcc(a, b) -> float:
    from models.experimental.hy4_preview.tests.common import pcc as _pcc

    return float(_pcc(a.float(), b.float()))


def ordered(v: torch.Tensor) -> torch.Tensor:
    """fp32 bits as integers in the order of the values (+0 and -0 one apart: a difference counts ulps)."""
    i = v.float().contiguous().view(torch.int32).long()
    return torch.where(i < 0, -(i & 0x7FFFFFFF), i)


def check_x(label, rec, failed) -> torch.Tensor:
    """Draft layer 0's P1 with post = True: stream 0 behind it = stream 0 + F of the restore probe (the post-mix of
    F on the coefficient page "post = 1 on stream 0"; fp32 sum, bit-equal or 1 ulp) on all 8 rows. Returns x [8, C]
    as the device holds it (stream 0 behind P1[d0])."""
    if "streams_p1" not in rec:
        failed.append(f"{label}: no probe behind p1[d0] (draft layer 0's P1 did not run)")
        return rec["stream0"] + rec["f"]
    x = rec["streams_p1"][:, 0]
    want = rec["stream0"].float() + rec["f"].float()
    ulps = (ordered(x) - ordered(want)).abs().amax(dim=-1)
    bad = [r for r in range(ROWS) if int(ulps[r]) > 1]
    if bad:
        failed.append(
            f"{label}: stream 0 behind P1[d0] is not stream 0 + F on rows {bad} (ulps {[int(ulps[r]) for r in bad]}): "
            f"the post-mix of F did not run as post = 1 on stream 0"
        )
    rec["x_ulps"] = int(ulps.max())
    rec["rest_zero"] = not bool(rec["streams_p1"][:, 1:].any())
    return x


_EMB = {}


def emb_row(token: int) -> torch.Tensor:
    if token not in _EMB:
        _EMB[token] = embedding_row(token)
    return _EMB[token]


def check_feed(label, rec, mirror, vocab, failed) -> None:
    """The verify's IN in the feed form (HY4_IN_WALK == 4) behind D-in: FED completed (no DRAFT marker), FED on first
    rows = the mirror's token, F = E[FED word] bit for bit on every live row (the backbone's embedding)."""
    if "fed_in" not in rec:
        failed.append(f"{label}: no probe behind the verify's IN")
        return
    tk, _, kinds, _ = mirror
    fed, bad = rec["fed_in"], []
    for r in range(ROWS):
        if kinds[r] == W.KIND_IDLE:
            continue
        w = int(fed[r])
        if not 0 <= w < vocab:
            bad.append((r, f"FED {w:#x}"))
        elif kinds[r] == W.KIND_TOKEN and tk[r] is not None and w != int(tk[r]):
            bad.append((r, f"FED {w}, the mirror's token {tk[r]}"))
        elif not torch.equal(rec["f_in"][r], emb_row(w)):
            bad.append((r, f"F is not E[{w}]"))
    if bad:
        failed.append(f"{label}: the verify's IN (feed form): {bad[:4]}")


def check_positions(label, rec, mirror, failed) -> None:
    """Every chip's positions page (form 3's hubs) = the root's; on live rows the mirror's positions."""
    ref = rec["positions"]
    chips = [c for c, v in enumerate(rec["positions_all"]) if v != ref]
    if chips:
        first = rec["positions_all"][chips[0]][:8]
        failed.append(f"{label}: positions page on chips {chips[:6]}: {first}, root {ref[:8]}")
    _, pos, kinds, _ = mirror
    rows = [r for r in range(ROWS) if kinds[r] != W.KIND_IDLE and int(ref[r]) != int(pos[r])]
    if rows:
        failed.append(f"{label}: positions page rows {rows}: {[ref[r] for r in rows]}, mirror {[pos[r] for r in rows]}")


def check_pass(label, rec, block, ids, table, kept_src, drafts_rows, failed, mirror):
    """The asserted part of one probed pass (the module docstring). Returns x (stream 0 behind P1[d0])."""
    bad_chips = [c for c, b in enumerate(rec["blocks"]) if b != block]
    if bad_chips:
        failed.append(f"{label}: BLOCK page on chips {bad_chips[:6]}: {rec['blocks'][bad_chips[0]]}, host {block}")
    check_positions(label, rec, mirror, failed)
    for r in drafts_rows:
        if rec["fed3"][r] != W.DRAFT:
            failed.append(f"{label}: FED behind D-in, DRAFT row {r}: {rec['fed3'][r]:#x}")
    want_rows = table[torch.tensor(ids, dtype=torch.long)].float()
    s0 = rec["stream0"]
    rows_bad = [r for r in range(ROWS) if not torch.equal(s0[r], want_rows[r])]
    if rows_bad:
        failed.append(f"{label}: stream 0 is not T'[id] on rows {rows_bad}")
    f_want = DI.host_restore(rec["kept"], block, rec["positions"])
    f_bad = [r for r in range(ROWS) if not torch.equal(rec["f"][r], f_want[r])]
    if f_bad:
        failed.append(f"{label}: F is not the restore of the kept rows on rows {f_bad}")
    if kept_src is not None and not torch.equal(rec["kept"], kept_src):
        failed.append(f"{label}: the kept rows D-in read are not the source pass's")
    check_feed(label, rec, mirror, table.shape[0], failed)
    return check_x(label, rec, failed)  # x (fp32: what layer 0's post-mix added up, read behind P1[d0])


# ---------------------------------------------------------------------------------------------------------------
@galaxy
@board_or_mock
@weights
@pytest.mark.timeout(0)
def test_d_in(mesh_device, monkeypatch):
    model, ds, w, table, l1 = build(mesh_device, monkeypatch)
    dr, wd = model.drafter, model.wd
    label = f"[{LAYERS} layers, {dr.n} draft layers on {list(dr.paired)}]"
    assert dr.d_in is not None and dr.on and isinstance(wd, W.DflyWalkDriver)
    assert l1[2] == l1[1], f"D-in allocated {l1[2] - l1[1]} B of L1 a core (spec R6)"
    probe = Probe(model, ds)
    model.walk_probe = probe
    oracle = {}  # position -> the plain greedy token there (the right draft)

    def drafter(tokens, positions, kinds, src):  # the DRAFT page (host-written until WP7): the oracle's or wrong
        return [
            oracle.get(int(positions[r]), tokens_of(1, 900 + r)[0]) if kinds[r] == W.KIND_DRAFT else 0
            for r in range(ROWS)
        ]

    wd.drafter = drafter
    P = HISTORY if not is_mock() else 9
    prompt = tokens_of(P + 8, 11)

    def history(frames):
        """Rows 0 .. 6 on one conversation, up to 7 positions a plain pass, the last position alone on row 0: its
        id (the bonus at P)."""
        model.set_tables([frames] * (ROWS - 1) + [None])
        p, ids = 0, None
        while p < P:
            n = 1 if p == P - 1 else min(ROWS - 1, P - 1 - p)
            for j in range(n):
                model.bind_row(j, p + j)
            tokens = list(prompt[p : p + n]) + [None] * (ROWS - n)
            ids = model.step(tokens, [p + j for j in range(n)] + [0] * (ROWS - n))
            p += n
        return 0 if is_mock() else int(ids[0])

    with LB.ProgramBuffers(tuple(mesh_device.shape)) as buffers:
        bonus_o = next_o = None
        if not is_mock():
            # the oracle: the same history on another conversation, then plain greedy at P (row 0 alone): the token
            # at P + 1, row 2's draft in the host-written pass (accepted a >= 1: the device pass's src 1 + a != first)
            bonus_o = history(model.identity_frames(1))
            model.set_tables([model.identity_frames(1)] + [None] * (ROWS - 1))
            model.bind_row(0, P)
            next_o = int(model.step([bonus_o] + [None] * (ROWS - 1), [P] + [0] * (ROWS - 1))[0])
            oracle[P + 1] = next_o
        # the history on conversation 0; its last pass is the source pass
        bonus = history(model.identity_frames(0))
        # the source pass's state as the host reads it behind it (nothing queued)
        src_kept = None if is_mock() else ds.keep.read_kept()
        h = None if is_mock() else model.read_hidden()
        src_snap = None if is_mock() else [ds.snapshots.selection(i, row=0) for i in range(len(ds.snapshots.layers))]
        # (1) a host-written pass with DRAFT rows behind a layout change: rows 1 .. 5 at P, source row 0. The device
        # pass (2) runs, probed, inside this call (queued ahead): the probe reads the snapshot rows of the sources the
        # device wrote to the BLOCK page, and behind each HEAD those of rows 1 .. 5 (the next pass's src 1 + a)
        probe.rows, probe.end_rows = None, list(range(1, 6))
        block = DBlock(range(1, 6), bonus, P, want=4, last=P + 64, src=0)
        ((a, committed, _),) = model.decode_blocks_walk([block], ahead=True)
        # (the layout's wiring words, the host's page of both passes; the mirror of the pass queued ahead)
        wiring_page = list(model.wd.page)
        device_pass = [list(v) for v in model._dfly_pass]
        # (2) the device pass queued behind it (the walk: rows 1 .. 5 at P + a + 1, source row 1 + a); collected here
        nxt = DBlock(range(1, 6), committed[-1], P + a + 1, want=4, last=P + 64, src=1 + a)
        ((a2, committed2, _),) = model.decode_blocks_walk([nxt], ahead=False)
    budget = LB.report(mesh_device, buffers, S.worker_l1())
    c = model.walk_stats()
    # (3) no source row, two rows: refused by the walk's driver before anything is written or queued
    with pytest.raises(AssertionError, match="no source row"):  # allow-pytest.raises: the driver's own check
        model.decode_blocks_walk([DBlock((1, 2), committed2[-1], P + a + a2 + 2, want=4, last=P + 64, src=-1)])
    assert not model.in_flight
    if is_mock():
        logger.info(
            f"HY4_DF6 D-in {label}: built and every program of the passes compiled on the mock ({buffers.count} "
            f"programs; D-in {len(dr.d_in.programs())}, the section {len(dr.programs())}); L1 tensors a core "
            f"{l1[0]} B, with the state {l1[1]} B, with D-in {l1[2]} B; the bench form on the draft ring {budget}; "
            f"passes {c}"
        )
        close(model)
        assert budget["margin"] >= 0, budget
        return
    failed = []
    assert len(probe.seen) == 2 and c["host"] >= 1 and c["device"] >= 1, (len(probe.seen), c)
    mask_row = embedding_row(W.MASK_ID)
    if not torch.equal(table[W.MASK_ID].float(), mask_row):
        failed.append("T'[120009] is not the embedding's row 120009")
    # (1) the host-written pass
    tk, pos, kinds, src = probe.seen[0]["mirror"]
    blk, ids1 = expected(wiring_page, pos, kinds, tk, src)
    x1 = check_pass(
        "host-written pass", probe.seen[0], blk, ids1, table, src_kept, range(2, 6), failed, probe.seen[0]["mirror"]
    )
    if bonus_o != bonus:
        failed.append(f"the oracle's history gave bonus {bonus_o}, the source history {bonus}")
    if a < 1:
        failed.append(
            f"host-written pass: accepted {a} with row 2's draft the plain greedy token {next_o}: the device pass "
            f"cannot show first + accepted"
        )
    snap_same = [bool(torch.equal(a_, b_)) for a_, b_ in zip(probe.seen[0]["snap"].get(0, ()), src_snap)]
    if not snap_same or not all(snap_same):
        failed.append(f"host-written pass: the snapshot rows of src 0 differ from the source pass's {snap_same}")
    for r in range(2, 6):
        if not torch.equal(x1[r], mask_row):
            failed.append(f"host-written pass: x of DRAFT row {r} is not E[120009]")
    s_ = C.stored_right(w, "bfp8")  # (once: about 1 s a call on this host)
    stored = [WT.half_operand(s_, ch) for ch in range(WT.CHIPS)]
    control = S.host_kept(h, stored, EPS)
    mag = sum((h[:, ch * 192 : (ch + 1) * 192].abs() @ stored[ch].abs()) for ch in range(WT.CHIPS))
    r_h = torch.rsqrt(h.double().pow(2).mean(-1) + EPS).float()
    bound = r_h[:, None] * mag * 2.0**-6 + control.abs() * 2.0**-7
    x_ctrl = table[bonus].float() + control[0]
    beyond = int(((x1[1] - x_ctrl).abs() > bound[0]).sum())
    x_fp32 = table[bonus].float() + r_h[0] * (h[0].float() @ w.float().t())
    p_ctrl, p_fp32 = pcc(x1[1], x_ctrl), pcc(x1[1], x_fp32)
    if p_ctrl < 0.9999 or beyond:
        failed.append(f"host-written pass: x of the first row against the control pcc {p_ctrl:.7f}, {beyond} beyond")
    # (2) the device pass: its source row first + accepted of the host-written pass
    tk2, pos2, kinds2, src2 = device_pass
    blk2, ids2 = expected(wiring_page, pos2, kinds2, tk2, src2)
    rec0, rec1 = probe.seen
    x2 = check_pass("device pass", rec1, blk2, ids2, table, rec0.get("kept_end"), range(2, 6), failed, device_pass)
    if src2[1] != 1 + a or blk2[8 + 1] != P + a + 1:
        failed.append(f"device pass: source / start of row 1 {src2[1]} / {blk2[9]}, want {1 + a} / {P + a + 1}")
    if "kept_end" not in rec0:
        failed.append("host-written pass: no probe behind the keep")
    if not torch.equal(rec1["f"][1], rec1["kept"][1 + a]):
        failed.append(f"device pass: F of the first row is not the kept row {1 + a}")
    snap2 = [bool(torch.equal(u, v)) for u, v in zip(rec1["snap"].get(1 + a, ()), rec0["snap_end"].get(1 + a, ()))]
    if not snap2 or not all(snap2):
        failed.append(
            f"device pass: the snapshot rows of src {1 + a} are not the host-written pass's ({snap2}; read "
            f"{sorted(rec1['snap'])})"
        )
    for r in range(2, 6):
        if not torch.equal(x2[r], mask_row):
            failed.append(f"device pass: x of DRAFT row {r} is not E[120009]")
    # (the fed page after each pass: the DRAFT page's words on DRAFT rows; walk_stats mismatch 0)
    drops = dr.drops()
    status = model.status()
    logger.info(
        f"HY4_DF6 D-in {label}: history {P}; host-written pass behind a layout change (rows 1 .. 5 at {P}, src 0): "
        f"BLOCK {blk[:8]} | {blk[8:]}, accepted {a}; x of the first row against the control pcc {p_ctrl:.7f} "
        f"({beyond} of {x1.shape[1]} beyond WP3's bound), against fp32 H'' {p_fp32:.6f}; DRAFT rows == E[120009] "
        f"{all(torch.equal(x1[r], mask_row) for r in range(2, 6))}; snapshot rows of src 0 as the source pass's "
        f"{snap_same}; behind P1[d0] stream 0 == stream 0 + F within {rec0.get('x_ulps')} / {rec1.get('x_ulps')} "
        f"ulp, streams 1 .. 3 zero {rec0.get('rest_zero')} / {rec1.get('rest_zero')}; oracle bonus {bonus_o}, draft "
        f"of row 2 {next_o}. Device pass: src {src2[:8]}, starts {blk2[8:]}, snapshot rows of src {1 + a} as the "
        f"host-written pass's {snap2}, accepted {a2}; passes {c}; drop counter "
        f"{drops}; status {str(status)[:200] or 'at rest'}"
    )
    if c["mismatch"] or c["fallback"]:
        failed.append(f"walk {c}")
    if any(drops) or status:
        failed.append(f"drops {drops}, status {str(status)[:200]}")
    close(model)
    assert not failed, "; ".join(failed)


# ---------------------------------------------------------------------------------------------------------------
from models.experimental.hy4_preview.fused.dfly2.tests import test_state_board as _TS  # noqa: E402


@_TS.serving
@board_or_mock
@weights
@pytest.mark.timeout(0)
def test_behind_prefill_and_copies(mesh_device, monkeypatch):
    """The serving form with the walk (HY4_DM_WALK=1, HY4_DM_PACK=1; shard_tables) and D-in attached inside its
    build (test_state_board.build_serving's hook, so that T' lies in the decode range: DRAFTER_MB)."""
    from models.experimental.hy4_preview.fused.model.prefill_decode_model import PrefillDecodeModel

    monkeypatch.setenv("HY4_DM_PACK", "1")
    monkeypatch.setenv("HY4_DM_WALK", "1")
    drafter = SE.Drafter()
    table = drafter.fusion_table()  # (this drafter's: its out, its run stamp)
    made = {}

    def built(pdm):
        made["ds"], made["w"], _, made["l1"] = attach(pdm.dm, mesh_device, table=table)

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
        # at 78 layers the pool needs layers on one copy of the experts (HY4_PDM_SHARED, as test_state_board.py
        # build_serving; dfly_b7_survives_L78b.log ran with 1 .. 45)
        shared = [int(v) for v in os.environ.get("HY4_PDM_SHARED", "").split(",") if v]
        if shared:
            kw["shared_layers"] = shared
    from models.experimental.hy4_preview.fused.model.prefill_decode_model import stack_eps_differs

    if stack_eps_differs():  # (no PrefillDecodeModel while the prefill stack's eps is not the checkpoint's)
        pytest.skip(stack_eps_differs())
    PrefillDecodeModel.on_decode_built = staticmethod(built)
    try:
        pdm = PrefillDecodeModel(mesh_device, **kw)
    finally:
        PrefillDecodeModel.on_decode_built = None
    model, ds = pdm.dm, made["ds"]
    dr = model.drafter
    # (its warm-up captured the step WITH D-in; this test's passes run program by program, probed: untraced from here)
    model.traced = False
    label = f"[{LAYERS} layers, {dr.n} draft layers, the serving form]"
    try:
        assert model.walk and model.dfly and dr.d_in is not None
        assert made["l1"][2] == made["l1"][1], f"D-in allocated {made['l1'][2] - made['l1'][1]} B of L1 a core"
        address = int(ttnn.get_device_tensors(dr.d_in.tin.table)[0].buffer_address())
        lo, hi = pdm.reserve.address, pdm.reserve.address + pdm.reserve.size
        probe = Probe(model, ds)
        model.walk_probe = probe
        model.wd.drafter = lambda tokens, positions, kinds, src: [
            tokens_of(1, 700 + r)[0] if kinds[r] == W.KIND_DRAFT else 0 for r in range(ROWS)
        ]
        # 8 rows, 8 conversations (pool frames 1 + r); two plain passes, the second the source pass
        pdm.set_tables([[1 + r] for r in range(ROWS)])
        for r in range(ROWS):
            model.bind_row(r, 0)
        tokens = tokens_of(ROWS, 5)
        with LB.ProgramBuffers(tuple(mesh_device.shape)) as buffers:
            for p in range(2):
                ids = model.step_probed(tokens, [p] * ROWS, probe)
                tokens = [0 if v is None else int(v) for v in ids]
            src_kept = None if is_mock() else ds.keep.read_kept()
            snaps = ds.snapshots
            src_snap = None if is_mock() else [snaps.selection(i, row=5) for i in range(len(snaps.layers))]
            if not is_mock():
                g = torch.Generator().manual_seed(6)
                prompt = [int(v) for v in torch.randint(100, 100_000, (300,), generator=g)]
                pdm.prefill_bench(prompt, 0, 256)
                pdm.copy_out([(0, 9)])
                pdm.copy_pool([(9, 10)])
            # a new layout: rows 3 .. 6 one conversation (row 5's, at position 2), its source row 5 of the source pass
            pdm.set_tables([[1 + r] for r in range(3)] + [[1 + 5]] * 4 + [[1 + 7]])
            if pdm._tables_stale:
                pdm.table_s += model.rewrite_tables()
                pdm._tables_stale = False
            probe.rows = [5]
            seen_before = len(probe.seen)
            block = DBlock(range(3, 7), tokens[5], 2, want=3, last=200, src=5)
            ((a, committed, _),) = model.decode_blocks_walk([block], ahead=False)
        budget = LB.report(mesh_device, buffers, worker_l1_size(_TS.SERVING_RING))
        if is_mock():
            logger.info(
                f"HY4_DF6 serving form {label}: built with D-in (T' at {address}, the decode range [{lo}, {hi})) and "
                f"every program of the passes compiled ({buffers.count}); L1 {made['l1']}; budget {budget}"
            )
            assert lo <= address < hi and budget["margin"] >= 0, (address, lo, hi, budget)
            return
        failed = []
        rec = probe.seen[seen_before]
        mirror = [list(v) for v in model._dfly_pass]
        tk, pos, kinds, src = mirror
        blk, ids1 = expected(model.wd.page, pos, kinds, tk, src)
        check_pass("behind a prefill pass and KV copies", rec, blk, ids1, table, src_kept, range(4, 7), failed, mirror)
        snap_same = [bool(torch.equal(x, y)) for x, y in zip(rec["snap"][5], src_snap)]
        if not all(snap_same):
            failed.append(f"the snapshot rows of src 5 differ from the source pass's: {snap_same}")
        if not torch.equal(rec["f"][3], src_kept[5]):
            failed.append("F of the first row is not the source pass's kept row 5")
        c = model.walk_stats()
        # (the passes are probed: DecodeModel._check_pass reads no status behind them; read here)
        status, drops = model.status(), dr.drops()
        if any(drops) or status:
            failed.append(f"drops {drops}, status {str(status)[:200]}")
        logger.info(
            f"HY4_DF6 behind a prefill pass and KV copies {label}: T' in the decode range {lo <= address < hi}; the "
            f"host-written pass (rows 3 .. 6 at 2, src 5): BLOCK {blk}; F of row 3 == the source pass's kept row 5 "
            f"{torch.equal(rec['f'][3], src_kept[5])}; snapshot rows of src 5 as the source pass's {snap_same}; "
            f"behind P1[d0] stream 0 == stream 0 + F within {rec.get('x_ulps')} ulp; "
            f"accepted {a}; passes {c}; L1 {made['l1']}; drop counter {drops}; status "
            f"{str(status)[:200] or 'at rest'}"
        )
        assert lo <= address < hi and not failed, "; ".join(failed)
    finally:
        pdm.close()


# ---------------------------------------------------------------------------------------------------------------
@galaxy
@board_only
@weights
@pytest.mark.timeout(0)
def test_t_in(mesh_device, monkeypatch):
    model, ds, w, table, l1 = build(mesh_device, monkeypatch)
    dr = model.drafter
    model.set_tables([model.identity_frames(0)] * ROWS)
    prompt = tokens_of(16, 31)
    for p in range(2):
        for r in range(ROWS):
            model.bind_row(r, 8 * p + r)
        model.step(prompt[8 * p : 8 * p + 8], [8 * p + r for r in range(ROWS)])
    # a sticky host-written pass: every replay of D-in takes the same 8 rows (DecodeModel._walk_time_pass's rule)
    model._walk_sticky = True
    for r in range(ROWS):
        model.bind_row(r, 16 + r)
    model.step(prompt[:8], [16 + r for r in range(ROWS)])
    t_in = dr.time(20, "d_in", programs=dr.d_in.programs())
    pages = {"page": model.wpack.view(5), "steps": [], "drafts": model.wpack.view(1), "source": model.wpack.view(2)}
    feed = [
        (f"in_feed{k}", io, desc)
        for k, (io, desc) in enumerate(
            model.ein.programs(model.ids_out, model.feed.force, step=None, walk=dict(pages, form=4))
        )
    ]
    t_feed = dr.time(20, "in_feed", programs=feed)
    form2 = [
        (f"in2_{k}", io, desc)
        for k, (io, desc) in enumerate(model.ein.programs(model.ids_out, model.feed.force, step=model.sin, walk=pages))
    ]
    t_in2 = dr.time(20, "in2", programs=form2)
    # (every wait of these kernels is bounded: a replay whose counts do not balance leaves a status and a wrong time)
    status, drops = model.status(), dr.drops()
    logger.info(
        f"HY4_DF6 t_in [{LAYERS} layers]: D-in (gather with the walk and the 128-B broadcast, spread, post-mix, "
        f"restore) {t_in:.4f} ms; the verify's IN in the feed form {t_feed:.4f} ms; the form-2 IN (walk + gather + spread, a "
        f"pass without a section) {t_in2:.4f} ms; spec 3.9: t_in ~0.10 ms; drop counter {drops}; status "
        f"{str(status)[:200] or 'at rest'}"
    )
    close(model)
    assert not status and not any(drops), f"drops {drops}, status {str(status)[:300]}"

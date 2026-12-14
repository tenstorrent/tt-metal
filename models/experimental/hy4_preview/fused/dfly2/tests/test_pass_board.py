# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""One pass without the host (the WP8 row of hy4_specs/dfly2_device_spec.md; 3.1, 3.4 R3 / R4, 3.6, 3.7): the DFly2
drafter on the device in the SERVING form (PrefillDecodeModel(dfly=True, drafter=, attach_drafter=): the drafter's
state, D-in, the correction, the pass as traces queued with no host write between them: "section" (D-in with the
walk, the five draft layers, Z, A, B), "step" x S, "verify4"; or "verify2" alone when every block is one row wide).
The configuration is the checkpoint's: on tencent/Hy4 the ``hy4`` configuration (its backbone, its drafter, the
prefill stack at its latent eps), on the preview the mechanical one (the preview backbone, Hy4's drafter; the tables
of the preview's embedding: the machinery, not acceptance).

    mock (the serving form built with the drafter attached, the warm-up's four plain passes compile the forms; a few
    passes of the loop through the driver, every board-path host read once for its shape; nothing runs or compares):
        HY4_MOCK=1 pytest <this file>                     (HY4_DF8_LAYERS=78 for the 78 + 5 layer compile)
    board (the lead's; NOT run without HY4_DFLY2_BOARD=1):
        HY4_DFLY2_BOARD=1 [HY4_DF8_LAYERS=78 HY4_PDM_SHARED=1,..,45] pytest <this file>
    Both need HY4_DFLY_SHARD (shard 245), HY4_DFLY2_WEIGHTS (the drafter's conversion for the checkpoint: dense,
    halves, tables), HY4_HF_MODEL (the checkpoint), HY4_MOE_STREAMS (its expert streams). The walk and the packs are switched on here
    (HY4_DM_WALK=1, HY4_DM_PACK=1).

  test_e2    E2 (spec 3.0, the WP8 row): for 1 / 2 / 4 conversations (HY4_DF8_CONVS) of random prompts, each prefilled
        through the stack into the workbench and copied to TWO pool frames: the plain greedy text of every
        conversation (one row a conversation, a token a pass, ``decode``: the verify alone, no section) on the first
        frames, then the same conversations on the second frames through the walk's driver (``decode_blocks``) with
        blocks of 2 .. 7 rows on layouts that change every HY4_DF8_PHASE passes (a host-written pass with DRAFT rows
        behind each change) and, every HY4_DF8_PREFILL passes, a prefill pass of another prompt, a copy-out and a
        copy inside the pool between two decode passes (the pass behind them host-written, its drafts from the state
        the KV copies left: R1), every other pass queued ahead by the device's own walk. Asserted: every committed
        token of every conversation (>= HY4_DF8_TOKENS = 512 each) equals the plain greedy text; walk mismatches 0,
        fallbacks 0; no host write in front of a pass queued ahead (``ahead_writes`` 0: the drafts are the
        device's); passes of both kinds (host-written with DRAFT rows, the device's own) and passes with and without
        a section occurred; on a sample of passes (every HY4_DF8_SAMPLE-th, not queued ahead; the device at rest) the
        fed page's DRAFT rows equal the DRAFT page the steps left, the drop counter is 0 on every chip and the status
        is at rest; at the first prefill pass the kept rows and the five snapshots read bit-equal before the prefill
        pass and behind the copies (R1 in the serving form); behind every sampled pass with DRAFT rows that accepted
        drafts and every HY4_DF8_PROBE-th other sampled one a probe (DecodeModel.time_pass(3), as BoardEngine's probes): the fed page read again equals the pass's,
        status at rest, drop counter 0, and the text from there on still plain greedy. Reported: the passes by kind (host-written, of them with
        DRAFT rows, the device's own, with a section), tokens a pass, drafts accepted.
  test_pass_time (board only) the pass by layout: 1 x 6, 1 x 7, 4 + 4, 2 + 2 + 2 + 2, and 8 x 1, 4 x 1, 1 x 1 with the
        drafter's state on and off (DecodeModel.time_pass: the pass's traces replayed 20 times back to back behind one synchronize;
        state off: the verify without the snapshots' copies and the keep); logged as ``HY4_DF8 MEASURED_DFLY2 =
        {layout: (rows in use, conversations, ms, S, state)}``, the form of the plugin's pass_shape.MEASURED_DFLY2
        (pass_shape.fit_dfly), with spec 3.9's estimate beside it and U18's reading (T_state = 8 x 1 on - off: at or
        below 0.15 ms nothing changes). The contexts are short (prompts of a few hundred tokens), not AgentX's.
        The passes are timed with DecodeModel.time_pass, which replays the pass with every row forced (the tokens it
        ran): the conversations' KV rows stay right.
  test_timed_table_fits (host) a table with exactly test_pass_time's keys, made from spec 3.9's estimate, goes
        through pass_shape.fit_dfly and gives the estimate's terms back (the pasted table cannot break the import).

    HY4_DF8_LAYERS (6) HY4_DF8_SPLIT (tp8g4) HY4_DF8_TOKENS (512) HY4_DF8_CONVS ("1,2,4") HY4_DF8_HEAD (bf16 | bfp8)
    HY4_DF8_PHASE (24) HY4_DF8_PREFILL (60) HY4_DF8_SAMPLE (16) HY4_DF8_PROBE (4; 0: no probes)
Lines start with HY4_DF8.
"""

import os

import pytest
import torch
from loguru import logger

from models.experimental.hy4_preview.fused.dfly2 import section as SE
from models.experimental.hy4_preview.fused.dfly2 import weights as WT
from models.experimental.hy4_preview.fused.dfly2.tests import l1_budget as LB
from models.experimental.hy4_preview.fused.dfly2.tests import test_state_board as _TS
from models.experimental.hy4_preview.fused.model import walk as W
from models.experimental.hy4_preview.fused.model.program import ROWS, is_mock, worker_l1_size

LAYERS = int(os.environ.get("HY4_DF8_LAYERS", "6"))
SPLIT = os.environ.get("HY4_DF8_SPLIT", "tp8g4")
TOKENS = int(os.environ.get("HY4_DF8_TOKENS", "512"))
CONVS = [int(v) for v in os.environ.get("HY4_DF8_CONVS", "1,2,4").split(",") if v]
HEAD = os.environ.get("HY4_DF8_HEAD", "bf16")
PHASE = int(os.environ.get("HY4_DF8_PHASE", "24"))
PREFILL = int(os.environ.get("HY4_DF8_PREFILL", "60"))
SAMPLE = int(os.environ.get("HY4_DF8_SAMPLE", "16"))
PROBE = int(os.environ.get("HY4_DF8_PROBE", "4"))  # a probe (time_pass) behind every PROBE-th sampled pass; 0: none
BOARD = os.environ.get("HY4_DFLY2_BOARD") == "1"
SEQ = 16384  # the workbench and the longest conversation (two frames)
board_or_mock = pytest.mark.skipif(not (is_mock() or BOARD), reason="mock (HY4_MOCK=1) or HY4_DFLY2_BOARD=1")
board_only = pytest.mark.skipif(is_mock() or not BOARD, reason="the board only, with HY4_DFLY2_BOARD=1")

# the layouts of E2 by conversations (widths of the blocks in row order; every width 2 .. 7 occurs), each for PHASE
# passes, then the next (a layout change: the tables written, a host-written pass)
LAYOUTS = {
    1: [(7,), (2,), (5,), (3,), (6,), (4,)],
    2: [(4, 4), (2, 6), (3, 3), (7, 1), (5, 2)],
    4: [(2, 2, 2, 2), (3, 2, 2, 1), (1, 3, 2, 2), (2, 1, 1, 4)],
}
# the layouts of test_pass_time: name -> widths (spec 3.9's table, plus two plain layouts of other row counts: the
# plugin's pass_shape.fit_dfly solves base + row from the plain passes with the state on and needs at least two row
# counts; every plain layout is timed with the state on and off). test_timed_table_fits holds that on the host.
TIMED = {
    "1x6": (6,), "1x7": (7,), "4+4": (4, 4), "2+2+2+2": (2, 2, 2, 2), "8x1": (1,) * 8, "4x1": (1,) * 4, "1x1": (1,),
}  # fmt: skip


def _have_weights():
    out = os.environ.get("HY4_DFLY2_WEIGHTS")
    if not (out and os.path.isfile(os.path.join(out, WT.STAMP_FILE)) and os.environ.get("HY4_DFLY_SHARD")):
        return False
    import json

    parts = json.loads(open(os.path.join(out, WT.STAMP_FILE)).read()).get("parts", ())
    return all(p in parts for p in ("dense", "halves", "tables"))


weights = pytest.mark.skipif(
    not _have_weights(), reason="HY4_DFLY2_WEIGHTS (a conversion with dense, halves and tables), HY4_DFLY_SHARD"
)


class DBlock:
    """A block in DflyWalkDriver's terms (fused/model walk.py; the plugin's engine.Block)."""

    def __init__(self, rows, token, position, want=0, last=-1, src=-1, forced=()):
        self.rows, self.token, self.position = tuple(rows), int(token), int(position)
        self.want, self.last, self.src, self.start = int(want), int(last), src, 0
        self.drafts, self.forced = (), tuple(forced)


def build(mesh_device, monkeypatch):
    """The serving form with the drafter on the device (attach_drafter: inside the decode range, before the warm-up,
    which compiles and captures the pass's four traces). Returns (pdm, the program buffers' record, L1 a core)."""
    from models.experimental.hy4_preview.fused.model.prefill_decode_model import PrefillDecodeModel

    monkeypatch.setenv("HY4_DM_PACK", "1")
    monkeypatch.setenv("HY4_DM_WALK", "1")
    kw = dict(layers=LAYERS, max_positions=SEQ, dfly=True, keep_logits=False, mlp_split=SPLIT, shard_tables=True)
    kw.update(drafter=SE.Drafter(), attach_drafter=HEAD)
    if is_mock():
        from models.experimental.hy4_preview.fused.kv_store import device as kv_device
        from models.experimental.hy4_preview.fused.kv_store import frames as fr
        from models.experimental.hy4_preview.fused.projections import prepare as PP

        full = sum(PP.is_full(n) for n in range(LAYERS))
        lat = fr.Kind("latent", LAYERS, fr.LATENT.width, fr.LATENT.shard_bytes, fr.LATENT.row_stride)
        idx = fr.Kind("index", full, fr.INDEX.width, fr.INDEX.shard_bytes, 0)
        kw["stores"] = tuple(
            kv_device.allocate(mesh_device, fr.Store(kind, 1, SEQ // fr.FRAME_TOKENS).geometry, 1)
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
    with LB.ProgramBuffers(tuple(mesh_device.shape)) as buffers:
        pdm = PrefillDecodeModel(mesh_device, **kw)
    dm = pdm.dm
    assert dm._r4 and dm.walk and dm.drafter.per_pass, "the drafter on the device in the form of R4"
    return pdm, buffers, dm.st.l1_bytes()


def prompt_of(n, seed):
    g = torch.Generator().manual_seed(seed)
    return [int(v) for v in torch.randint(100, 100_000, (n,), generator=g)]


def prefill_to(pdm, ids, frames):
    """ids through the stack into the workbench (one pass), copied out to each pool frame of ``frames``."""
    pdm.prefill_bench(ids, 0, len(ids))
    for f in frames:
        pdm.copy_out([(0, int(f))])


def greedy(pdm, convs, n):
    """Plain greedy of every conversation (row i its first frame), one row and one token a pass: the verify alone
    (no block wider than one row: no section). Returns per conversation [token at N, N + 1, ..] (n + 1 tokens)."""
    pdm.set_tables([[c["ref"]] for c in convs] + [None] * (ROWS - len(convs)))
    out = [[] for _ in convs]
    tok = [c["ids"][-1] for c in convs]
    pos = [len(c["ids"]) - 1 for c in convs]
    for _ in range(n + 1):
        ids = pdm.decode([(i, tok[i], pos[i]) for i in range(len(convs))])
        for i, t in enumerate(ids):
            out[i].append(int(t))
            tok[i], pos[i] = int(t), pos[i] + 1
    return out


def at_rest(pdm):
    """(status, drop counter of every chip) with the device at rest."""
    dm = pdm.dm
    return dm.status(), dm.drafter.drops()


def state_image(pdm):
    """The drafter's state as the device holds it: the kept rows and the five snapshots (chip 0 and the root)."""
    dr = pdm.dm.drafter
    ds = dr.state
    snaps = [ds.snapshots.read(i, device=c) for i in range(len(ds.snapshots.tables)) for c in (0, pdm.dm.root)]
    return ds.keep.read_kept(), snaps


def same_state(a, b) -> bool:
    kept_a, snaps_a = a
    kept_b, snaps_b = b
    return bool(torch.equal(kept_a, kept_b)) and all(
        torch.equal(x[0], y[0]) and torch.equal(x[1], y[1]) for x, y in zip(snaps_a, snaps_b)
    )


def spec_loop(pdm, convs, tokens, record, phase=PHASE, prefill_every=PREFILL):
    """The conversations on their second frames by verify blocks through the walk's driver: the layouts of LAYOUTS in
    turn (PHASE passes each), a prefill pass and two KV copies every PREFILL passes, every pass that can queued ahead
    by the device's walk. ``record``: counters and the samples. Returns per conversation the committed tokens."""
    dm = pdm.dm
    root = dm.root
    layouts = LAYOUTS.get(len(convs)) or [tuple([max(1, ROWS // len(convs))] * len(convs))]
    m = tokens
    state = [
        dict(P=len(c["ids"]) - 1, token=c["ids"][-1], src=-1, out=[], last=len(c["ids"]) - 1 + m - 1) for c in convs
    ]
    n, layout, tables = 0, None, None
    other = prompt_of(256, 999)
    while any(len(s["out"]) < m for s in state):
        assert n < 40 * m, "the loop does not end"
        widths = layouts[(n // phase) % len(layouts)]
        if widths != layout:  # (a layout change: the tables by the rows of the layout; no pass in flight)
            assert not pdm.in_flight
            frames, first = [None] * ROWS, 0
            for c, w in zip(convs, widths):
                for r in range(first, first + w):
                    frames[r] = [c["spec"]]
                first += w
            pdm.set_tables(frames)
            layout, record["layouts"] = widths, record["layouts"] + 1
        blocks, first, live = [], 0, []
        for s, w in zip(state, widths):
            left = m - len(s["out"])
            if left > 0:
                k = max(1, min(w, left)) if s["src"] >= 0 else 1
                blocks.append(DBlock(range(first, first + k), s["token"], s["P"], w - 1, s["last"], s["src"]))
                live.append(s)
            first += w
        nxt = n + 1
        sample = n % SAMPLE == SAMPLE - 1
        prefill = nxt % prefill_every == 0
        ending = any(len(s["out"]) + len(b.rows) >= m for s, b in zip(live, blocks))
        same = layouts[(nxt // phase) % len(layouts)] == widths
        ahead = same and not (sample or prefill or ending)
        results = pdm.decode_blocks(blocks, ahead=ahead)
        for s, b, (a, toks, _) in zip(live, blocks, results):
            s["out"] += list(toks[: m - len(s["out"])])
            s["P"], s["token"], s["src"] = s["P"] + a + 1, toks[-1], b.rows[0] + a
            record["drafts"] += len(b.rows) - 1
            record["accepted"] += a
        for s in state:  # (a conversation that did not run in this pass has no draft state, R3)
            if s not in live:
                s["src"] = -1
        record["passes"] += 1
        if sample and not pdm.in_flight and not is_mock():
            # (the device at rest behind the pass's read: the fed page against the DRAFT page the steps left, on the
            # pass's DRAFT rows as the host's mirror has them)
            _, positions, kinds, _ = dm._dfly_pass
            fed = dm.rpack.read_slot(1, chip=root, n=16)
            drafts = dm.wpack.read_slot(1, chip=root, n=ROWS)
            rows = [r for r in range(ROWS) if kinds[r] == W.KIND_DRAFT and positions[r] < W.IDLE_FROM]
            bad = [(r, fed[r], drafts[r]) for r in rows if int(fed[r]) != int(drafts[r])]
            status, drops = at_rest(pdm)
            record["samples"] += 1
            record["sample_rows"] += len(rows)
            if bad or status or any(drops):
                record["failed"].append(
                    f"pass {n}: fed / DRAFT page {bad[:4]}, drops {drops}, status {str(status)[:160]}"
                )
            accepted = any(a > 0 and len(b.rows) > 1 for b, (a, _, _) in zip(blocks, results))
            if PROBE and rows and (accepted or record["samples"] % PROBE == 0) and dm._r4_ready():
                # (a probe behind a pass with DRAFT rows, every one that accepted drafts (the case where a replay that
                # fed other drafts would rewrite committed KV rows; rare in the mechanical configuration) and every
                # PROBE-th sampled one, as BoardEngine's probes run: the pass's traces replayed
                # with every row forced to what it ran (walk.dfly_probe_page); the replays feed what the pass fed,
                # the device stays at rest, and the text from here on must still be plain greedy)
                ms = dm.time_pass(3)
                again = dm.rpack.read_slot(1, chip=root, n=16)
                status, drops = at_rest(pdm)
                record["probes"] += 1
                record["probes_accepted"] += accepted
                if [int(v) for v in again] != [int(v) for v in fed] or status or any(drops):
                    record["failed"].append(
                        f"pass {n}: probe ({ms:.3f} ms) fed {list(again)[:16]} against the pass's {list(fed)[:16]}, "
                        f"drops {drops}, status {str(status)[:160]}"
                    )
        if prefill and any(len(s["out"]) < m for s in state):
            assert not pdm.in_flight
            before = None if is_mock() or record["r1"] is not None else state_image(pdm)
            prefill_to(pdm, other, [convs[0]["scratch"]])
            pdm.copy_pool([(convs[0]["scratch"], convs[0]["scratch2"])])
            record["prefills"] += 1
            if before is not None:
                record["r1"] = same_state(before, state_image(pdm))
        n += 1
    if pdm.in_flight:
        pdm.drop_flight()
    return [s["out"] for s in state]


# ---------------------------------------------------------------------------------------------------------------
@_TS.serving
@board_or_mock
@weights
@pytest.mark.timeout(0)
def test_e2(mesh_device, monkeypatch):
    pdm, buffers, l1 = build(mesh_device, monkeypatch)
    dm = pdm.dm
    dr = dm.drafter
    label = f"[{LAYERS} layers, {dr.n} draft layers, step head {HEAD}, the serving form]"
    try:
        budget = LB.report(mesh_device, buffers, worker_l1_size(_TS.SERVING_RING))
        # (the mock: every draft is "right" (ids and drafts read 0), a few passes a conversation, every stage of
        # HY4_DF8_CONVS; layouts change every 2 passes and a prefill pass with its copies every 3, so that every path
        # of the loop is taken once)
        tokens = TOKENS if not is_mock() else 40
        phase, prefill_every = (PHASE, PREFILL) if not is_mock() else (2, 3)
        failed, lines = [], []
        # (pool frames: every stage starts again at frame 1 (frame 0 left alone): C conversations take two frames each
        # (plain, speculative) and the scratch pair two more; the pool of this form is pool_for's (16 frames at
        # max_positions 16384 on the board as on the mock), so the widest stage must fit before the first pass)
        need = 1 + 2 * max(CONVS) + 2
        assert need <= pdm.pool_frames, f"E2 needs pool frames 0 .. {need - 1}, the pool has {pdm.pool_frames}"

        def done(line):  # (a stage's line logged as the stage ends: a later stage's failure does not lose it)
            lines.append(line)
            logger.info(f"HY4_DF8 E2 {label}: {line}")

        for C in CONVS:
            frame = 1
            convs = []
            for i in range(C):
                ids = prompt_of(200 + 61 * i + 7 * C, 100 * C + i)
                c = dict(ids=ids, ref=frame, spec=frame + 1)
                frame += 2
                prefill_to(pdm, ids, [c["ref"], c["spec"]])
                convs.append(c)
            convs[0]["scratch"], convs[0]["scratch2"] = frame, frame + 1
            frame += 2
            text = greedy(pdm, convs, tokens)
            before = dict(dm.walk_stats())
            ahead_writes = dm.ahead_writes
            record = dict(layouts=0, passes=0, drafts=0, accepted=0, samples=0, sample_rows=0, prefills=0, r1=None)
            record["probes"] = record["probes_accepted"] = 0
            record["failed"] = []
            out = spec_loop(pdm, convs, tokens, record, phase, prefill_every)
            c = {k: v - before.get(k, 0) for k, v in dm.walk_stats().items() if isinstance(v, int)}
            written = dm.ahead_writes - ahead_writes
            committed = sum(len(o) for o in out)
            if is_mock():
                # (every host read of the board path once, for its shape: the mock executes reads of device buffers)
                shapes = dict(
                    fed=len(dm.rpack.read_slot(1, chip=dm.root, n=16)),
                    drafts=len(dm.wpack.read_slot(1, chip=dm.root, n=ROWS)),
                    kept=tuple(state_image(pdm)[0].shape),
                    snaps=len(state_image(pdm)[1]),
                    drops=len(dr.drops()),
                    status=len(dm.status()),
                )
                # (the probe's page as time_pass builds it, on the last pass's mirror: the mock has no fed page, so
                # the one the mirror implies, DRAFT rows feeding 0)
                tokens_m, positions_m, kinds_m, _ = dm._dfly_pass
                fed_m = W.dfly_fed(tokens_m, kinds_m, [0] * ROWS) + [int(p) for p in positions_m]
                probe = W.dfly_probe_page(dm._dfly_pass, fed_m, dm._walk_page[16:24], dm._walk_page[24:32])
                shapes["probe"] = tuple(len(v) for v in probe[:3])
                # (the programs of every trace form, as a capture records them: launched once on the mock)
                for form in ("section", "step", "verify4", "verify2", "verify2_nostate"):
                    dm._r4_form(form)
                done(
                    f"{C} conversation(s): {record['passes']} passes, {record['layouts']} layouts, {record['prefills']} "
                    f"prefill passes, walk {c}, reads {shapes}"
                )
                continue
            same = [o == t[: len(o)] and len(o) == tokens for o, t in zip(out, text)]
            if not all(same):
                bad = [
                    (i, next((k for k, (x, y) in enumerate(zip(o, t)) if x != y), None), len(o))
                    for i, (o, t) in enumerate(zip(out, text))
                    if o != t[: len(o)] or len(o) != tokens
                ]
                failed.append(
                    f"{C} conversation(s): committed tokens differ from plain greedy (conv, first, len) {bad}"
                )
            if c.get("mismatch") or c.get("fallback") or written:
                failed.append(f"{C} conversation(s): walk {c}, host writes in front of passes queued ahead {written}")
            if not (c.get("device", 0) > 0 and c.get("host_draft", 0) > 0 and c.get("section", 0) > 0):
                failed.append(f"{C} conversation(s): passes of every kind wanted, walk {c}")
            if record["prefills"] and record["r1"] is not True:
                failed.append(
                    f"{C} conversation(s): the drafter's state across a prefill pass and KV copies {record['r1']}"
                )
            if record["samples"] == 0 or record["sample_rows"] == 0:
                failed.append(f"{C} conversation(s): no sampled pass with DRAFT rows ({record['samples']} samples)")
            if PROBE and record["probes"] == 0:
                failed.append(f"{C} conversation(s): no probe behind a sampled pass with DRAFT rows")
            failed += [f"{C} conversation(s): {f}" for f in record["failed"]]
            done(
                f"{C} conversation(s): {committed} tokens committed == plain greedy {all(same)}; {record['passes']} "
                f"decode passes ({committed / max(1, record['passes']):.2f} tokens a pass), host-written "
                f"{c.get('host', 0)} (with DRAFT rows {c.get('host_draft', 0)}), the device's own {c.get('device', 0)}, "
                f"with a section {c.get('section', 0)}; drafts {record['drafts']}, accepted {record['accepted']}; "
                f"layouts {record['layouts']}, prefill passes {record['prefills']} (state across them bit-equal "
                f"{record['r1']}); walk mismatches {c.get('mismatch', 0)}, fallbacks {c.get('fallback', 0)}, host writes "
                f"ahead {written}; sampled {record['samples']} passes, {record['sample_rows']} DRAFT rows: fed == DRAFT "
                f"page; probes {record['probes']}, of them behind accepted drafts {record['probes_accepted']} (fed again == "
                f"fed, text still greedy)"
            )
        status, drops = (None, None) if is_mock() else at_rest(pdm)
        logger.info(
            f"HY4_DF8 E2 {label}: L1 tensors a core {l1} B; the serving ring {budget}; drop counter {drops}; status "
            f"{str(status)[:200] or 'at rest'}; trace forms {sorted(dm._r4_traces) or sorted(dm._r4_ran)}"
        )
        if is_mock():
            assert budget["margin"] >= 0, budget
            assert len(lines) == len(CONVS), lines
            assert set(dm._r4_ran) >= {"section", "step", "verify4", "verify2"}, dm._r4_ran
            return
        if status or any(drops):
            failed.append(f"at the end: drops {drops}, status {str(status)[:200]}")
        assert not failed, "; ".join(failed[:10])
    finally:
        pdm.close()


# ---------------------------------------------------------------------------------------------------------------
@_TS.serving
@board_only
@weights
@pytest.mark.timeout(0)
def test_pass_time(mesh_device, monkeypatch):
    pdm, _, _ = build(mesh_device, monkeypatch)
    dm = pdm.dm
    measured, est = {}, {}
    try:
        convs = []
        for i in range(ROWS):
            ids = prompt_of(300 + 13 * i, 700 + i)
            convs.append(dict(ids=ids, spec=1 + i))
            prefill_to(pdm, ids, [1 + i])
        state = {i: dict(P=len(c["ids"]) - 1, token=c["ids"][-1], src=-1) for i, c in enumerate(convs)}
        for name, widths in TIMED.items():
            frames, first = [None] * ROWS, 0
            for i, w in enumerate(widths):
                for r in range(first, first + w):
                    frames[r] = [convs[i]["spec"]]
                first += w
            pdm.set_tables(frames)
            for _ in range(3):  # (the first pass of a layout is host-written; every block at its width from then on)
                blocks, first = [], 0
                for i, w in enumerate(widths):
                    s = state[i]
                    k = w if s["src"] >= 0 else 1
                    blocks.append(DBlock(range(first, first + k), s["token"], s["P"], w - 1, s["P"] + 4096, s["src"]))
                    first += w
                for i, (b, (a, toks, _)) in enumerate(zip(blocks, pdm.decode_blocks(blocks, ahead=False))):
                    state[i].update(P=state[i]["P"] + a + 1, token=toks[-1], src=b.rows[0] + a)
                for i in range(len(widths), ROWS):
                    state[i]["src"] = -1
            steps = max(widths) - 1
            assert dm.drafter.steps == steps and all(len(b.rows) == w for b, w in zip(blocks, widths))
            ms = dm.time_pass(20)
            measured[name] = (sum(widths), len(widths), round(ms, 4), steps, True)
            if steps == 0:
                off = dm.time_pass(20, state=False)
                measured[name + " state off"] = (sum(widths), len(widths), round(off, 4), 0, False)
        status, drops = at_rest(pdm)
    finally:
        pdm.close()
    logger.info(f"HY4_DF8 MEASURED_DFLY2 = {measured!r}")
    try:
        from models.experimental.hy4_preview.fused.serve import pass_shape as PS

        logger.info(f"HY4_DF8 fit_dfly(MEASURED_DFLY2) = {PS.fit_dfly(measured, 'measured')}")
    except (ImportError, AttributeError, AssertionError) as e:
        logger.info(f"HY4_DF8 fit_dfly(MEASURED_DFLY2): not available or refused: {str(e)[:120]}")
    try:  # (the plugin's pass shape: spec 3.9's estimate beside the measurement; not needed for the measurement)
        from models.experimental.hy4_preview.fused.serve import pass_shape as PS

        for key, (rows, _, _, steps, on) in measured.items():
            est[key] = round(PS.DFLY2_ESTIMATE.pass_ms(rows, steps + 1, on), 2)
    except (ImportError, AttributeError) as e:
        est = f"not available: {str(e)[:80]}"
    t_state = measured["8x1"][2] - measured["8x1 state off"][2]
    logger.info(
        f"HY4_DF8 pass time [{LAYERS} layers, the serving form, short contexts]: {measured}; spec 3.9's estimate (78 "
        f"layers, AgentX contexts) {est}; T_state (8 x 1, on - off) {t_state:.4f} ms: U18 "
        f"{'nothing changes (<= 0.15 ms)' if t_state <= 0.15 else 'above 0.15 ms: the copies go first (spec 3.9)'}; "
        f"drop counter {drops}; status {str(status)[:200] or 'at rest'}"
    )
    assert not status and not any(drops), (status, drops)


# ---------------------------------------------------------------------------------------------------------------
def test_timed_table_fits():
    """The table test_pass_time logs (its keys exactly, the values from spec 3.9's estimate) through the plugin's
    pass_shape.fit_dfly: it must determine every term, or the pasted MEASURED_DFLY2 breaks the module's import."""
    PS = pytest.importorskip("models.experimental.hy4_preview.fused.serve.pass_shape")
    truth = PS.DFLY2_ESTIMATE
    table = {}
    for name, widths in TIMED.items():
        rows, steps = sum(widths), max(widths) - 1
        table[name] = (rows, len(widths), truth.pass_ms(rows, steps + 1, True), steps, True)
        if steps == 0:
            table[name + " state off"] = (rows, len(widths), truth.pass_ms(rows, 1, False), 0, False)
    got = PS.fit_dfly(table, "measured")
    for term in ("base_ms", "row_ms", "state_ms", "d0_ms", "d_row_ms", "d_step_ms"):
        assert getattr(got, term) == pytest.approx(getattr(truth, term), abs=2e-3), (term, got, truth)

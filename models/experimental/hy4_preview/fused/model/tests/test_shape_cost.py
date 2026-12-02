# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""What a decode pass costs on the device by the rows in use and their layout as blocks: ONE build of the serving
form's decode model (DecodeModel(tables=True, mtp=True) with the block input on the device, two draft steps, the
range form, chain "rows", inputs on the device; HY4_SHAPE_DRAFT=0: the plain model without the MTP layer), 8
conversations of different texts fed HY4_SHAPE_FEED positions (default 2,100: every row's context above the top-k),
then for each layout of HY4_SHAPE_LAYOUTS one pass through ``decode_blocks`` and the pass's trace 20 times back to
back behind one synchronize, three times (DecodeModel.time_pass: every replay the same rows, tokens and positions).

    HY4_MOCK=1 HY4_DM_LAYERS=6 HY4_DM_SPLIT=tp8g4 pytest <this file>
    HY4_DM_LAYERS=6 HY4_DM_SPLIT=tp8g4 pytest <this file> -x

A layout is the widths of its blocks, "+" between them: "1+1" two conversations a row each, "4" one conversation on
four rows, "2+2+2" three conversations of two rows; the blocks take the token rows from row 0 on (HY4_SHAPE_SPREAD=1:
a second sweep with the blocks spread over the 8 rows, to see whether the place of a live row matters); the rows
behind them idle the way the serving loop leaves them (no token: position idle, context 0, the MLP half's mask).
Behind the passes of the layouts 1, 2, 4, 2+2 and 8 x 1 the draft tail is also timed alone (traces of their own: the
whole tail, and the fill without the draft steps): what a pass would save that needs no drafts, or one draft only.
Conversation c's block runs the positions FEED - 10 .. of its text (committed tokens the feed wrote: the pass
rewrites those rows with the same values, so a layout's pass does not depend on the layouts before it).

HY4_SHAPE_CONTEXTS ("": the fed form above; "agentx": the eight contexts of AGENTX_SHAPE.md; or eight numbers): the
conversations are NOT fed: the key store is filled by the host with random keys (a chip's keys: one random block
rolled by the chip's index), the latent store stays zero, and conversation c is bound at its context. The scan
then reads the keys of that many positions, the selection is 2,048 positions spread over the context (64 a chip,
as a real long conversation's; the fed form has 128 on half the chips and none on the others), the row readers read
zero rows there: the pass's TIME at the real shape, nothing of its values. The conversations in context order:
median first, the longest (535,958) last, so only layouts with 8 conversations hold it; HY4_SHAPE_MAXPOS
(786,432: the serving form's) positions a row.

HY4_SHAPE_LIVES ("0"; "0,1": two builds in one job, before and after): the model as it is / with HY4_ATTN_LIVE=1;
the other forms are in FORMS below ("0,L,3": every switch off, the second fabric link alone, all three switches: the
job of record of the composed form). Every build sets HY4_ATTN_LIVE, HY4_DM_TAIL_SPLIT and HY4_LINK2 itself.
HY4_SHAPE_OUT=<path prefix>: the table as <prefix>_live<form>.json.

Added by goal50/x4 (the draft tail in the serving form; all off unless set):
HY4_SHAPE_TAIL_AT (layouts, as HY4_SHAPE_LAYOUTS): behind which layouts' passes the draft tail is timed alone.
HY4_SHAPE_TAIL_MAP=1: there also the tail's parts as traces of their own (the fill without its head, the fill with
    the first draft step) and the model's own split traces as the serving loop queues them (fill; fill | steps).
HY4_SHAPE_TIMING=1: the timing build (Stack(timing=True)) and, behind those layouts, THE MTP LAYER'S STAGES from the
    stamps on the root's clock, for the fill and for each draft step: one trace a boundary (the pass | the tail up to
    its P1, its P2, its MLP program, its head), run once, as test_step_map.py's BOUNDS does for a backbone layer.
    Not for a job of record: the stamps are in the kernels.
HY4_SHAPE_CONTEXTS2 (eight numbers) with HY4_SHAPE_LAYOUTS2 (default 8 x 1): a second sweep of the SAME build with the
    conversations bound at these contexts (e.g. eight equal ones: what the one long row of AgentX's list costs).

HY4_SHAPE_STORES ("": the model's own stores, 8 slots of HY4_SHAPE_MAXPOS positions for the latent rows and for the
    keys, a conversation on the frames of its slot): one build a value in the SAME job, each
    "<positions a row>:<key slots>:<pool frames>": the stores handed in as the serving form's POOL (the latent rows
    a frame-major pool of that many frames, the keys <key slots> slots of the longest conversation: 8 = the form
    without PrefillDecodeModel's key_slots, "auto" = the fewest that hold the pool), conversation c on consecutive
    pool frames behind conversation c - 1's. "786432:8:192,1048576:auto:192": the serving form's stores as they are
    against one conversation of 1,048,576 with the key store sized by the pool, like for like.

Lines start with HY4_SHAPE. The last line is a table: layout, live rows, conversations, ms (min of three), the
expert union of the last MoE layer.
"""

import json
import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.model import program as MP
from models.experimental.hy4_preview.fused.model.program import ROWS, is_mock
from models.experimental.hy4_preview.fused.model.tests import test_decode_model as TD
from models.experimental.hy4_preview.fused.serve.engine import Block
from models.experimental.hy4_preview.tt import prefill_bridge as pb

MESH = (8, 4)
FEED = int(os.environ.get("HY4_SHAPE_FEED", "2100"))
DRAFT = os.environ.get("HY4_SHAPE_DRAFT", "1") == "1"
STEPS = int(os.environ.get("HY4_SHAPE_STEPS", "2"))
SPREAD = os.environ.get("HY4_SHAPE_SPREAD", "0") == "1"
RING = int(os.environ.get("HY4_RING_EXTRA", "0"))  # (the serving form runs on the default ring)
WEIGHTS = os.environ.get("HY4_MTP_TABLE_DIR", "generated/hy4_preview/weights/mtp")
OUT = os.environ.get("HY4_SHAPE_OUT", "")
DEFAULT = (
    "1,1+1,1+1+1,1+1+1+1,1+1+1+1+1+1,1+1+1+1+1+1+1+1,2,3,4,2+2,3+3,4+4,2+2+2,2+2+2+2,4+2,4+2+2,4+1+1,2+1,2+1+1,3+1"
)
LAYOUTS = [tuple(int(w) for w in s.split("+")) for s in os.environ.get("HY4_SHAPE_LAYOUTS", DEFAULT).split(",") if s]
REPLAYS = int(os.environ.get("HY4_SHAPE_REPLAYS", "20"))
# the draft tail alone, measured behind the pass of these layouts (HY4_SHAPE_TAIL=0: not at all)
TAIL = os.environ.get("HY4_SHAPE_TAIL", "1") == "1"
_at = os.environ.get("HY4_SHAPE_TAIL_AT", "1,2,4,2+2,1+1+1+1+1+1+1+1")
TAIL_AT = [tuple(int(w) for w in s.split("+")) for s in _at.split(",") if s]
TAIL_MAP = os.environ.get("HY4_SHAPE_TAIL_MAP", "0") == "1"
TIMING = os.environ.get("HY4_SHAPE_TIMING", "0") == "1"
# HY4_SHAPE_ANSWERS (with contexts; default "80"): how many positions of a conversation the MTP layer has entries for
# below its context ("all": every position, the range's 2,048: a prompt whose entries the prefill stack's MTP level
# wrote, goal50/draft/PROMPT_ENTRIES.md). Several values: the sweep once for each, in turn, HY4_SHAPE_ROUNDS times in
# the SAME build (the same traces: only the chips' starts page differs).
ANSWERS = [v for v in os.environ.get("HY4_SHAPE_ANSWERS", "80").split(",") if v]
ROUNDS = int(os.environ.get("HY4_SHAPE_ROUNDS", "2" if len(ANSWERS) > 1 else "1"))
_ANSWER = [ANSWERS[0]]  # (the sweep's value now)


def answer_start(context: int) -> int:
    return 0 if _ANSWER[0] == "all" else max(int(context) - int(_ANSWER[0]), 0)


CYCLE_US = 1.0 / 1350
TRACE_REGION = 64 << 20
galaxy = pytest.mark.parametrize(
    "device_params, mesh_device",
    [(dict(pb.device_params(), trace_region_size=TRACE_REGION, worker_l1_size=MP.worker_l1_size(RING)), MESH)],
    indirect=True,
    ids=["8x4"],
)


def rows_of(layout, spread=False):
    """The token rows of each block of a layout: from row 0 on, or spread over the 8 rows."""
    assert sum(layout) <= ROWS, layout
    if not spread:
        out, r = [], 0
        for w in layout:
            out.append(tuple(range(r, r + w)))
            r += w
        return out
    gap = (ROWS - sum(layout)) // len(layout)
    out, r = [], 0
    for w in layout:
        out.append(tuple(range(r, r + w)))
        r += w + gap
    return out


def pool_stores(mesh_device, positions, key_slots, pool):
    """The serving form's two stores (PrefillDecodeModel._make_pool), allocated and zeroed here: the latent rows a
    frame-major pool of ``pool`` frames (with the MTP layer's slot in the draft form), the keys ``key_slots`` slots
    ("auto": the fewest that hold the pool) of ``positions``."""
    from models.experimental.hy4_preview.fused.kv_store import device as kv_device
    from models.experimental.hy4_preview.fused.kv_store import frames as fr
    from models.experimental.hy4_preview.fused.projections import prepare as PP

    n, cap = TD.LAYERS, -(-positions // fr.FRAME_TOKENS)
    full = sum(PP.is_full(k) for k in range(n))
    lat = fr.Kind("latent", n + int(DRAFT), fr.LATENT.width, fr.LATENT.shard_bytes, fr.LATENT.row_stride)
    idx = fr.Kind("index", full, fr.INDEX.width, fr.INDEX.shard_bytes, 0)
    slots = fr.key_slots_for(pool, cap) if key_slots == "auto" else int(key_slots)
    stores = (fr.Store(lat, pool, 1), fr.Store(idx, slots, cap))
    assert pool <= stores[1].frames, (pool, slots, cap)
    tensors = tuple(kv_device.allocate(mesh_device, st.geometry, st.slots) for st in stores)
    ttnn.synchronize_device(mesh_device)
    for t in tensors:
        kv_device.zero_fill(t)
    ttnn.synchronize_device(mesh_device)
    return tensors


def conv_frames(model, c):
    """The pool frames of conversation c: the frames of slot c of the model's own stores; with the stores as a pool
    (HY4_SHAPE_STORES) consecutive frames behind conversation c - 1's, as many as its context (or the feed) needs."""
    if getattr(model, "shape_pool", None) is None:
        return model.identity_frames(c)
    from models.experimental.hy4_preview.fused.kv_store import frames as fr

    fits = lambda v: v + 16 < model.max_positions  # (a second context the build's rows do not hold is not run)
    need = [
        fr.frames_for((max(v for v in _CONTEXTS_ALL[k] if fits(v)) if _CONTEXTS_ALL else FEED) + 64)
        for k in range(ROWS)
    ]
    first = sum(need[:c])
    assert first + need[c] <= model.shape_pool, (need, model.shape_pool)
    return list(range(first, first + need[c]))


def build(mesh_device, store=None):
    kw = dict(
        layers=TD.LAYERS, max_positions=MAXPOS, trace=True, mlp_split=TD.SPLIT, check_every=0, tables=True, feed=True
    )
    if store is not None:
        positions, key_slots, pool = store
        kw.update(max_positions=positions, stores=pool_stores(mesh_device, positions, key_slots, pool))
    model = _build(mesh_device, kw)
    model.shape_pool = None if store is None else store[2]
    return model


def _build(mesh_device, kw):
    if not DRAFT:
        from models.experimental.hy4_preview.fused.model.decode_model import DecodeModel

        return DecodeModel(mesh_device, **kw)
    from models.experimental.hy4_preview.fused.mtp import block_input as BI
    from models.experimental.hy4_preview.fused.mtp.spec_model import HIDDEN, SpecDecodeModel
    from models.experimental.hy4_preview.fused.projections import prepare as PP

    model = SpecDecodeModel(mesh_device, **kw)
    parts = BI.Parts()
    if is_mock():
        table = torch.zeros(model.vocab, HIDDEN, dtype=torch.bfloat16)
    else:
        table = BI.token_table(parts, PP.checkpoint_tensors(["model.embed_tokens.weight"])[0], WEIGHTS)
    model.set_draft_input(BI.DeviceBlockInput(model, parts, table), steps=STEPS, ranges=True, chain="rows")
    model.set_draft_starts([0] * ROWS)
    return model


def union_of(model, rows):
    """The expert union of the last backbone MoE layer's picks over the live rows (the root's picks buffer)."""
    st = model.st
    state = st.layers[model.layers - 1]
    if state.mlp.dense:
        return None
    picks = ttnn.to_torch(ttnn.get_device_tensors(state.mlp.op.picks)[st.topo.chip(st.topo.root)])
    ids = (picks.to(torch.int32) & 0xFFFF)[:ROWS, :8]
    return len({int(v) for r in rows for v in ids[r].tolist()} - {0xFFFF})


def one_pass(model, feeds, layout, spread, bases, contexts=None):
    """One pass of the layout through decode_blocks (or step, a model without drafts): conversation c's block from
    position bases[c] on. Returns the live rows."""
    blocks_rows = rows_of(layout, spread)
    frames = [conv_frames(model, r) for r in range(ROWS)]  # (an idle row keeps a slot no block uses)
    used = set(range(len(layout)))
    free = [s for s in range(ROWS) if s not in used]
    table = [None] * ROWS
    for c, rows in enumerate(blocks_rows):
        for r in rows:
            table[r] = frames[c]
    for r in range(ROWS):
        if table[r] is None:
            table[r] = frames[free.pop()]
    model.set_tables(table)
    live = [r for rows in blocks_rows for r in rows]
    contexts = contexts or CONTEXTS
    if contexts and model.draft_block is not None:  # (the MTP layer has entries of the answer so far: 80 positions)
        starts = [0] * ROWS
        for c, rows in enumerate(blocks_rows):
            for r in rows:
                starts[r] = answer_start(contexts[c])
        model.set_draft_starts(starts)
    at = lambda c, j: feeds[c][bases[c] % 2048 + j]  # (a token of the conversation's text; any token will do)
    if model.draft_block is not None:
        # (what a block wants: every draft a pass makes, as the serving loop asks today; with the steps on demand
        # the drafts a block of this width can use, at least one)
        want = lambda rows: max(len(rows) - 1, 1) if model.tail_split else model.max_block - 1
        blocks = [
            Block(rows, at(c, 0), bases[c], tuple(at(c, j) for j in range(1, len(rows))), want(rows))
            for c, rows in enumerate(blocks_rows)
        ]
        model.decode_blocks(blocks)
    else:
        tokens, positions = [None] * ROWS, [0] * ROWS
        for c, rows in enumerate(blocks_rows):
            for j, r in enumerate(rows):
                tokens[r], positions[r] = at(c, j), bases[c] + j
                model.bind_row(r, bases[c] + j)
        advance = [1] * ROWS
        for rows in blocks_rows:
            for r in rows:
                advance[r] = len(rows)
        model.set_advance(advance)
        model.step(tokens, positions)
    return live


def tail_ms(model):
    """ms of the draft tail of the LAST pass alone, as traces of their own (20 replays behind one synchronize, three
    times): (the whole tail: block input, MTP layer, draft head, then the draft steps; the fill alone: without the
    steps). The steps' pages advance with every replay (their RoPE tiles move on; nothing else reads them): the
    device-held inputs are marked unknown behind it, so the next pass writes them again."""
    from models.experimental.hy4_preview.fused.model.program import Stack

    mesh = model.mesh

    def fill():
        model.draft_block.launch(model.ids_out)
        Stack.launch(model.draft_programs)
        model.draft_head.launch(model.draft_ids, None)

    out = []
    for launch in (model._draft_tail, fill):
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        launch()
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
        times = []
        for _ in range(3):
            ttnn.synchronize_device(mesh)
            t0 = time.perf_counter()
            for _ in range(REPLAYS):
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            times.append(1e3 * (time.perf_counter() - t0) / REPLAYS)
        ttnn.release_trace(mesh, trace)
        out.append(round(min(times), 3))
    model._foreign = True
    return tuple(out)


def us(a, b):
    """b - a on a chip's wall clock, signed (a stamp of a stage that did not run is 0 or stale)."""
    d = (int(b) - int(a)) & 0xFFFFFFFF
    return (d - (1 << 32) if d >= 1 << 31 else d) * CYCLE_US


def tail_parts(model):
    """The draft tail's launches in order, as (name, callable): the fill's block input, P1, P2, MLP program, head,
    then the same five of each draft step (after the model's first pass: _draft_tail built the programs)."""
    from models.experimental.hy4_preview.fused.model.program import Stack

    block = model.draft_block
    assert len(model.draft_programs) == 3, [p[0] for p in model.draft_programs]
    one = lambda p: (lambda: Stack.launch([p]))
    parts = [("block", lambda: block.launch(model.ids_out))]
    parts += [(n, one(p)) for n, p in zip(("p1", "p2", "mlp"), model.draft_programs)]
    parts.append(("head", lambda: model.draft_head.launch(model.draft_ids, None)))
    ids = model.draft_ids
    for i, step in enumerate(model.draft_steps):
        assert len(step["programs"]) == 3
        parts.append((f"s{i + 1}.block", lambda i=i, ids=ids, step=step: block.launch_step(i, ids, step=step["sin"])))
        parts += [(f"s{i + 1}.{n}", one(p)) for n, p in zip(("p1", "p2", "mlp"), step["programs"])]
        ids = step["ids"]
        parts.append((f"s{i + 1}.head", lambda ids=ids: model.draft_head.launch(ids, None)))
    return parts


def _timed(mesh, queue):
    """ms of ``queue()`` (which queues traces, non-blocking) a call: 20 calls behind one synchronize, least of three."""
    times = []
    for _ in range(3):
        ttnn.synchronize_device(mesh)
        t0 = time.perf_counter()
        for _ in range(REPLAYS):
            queue()
        ttnn.synchronize_device(mesh)
        times.append(1e3 * (time.perf_counter() - t0) / REPLAYS)
    return round(min(times), 3)


def tail_map(model, label):
    """The draft tail of the LAST pass in parts, each a trace of its own replayed as tail_ms replays the whole tail
    (only parts that end where a program set is complete: behind an MLP program or a head), and the model's own
    split traces as the serving loop queues them."""
    mesh = model.mesh
    parts = tail_parts(model)
    cuts = [("the fill without its head (block input, P1, P2, MLP program)", 4), ("the fill", 5)]
    if model.draft_steps and model._tail_ran >= 2:  # (the steps' pages are the pass's only when the pass ran them)
        cuts += [("the fill and step 1 without its head", 9), ("the fill and step 1", 10)]
        if len(model.draft_steps) > 1:
            cuts += [("the fill, step 1 and step 2 without its head", 14), ("the whole tail", 15)]
    out = []
    for name, n in cuts:
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        for _, launch in parts[:n]:
            launch()
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
        out.append((name, _timed(mesh, lambda: ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False))))
        ttnn.release_trace(mesh, trace)
    served = ""
    if model._tail_traces is not None:
        fill, steps = model._tail_traces["fill"], model._tail_traces["steps"]
        f_ms = _timed(mesh, lambda: ttnn.execute_trace(mesh, fill, cq_id=0, blocking=False))
        served = f"; the model's own split traces: fill {f_ms} ms"
        if model._tail_ran >= 2:

            def both():
                ttnn.execute_trace(mesh, fill, cq_id=0, blocking=False)
                ttnn.execute_trace(mesh, steps, cq_id=0, blocking=False)

            served += f", fill | steps {_timed(mesh, both)} ms"
    model._foreign = True
    status = model.status()
    logger.info(
        f"HY4_SHAPE {label} TAIL MAP (traces of the tail's parts alone, ms, {REPLAYS} replays, least of three; level "
        f"of the pass {model._tail_ran}): "
        + "; ".join(f"{name} {ms}" for name, ms in out)
        + served
        + f"; status {status or 'at rest'}"
    )
    assert not status, status
    return out


def tail_stamps(model, label):
    """HY4_SHAPE_TIMING=1: the MTP layer's stages on the ROOT's clock, for the fill and each draft step the last pass
    ran. One trace a boundary, each the pass (IN | layers | HEAD) and the tail up to that boundary, run ONCE with
    the pass's rows, tokens and positions held (time_pass's preparation): the head before leaves "every list in" and
    "ids written" on the root's hub (the gather's hub kernel stamps the other three words), the gather its reduce
    core's stamps, P1 its site's and hubs' (read from the trace that ends with it, then the set's words are zeroed
    as test_step_map.py does), P2 its merge core's first stamp, the MLP program and the head theirs."""
    from types import SimpleNamespace

    from models.experimental.hy4_preview.fused.layer_attn import program as A
    from models.experimental.hy4_preview.fused.model import ends_fused as EF

    st, mesh = model.st, model.mesh
    mt, root, hub = st.mt, st.topo.root, tuple(st.hub)
    state = model.mtp_state
    a = st._set_of(state)
    site0 = (st.site.cores[0].x, st.site.cores[0].y)
    red0 = mt.reduce_cores(root)[0]
    ared0 = a.t.reduce_cores(root)[0]
    parts = tail_parts(model)
    five = lambda t, words, coord, core: [int(t.core_words(words[coord], core)[i]) for i in (8, 9, 10, 11, 15)]
    med = lambda xs: sorted(xs)[len(xs) // 2]

    # (time_pass's preparation: every execution the same rows, tokens and positions)
    tokens, pos = model._pass
    keep = list(model.sin.steps)
    model.sin.write(pos, steps=[0] * ROWS)
    model.ein.write_ids(model.feed.force, tokens, forced=True)
    for step in model.draft_steps if model._tail_ran >= 2 else ():
        s = step["sin"]
        back = [p if p >= EF.IDLE_FROM else p - adv for p, adv in zip(s.held, s.steps)]
        s.write([None if p >= EF.IDLE_FROM else p for p in back], steps=[0] * ROWS)
    model._flush_pack()
    ran = [0]

    def run(n):
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        model._launch(tail=False)
        for _, launch in parts[:n]:
            launch()
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
        ttnn.synchronize_device(mesh)
        ttnn.release_trace(mesh, trace)
        ran[0] += 1
        return a.t.read_words(), mt.read_words()

    try:
        # the pass alone: its HEAD
        _, mw = run(0)
        heads = {c: five(mt, mw, c, hub) for c in st.topo.chips}
        h = heads[root]
        f_last = five(mt, mw, root, red0)[3]
        logger.info(
            f"HY4_SHAPE {label} TAIL STAGES the pass's HEAD (us; the root's hub from its start): the last MLP program's F "
            f"written -> HEAD's start {us(f_last, h[0]):.1f}; x arrived {us(h[0], h[1]):.1f}, units released "
            f"{us(h[0], h[2]):.1f}, every list in {us(h[0], h[3]):.1f}, ids written {us(h[0], h[4]):.1f}"
        )
        units = [("the fill", 0)]
        if model._tail_ran >= 2:
            units += [(f"draft step {i + 1}", 5 * (i + 1)) for i in range(len(model.draft_steps))]
        for unit, base in units:
            # ---- up to P1
            aw, mw = run(base + 2)
            a.reset_words()
            g = five(
                mt, mw, root, hub
            )  # gather: 0 start, 1 x arrived, 2 partial handed; the head before: 3 lists, 4 ids
            red = five(mt, mw, root, red0)  # the gather's reduce on the root
            post = five(mt, mw, root, site0)  # (the post-mix program's site, if it stamps these words)
            site = five(a.t, aw, root, site0)
            pre = five(a.t, aw, root, A.PRE_HUB)
            qry = five(a.t, aw, root, A.QUERY_HUB)
            t0 = g[4]
            hubs1 = {c: five(mt, mw, c, hub) for c in st.topo.chips}
            x3 = us(red[3], qry[4])
            # ---- up to P2
            aw, mw = run(base + 3)
            p2_gap = us(five(mt, mw, root, red0)[3], five(a.t, aw, root, A.MERGE[0])[0]) - x3
            # ---- up to the MLP program
            aw, mw = run(base + 4)
            p2_start = five(a.t, aw, root, A.MERGE[0])[0]
            ared = five(a.t, aw, root, ared0)
            msite = five(mt, mw, root, site0)
            hubs = {c: five(mt, mw, c, hub) for c in st.topo.chips}
            mred = five(mt, mw, root, red0)
            hr = hubs[root]
            picks = ttnn.to_torch(ttnn.get_device_tensors(state.mlp.op.picks)[st.topo.chip(root)])
            ids = {int(v) for v in (picks.to(torch.int32) & 0xFFFF)[:ROWS, :8].flatten().tolist()} - {0xFFFF}
            cols = sorted({c[1] for c in hubs})
            by_group = [sum(1 for e in ids if e * len(cols) // 256 == k) for k in cols]
            x2p = {c: us(v[1], v[3]) for c, v in hubs.items()}
            slow = max(x2p, key=x2p.get)
            try:
                from models.experimental.hy4_preview.fused.layer_attn.tests import test_p2 as TP2

                TP2.stage_times(SimpleNamespace(a=a), f"tail stages {label.split('layout ')[-1]} {unit}")
            except Exception as e:  # (another piece's reader: its lines are a courtesy)
                logger.info(
                    f"HY4_SHAPE {label}: the attention half's stage reader did not run: {type(e).__name__}: {e}"
                )
            # ---- up to the head
            _, mw = run(base + 5)
            dh = {c: five(mt, mw, c, hub) for c in st.topo.chips}
            d = dh[root]
            f_mlp = five(mt, mw, root, red0)[3]
            mlp = us(msite[0], mred[3])
            logger.info(
                f"HY4_SHAPE {label} TAIL STAGES {unit} (the root's clock, us). THE BLOCK INPUT, from the ids of the head "
                f"before written (that head: every list in -> ids written {us(g[3], g[4]):.1f}): the post-mix program's "
                f"site start {us(t0, post[0]):.1f}, done {us(t0, post[1]):.1f}; the gather's hub start {us(t0, g[0]):.1f} "
                f"(other chips: median {med([us(t0, v[0]) for v in hubs1.values()]):.1f}), x arrived {us(t0, g[1]):.1f}, "
                f"partial handed {us(t0, g[2]):.1f}; the root's reduce: start {us(t0, red[0]):.1f}, stage 1 "
                f"{us(t0, red[1]):.1f}, stage 2 {us(t0, red[2]):.1f}, F written {us(t0, red[3]):.1f}; P1's first "
                f"instruction {us(t0, site[0]):.1f} (F written -> {us(red[3], site[0]):.1f}). "
                f"P1: site start -> x staged {us(site[0], site[1]):.1f} -> x in the root's pre hub {us(site[0], pre[1]):.1f} "
                f"-> Xa handed {us(site[0], pre[4]):.1f} -> Xa complete {us(site[0], qry[1]):.1f} -> X3 handed "
                f"{us(site[0], qry[4]):.1f}; X3 handed -> P2's first instruction {p2_gap:.1f}. "
                f"P2 from its start to F written {us(p2_start, ared[3]):.1f} (its X5 from the reduce core's start "
                f"{us(ared[0], ared[3]):.1f}) | gap to the MLP program's start {us(ared[3], msite[0]):.1f} | MLP program "
                f"to F written {mlp:.1f}: site {us(msite[0], msite[1]):.1f}, X1' {us(msite[1], hr[1]):.1f}, router phase "
                f"root {us(hr[1], hr[2]):.1f} max {max(us(v[1], v[2]) for v in hubs.values()):.1f}, experts median "
                f"{med([us(v[2], v[3]) for v in hubs.values()]):.1f} max {max(us(v[2], v[3]) for v in hubs.values()):.1f}, "
                f"x to partial median {med(list(x2p.values())):.1f} slowest {x2p[slow]:.1f} (chip {slow}), the root's "
                f"reduce: stage 1 {us(msite[0], mred[1]):.1f}, stage 2 {us(msite[0], mred[2]):.1f}; union {len(ids)}, "
                f"picks by column group {by_group}. "
                f"ITS HEAD: the MLP program's F written -> the head's start {us(f_mlp, d[0]):.1f}; x arrived "
                f"{us(d[0], d[1]):.1f}, units released {us(d[0], d[2]):.1f}, every list in {us(d[0], d[3]):.1f}, ids "
                f"written {us(d[0], d[4]):.1f}. "
                f"THE UNIT from the ids before to its ids: {us(t0, site[0]) + us(site[0], qry[4]) + p2_gap + us(p2_start, ared[3]) + us(ared[3], msite[0]) + mlp + us(f_mlp, d[0]) + us(d[0], d[4]):.1f}"
            )
    finally:
        EF.write_ids(model.feed.force, [None] * ROWS)
        model.sin.steps, model.sin.passes = keep, model.sin.passes + ran[0]
        model._foreign, model._force_left = True, False
    status = model.status()
    assert not status, status


def split_check(model, feeds, label):
    """The draft steps on demand (a split tail): the same pass of two blocks (4 and 2 rows) three times: wanting
    every draft, wanting one (the steps do not run), wanting every draft again. The first and the third must give
    the same tokens and the same drafts (the steps' pages are written again behind a pass that skipped them); the
    second the same tokens and the first's first draft."""
    bases = [c + 2 for c in CONTEXTS] if CONTEXTS else [FEED - 10] * ROWS
    frames = [conv_frames(model, r) for r in range(ROWS)]
    model.set_tables([frames[0]] * 4 + [frames[1]] * 2 + [frames[6], frames[7]])
    if CONTEXTS:
        model.set_draft_starts([max(CONTEXTS[c] - 80, 0) for c in (0, 0, 0, 0, 1, 1, 6, 7)])
    at = lambda c, j: feeds[c][bases[c] % 2048 + j]
    out = []
    for want in (3, 1, 3):
        blocks = [
            Block(rows, at(c, 0), bases[c], tuple(at(c, j) for j in range(1, len(rows))), want)
            for c, rows in enumerate(((0, 1, 2, 3), (4, 5)))
        ]
        out.append((model.decode_blocks(blocks), model._tail_ran))
    (first, l1), (second, l2), (third, l3) = out
    same = first == third
    one = all(a[:2] == b[:2] and a[2][:1] == b[2][:1] for a, b in zip(first, second))
    logger.info(
        f"HY4_SHAPE {label} SPLIT CHECK: levels run {[l1, l2, l3]}; a pass that wants every draft before and behind a "
        f"pass without the steps: {'equal' if same else 'DIFFERENT'} ({first} / {third}); the pass without the steps: "
        f"its tokens and its first draft {'equal' if one else 'DIFFERENT'} ({second}); status {model.status() or 'at rest'}"
    )
    assert [l1, l2, l3] == [2, 1, 2] and same and one


def sweep(model, feeds, label, spread=False, contexts=None, layouts=None):
    contexts = contexts or CONTEXTS
    if contexts:
        bases = [c + 2 for c in contexts]
    else:
        bases = [0 if is_mock() else FEED - 10] * ROWS
    out = []
    for layout in layouts or LAYOUTS:
        live = one_pass(model, feeds, layout, spread, bases, contexts)
        if is_mock():
            continue
        ms = [model.time_pass(REPLAYS) for _ in range(3)]
        union = union_of(model, live)
        at_tail = TAIL and model.draft_block is not None and layout in TAIL_AT
        name = "+".join(map(str, layout))
        if at_tail and TIMING:
            tail_stamps(model, f"{label} layout {name}")
        if at_tail and TAIL_MAP:
            tail_map(model, f"{label} layout {name}")
        tail = tail_ms(model) if at_tail else None
        status = model.status()
        assert not status, (layout, status)
        if tail is not None:
            logger.info(
                f"HY4_SHAPE {label} layout {'+'.join(map(str, layout))}: THE DRAFT TAIL alone as a trace: {tail[0]} ms "
                f"(block input, MTP layer, draft head, {len(model.draft_steps)} draft steps); without the steps "
                f"{tail[1]} ms; the pass with it {round(min(ms), 3)} ms"
            )
        row = dict(
            tail=tail,
            level=getattr(model, "_tail_ran", 2),
            layout="+".join(str(w) for w in layout),
            rows=len(live),
            convs=len(layout),
            ms=round(min(ms), 3),
            all=[round(v, 3) for v in ms],
            union=union,
            spread=spread,
        )
        out.append(row)
        logger.info(
            f"HY4_SHAPE {label} layout {row['layout']}{' (spread)' if spread else ''}: {row['rows']} rows in use, "
            f"{row['convs']} conversations: the pass's trace {row['all']} ms; expert union of the last layer {union}"
        )
    return out


# the builds of one job, one after the other on the mesh: "0": the model as it is; "1": HY4_ATTN_LIVE=1 (X4 cut to the
# rows in use, fused/layer_attn AttnLayer(live=True)); "2": that and HY4_DM_TAIL_SPLIT=1 (the draft steps only in a
# pass with a block of more than two rows: a block then wants its width - 1 drafts, at least one). "0,2": before and
# after in one sitting.
# "L": HY4_LINK2=2 alone (X4's column and row stage over the fabric's two links, fused/layer_attn AttnLayer(link2=2));
# "T": that and HY4_DM_TAIL_SPLIT=1; "3": all three switches. "4": the three with HY4_LINK2=4 (X5 and X1 on two links
# as well; run it with HY4_MLP_LINK2=2 in the environment for X6 and X1': the MLP half's switch is not set here).
LIVES = [v for v in os.environ.get("HY4_SHAPE_LIVES", "0").split(",") if v]
FORMS = {
    "0": "as it is",
    "1": "X4 by the rows in use",
    "2": "X4 by the rows in use, draft steps on demand",
    "L": "X4 on two links",
    "T": "X4 on two links, draft steps on demand",
    "3": "X4 by the rows in use on two links, draft steps on demand",
    "4": "X4 by the rows in use, X4 / X5 / X1 on two links, draft steps on demand",
    "5": "X4 by the rows in use, X4 / X5 on two links (X1 as one op: HY4_P1_XSTREAM / _X_OWN apply), draft steps on demand",
}
# form -> (HY4_ATTN_LIVE, HY4_DM_TAIL_SPLIT, HY4_LINK2)
SWITCHES = {
    "0": (0, 0, 0),
    "1": (1, 0, 0),
    "2": (1, 1, 0),
    "L": (0, 0, 2),
    "T": (0, 1, 2),
    "3": (1, 1, 2),
    "4": (1, 1, 4),
    "5": (1, 1, 3),
}
# (median first, the longest last)
AGENTX = [92682, 115666, 71284, 144011, 45609, 175480, 215110, 535958]
_ctx = os.environ.get("HY4_SHAPE_CONTEXTS", "")
CONTEXTS = AGENTX if _ctx == "agentx" else [int(v) for v in _ctx.split(",") if v]
assert len(CONTEXTS) in (0, ROWS), CONTEXTS
MAXPOS = int(os.environ.get("HY4_SHAPE_MAXPOS", "786432" if CONTEXTS else "16384"))
CONTEXTS2 = [int(v) for v in os.environ.get("HY4_SHAPE_CONTEXTS2", "").split(",") if v]
assert len(CONTEXTS2) in (0, ROWS) and (not CONTEXTS2 or CONTEXTS), CONTEXTS2
LAYOUTS2 = [
    tuple(int(w) for w in s.split("+")) for s in os.environ.get("HY4_SHAPE_LAYOUTS2", "1+1+1+1+1+1+1+1").split(",") if s
]
# (per conversation every context it is ever bound at: what its pool frames must hold)
_CONTEXTS_ALL = [(CONTEXTS[c],) + ((CONTEXTS2[c],) if CONTEXTS2 else ()) for c in range(ROWS)] if CONTEXTS else []
# HY4_SHAPE_STORES: the builds of one job by their stores ("": the model's own); see the module docstring
STORES = [v for v in os.environ.get("HY4_SHAPE_STORES", "").split(",") if v] or [""]


def store_of(text):
    if not text:
        return None
    positions, key_slots, pool = text.split(":")
    return int(positions), key_slots if key_slots == "auto" else int(key_slots), int(pool)


_KEYS = {}


def random_keys(model, seed=5):
    """The key store filled with random keys by the host: per chip one random block [stripe rows, 128] (the same
    for every user and layer: the queries differ), rolled by 131 rows a chip so that no two chips hold the same
    scores. Returns the seconds it took."""
    t0 = time.perf_counter()
    slots, _, rows, dim = (int(v) for v in model.keys.shape)
    shape = (slots, rows, dim, model.mesh.get_num_devices(), seed)
    if shape not in _KEYS:  # (the host's tiles are kept for the job's next build: the conversion is the slow part)
        base = torch.randn(1, 1, rows, dim, generator=torch.Generator().manual_seed(seed))
        _KEYS.clear()
        _KEYS[shape] = [
            ttnn.from_torch(
                torch.roll(base, 131 * chip, dims=2).expand(slots, 1, rows, dim).contiguous(),
                dtype=ttnn.bfloat8_b,
                layout=ttnn.TILE_LAYOUT,
            )
            for chip in range(model.mesh.get_num_devices())
        ]
    ttnn.copy_host_to_device_tensor(ttnn.from_host_shards(_KEYS[shape], model.mesh.shape), model.keys)
    ttnn.synchronize_device(model.mesh)
    return time.perf_counter() - t0


@pytest.mark.timeout(0)
@galaxy
@pytest.mark.parametrize("live", LIVES)
@pytest.mark.parametrize("stores", STORES)
def test_shape_cost(mesh_device, monkeypatch, live, stores):
    x4_live, tail_split, link2 = SWITCHES[live]
    store = store_of(stores)
    if TIMING:
        from models.experimental.hy4_preview.fused.model import decode_model as DM

        class TimedStack(DM.Stack):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **dict(kwargs, timing=True))

        monkeypatch.setattr(DM, "Stack", TimedStack)
    monkeypatch.setenv("HY4_ATTN_LIVE", str(x4_live))
    monkeypatch.setenv("HY4_DM_TAIL_SPLIT", str(tail_split))
    monkeypatch.setenv("HY4_LINK2", str(link2))
    text = [int(t) for t in TD.golden_of(3000)["input_ids"]]
    feed = FEED if not is_mock() else 2
    assert len(text) >= feed + 7 * 37 + 1
    feeds = [text[37 * r :] for r in range(ROWS)]
    form = f"draft form, {STEPS} draft steps" if DRAFT else "plain model, no MTP layer"
    label = (
        f"shape cost [{TD.LAYERS} layers, experts {TD.SPLIT}, {form}, "
        f"{'contexts ' + str(CONTEXTS) if CONTEXTS else str(feed) + ' positions fed'}, ring + {RING} B, "
        f"{FORMS[live]}]"
    )
    if store is not None:
        label = label[:-1] + f", stores as a pool: {store[0]} positions a row, key slots {store[1]}, {store[2]} frames]"
    model = build(mesh_device, store)
    if store is not None:
        logger.info(
            f"HY4_SHAPE {label}: latent store {model.lat_store.slots} x {model.lat_store.cap} frames, key store "
            f"{model.key_store.slots} x {model.key_store.cap} ({model.key_store.bytes_per_chip() >> 20} MB a chip); "
            f"conversations on frames {[(f[0], f[-1]) for f in (conv_frames(model, c) for c in range(ROWS))]}"
        )
        model.set_tables([conv_frames(model, c) for c in range(ROWS)])  # (no row on the start's one frame)
    assert bool(getattr(model.st.a, "live", False)) == bool(x4_live)
    assert int(getattr(model.st.a, "link2", 0)) == link2
    assert bool(getattr(model, "tail_split", False)) == (bool(tail_split) and DRAFT and STEPS > 0)
    t0 = time.perf_counter()
    if CONTEXTS:
        # nothing is fed: random keys, zero rows, every conversation bound at its context; two passes there (the
        # first compiles, the second is captured)
        wrote = 0.0 if is_mock() else random_keys(model)
        if model.draft_block is not None:
            model.set_draft_starts([max(c - 80, 0) for c in CONTEXTS])  # (the MTP layer: entries of an answer so far)
        for k in range(2):
            for r in range(ROWS):
                model.bind_row(r, CONTEXTS[r] + k)
            model.step([feeds[r][k] for r in range(ROWS)], [CONTEXTS[r] + k for r in range(ROWS)])
        logger.info(
            f"HY4_SHAPE {label}: NOT fed: random keys written in {wrote:.0f} s, the conversations bound at "
            f"{CONTEXTS} of {model.max_positions} positions; L1 tensors {model.st.l1_bytes()} B a core; status "
            f"{'-' if is_mock() else (model.status() or 'at rest')}"
        )
    else:
        for s in range(feed):
            model.step([feeds[r][s] for r in range(ROWS)], [s] * ROWS)
        logger.info(
            f"HY4_SHAPE {label}: fed in {time.perf_counter() - t0:.0f} s; L1 tensors {model.st.l1_bytes()} B a core; "
            f"status {'-' if is_mock() else (model.status() or 'at rest')}"
        )
    if model.tail_split if hasattr(model, "tail_split") else False:
        if not is_mock():
            split_check(model, feeds, label)
    table = sweep(model, feeds, label)
    for k in range(1, len(ANSWERS) * ROUNDS):  # (the same build, the other answers in turn)
        _ANSWER[0] = ANSWERS[k % len(ANSWERS)]
        again = sweep(model, feeds, f"{label} ENTRIES {_ANSWER[0]} (round {k // len(ANSWERS)})")
        table += [dict(row, answer=_ANSWER[0], round=k // len(ANSWERS)) for row in again]
    _ANSWER[0] = ANSWERS[0]
    if SPREAD:
        table += sweep(model, feeds, label, spread=True)
    if CONTEXTS2 and max(CONTEXTS2) + 16 >= model.max_positions:
        # (a build of several, HY4_SHAPE_STORES, whose rows do not hold the second contexts: its first sweep only)
        logger.info(f"HY4_SHAPE {label} CONTEXTS2 {CONTEXTS2}: NOT run: a row holds {model.max_positions} positions")
    elif CONTEXTS2:
        second = sweep(model, feeds, f"{label} CONTEXTS2 {CONTEXTS2}", contexts=CONTEXTS2, layouts=LAYOUTS2)
        table += [dict(row, contexts=CONTEXTS2) for row in second]
    if is_mock():
        logger.info(f"HY4_SHAPE {label}: built, compiled and stepped {len(LAYOUTS)} layouts on the mock")
        return
    logger.info(f"HY4_SHAPE {label} TABLE " + json.dumps(table))
    if OUT:
        with open(f"{OUT}_live{live}{'_' + stores.replace(':', '_') if stores else ''}.json", "w") as f:
            json.dump(dict(label=label, table=table), f, indent=1)

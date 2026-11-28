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
WEIGHTS = os.environ.get("HY4_MTP_TABLE_DIR", "/mnt/data/zni/hy4/kernel/weights/mtp")
OUT = os.environ.get("HY4_SHAPE_OUT", "")
DEFAULT = (
    "1,1+1,1+1+1,1+1+1+1,1+1+1+1+1+1,1+1+1+1+1+1+1+1,2,3,4,2+2,3+3,4+4,2+2+2,2+2+2+2,4+2,4+2+2,4+1+1,2+1,2+1+1,3+1"
)
LAYOUTS = [tuple(int(w) for w in s.split("+")) for s in os.environ.get("HY4_SHAPE_LAYOUTS", DEFAULT).split(",") if s]
REPLAYS = int(os.environ.get("HY4_SHAPE_REPLAYS", "20"))
# the draft tail alone, measured behind the pass of these layouts (HY4_SHAPE_TAIL=0: not at all)
TAIL = os.environ.get("HY4_SHAPE_TAIL", "1") == "1"
TAIL_AT = [(1,), (2,), (4,), (2, 2), (1,) * 8]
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


def build(mesh_device):
    kw = dict(
        layers=TD.LAYERS, max_positions=MAXPOS, trace=True, mlp_split=TD.SPLIT, check_every=0, tables=True, feed=True
    )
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


def one_pass(model, feeds, layout, spread, bases):
    """One pass of the layout through decode_blocks (or step, a model without drafts): conversation c's block from
    position bases[c] on. Returns the live rows."""
    blocks_rows = rows_of(layout, spread)
    frames = [model.identity_frames(r) for r in range(ROWS)]  # (an idle row keeps a slot no block uses)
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
    if CONTEXTS and model.draft_block is not None:  # (the MTP layer has entries of the answer so far: 80 positions)
        starts = [0] * ROWS
        for c, rows in enumerate(blocks_rows):
            for r in rows:
                starts[r] = max(CONTEXTS[c] - 80, 0)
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


def split_check(model, feeds, label):
    """The draft steps on demand (a split tail): the same pass of two blocks (4 and 2 rows) three times: wanting
    every draft, wanting one (the steps do not run), wanting every draft again. The first and the third must give
    the same tokens and the same drafts (the steps' pages are written again behind a pass that skipped them); the
    second the same tokens and the first's first draft."""
    bases = [c + 2 for c in CONTEXTS] if CONTEXTS else [FEED - 10] * ROWS
    frames = [model.identity_frames(r) for r in range(ROWS)]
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


def sweep(model, feeds, label, spread=False):
    if CONTEXTS:
        bases = [c + 2 for c in CONTEXTS]
    else:
        bases = [0 if is_mock() else FEED - 10] * ROWS
    out = []
    for layout in LAYOUTS:
        live = one_pass(model, feeds, layout, spread, bases)
        if is_mock():
            continue
        ms = [model.time_pass(REPLAYS) for _ in range(3)]
        union = union_of(model, live)
        tail = tail_ms(model) if TAIL and model.draft_block is not None and layout in TAIL_AT else None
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
# "6": the three with HY4_LINK2=5 (X3, the absorbed queries of P1, as two ops as well; it pays with the K relay of a
# two-converter S-block, HY4_SM_CONVERTERS=2 HY4_SM_K_RELAY=1 in the environment: sparse_mla's switches are not set here).
# "7": "6" with the K relay set by the build itself; "8": "4" with the K relay (MORE below). "9": "4" with the reduces
# X5 and X6 on two heads a mesh row (HY4_ATTN_HEADS2, HY4_MLP_HEADS2; the latter needs HY4_MLP_LINK2 in the environment);
# "A": "7" and "9" together.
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
    "6": "X4 by the rows in use, X4 / X5 / X1 / X3 on two links, draft steps on demand",
    "7": "X4 by the rows in use, X4 / X5 / X1 / X3 on two links, the K relay, draft steps on demand",
    "8": "X4 by the rows in use, X4 / X5 / X1 on two links, the K relay, draft steps on demand",
    "9": "X4 by the rows in use, X4 / X5 / X1 on two links, X5 and X6 with two heads a row, draft steps on demand",
    "A": "X4 by the rows in use, X4 / X5 / X1 / X3 on two links, the K relay, X5 and X6 with two heads a row, draft steps on demand",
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
    "6": (1, 1, 5),
    "7": (1, 1, 5),
    "8": (1, 1, 4),
    "9": (1, 1, 4),
    "A": (1, 1, 5),
}
# form -> more switches the build sets itself (a job with the forms "4,7" is the serving form and a candidate in one
# sitting; the other forms take sparse_mla's switches as the environment has them)
MORE = {
    "7": {"HY4_SM_CONVERTERS": "2", "HY4_SM_K_RELAY": "1"},
    "8": {"HY4_SM_CONVERTERS": "2", "HY4_SM_K_RELAY": "1"},
    "9": {"HY4_MLP_HEADS2": "1", "HY4_ATTN_HEADS2": "1"},
    "A": {"HY4_SM_CONVERTERS": "2", "HY4_SM_K_RELAY": "1", "HY4_MLP_HEADS2": "1", "HY4_ATTN_HEADS2": "1"},
}
# (median first, the longest last)
AGENTX = [92682, 115666, 71284, 144011, 45609, 175480, 215110, 535958]
_ctx = os.environ.get("HY4_SHAPE_CONTEXTS", "")
CONTEXTS = AGENTX if _ctx == "agentx" else [int(v) for v in _ctx.split(",") if v]
assert len(CONTEXTS) in (0, ROWS), CONTEXTS
MAXPOS = int(os.environ.get("HY4_SHAPE_MAXPOS", "786432" if CONTEXTS else "16384"))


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
def test_shape_cost(mesh_device, monkeypatch, live):
    x4_live, tail_split, link2 = SWITCHES[live]
    monkeypatch.setenv("HY4_ATTN_LIVE", str(x4_live))
    monkeypatch.setenv("HY4_DM_TAIL_SPLIT", str(tail_split))
    monkeypatch.setenv("HY4_LINK2", str(link2))
    for name, value in MORE.get(live, {}).items():
        monkeypatch.setenv(name, value)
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
    model = build(mesh_device)
    assert bool(getattr(model.st.a, "live", False)) == bool(x4_live)
    assert int(getattr(model.st.a, "link2", 0)) == link2
    if "HY4_SM_K_RELAY" in MORE.get(live, {}):  # (the K relay of a two-converter S-block is in the build)
        sm = model.st.a.sm
        assert sm is not None and sm.k_relay and sm.cfg.converters == 2, "the build has no K relay"
    if "HY4_ATTN_HEADS2" in MORE.get(live, {}):  # (two heads a row in both programs' reduces)
        assert model.st.a.heads2 and model.st.a.t.heads2, "X5 has one head a row"
        assert model.st.mt is not None and model.st.mt.heads2, "X6 has one head a row (HY4_MLP_LINK2?)"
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
    if SPREAD:
        table += sweep(model, feeds, label, spread=True)
    if is_mock():
        logger.info(f"HY4_SHAPE {label}: built, compiled and stepped {len(LAYOUTS)} layouts on the mock")
        return
    logger.info(f"HY4_SHAPE {label} TABLE " + json.dumps(table))
    if OUT:
        with open(f"{OUT}_live{live}.json", "w") as f:
            json.dump(dict(label=label, table=table), f, indent=1)

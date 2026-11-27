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
Conversation c's block runs the positions FEED - 10 .. of its text (committed tokens the feed wrote: the pass
rewrites those rows with the same values, so a layout's pass does not depend on the layouts before it).

HY4_SHAPE_ROWS (default "": the model as built): the value of DecodeModel.set_shape_rows for the sweep, a second sweep
after the first (the pass with its fixed stages following the rows in use), on the same build.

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
DEFAULT = "1,1+1,1+1+1,1+1+1+1,1+1+1+1+1+1,1+1+1+1+1+1+1+1,2,3,4,2+2,3+3,4+4,2+2+2,2+2+2+2,4+2,4+2+2,4+1+1,2+1,2+1+1,3+1"
LAYOUTS = [tuple(int(w) for w in s.split("+")) for s in os.environ.get("HY4_SHAPE_LAYOUTS", DEFAULT).split(",") if s]
REPLAYS = int(os.environ.get("HY4_SHAPE_REPLAYS", "20"))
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
        layers=TD.LAYERS, max_positions=16_384, trace=True, mlp_split=TD.SPLIT, check_every=0, tables=True, feed=True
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


def one_pass(model, feeds, layout, spread, base):
    """One pass of the layout through decode_blocks (or step, a model without drafts). Returns the live rows."""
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
    if model.draft_block is not None:
        blocks = [
            Block(rows, feeds[c][base], base, tuple(feeds[c][base + 1 : base + len(rows)]), model.max_block - 1)
            for c, rows in enumerate(blocks_rows)
        ]
        model.decode_blocks(blocks)
    else:
        tokens, positions = [None] * ROWS, [0] * ROWS
        for c, rows in enumerate(blocks_rows):
            for j, r in enumerate(rows):
                tokens[r], positions[r] = feeds[c][base + j], base + j
                model.bind_row(r, base + j)
        advance = [1] * ROWS
        for rows in blocks_rows:
            for r in rows:
                advance[r] = len(rows)
        model.set_advance(advance)
        model.step(tokens, positions)
    return live


def sweep(model, feeds, label, spread=False):
    base = 0 if is_mock() else FEED - 10
    out = []
    for layout in LAYOUTS:
        live = one_pass(model, feeds, layout, spread, base)
        if is_mock():
            continue
        ms = [model.time_pass(REPLAYS) for _ in range(3)]
        union = union_of(model, live)
        status = model.status()
        assert not status, (layout, status)
        row = dict(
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


@pytest.mark.timeout(0)
@galaxy
def test_shape_cost(mesh_device):
    text = [int(t) for t in TD.golden_of(3000)["input_ids"]]
    feed = FEED if not is_mock() else 2
    assert len(text) >= feed + 7 * 37 + 1
    feeds = [text[37 * r :] for r in range(ROWS)]
    form = f"draft form, {STEPS} draft steps" if DRAFT else "plain model, no MTP layer"
    label = f"shape cost [{TD.LAYERS} layers, experts {TD.SPLIT}, {form}, {feed} positions fed, ring + {RING} B]"
    model = build(mesh_device)
    t0 = time.perf_counter()
    for s in range(feed):
        model.step([feeds[r][s] for r in range(ROWS)], [s] * ROWS)
    logger.info(
        f"HY4_SHAPE {label}: fed in {time.perf_counter() - t0:.0f} s; L1 tensors {model.st.l1_bytes()} B a core; "
        f"status {'-' if is_mock() else (model.status() or 'at rest')}"
    )
    table = sweep(model, feeds, label)
    if SPREAD:
        table += sweep(model, feeds, label, spread=True)
    shape = os.environ.get("HY4_SHAPE_ROWS", "")
    if shape and hasattr(model, "set_shape_rows"):
        model.set_shape_rows(shape)
        after = sweep(model, feeds, label + f" SHAPE ROWS {shape}")
        for row in after:
            row["shape_rows"] = shape
        table += after
    if is_mock():
        logger.info(f"HY4_SHAPE {label}: built, compiled and stepped {len(LAYOUTS)} layouts on the mock")
        return
    logger.info(f"HY4_SHAPE {label} TABLE " + json.dumps(table))
    if OUT:
        with open(OUT, "w") as f:
            json.dump(dict(label=label, table=table), f, indent=1)

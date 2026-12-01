# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The half-height program set (HY4_ROWS4=1: fused/model Stack.rows4, fused/layer_mlp MlpLayer.rows4) against the
8-row programs on passes whose rows in use are token rows 0..3, bit for bit, and the pass's time, in the cost job's
form (tests/test_shape_cost.py: the serving model at the AgentX contexts, random keys, nothing fed; its ``build``,
``random_keys`` and ``one_pass``).

    HY4_MOCK=1 <the cost job's environment> pytest <this file>
    <the cost job's environment> HY4_ROWS4_KEEP=<file a> pytest <this file> -x                      (the 8-row programs)
    <the cost job's environment> HY4_ROWS4=1 HY4_ROWS4_KEEP=<file b> pytest <this file> -x          (the half-height set)
    python <this file's directory>/cmp_rows4.py <file a> <file b>

After the cost test's two passes at the contexts (8 rows: the first compiles, the second is captured), for each layout
of HY4_ROWS4_LAYOUTS (default 4,2+2,1+1+1+1,2,1: every one in token rows 0..3) HY4_ROWS4_PASSES passes (default 2)
through ``decode_blocks``; after each pass what the pass left is read: ``decode_blocks``' own results, the drafts, the
draft steps' ids, the selection, the rows' hidden state behind the last layer, the status; then the layout's pass as
a trace, HY4_ROWS4_REPLAYS times (default 20) behind one synchronize, the least of three. Everything goes to
HY4_ROWS4_KEEP with the rows in use of every pass: cmp_rows4.py compares THE ROWS IN USE (token rows 4..7 are not
the half-height set's output). Lines start with HY4_ROWS4."""

import json
import os
import time

import pytest
import torch
from loguru import logger

from models.experimental.hy4_preview.fused.model.program import ROWS, is_mock
from models.experimental.hy4_preview.fused.model.tests import test_shape_cost as SC

KEEP = os.environ.get("HY4_ROWS4_KEEP", "")
LAYOUTS = [
    tuple(int(w) for w in s.split("+")) for s in os.environ.get("HY4_ROWS4_LAYOUTS", "4,2+2,1+1+1+1,2,1").split(",") if s
]
PASSES = int(os.environ.get("HY4_ROWS4_PASSES", "2"))
REPLAYS = int(os.environ.get("HY4_ROWS4_REPLAYS", "20"))


@pytest.mark.timeout(0)
@SC.galaxy
def test_rows4(mesh_device):
    assert all(sum(layout) <= ROWS // 2 for layout in LAYOUTS), "the half-height set: token rows 0..3"
    assert len(SC.CONTEXTS) == ROWS, "the cost job's form: HY4_SHAPE_CONTEXTS=agentx"
    on = os.environ.get("HY4_ROWS4") == "1"
    text = [int(t) for t in SC.TD.golden_of(3000)["input_ids"]]
    feeds = [text[37 * r :] for r in range(ROWS)]
    contexts = list(SC.CONTEXTS)
    t0 = time.perf_counter()
    model = SC.build(mesh_device)
    assert bool(getattr(model.st, "rows4", False)) == on
    built = time.perf_counter() - t0
    if not is_mock():
        SC.random_keys(model)
    if model.draft_block is not None:
        model.set_draft_starts([max(c - 80, 0) for c in contexts])
    out = []
    for k in range(2):
        for r in range(ROWS):
            model.bind_row(r, contexts[r] + k)
        ids = model.step([feeds[r][k] for r in range(ROWS)], [contexts[r] + k for r in range(ROWS)])
        out.append((f"warm pass {k}: ids", list(range(ROWS)), list(ids) if ids is not None else None))
    label = (
        f"rows4 [{SC.TD.LAYERS} layers, experts {SC.TD.SPLIT}, the half-height set {'ON' if on else 'off'}"
        f"{' (F: ' + os.environ.get('HY4_ROWS4_F', 'sfpu') + ')' if on else ''}]"
    )
    logger.info(
        f"HY4_ROWS4 {label}: built in {built:.0f} s; L1 tensors {model.st.l1_bytes()} B a core; status "
        f"{'-' if is_mock() else (model.status() or 'at rest')}"
    )
    taken = []
    decode_blocks = model.decode_blocks
    model.decode_blocks = lambda blocks: (taken.append(decode_blocks(blocks)), taken[-1])[1]
    ms = {}
    for layout in LAYOUTS:
        name = "+".join(map(str, layout))
        for p in range(PASSES):
            bases = [c + 2 + 8 * p for c in contexts]
            del taken[:]
            live = SC.one_pass(model, feeds, layout, False, bases, contexts)
            if is_mock():
                continue
            where = f"layout {name} pass {p}"
            out.append((f"{where}: decode_blocks", live, json.loads(json.dumps(taken))))
            for what in ("read_drafts", "read_draft_steps", "read_selection", "read_hidden"):
                fn = getattr(model, what, None)
                if fn is not None and (what == "read_selection" or model.draft_block is not None or what == "read_hidden"):
                    out.append((f"{where}: {what}", live, fn()))
            status = dict(model.status())
            out.append((f"{where}: status", live, {str(k): str(v) for k, v in status.items()}))
            assert not status, f"{where}: not at rest: {status}"
        if not is_mock():
            ms[name] = min(model.time_pass(REPLAYS) for _ in range(3))
            status = dict(model.status())
            assert not status, f"layout {name} after the timed replays: not at rest: {status}"
    model.decode_blocks = decode_blocks
    # A layer's P2 carries the fetch of its MLP site's data to where the layer's MLP program has its site's buffers
    # (Stack._site_fetch_in_p2, MlpLayer.site_offset): the same place in both forms of the MLP program, or a layer's
    # P2 would have to be another program in the half-height set. (Built here once more per form, on the root.)
    st, offsets = model.st, {}
    for state in st.layers:
        if not getattr(state.mlp, "site_resident", False):
            continue
        st._use(state)
        pair = []
        for form in (False, True):
            was, st.rows4 = st.rows4, form
            try:
                st._mlp_chip(state.mlp, st.topo.root, True)
            finally:
                st.rows4 = was
            pair.append(state.mlp.site_offset)
        offsets[str(state.key)] = tuple(pair)
    logger.info(
        f"HY4_ROWS4 {label}: the resident MLP site's place on the root's site cores, 8-row program / half-height "
        f"program, by layer: {offsets}"
    )
    assert all(a == b for a, b in offsets.values()), offsets
    if is_mock():
        logger.info(f"HY4_ROWS4 {label}: built, compiled and stepped {len(LAYOUTS)} layouts on the mock")
        return
    logger.info(
        f"HY4_ROWS4 {label}: device ms a pass with its tail (least of 3 x {REPLAYS} replays): "
        + ", ".join(f"layout {k} {v:.3f}" for k, v in ms.items())
    )
    if KEEP:
        torch.save({"on": on, "ms": ms, "out": out}, KEEP)
        logger.info(f"HY4_ROWS4 {label}: {len(out)} outputs kept in {KEEP}")

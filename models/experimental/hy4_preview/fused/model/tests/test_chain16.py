# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""A 16-row pass as a CHAIN against the 8-row step run twice, on one Stack(rows16=True):

    16 rows   IN (16 ids, both sites) | per layer P1 (post) P2 MLP (post) at 16 rows | HEAD at 16 rows
    8 rows    IN | per layer P1 (post) P2 MLP (post) | HEAD, once on token rows 0..7 and once on token rows 8..15

Token rows u and 8 + u read the SAME cache rows (the 16-user cache holds every user's rows twice; the selection
tables name the same rows) at different positions' RoPE tables with different tokens: two rows of one conversation
in a pass, without the append (a row reads nothing the other wrote in the pass: that, the full-indexer layers and
the dense layer 0 are what this form of the test does not have; see goal50/rows16/NOTES.md, D).

Layers: shared-indexer layers with random attention weights and random cache rows; their MLP halves are checkpoint
layers HY4_C16_MOE_FROM + n (prepared expert streams, router weight and bias). Compared per token row: the MoE picks
of every layer (the device's own, read between the layers), the root's streams after the last layer, the logits and
the 16 ids. The 16-row sets are other arithmetic than the 8-row ones (hifi_mm16, two sub-passes of the attention),
so nothing is expected bit-equal: a row whose picks are the 8-row step's in every layer must give the 8-row step's
token unless its top-1 margin is a near tie, and its logits a pcc above 0.999.

    HY4_MOCK=1 pytest <this file>
    TT_METAL_OPERATION_TIMEOUT_SECONDS=30 pytest <this file> -x

HY4_C16_LAYERS (default 2), HY4_C16_MOE_FROM (default 2: checkpoint layers 2, 3, ..). Lines start with HY4_C16.
"""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.model import ends_fused as EF
from models.experimental.hy4_preview.fused.model.program import ROWS, Stack, is_mock
from models.experimental.hy4_preview.fused.model.tests import test_ends_fused as TE
from models.experimental.hy4_preview.fused.model.tests import test_rows16 as R16
from models.experimental.hy4_preview.fused.model.tests.test_mock import galaxy
from models.experimental.hy4_preview.fused.projections.tests.harness import tables
from models.experimental.hy4_preview.tests.common import pcc

R = 2 * ROWS
LAYERS = int(os.environ.get("HY4_C16_LAYERS", "2"))
MOE_FROM = int(os.environ.get("HY4_C16_MOE_FROM", "2"))
DENSE = os.environ.get("HY4_C16_DENSE", "0") == "1"  # layer 0's MLP half: the dense FFN (checkpoint layer 0's)
VOCAB = 4096


def picks_of(st, state, rows):
    """The rows' picked experts [rows, 8] of the layer's last MLP program, from the root's hub (a dense layer: none)."""
    if state.mlp.dense:
        return torch.zeros(rows, 8, dtype=torch.int32)
    m = state.mlp if rows == ROWS else state.mlp16
    root = st.topo.chip(st.topo.root)
    words = ttnn.to_torch(ttnn.get_device_tensors(m.op.picks)[root]).to(torch.int32) & 0xFFFF
    return words[:rows, :8].clone()


def margins_of(st, state, rows):
    """Per row the gap between the 8th and the 9th best expert of the layer's last MLP program by the device's own
    scores (sigmoid, FP32, from the root's hub) with the layer's bias: what a pick that differs has to be measured
    against (a dense layer: none)."""
    if state.mlp.dense:
        return torch.full((rows,), float("inf"))
    from models.experimental.hy4_preview.fused.moe import layout as ML

    m = state.mlp if rows == ROWS else state.mlp16
    root = st.topo.chip(st.topo.root)
    raw = ttnn.to_torch(ttnn.get_device_tensors(m.op.scores)[root]).float().flatten()
    cols = m.op.router_cols
    scores = ML.from_row_tiles(raw[: cols * 32 * rows].reshape(cols, 32 * rows), rows)
    bias = torch.tensor(state.mlp_state["bias_values"], dtype=torch.float64) / (1 << 30)
    best = torch.sort(scores.double() + bias, dim=-1, descending=True).values
    return (best[:, 7] - best[:, 8]).float()


def streams_of(st, rows):
    if rows == ROWS:
        return st.read_streams()
    from models.experimental.hy4_preview.fused.ihc_site import layout as ihc_layout
    from models.experimental.hy4_preview.fused.model.tests.test_ends16 import root_site2

    return torch.cat((st.read_streams(), ihc_layout.pages_to_streams(root_site2(st, "x"))))


@galaxy
def test_chain16(mesh_device):
    mesh = mesh_device
    fn, base, scale, norm_w = TE.random_head()
    st = R16.build(
        mesh,
        LAYERS,
        pairs=True,
        moe_from=MOE_FROM,
        dense_first=DENSE,
        extra_sites=[EF.head_site(fn, base, scale)],
        extra_gammas=[norm_w],
        wait_limit=100_000_000,
    )
    label = (
        f"a 16-row chain against the 8-row step twice [{LAYERS} shared-indexer layers, MLP halves of checkpoint "
        f"layers {'0 (the dense FFN), ' if DENSE else ''}{MOE_FROM + int(DENSE)}..{MOE_FROM + LAYERS - 1}]"
    )
    table = TE.random_table(VOCAB)
    ein16 = EF.EndsIn(st, table, rows=R)
    ein8 = EF.EndsIn(st, ein16.table)
    shard = TE.random_shard(0)
    stream = EF.head_stream(mesh, shard)
    head16 = EF.EndsHead(st, 2 * LAYERS, stream, rows=R)
    head8 = EF.EndsHead(st, 2 * LAYERS, stream)
    ttnn.synchronize_device(mesh)
    g = torch.Generator().manual_seed(11)
    tokens = [int(v) for v in torch.randint(0, VOCAB, (R,), generator=g)]
    _, _, cos, sin = tables(R)
    ids16, out16, kept16 = EF.id_tensor(mesh, tokens), EF.id_tensor(mesh), EF.logits_tensor(mesh, R)
    ids8, out8, kept8 = EF.id_tensor(mesh), EF.id_tensor(mesh), EF.logits_tensor(mesh)
    a16, m16, m8 = st.a16, st.mlp16, st.mlps[False]
    assert m16 is not None, "a MoE layer: the 16-row transport and the HEAD's"
    root = st.topo.chip(st.topo.root)
    margins16, margins8 = [], {0: [], 1: []}

    def wide():
        """The 16-row pass, a layer at a time; (picks per layer [16, 8], streams [16, 4, C], logits, ids)."""
        a16.set_mask(0xFFFF)
        m16.set_rows((1 << R) - 1)
        st.set_rope(cos, sin)
        ttnn.synchronize_device(mesh)
        ein16.launch(ids16)
        picks = []
        for n, state in enumerate(st.layers):
            Stack.launch(st.layer_programs16(state, post=True, mlp_post=True))
            if not is_mock():
                ttnn.synchronize_device(mesh)
                picks.append(picks_of(st, state, R))
                margins16.append(margins_of(st, state, R))
        streams = None if is_mock() else streams_of(st, R)
        head16.launch(out16, kept16)
        if is_mock():
            return None
        ttnn.synchronize_device(mesh)
        return picks, streams, EF.read_logits(kept16, [root])[0], EF.read_ids(out16, root, rows=R)

    def narrow(half):
        """The 8-row step on token rows 8 half .. 8 half + 7."""
        m8.set_rows((1 << ROWS) - 1)
        st.set_rope(cos[half * ROWS :][:ROWS], sin[half * ROWS :][:ROWS])
        ein8.write_ids(ids8, tokens[half * ROWS :][:ROWS])
        ttnn.synchronize_device(mesh)
        ein8.launch(ids8)
        picks = []
        for n, state in enumerate(st.layers):
            Stack.launch(st.layer_programs(state, post=True))
            if not is_mock():
                ttnn.synchronize_device(mesh)
                picks.append(picks_of(st, state, ROWS))
                margins8[half].append(margins_of(st, state, ROWS))
        streams = None if is_mock() else streams_of(st, ROWS)
        head8.launch(out8, kept8)
        if is_mock():
            return None
        ttnn.synchronize_device(mesh)
        return picks, streams, EF.read_logits(kept8, [root])[0], EF.read_ids(out8, root)

    got = wide()
    if is_mock():
        narrow(0)
        logger.info(f"HY4_C16 {label}: both forms compiled on the mock; L1 tensors {st.l1_bytes()} B per core")
        return
    status = st.status()
    assert not status, f"after the 16-row pass: {status}"
    halves = [narrow(0), narrow(1)]
    status = st.status()
    assert not status, f"after the 8-row steps: {status}"
    again = wide()  # (the 16-row pass after the 8-row sets ran on the layout: the same bits)
    status = st.status()
    assert not status, f"after the second 16-row pass: {status}"
    repeat = torch.equal(got[2], again[2]) and got[3] == again[3]

    picks16, streams16, logits16, tok16 = got
    lines, same_picks_rows, same_tok, flips = [], 0, 0, []
    for r in range(R):
        h, q = divmod(r, ROWS)
        picks8, streams8, logits8, tok8 = halves[h]
        layers_same = [
            sorted(picks16[n][r].tolist()) == sorted(picks8[n][q].tolist()) for n in range(LAYERS)
        ]
        p_stream = pcc(streams8[q], streams16[r])
        p_logit = pcc(logits8[q], logits16[r])
        top2 = torch.topk(logits8[q], 2).values
        margin = float(top2[0] - top2[1])
        err = float((logits8[q] - logits16[r]).abs().max())
        gaps = [
            None if layers_same[n] else (round(float(margins8[h][n][q]), 6), round(float(margins16[n][r]), 6))
            for n in range(LAYERS)
        ]
        lines.append(
            (r, layers_same, round(p_stream, 6), round(p_logit, 6), tok16[r] == tok8[q], round(margin, 4), gaps)
        )
        if all(layers_same):
            same_picks_rows += 1
            if tok16[r] == tok8[q]:
                same_tok += 1
            else:
                flips.append((r, tok16[r], tok8[q], margin, err))
    with_picks = [l for l in lines if all(l[1])]
    logger.info(
        f"HY4_C16 {label}: rows whose picks are the 8-row step's in every layer {same_picks_rows} of {R} (per layer "
        f"{[sum(l[1][n] for l in lines) for n in range(LAYERS)]}); of those: token equal {same_tok}, streams pcc min "
        f"{min((l[2] for l in with_picks), default=float('nan')):.6f}, logits pcc min "
        f"{min((l[3] for l in with_picks), default=float('nan')):.6f}; all rows: token equal "
        f"{sum(l[4] for l in lines)} of {R}, logits pcc min {min(l[3] for l in lines):.6f}; the 16-row pass run "
        f"again after the 8-row steps gives the same logits and ids: {repeat}; status at rest after every pass"
    )
    for l in lines:
        logger.info(
            f"HY4_C16 row {l[0]}: picks equal per layer {l[1]}, streams pcc {l[2]}, logits pcc {l[3]}, token equal "
            f"{l[4]} (the 8-row step's top-1 margin {l[5]})"
            + (
                ""
                if all(l[1])
                else f"; where the picks differ, the gap between the 8th and the 9th expert's score (8-row step, "
                f"16-row pass) per layer {l[6]}"
            )
        )
    assert same_picks_rows >= R // 2, "most rows' picks differ: not near ties"
    assert all(l[3] > 0.999 for l in with_picks), "logits of a row with the same picks"
    assert all(abs(f[3]) < 4 * f[4] for f in flips), f"a token differs beyond a near tie: {flips}"
    assert repeat
    # each pass as ONE trace on its last inputs: 20 replays behind one synchronize, three times
    import time

    def traced(launch):
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        launch()
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
        out = []
        for _ in range(3):
            ttnn.synchronize_device(mesh)
            t0 = time.perf_counter()
            for _ in range(20):
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            out.append(1e3 * (time.perf_counter() - t0) / 20)
        ttnn.release_trace(mesh, trace)
        return out

    def pass16():
        ein16.launch(ids16)
        Stack.launch(st.step_programs16(first_post=True))
        head16.launch(out16, kept16)

    def pass8():
        ein8.launch(ids8)
        Stack.launch(st.step_programs(first_post=True, last_post=False))
        head8.launch(out8, kept8)

    a16.set_mask(0xFFFF)
    m16.set_rows((1 << R) - 1)
    st.set_rope(cos, sin)
    ttnn.synchronize_device(mesh)
    t16 = traced(pass16)
    status16 = st.status()
    m8.set_rows((1 << ROWS) - 1)
    st.set_rope(cos[:ROWS], sin[:ROWS])
    ttnn.synchronize_device(mesh)
    t8 = traced(pass8)
    status8 = st.status()
    unions = [
        (len(set(picks16[n].flatten().tolist())), len(set(halves[0][0][n].flatten().tolist())))
        for n in range(LAYERS)
        if not st.layers[n].mlp.dense
    ]
    logger.info(
        f"HY4_C16 {label}: each pass as ONE trace (IN | layers | HEAD; the attention sets without the fast switches "
        f"on the 16-row layout), ms a replay: 16 rows {[round(v, 3) for v in t16]}, 8 rows on the same layout "
        f"{[round(v, 3) for v in t8]}: ratio {min(t16) / min(t8):.3f} for twice the rows; expert unions of the MoE "
        f"layers (16-row pass, 8-row step on rows 0..7) {unions}; status after the replays "
        f"{status16 or 'at rest'} / {status8 or 'at rest'}"
    )
    assert not status16 and not status8


@galaxy
@pytest.mark.parametrize("rung", ["solo", "all"])
def test_dense2(mesh_device, rung):
    """The dense FFN of a 16-row pass: the 8-row dense program on the first site, then on the second
    (Stack._dense2: the second site and its rows as the program's site, the root's placement clear of its cores).
    Both sites hold the same streams and a zero F: the second program's F rows (8..15, the second site's range of
    the arena) must be the first one's (rows 0..7) bit for bit, and so must x; every word at rest after each."""
    from models.experimental.hy4_preview.fused.layer_attn import program as A

    mesh = mesh_device
    st = R16.build(mesh, 1, dense_first=True, **({"chips": [(0, 0)]} if rung == "solo" else {}))
    state = st.layers[0]
    a16 = st.a16
    assert state.dense2 is not None and state.mlp.dense
    moved = st.dense2._root_moves(4, 4)  # (what its root instance was built with: MlpLayer(root_free=))
    moved = {k: v for k, v in moved.items() if v is not None}
    label = f"the dense FFN at 16 rows as its 8-row program on each site [{rung}]"
    g = torch.Generator().manual_seed(5)
    x = torch.randn(ROWS, 4, A.HIDDEN, generator=g)
    st.set_streams(torch.cat((x, x)))
    a16.set_f(torch.zeros(R, A.HIDDEN))
    ttnn.synchronize_device(mesh)
    st._use16(state)
    programs = [("mlp", state.mlp), ("mlp2", state.dense2)]
    out = {}
    for name, m in programs:
        io, desc = m.program(post=True)
        Stack.launch([(name, [t for t in io if isinstance(t, ttnn.Tensor)], desc)])
        if is_mock():
            continue
        ttnn.synchronize_device(mesh)
        status = st.status()
        assert not status, f"{name}: {status}"
        out[name] = a16.read_root(a16.read_arena(st.topo.root))
    if is_mock():
        logger.info(
            f"HY4_C16 {label}: both programs compiled on the mock; the root's cores moved off the second site "
            f"{len(moved)}; L1 tensors {st.l1_bytes()} B per core"
        )
        return
    f1, f2 = out["mlp"]["f"][:ROWS], out["mlp2"]["f"][ROWS:]
    x1, x2 = out["mlp"]["x"][:ROWS], out["mlp2"]["x"][ROWS:]
    kept = torch.equal(out["mlp2"]["f"][:ROWS], f1)
    logger.info(
        f"HY4_C16 {label}: x of the second site equal to the first site's {torch.equal(x1, x2)}; F rows 8..15 (the "
        f"program on the second site) equal to F rows 0..7 (the program on the first): {torch.equal(f1, f2)} (pcc "
        f"{pcc(f1, f2):.8f}, max abs {float((f1 - f2).abs().max()):.3e}, F rms {float(f1.pow(2).mean().sqrt()):.4f}, "
        f"x rms {float(x1.pow(2).mean().sqrt()):.4f}); the first site's F rows untouched by the second program "
        f"{kept}; status at rest after each"
    )
    assert torch.equal(x1, x2) and kept
    assert float(f1.abs().max()) > 0 and pcc(f1, f2) > 0.99999
    assert torch.equal(f1, f2), "the second site's dense program is not the first one's bit for bit"

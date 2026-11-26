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
VOCAB = 4096


def picks_of(st, state, rows):
    """The rows' picked experts [rows, 8] of the layer's last MLP program, from the root's hub."""
    m = state.mlp if rows == ROWS else state.mlp16
    root = st.topo.chip(st.topo.root)
    words = ttnn.to_torch(ttnn.get_device_tensors(m.op.picks)[root]).to(torch.int32) & 0xFFFF
    return words[:rows, :8].clone()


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
        extra_sites=[EF.head_site(fn, base, scale)],
        extra_gammas=[norm_w],
        wait_limit=100_000_000,
    )
    label = (
        f"a 16-row chain against the 8-row step twice [{LAYERS} shared-indexer layers, MLP halves of checkpoint "
        f"layers {MOE_FROM}..{MOE_FROM + LAYERS - 1}]"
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
    root = st.topo.chip(st.topo.root)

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
        lines.append((r, layers_same, round(p_stream, 6), round(p_logit, 6), tok16[r] == tok8[q], round(margin, 4)))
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
        )
    assert same_picks_rows >= R // 2, "most rows' picks differ: not near ties"
    assert all(l[3] > 0.999 for l in with_picks), "logits of a row with the same picks"
    assert all(abs(f[3]) < 4 * f[4] for f in flips), f"a token differs beyond a near tie: {flips}"
    assert repeat

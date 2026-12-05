# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B2-QSA (no device; run with ``pytest --noconftest``): the host side of the QSA chain (ttnn/qsa_stock.py).

* the selection row built by the device program (emulated on the host from ``StepInputs`` keep / fill, ``block_offsets_host`` and the top-k block ids)
  holds exactly the oracle's token set (top-``budget/ratio`` complete blocks + the incomplete tail) at the user's own KV region, for both DP pairs,
  below and above the budget, and the dead lanes hold the single zero row;
* the position inputs of the row writers (KV row, ring slot) and the KV / index footprint per chip at 8K and 32K contexts.
"""
import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_stock import SENT, TILE, QsaShape, StepInputs, block_offsets_host

SMALL = dict(
    hidden=64, q_heads=8, kv_heads=1, head_dim=256, rope=64, idx_heads=4, idx_dim=128, ratio=4, budget=64, users=16
)


def small_shape(ctx=256):
    return QsaShape(ctx=ctx, **SMALL)


def emulate_selection_row(ids, offsets, keep, fill, sentinel):
    """qsa_block.selection_row on the host: ((ids[i >> 2] << 2) + offsets[i]) & keep | fill for i < budget, (sentinel & keep) | fill after."""
    rows = ids.shape[0]
    expanded = (ids << 2).repeat_interleave(4, dim=1)
    template = torch.cat([expanded + offsets, sentinel.expand(rows, -1)], dim=1)
    return (template & keep) | fill


@pytest.mark.parametrize("row0", [0, 16])
@pytest.mark.parametrize("pos", [20, 47, 63, 100, 203])
def test_selection_rows_match_oracle(row0, pos):
    s = small_shape()
    cos = sin = torch.zeros(s.ctx, s.rope)
    host = StepInputs(s, row0, cos, sin).host(pos)
    t = lambda name: host[name][0]
    keep, fill = t("keep_bits").reshape(TILE, -1).to(torch.int64), t("fill").reshape(TILE, -1).to(torch.int64)
    neg = t("neg_mask").reshape(TILE, -1).float()
    assert keep.shape[1] == s.sel_width == 96
    g = torch.Generator().manual_seed(pos)
    scores = torch.randn(TILE, s.block_rows, generator=g)
    masked = scores + neg  # blocks >= complete are hidden
    ids = torch.topk(masked, s.topk, dim=1).indices.to(torch.int64)  # (the device top-k returns the best first)
    sentinel = torch.full((1, s.sel_width - s.budget), SENT, dtype=torch.int64)
    row = emulate_selection_row(ids, block_offsets_host(s, row0), keep, fill, sentinel) & 0xFFFFFFFF
    length, cb = pos + 1, (pos + 1) // s.ratio
    for lane in range(s.users):
        r = row0 + lane
        got = row[r][row[r] != SENT] - lane * s.ctx
        best = torch.topk(scores[r, :cb], min(cb, s.topk)).indices
        blocks = ((best * s.ratio).unsqueeze(1) + torch.arange(s.ratio)).flatten()
        expect = torch.cat([blocks, torch.arange(s.ratio * cb, length)])
        assert sorted(got.tolist()) == sorted(expect.tolist()), (row0, pos, lane)
    for r in [*range(row0), *range(row0 + s.users, TILE)]:  # dead lanes: the one zero row (ctx - 1 of user 0)
        assert row[r][0] == s.ctx - 1 and bool((row[r][1:] == SENT).all())


@pytest.mark.parametrize("row0", [0, 16])
def test_row_writer_inputs(row0):
    s = small_shape()
    pos = 203
    host = StepInputs(s, row0, torch.zeros(s.ctx, s.rope), torch.zeros(s.ctx, s.rope)).host(pos)
    mt_row, slot = host["mt_row"][0].reshape(-1).to(torch.int64), host["ring_slot"][0].reshape(-1).to(torch.int64)
    for lane in range(s.users):
        assert mt_row[row0 + lane] == lane * s.ctx + pos and slot[row0 + lane] == pos % s.ratio


def test_dram_footprint_per_chip():
    """16 users, one kv head, bf16 [v | k] rows (1 KB) + compressed index keys (256 B per block): per layer and for the 10 QSA layers."""
    mb = lambda x: x / 2**20
    for ctx, kv_mb, idx_mb in ((8192 + 128, 130.0, 8.5), (32768 + 128, 514.0, 32.6)):
        s = QsaShape(ctx=ctx, **{**SMALL, "budget": 2048, "hidden": 2048})
        assert mb(s.kv_bytes) == pytest.approx(kv_mb, abs=1.0)
        assert mb(s.index_bytes) == pytest.approx(idx_mb, abs=0.6)
        assert 10 * (s.kv_bytes + s.index_bytes) < 8 * 2**30  # < 8 GiB of the 32 GB per chip at 32K


def test_length_mask_add_is_a_select():
    """segment_rows_masked.cpp writes bf16 0xFF7F into the masked columns instead of adding neg_mask: x + NEG == NEG for every finite score."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_stock import NEG

    neg = torch.tensor(NEG).bfloat16()
    assert int(neg.view(torch.int16).item()) & 0xFFFF == 0xFF7F
    x = (torch.randn(8192) * 1e4).bfloat16()
    assert torch.equal(x + neg, neg.expand_as(x))
    assert torch.equal(x + torch.zeros_like(x), x)

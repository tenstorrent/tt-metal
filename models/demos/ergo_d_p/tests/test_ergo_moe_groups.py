# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The grouped MoE forward's host-side bookkeeping, no device: which chunks share a forward, the rows each chip holds
and the padding config that masks them.

A grouped forward concatenates its chunks' residual streams on the sequence dim of each chip, so chip c holds chunk 0's
rows of chip c, then chunk 1's: the packed forward layout of ``chunk_layout.pack_forward_tokens``, which
``packed_real_rows`` counts real rows for.
"""

from types import SimpleNamespace

import pytest
import torch

from models.demos.common.prefill.chunk_layout import pack_forward_tokens, rotated_chunk_positions
from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.deepseek_v3_d_p.utils.chunk_config import PREFILL_CHUNK_TOKENS
from models.demos.ergo_d_p.tt import model as model_module
from models.demos.ergo_d_p.tt import moe as moe_module
from models.demos.ergo_d_p.tt.model import LABEL_SLICES, ErgoModel, group_chunks, group_padding_rows
from models.demos.ergo_d_p.tt.moe import ErgoMoE

SP = 4
CHUNK_LOCAL = PREFILL_CHUNK_TOKENS // SP


def chunk_ranges(n_tokens: int) -> list[tuple[int, int]]:
    return [(a, min(a + PREFILL_CHUNK_TOKENS, n_tokens)) for a in range(0, n_tokens, PREFILL_CHUNK_TOKENS)]


@pytest.mark.parametrize(
    "n_tokens, moe_chunks, sizes",
    [
        (100000, 2, [2] * 10),
        (32768, 2, [2, 2, 2, 1]),
        (8192, 2, [2]),
        (3 * PREFILL_CHUNK_TOKENS, 2, [2, 1]),
        (100000, 1, [1] * 20),
    ],
)
def test_group_chunks_keeps_order_and_leaves_the_rest_single(n_tokens, moe_chunks, sizes):
    chunks = chunk_ranges(n_tokens)
    groups = group_chunks(chunks, moe_chunks)
    assert [len(g) for g in groups] == sizes
    assert [c for g in groups for c in g] == chunks


def brute_rows(chunks: list[PrefillChunk]) -> list[int]:
    """Each chip's rows up to its last real one, from the positions the KV writer gives each row."""
    rows = []
    for chip in range(SP):
        flags = [
            c.actual_start <= p < c.actual_end
            for c in chunks
            for p in rotated_chunk_positions(c.actual_start, SP, CHUNK_LOCAL)[chip]
        ]
        rows.append(max((i + 1 for i, real in enumerate(flags) if real), default=0))
    return rows


@pytest.mark.parametrize("start", [0, PREFILL_CHUNK_TOKENS * 7, 4096, 160])
@pytest.mark.parametrize("last", [PREFILL_CHUNK_TOKENS, 1, 31, CHUNK_LOCAL, PREFILL_CHUNK_TOKENS // 3, 2720])
def test_group_padding_masks_only_the_last_chunks_pad_rows(start, last):
    chunks = [
        PrefillChunk(0, start, start + PREFILL_CHUNK_TOKENS),
        PrefillChunk(0, start + PREFILL_CHUNK_TOKENS, start + PREFILL_CHUNK_TOKENS + last),
    ]
    rows = group_padding_rows(chunks, SP, CHUNK_LOCAL)
    assert [r for r, _ in rows] == brute_rows(chunks)
    assert all(side == 0 for _, side in rows), "right padding"
    real = sum(r for r, _ in rows)
    assert real == PREFILL_CHUNK_TOKENS + last, "every real row is inside the count and no pad row is"


def test_group_padding_refuses_pad_rows_ahead_of_real_rows():
    chunks = [
        PrefillChunk(0, 0, PREFILL_CHUNK_TOKENS // 3),
        PrefillChunk(0, PREFILL_CHUNK_TOKENS, PREFILL_CHUNK_TOKENS + CHUNK_LOCAL + 1),
    ]
    with pytest.raises(AssertionError):
        group_padding_rows(chunks, SP, CHUNK_LOCAL)


def test_concatenated_chunks_are_the_packed_layout_and_split_back():
    tokens = torch.randperm(10 * PREFILL_CHUNK_TOKENS)
    starts = [0, PREFILL_CHUNK_TOKENS]
    per_chunk = [tokens[s : s + PREFILL_CHUNK_TOKENS].reshape(SP, CHUNK_LOCAL) for s in starts]
    joined = torch.cat(per_chunk, dim=-1)
    packed = pack_forward_tokens([tokens[s : s + PREFILL_CHUNK_TOKENS].tolist() for s in starts], starts, SP)
    assert joined.flatten().tolist() == packed
    for k, chunk in enumerate(per_chunk):
        assert torch.equal(joined[:, k * CHUNK_LOCAL : (k + 1) * CHUNK_LOCAL], chunk)


def test_each_chunks_rows_keep_their_label_slices():
    rows = torch.arange(2 * CHUNK_LOCAL)
    assert torch.equal(rows[CHUNK_LOCAL:] % LABEL_SLICES, rows[:CHUNK_LOCAL] % LABEL_SLICES)


class Rows:
    """A host stand-in for a device tensor that fails on use after ``deallocate``."""

    def __init__(self, t):
        self.t, self.freed = t, False

    @property
    def shape(self):
        return self.t.shape

    def get(self):
        assert not self.freed, "used after deallocate"
        return self.t

    def deallocate(self, force=True):
        self.freed = True


class Layer:
    """Per-chunk attention ``x + 10 * chunk`` and a per-row FFN ``2x + 1``; dense layers ``3x + chunk``."""

    def __init__(self, index, dense, calls):
        self.index, self.dense, self.calls = index, dense, calls

    def __call__(self, x, rope, transformation, kv, chunk, i, slot_start):
        self.calls.append(("dense", i, chunk))
        return Rows(3 * x.get() + chunk)

    def attend(self, x, rope, transformation, kv, chunk, i, slot_start):
        self.calls.append(("attend", i, chunk))
        return Rows(x.get() + 10 * chunk)

    def feed_forward(self, x, metadata, ffn):
        assert metadata is None and ffn == f"moe {self.index}"
        self.calls.append(("ffn", self.index, x.shape[2]))
        return Rows(2 * x.get() + 1)


def test_grouped_forward_runs_attention_per_chunk_and_each_moe_once(monkeypatch):
    rows, hidden, chunks, dense = 64, 8, 2, {0}
    calls = []
    model = ErgoModel.__new__(ErgoModel)
    model.layers = [Layer(i, i in dense, calls) for i in range(4)]
    model.group_moes = [None if i in dense else f"moe {i}" for i in range(4)]
    model.seq_len_per_chip, model.moe_chunks, model.transformation_mat, model.expert_labels = rows, chunks, None, None
    fake = SimpleNamespace(
        DRAM_MEMORY_CONFIG=None,
        concat=lambda parts, dim, memory_config: Rows(torch.cat([p.get() for p in parts], dim)),
        slice=lambda x, starts, ends: Rows(x.get()[tuple(slice(a, b) for a, b in zip(starts, ends))].clone()),
    )
    monkeypatch.setattr(model_module, "ttnn", fake)
    inputs = [torch.randn(1, 1, rows, hidden) for _ in range(chunks)]

    outs = model.prefill_forward_group([Rows(x.clone()) for x in inputs], None, None, [0, 1], [(0, 0), (0, 0)])

    for chunk, (x, out) in enumerate(zip(inputs, outs)):
        for layer in model.layers:
            x = 3 * x + chunk if layer.dense else 2 * (x + 10 * chunk) + 1
        assert torch.equal(out.get(), x)
    expected = [("dense", 0, 0), ("dense", 0, 1)]
    for i in range(1, 4):
        expected += [("attend", i, 0), ("attend", i, 1), ("ffn", i, chunks * rows)]
    assert calls == expected


def test_moe_with_rows_shares_weights_and_resizes(monkeypatch):
    monkeypatch.setattr(moe_module.ttnn, "repeat", lambda row, shape: ("bias", shape[2]))
    monkeypatch.setattr(moe_module.ttnn, "reshape", lambda t, shape: (t, shape))
    moe = ErgoMoE.__new__(ErgoMoE)
    moe.config = SimpleNamespace(num_experts=256, num_experts_per_tok=8, hidden_size=8192)
    moe.mesh_device = SimpleNamespace(shape=(SP, 8), get_num_devices=lambda: SP * 8)
    moe.ccl = SimpleNamespace(num_links=2, topology=None)
    moe.num_labels, moe.dispatch_sub_device, moe.router_bias_row = 256 + SP * 8, None, "row"
    moe.up, moe.down, moe.expert_norm = [], [], []
    moe.trace_controller, moe.padding_config, moe.route_counts, moe.route_histograms = "one", "own", "c", "h"
    moe.row_batches = moe_module.ROW_BATCHES
    moe._size(CHUNK_LOCAL)

    group = moe.with_rows(2 * CHUNK_LOCAL, "grouped", "shared")

    assert group.up is moe.up and group.down is moe.down and group.expert_norm is moe.expert_norm
    assert (group.trace_controller, group.padding_config, group.route_counts, group.route_histograms) == (
        "grouped",
        "shared",
        None,
        None,
    )
    assert (moe.trace_controller, moe.padding_config, moe.seq_len_per_chip) == ("one", "own", CHUNK_LOCAL)
    assert group.seq_len_per_chip == group.dispatch.seq_len_per_chip == 2 * CHUNK_LOCAL
    assert moe.dispatch.seq_len_per_chip == CHUNK_LOCAL
    assert group.max_tokens == 2 * moe.max_tokens and group.experts_per_chip == moe.experts_per_chip
    assert group.router_bias[1] == (2 * CHUNK_LOCAL, 256) and moe.router_bias[1] == (CHUNK_LOCAL, 256)
    assert group.router_program.per_core_M == 2 * moe.router_program.per_core_M
    assert group.router_program.in0_block_w == moe.router_program.in0_block_w, "the router's K order stays"
    assert group.row_batches == 2 * moe.row_batches, "row batches keep their size"

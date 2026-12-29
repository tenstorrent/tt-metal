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


CHUNK = PREFILL_CHUNK_TOKENS


def chunk_ranges(end: int, begin: int = 0) -> list[tuple[int, int]]:
    return [(a, min(a + CHUNK, end)) for a in range(begin, end, CHUNK)]


@pytest.mark.parametrize(
    "begin, end, moe_chunks, firsts",
    [
        (0, 100000, 2, list(range(0, 20, 2))),
        (0, 7 * CHUNK, 2, [0, 2, 4, 6]),
        (0, 6 * CHUNK + 100, 2, [0, 2, 4, 6]),
        (0, 7 * CHUNK + 100, 2, [0, 2, 4, 6]),
        (0, 8192, 2, [0]),
        (2 * CHUNK, 7 * CHUNK, 2, [2, 4, 6]),
        (3 * CHUNK, 8 * CHUNK + 100, 2, [3, 4, 6, 8]),
        (3 * CHUNK, 4 * CHUNK, 2, [3]),
        (0, 100000, 4, [0, 2, 4, 8, 12, 16]),
        (0, 3000, 4, [0]),
        (0, 2 * CHUNK, 4, [0]),
        (0, 3 * CHUNK, 4, [0, 2]),
        (0, 4 * CHUNK, 4, [0, 2]),
        (0, 5 * CHUNK, 4, [0, 2, 4]),
        (0, 5 * CHUNK + 100, 4, [0, 2, 4]),
        (0, 6 * CHUNK + 100, 4, [0, 2, 4, 6]),
        (0, 7 * CHUNK + 100, 4, [0, 2, 4]),
        (0, 8 * CHUNK, 4, [0, 2, 4]),
        (0, 11 * CHUNK, 4, [0, 2, 4, 8, 10]),
        (0, 21 * CHUNK + 777, 4, [0, 2, 4, 8, 12, 16, 20]),
        (0, 22 * CHUNK + 777, 4, [0, 2, 4, 8, 12, 16, 20, 22]),
        (5 * CHUNK, 13 * CHUNK, 4, [5, 6, 8, 12]),
        (0, 100000, 1, list(range(20))),
    ],
    ids=[
        "full",
        "full-odd-count",
        "partial-tail-alone",
        "partial-tail-paired",
        "short-prompt",
        "resumed-even",
        "resumed-odd",
        "resumed-odd-one-chunk",
        "moe-4-full-100k",
        "moe-4-one-partial-chunk",
        "moe-4-two-chunks",
        "moe-4-three-chunks",
        "moe-4-four-chunks",
        "moe-4-first-quad-chunk-alone",
        "moe-4-partial-tail-paired",
        "moe-4-partial-tail-alone",
        "moe-4-partial-tail-in-quad",
        "moe-4-quad-after-pairs",
        "moe-4-pair-and-one-after-quad",
        "moe-4-22-chunks",
        "moe-4-23-chunks",
        "moe-4-resumed-off-grid",
        "moe-1",
    ],
)
def test_group_chunks_on_the_absolute_grid(begin, end, moe_chunks, firsts):
    chunks = chunk_ranges(end, begin)
    groups = group_chunks(chunks, moe_chunks, CHUNK)
    assert [g[0][0] // CHUNK for g in groups] == firsts
    assert [c for g in groups for c in g] == chunks


def test_quads_start_after_the_warm_pairs_on_their_grid():
    for begin in range(0, 12 * CHUNK, CHUNK):
        for end in range(begin + 1, 26 * CHUNK, CHUNK // 2):
            for group in group_chunks(chunk_ranges(end, begin), 4, CHUNK):
                index, size = group[0][0] // CHUNK, len(group)
                assert size in (1, 2, 4) and index % size == 0, f"{size} chunks at chunk {index}"
                assert size < 4 or index >= 4, f"a quad at chunk {index}"
                assert all(e - s == CHUNK for s, e in group[:-1]), "only a group's last chunk may be partial"


def test_group_sizes_halve_down_to_one_chunk():
    with pytest.raises(AssertionError):
        group_chunks(chunk_ranges(6 * CHUNK), 3, CHUNK)


@pytest.mark.parametrize(
    "moe_chunks, n_chunks, starts",
    [(2, 10, {0, 2, 4, 6, 8}), (4, 22, {0, 2, 4, 8, 12, 16, 20})],
    ids=["moe-2", "moe-4"],
)
def test_resume_on_a_group_start_forms_the_full_prompts_groups(moe_chunks, n_chunks, starts):
    end = (n_chunks - 1) * CHUNK + 777
    full = group_chunks(chunk_ranges(end), moe_chunks, CHUNK)
    assert {g[0][0] // CHUNK for g in full} == starts
    for resume in range(0, end, CHUNK):
        resumed = group_chunks(chunk_ranges(resume), moe_chunks, CHUNK)
        resumed += group_chunks(chunk_ranges(end, resume), moe_chunks, CHUNK)
        assert (resumed == full) == (resume // CHUNK in starts), f"resume at chunk {resume // CHUNK}"


@pytest.mark.parametrize(
    "moe_chunks, resume, end, sizes",
    [(2, CHUNK + CHUNK // 2, 5 * CHUNK + 1, [1, 2, 2]), (4, 4 * CHUNK + CHUNK // 2, 12 * CHUNK + 1, [1, 1, 2, 4, 1])],
    ids=["moe-2", "moe-4"],
)
def test_a_mid_chunk_resume_runs_smaller_groups_until_the_next_start(moe_chunks, resume, end, sizes):
    first = -(-resume // CHUNK) * CHUNK
    chunks = [(resume, first)] + chunk_ranges(end, first)
    assert [len(g) for g in group_chunks(chunks, moe_chunks, CHUNK)] == sizes
    off_grid = chunk_ranges(end, resume)
    assert [len(g) for g in group_chunks(off_grid, moe_chunks, CHUNK)] == [1] * len(off_grid)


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


@pytest.mark.parametrize("size", [2, 4])
@pytest.mark.parametrize("start", [0, PREFILL_CHUNK_TOKENS * 7, 4096, 160])
@pytest.mark.parametrize("last", [PREFILL_CHUNK_TOKENS, 1, 31, CHUNK_LOCAL, PREFILL_CHUNK_TOKENS // 3, 2720])
def test_group_padding_masks_only_the_last_chunks_pad_rows(size, start, last):
    full = (size - 1) * PREFILL_CHUNK_TOKENS
    chunks = [PrefillChunk(0, a, a + PREFILL_CHUNK_TOKENS) for a in range(start, start + full, PREFILL_CHUNK_TOKENS)]
    chunks.append(PrefillChunk(0, start + full, start + full + last))
    rows = group_padding_rows(chunks, SP, CHUNK_LOCAL)
    assert [r for r, _ in rows] == brute_rows(chunks)
    assert all(side == 0 for _, side in rows), "right padding"
    real = sum(r for r, _ in rows)
    assert real == full + last, "every real row is inside the count and no pad row is"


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
        assert metadata is None
        self.calls.append(("ffn", ffn, x.shape[2]))
        return Rows(2 * x.get() + 1)


@pytest.mark.parametrize("chunks", [2, 4])
def test_grouped_forward_runs_attention_per_chunk_and_each_moe_once(monkeypatch, chunks):
    rows, hidden, dense = 64, 8, {0}
    calls = []
    model = ErgoModel.__new__(ErgoModel)
    model.layers = [Layer(i, i in dense, calls) for i in range(4)]
    model.group_moes = {size: [None if i in dense else f"{size}-chunk moe {i}" for i in range(4)] for size in (2, 4)}
    model.seq_len_per_chip, model.moe_chunks, model.transformation_mat, model.expert_labels = rows, 4, None, None
    fake = SimpleNamespace(
        DRAM_MEMORY_CONFIG=None,
        concat=lambda parts, dim, memory_config: Rows(torch.cat([p.get() for p in parts], dim)),
        slice=lambda x, starts, ends: Rows(x.get()[tuple(slice(a, b) for a, b in zip(starts, ends))].clone()),
    )
    monkeypatch.setattr(model_module, "ttnn", fake)
    inputs = [torch.randn(1, 1, rows, hidden) for _ in range(chunks)]

    outs = model.prefill_forward_group(
        [Rows(x.clone()) for x in inputs],
        None,
        None,
        list(range(chunks)),
        [(0, 0)] * chunks,
        on_layer_complete=lambda i: calls.append(("complete", i)),
    )

    for chunk, (x, out) in enumerate(zip(inputs, outs)):
        for layer in model.layers:
            x = 3 * x + chunk if layer.dense else 2 * (x + 10 * chunk) + 1
        assert torch.equal(out.get(), x)
    expected = [("dense", 0, k) for k in range(chunks)] + [("complete", 0)]
    for i in range(1, 4):
        expected += [("attend", i, k) for k in range(chunks)]
        expected += [("ffn", f"{chunks}-chunk moe {i}", chunks * rows), ("complete", i)]
    assert calls == expected


def test_grouped_forward_refuses_a_size_it_did_not_build():
    model = ErgoModel.__new__(ErgoModel)
    model.group_moes = {2: [None]}
    with pytest.raises(AssertionError):
        model.prefill_forward_group([None] * 3, None, None, [0] * 3, [(0, 0)] * 3)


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

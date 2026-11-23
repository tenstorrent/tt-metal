# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The packed decode inputs on the host (tt/slots.py DecodePack, SlotQSAIndexer.decode_fields): the packing keeps every
field's 32 bits at an aligned offset, and the vectorized QSA fields equal the per-chip rows built one chip at a time."""

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tt.qsa_indexer import SENTINEL, IndexerConfig, causal_rows, tail_rows
from models.demos.qwen38_flash_next.tt.slot_attention import SlotQSAIndexer
from models.demos.qwen38_flash_next.tt.slots import DECODE_CQ, PACK_ALIGN, SKIP, DecodePack, SlotDecodeInputs, bits32


def test_pack_keeps_every_fields_bits_at_an_aligned_offset():
    rows, cols = 2, 4
    pack = DecodePack({"ids": cols, "rows": 1, "flags": cols, "dense": 70})
    offsets = [o for o, _ in pack.fields.values()]
    assert all(o % PACK_ALIGN == 0 for o in offsets) and pack.width % PACK_ALIGN == 0
    values = {
        "ids": torch.randint(0, 150_000, (rows, cols, cols)),
        "rows": torch.tensor([[SKIP, 5, 0, 1 << 20], [7, SKIP, 3, 2]])[..., None],
        "flags": torch.tensor([[1.0, 0.0, 1.0, 1.0], [0.0, 1.0, 0.0, 0.0]])[:, None, :].expand(rows, cols, cols),
        "dense": torch.where(torch.rand(rows, cols, 70) < 0.5, torch.tensor(SENTINEL), torch.tensor(9)),
    }
    out = pack.host(values)
    assert out.shape == (rows, cols, 1, pack.width) and out.dtype == torch.int32
    for name, (offset, width) in pack.fields.items():
        got = out[:, :, 0, offset : offset + width]
        assert torch.equal(got, bits32(values[name])), name
        if values[name].dtype == torch.float32:
            assert torch.equal(got.view(torch.float32), values[name]), f"{name}: fp32 bits"
        else:  # uint32 on device: the same bits as the unsigned value
            assert torch.equal(got.to(torch.int64) & 0xFFFFFFFF, values[name].to(torch.int64)), name
    padding = torch.ones(pack.width, dtype=torch.bool)
    for offset, width in pack.fields.values():
        padding[offset : offset + width] = False
    assert (out[..., padding] == 0).all()


def test_pack_rejects_missing_or_misshaped_fields(expect_error):
    pack = DecodePack({"a": 2, "b": 1})
    with expect_error(AssertionError, "pack fields"):
        pack.host({"a": torch.zeros(1, 1, 2)})
    with expect_error(AssertionError, "field a"):
        pack.host({"a": torch.zeros(1, 1, 3), "b": torch.zeros(1, 1, 1)})


class _Tables:
    dim = 64


def _indexer(budget, ratio, rope_offset=0):
    """A SlotQSAIndexer with only what decode_fields reads (no device)."""
    indexer = object.__new__(SlotQSAIndexer)
    indexer.cfg = IndexerConfig(
        hidden=64, n_heads=4, head_dim=128, budget=budget, compress_ratio=ratio, rope=_Tables(), eps=1e-6
    )
    indexer._rope_offset = rope_offset
    return indexer


def _reference(indexer, positions, active):
    """The per-chip loop decode_inputs ran before the fields were vectorized."""
    c = indexer.cfg
    r = c.compress_ratio
    p = torch.where(active, positions, torch.zeros_like(positions))
    n = (p + 1) // r
    rows, cols = p.shape
    idx_w = c.index_width

    def span(q):
        return (q, q + 1) if q < c.dense_rows else (0, 1)

    dense = torch.stack(
        [torch.stack([causal_rows(*span(int(p[i, j])), idx_w)[0] for j in range(cols)]) for i in range(rows)]
    )
    tails = torch.stack(
        [
            torch.stack([tail_rows(int(p[i, j]), int(p[i, j]) + 1, r, idx_w - c.budget)[0] for j in range(cols)])
            for i in range(rows)
        ]
    )
    use_sparse = (active & (n > c.block_topk))[:, :, None].expand(-1, -1, idx_w)
    ones = torch.full(use_sparse.shape, SENTINEL, dtype=torch.int64)
    completes = active & ((p + 1) % r == 0)
    return {
        "keep": ((p % r != 0) | ~active).float()[..., None],  # 1 on an inactive chip: the sum passes through
        "hold": active.float()[..., None],
        "store_index": torch.where(completes, p // r, torch.full_like(p, -1))[..., None],
        "query": p.float()[..., None],
        "dense": dense,
        "tail": tails,
        "mask": torch.where(use_sparse, ones, torch.zeros_like(ones)),
        "inv": torch.where(use_sparse, torch.zeros_like(ones), ones),
        "q_pos": (p.clamp(min=0) + indexer._rope_offset)[..., None],
        "store_pos": ((p + 1 - r).clamp(min=0) + indexer._rope_offset)[..., None],
    }


@pytest.mark.parametrize("rope_offset", [0, 256])
def test_qsa_decode_fields_match_the_per_chip_rows(rope_offset):
    indexer = _indexer(budget=128, ratio=4, rope_offset=rope_offset)
    c = indexer.cfg
    # Around every boundary: block starts / ends, the last dense row, the first sparse step, far past the budget.
    edges = [0, 1, 2, 3, 4, 5, c.dense_rows - 1, c.dense_rows, c.dense_rows + 1, c.budget, c.budget + 4, 1000, 4095]
    positions = torch.tensor(edges + [7, 63, 130]).reshape(4, 4)
    active = torch.ones_like(positions, dtype=torch.bool)
    active[1, 2] = active[3, 0] = active[0, 0] = False
    got = indexer.decode_fields(positions, active)
    want = _reference(indexer, positions, active)
    widths = indexer.decode_field_widths()
    assert set(got) == set(want) == set(widths)
    for name, values in want.items():
        assert got[name].shape == (4, 4, widths[name]), f"{name}: {tuple(got[name].shape)}"
        assert torch.equal(bits32(got[name]), bits32(values)), name


def test_inputs_are_written_on_the_decode_queue(monkeypatch):
    """The first write allocates, the later ones write in place: both on DECODE_CQ, the queue the decode trace replays
    on (a write waits there for the replays enqueued before it)."""
    calls = []
    monkeypatch.setattr(ttnn, "to_device", lambda host, mesh, **kw: calls.append(("alloc", kw)) or f"device {host}")
    monkeypatch.setattr(ttnn, "copy_host_to_device_tensor", lambda host, t, **kw: calls.append(("write", kw)))
    inputs = SlotDecodeInputs()
    for step in range(3):
        inputs.write(None, "packed", f"step {step}")
    assert [c[0] for c in calls] == ["alloc", "write", "write"] and inputs.writes == 3
    assert calls[0][1]["queue_id"] == DECODE_CQ and all(kw["cq_id"] == DECODE_CQ for _, kw in calls[1:])

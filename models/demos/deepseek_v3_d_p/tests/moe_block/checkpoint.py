# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Model-independent scoring and load accounting for recorded MoE calls."""


import torch

import ttnn
from tt_py_test_utils_common.measure.accuracy import nrmse, pcc


def owner_rows(tensor, mesh_shape, row_blocks, chunk, width=None, pad_rows=0):
    """Undo the MoE head's TP ownership inside each SP row and drop trailing SP padding."""
    sp, tp = mesh_shape
    rows, extra = divmod(chunk, sp)
    assert not extra and row_blocks > 0 and (rows + pad_rows) % (row_blocks * tp) == 0
    shards = ttnn.get_device_tensors(tensor)
    assert len(shards) == sp * tp
    width = width or shards[0].shape[-1]
    local = (rows + pad_rows) // tp
    data = torch.stack([ttnn.to_torch(x).reshape(local, width) for x in shards])
    ordered = data.reshape(sp, tp, row_blocks, local // row_blocks, width).transpose(1, 2)
    return ordered.reshape(sp, rows + pad_rows, width)[:, :rows].reshape(chunk, width)


def check_placement(head, dims, chunk, *, live=None):
    """Rebuild a single row block's dispatch table, including its padding, from physical routing rows.

    For a chunk-aligned start the live rows form a prefix in chip order. The head groups them
    by destination expert, then local token, source chip and top-k lane.
    """
    shards = ttnn.get_device_tensors(head.routing_rows)
    chips, k = len(shards), dims.top_k
    rows, extra = divmod(chunk, chips)
    experts, remainder = divmod(dims.num_experts, chips)
    assert head.row_blocks == 1 and not extra and not remainder
    live = chunk if live is None else live
    assert 0 < live <= chunk
    words = torch.cat([ttnn.to_torch(t).reshape(rows, 2 * k) for t in shards])[:live].long() & 0xFFFF
    ids, weights = words.chunk(2, dim=1)
    assert ids.max() < dims.num_experts
    parts = [ttnn.get_device_tensors(t) for t in (head.counts, head.regions, head.token_index, head.table)]
    assert all(len(t) == chips for t in parts)
    for chip, tensors in enumerate(zip(*parts, strict=True)):
        owner, pick = torch.where(ids // experts == chip)
        local = ids[owner, pick] % experts
        token, source = owner % rows, owner // rows
        counts = torch.bincount(local, minlength=experts)
        span = ((counts + 31) // 32) * 32
        starts = span.cumsum(0) - span
        order = torch.argsort((local * rows + token) * chips + source, stable=True)
        offsets = starts - (counts.cumsum(0) - counts)
        pos = offsets[local[order]] + torch.arange(order.numel())
        indices = torch.zeros(int(span.sum()), dtype=torch.long)
        indices[pos] = owner[order]
        table = torch.zeros((indices.numel(), 2), dtype=torch.long)
        table[pos, 0] = (weights[owner, pick][order] & 0x7FFF) << 16
        table[pos, 1] = ((local << 24) | (token << 8) | source)[order]

        own = slice(experts * chip, experts * (chip + 1))
        sizes, regions, tokens, actual = [ttnn.to_torch(t).reshape(-1).long() for t in tensors]
        assert torch.equal(sizes[own], counts), f"Counts on chip {chip}"
        assert torch.equal(regions[own], starts), f"Regions on chip {chip}"
        assert torch.equal(tokens[: indices.numel()], indices), f"Token order on chip {chip}"
        actual = actual[: table.numel()].view(-1, 2)
        actual[:, 0] &= 0xFFFFFF00  # Physical port or accumulator, independent of token and score.
        assert torch.equal(actual, table), f"Routing table on chip {chip}"
    return ids, weights


def routing_counts(head, num_experts: int, chips: int) -> torch.Tensor:
    """Per-(chip, local_expert) planned real-token counts from moe_head.counts."""
    epc = num_experts // chips
    return torch.stack(
        [
            ttnn.to_torch(d).reshape(-1)[i * epc : (i + 1) * epc].to(torch.int64)
            for i, d in enumerate(ttnn.get_device_tensors(head.counts))
        ]
    )


def owner_loads(counts):
    """Read each active expert once and round its assigned rows to 32-token tiles."""
    active = (counts > 0).sum(1)
    assignments = counts.sum(1)
    tiles = ((counts + 31) // 32).sum(1)
    return dict(
        active=int(active.sum()),
        max_active=int(active.max()),
        max_load=int(assignments.max()),
        tiles=int(tiles.sum()),
        active_per_chip=active.tolist(),
        assignments_per_chip=assignments.tolist(),
        tiles_per_chip=tiles.tolist(),
    )


def block_accuracy(actual, expected, packed_expected=None):
    """Score one device result against checkpoint and stored weights outside the timed region."""
    actual, expected = actual.flatten(), expected.flatten()
    result = dict(accuracy_precision="fp64", pcc=float(pcc(expected, actual)), nrmse=float(nrmse(expected, actual)))
    if packed_expected is not None:
        packed = packed_expected.flatten()
        result.update(
            packed_pcc=float(pcc(packed, actual)),
            packed_nrmse=float(nrmse(packed, actual)),
            conversion_nrmse=float(nrmse(expected, packed)),
        )
    return result

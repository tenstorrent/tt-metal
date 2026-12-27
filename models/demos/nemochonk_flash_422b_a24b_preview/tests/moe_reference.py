# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Run the CPU MoE with routed matrices packed as in the Blaze tests."""

import hashlib
from pathlib import Path

import torch

import ttnn
from models.demos.deepseek_v3_d_p.tests.moe_block.block_cases import _bfp4_round_trip
from models.demos.deepseek_v3_d_p.tt.moe_block.flat_gather import flat_weights_module
from models.demos.nemochonk_flash_422b_a24b_preview.reference.cache import cached_reference
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.mesh_traffic import moe_traffic
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.roofline import routed_owner_cost
from models.demos.nemochonk_flash_422b_a24b_preview.tt.routed_weights import ROUTED_CONVERSION, CheckpointExperts
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK


def check_routed_traffic(layout):
    """Check the one-read, uniform-bank assumption of the Flash BFP4_B roofline.

    Count payload requested by the readers, excluding padding in the stored
    weight regions. A pinned expert can have multiple compute entries. Both
    projections must read per *load* to count that expert just once.
    """
    weights = flat_weights_module()
    banks = layout["dram_banks"]
    assert layout["nongated"] and banks == layout["gate_up_weight_slots"] == 8
    assert layout["pin_chunk_sub_blocks"] == 1 and layout["down_weights_per_load"]
    assert layout["down_weight_ring_experts"] == 2
    assert layout["gate_up_weight_ring_blocks"] == 2 * layout["gate_up_k_blocks"]
    # One gate/up weight slot per bank. Flash has an up matrix only.
    groups = layout["column_groups_per_weight_slot"]
    assert len(layout["gate_up_cores"]) == banks * groups == 56
    up = groups * layout["gate_up_pairs_per_core"] * layout["gate_up_k_blocks"] * weights.KBLK
    assert up == (1536 // 32) * (7168 // 32) // banks
    # down_weight_reader::block_source uses the block index in the packed
    # expert table, not the order in which the router selected the experts.
    columns = layout["down_columns_per_core"]
    patterns = layout["down_bank_patterns"]
    kt = layout["down_k_tiles"]
    assert layout["down_ksplit"] == 8 and len(columns) == 48
    for expert in range(32):
        down = [0] * banks
        for width, pattern in zip(columns, patterns, strict=True):
            assert len(pattern) == banks and all(0 <= bank < banks for bank in pattern)
            k = weights.down_k_block_tiles(width, kt)
            blocks = kt // k
            for block in range(expert * blocks, (expert + 1) * blocks):
                down[pattern[block % banks]] += k * width
        assert down == [up] * banks, (expert, up, down)
    per_bank = 2 * up * 576
    cost = routed_owner_cost(32, 1600, 64)
    assert 32 * banks * per_bank == cost["weight_bytes"]
    return cost["weight_bytes"]


class StoredExperts:
    """The donor's TT BFP4_B storage reference, dequantized only for selected experts."""

    def __init__(self, source):
        self.source = source

    def weight(self, expert, projection):
        weight = self.source.weight(expert, projection)
        if isinstance(self.source, CheckpointExperts):
            # Reference calls visit each selected matrix once in expert order.
            self.source.pairs.pop(expert)
        return _bfp4_round_trip(weight)


def verify_packing(experts):
    """Check every matrix, including experts the current chunk does not select."""
    for expert in range(experts.source.n):
        for name in ("w1", "w2"):
            if not torch.equal(_bfp4_round_trip(experts.weight(expert, name)), experts.weight(expert, name)):
                raise ValueError(f"BFP4_B pack changed projected expert {expert} {name}")


def stored_routed(ref, layer, shortcut, routes, *, cache=None):
    def project():
        weights = ref.w[layer]
        stored = {**weights, "experts": StoredExperts(CheckpointExperts(weights))}
        gated = ref.component(layer, "latent_down")(None, shortcut)
        result = ref.component(layer, "latent_up")(None, ref._experts(stored, gated, routes))
        return (result.contiguous(),)

    if cache is None:
        return project()[0]
    # Use the same validated checkpoint identity as the stage's persistent tensorbins.
    base = hashlib.sha256(f"{ROUTED_CONVERSION} {layer} {ref.dtype}".encode())
    base.update((cache / "identity.json").read_bytes())
    root = Path(__file__).resolve().parents[1]
    for file in ("tt/routed_weights.py", "reference/model.py", "reference/weights.py", "tests/moe_reference.py"):
        base.update((root / file).read_bytes())
    return cached_reference(cache / "reference", base, (shortcut, routes), ("routed",), project)[0]


def _expected_placement(rows, chip):
    """Flash F1. Reconstruct active rows in the shared head's (expert, token, source, k) order."""
    assert rows.shape[1] == 20 and 0 < rows.shape[0] <= 2560
    ids, weights = (rows.long() & 0xFFFF).chunk(2, dim=1)
    owner, k = torch.where(ids // 32 == chip)
    local = ids[owner, k] % 32
    # Owners are contiguous groups of 160 tokens in the SP x TP mesh.
    token, source = owner % 160, owner // 160
    counts = torch.bincount(local, minlength=32)
    span = ((counts + 31) // 32) * 32
    starts = span.cumsum(0) - span
    order = torch.argsort((local * 160 + token) * 16 + source, stable=True)
    offsets = starts - (counts.cumsum(0) - counts)
    pos = offsets[local[order]] + torch.arange(order.numel())
    total = int(span.sum())
    indices = torch.zeros(total, dtype=torch.long)
    indices[pos] = owner[order]
    table = torch.zeros((total, 2), dtype=torch.long)
    table[pos, 0] = (weights[owner, k][order] & 0x7FFF) << 16
    table[pos, 1] = ((local << 24) | (token << 8) | source)[order]
    return counts, starts, indices, table


def check_dispatch_traffic(head, picks):
    """Read one word per token after profiling. The head retains these until the next call."""
    words = torch.stack([ttnn.to_torch(t).long().reshape(-1) for t in ttnn.get_device_tensors(head.route_words)])
    return moe_traffic(words.numpy(), picks=picks.numpy())


def expert_counts(ids):
    """Group physical picks across all live lanes before rounding each expert to tiles."""
    if ids.shape not in ((2560, 10), (4, 2560, 10)) or ids.dtype != torch.long:
        raise ValueError("Expected top-ten expert IDs for one or four full chunks")
    if ids.min() < 0 or ids.max() >= 512 or (ids.sort(dim=-1).values.diff(dim=-1) == 0).any():
        raise ValueError("Expected ten distinct physical experts per token")
    return torch.bincount(ids.flatten(), minlength=512).reshape(16, 32)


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


def packed_route_rows(rows, row_blocks):
    """Return [lane, token, word] for four complete chunks on the SP4 x TP4 head."""
    if rows.shape != (16, 640, 20) or row_blocks <= 0 or 640 % row_blocks:
        raise ValueError("Expected 16 owner tables with complete F4 row blocks")
    # Same order as the donor's padding test. The head visits row blocks
    # within each TP owner. Interleave the owners before separating lanes.
    by_owner = rows.reshape(4, 4, row_blocks, -1, 20)
    by_sp = by_owner.transpose(1, 2).reshape(4, 4, 640, 20)
    return by_sp.transpose(0, 1).reshape(4, 2560, 20).long() & 0xFFFF


def check_placement(head, *, live=2560, return_weights=False):
    """Validate the entire active table and the zero padding, outside timing."""
    rows = torch.cat([ttnn.to_torch(t).reshape(-1, 20) for t in ttnn.get_device_tensors(head.routing_rows)])
    # At a chunk boundary the routed rows are the first live tokens across the 16 owners.
    assert tuple(rows.shape) == (2560, 20) and 0 < live <= 2560
    rows = rows[:live]
    outputs = [ttnn.get_device_tensors(t) for t in (head.counts, head.regions, head.token_index, head.table)]
    assert all(len(shards) == 16 for shards in outputs)
    for chip, parts in enumerate(zip(*outputs, strict=True)):
        counts, starts, indices, table = _expected_placement(rows, chip)
        own = slice(32 * chip, 32 * (chip + 1))
        count_words, start_words, index_words, table_words = [ttnn.to_torch(t).reshape(-1).long() for t in parts]
        assert torch.equal(count_words[own], counts), f"Counts on chip {chip}"
        assert torch.equal(start_words[own], starts), f"Regions on chip {chip}"
        assert torch.equal(index_words[: indices.numel()], indices), f"Token order on chip {chip}"
        actual = table_words[: table.numel()].view(-1, 2)
        # The low byte selects a physical port or accumulator. Routing
        # identity and exact BF16 scores are independent of placement.
        actual[:, 0] &= 0xFFFFFF00
        assert torch.equal(actual, table), f"Routing table on chip {chip}"
    picks = rows[:, :10].long() & 0xFFFF
    if return_weights:
        return picks, rows[:, 10:].long() & 0xFFFF
    return picks


def routing_ids(layer, width=1):
    """Read each owner once per forward and recover the logical lane and token order."""
    block = layer.feed_forward._block(CHUNK * width, width)
    shards = [ttnn.to_torch(t).reshape(-1, 20) for t in ttnn.get_device_tensors(block.last_head.routing_rows)]
    if width == 4:
        return packed_route_rows(torch.stack(shards), block.row_blocks)[:, :, :10]
    rows = torch.cat(shards)
    assert width == 1 and tuple(rows.shape) == (CHUNK, 20), rows.shape
    return (rows[:, :10].long() & 65535).unsqueeze(0)

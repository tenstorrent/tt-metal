# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU bridge from vLLM per-layer KV metadata to Inkling's six group tables."""

import torch

from .roofline import VISITS

GROUPS = 6
BLOCK = 128
WINDOW = 1024
VISIT_COUNT = len(VISITS)
BUFFER_COUNT = VISIT_COUNT // GROUPS


def specifications():
    from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec

    # Plugin divides total KV heads by its runtime-discovered TP count.
    common = dict(block_size=BLOCK, num_kv_heads=8, head_size=128, dtype=torch.bfloat16)
    return {
        f"model.layers.{visit}.self_attn": (
            FullAttentionSpec(**common)
            if layer % GROUPS == GROUPS - 1
            else SlidingWindowSpec(sliding_window=WINDOW, **common)
        )
        for visit, layer in enumerate(VISITS)
    }


def allocation(per_layer_specs):
    """Check pinned LBNHC sharing before allocating any device storage."""
    if len(per_layer_specs) != VISIT_COUNT:
        raise ValueError(f"Expected {VISIT_COUNT} logical layer specs")
    count = per_layer_specs[0][0][0]
    if count < GROUPS + 1:
        raise ValueError(f"Too few physical blocks ({count})")
    for visit, (shape, dtype, index) in enumerate(per_layer_specs):
        if tuple(shape) != (count, 2, BLOCK, 128) or dtype != torch.bfloat16 or index != visit // GROUPS:
            raise ValueError(f"Unexpected hybrid KV layout at visit {visit}: {shape}, {dtype}, {index}")
    return count


def group_tables(page_tables_per_layer, rows):
    """On a reload only, pack the six tables in visit order, trimming extra rows."""
    if page_tables_per_layer is None or len(page_tables_per_layer) != VISIT_COUNT or rows < 1:
        raise ValueError(f"Expected {VISIT_COUNT} per-layer tables and at least one row")
    groups = []
    for visit, table in enumerate(page_tables_per_layer):
        if (
            not isinstance(table, torch.Tensor)
            or table.ndim != 2
            or len(table) < rows
            or table.shape[1] < 1
            or table.device.type != "cpu"
            or table.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError(f"Invalid block table at visit {visit}")
        if visit < GROUPS:
            if groups and table.shape[1] != groups[0].shape[1]:
                raise ValueError("Inconsistent table widths")
            groups.append(table)
        else:
            first = groups[visit % GROUPS]
            # Plugin may have padded separately, so identity is only a fast path.
            if table is not first and not torch.equal(table[:rows], first[:rows]):
                raise ValueError(f"Layer {visit} has an unexpected group table")
    packed = torch.stack([t[:rows] for t in groups], dim=1)
    if packed.dtype != torch.int32 and not torch.equal(packed, packed.int().long()):
        raise ValueError("Block ID exceeds int32 range")
    return packed.int()


def check_pages(table, positions, num_blocks, starts=None):
    """Validate only referenced IDs. Positions are inclusive final input positions.

    During decode, -1 denotes an inactive row. On prefill include the history
    of the first query and all subsequent pages, even when the slice is longer
    than the sliding window. Earlier columns can be null or previously leased.
    """
    positions = positions.flatten()
    if (
        table.ndim != 3
        or table.shape[:2] != (len(positions), GROUPS)
        or not 1 <= len(positions) <= 16
        or table.dtype != torch.int32
        or table.device.type != "cpu"
    ):
        raise ValueError((table.shape, positions.shape))
    if starts is None:
        starts = positions
    else:
        starts = starts.flatten()
        if starts.shape != positions.shape or (starts < 0).any() or (starts > positions).any():
            raise ValueError("Invalid prefill range")
    width = int(positions.max()) // BLOCK + 1
    if int(positions.min()) < -1 or width > table.shape[2]:
        raise ValueError("Missing block table column or invalid position")
    if width == 0:
        return
    ids = table[:, :, :width]
    present = (ids > 0) & (ids < num_blocks)
    first = ((starts.long() - (WINDOW - 1)).clamp_min(0) // BLOCK)[:, None]
    key = torch.arange(width)[None, :]
    used = key <= positions[:, None] // BLOCK
    invalid_full = used & ~present[:, -1]
    invalid_local = used & (key >= first) & ~present[:, :-1].all(dim=1)
    if (invalid_full | invalid_local).any():
        raise ValueError("A live hybrid page is null or outside the allocated pool")


def refresh_pages(generator, plan, page_table, active, positions):
    """Apply a v1 table-only refresh while preserving resident device inputs."""
    table = page_table[active]
    generator._check_pages(table, positions)
    plan.update_pages(table)

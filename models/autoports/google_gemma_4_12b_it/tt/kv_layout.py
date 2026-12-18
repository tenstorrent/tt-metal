# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Paged KV layout of google/gemma-4-12B-it as vLLM's hybrid KV groups produce it.

vLLM 0.32 (non block-outermost layout, which is what the TT worker advertises) unifies the page size of the two
attention types by raising the block size of the smaller one: a full layer stores 1 x 512 per token, a sliding layer
8 x 256, so the full group's block holds 4x the tokens of a sliding block (block 128 vs 32 at --block-size 32). It then
splits the 48 layers into groups of 8 layers of one type each (min layer count per type = 8 full layers): one full
group and five sliding groups. Physical storage is 8 buffers (per K and V here); buffer j is shared by the j-th layer
of every group, and the block pool is shared by all groups, so block ids of different groups never collide. Each
group has its own page table (the plugin expands them to ``page_tables_per_layer``).

This module derives that layout from the plugin's ``per_layer_specs`` (or builds the same layout standalone for
tests) and allocates the shared buffers. One device tensor per (buffer, K|V) in the sliding geometry
``[num_blocks, 8, 32, 256]``; full layers get a metadata view ``[num_blocks, 1, 128, 512]`` of the same buffer (same
tiles per block, so block b of either view is the same 64 tiles).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

N_LAYERS = 48
FULL_EVERY = 6  # layer i is full attention when i % 6 == 5
SLIDING_WINDOW = 1024
SLIDING_KV = (8, 256)  # kv heads, head dim
FULL_KV = (1, 512)


def layer_kind(i: int) -> str:
    return "full" if i % FULL_EVERY == FULL_EVERY - 1 else "sliding"


@dataclass
class KVGroup:
    kind: str  # "full" | "sliding"
    block_size: int  # tokens per block in this group
    layers: list[int]
    num_kv_heads: int
    head_dim: int
    table_width: int = 0  # page-table columns the generator keeps for this group (cdiv(max_len, block_size))


@dataclass
class KVLayout:
    num_blocks: int
    groups: list[KVGroup]
    layer_group: list[int]  # group index of each layer
    tensor_idx: list[int]  # shared physical buffer of each layer
    max_seq_len: int
    window: int = SLIDING_WINDOW
    dtype_note: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def num_buffers(self) -> int:
        return max(self.tensor_idx) + 1

    def group_of(self, layer: int) -> KVGroup:
        return self.groups[self.layer_group[layer]]

    def rep_layer(self, g: int) -> int:
        """A layer whose page table stands for group g (all layers of a group share one table)."""
        return self.groups[g].layers[0]

    def tables_from_per_layer(self, per_layer, rows=None):
        """Per-group torch tables from the plugin's per-layer list (one entry per layer, shared per group)."""
        out = []
        for g, grp in enumerate(self.groups):
            t = per_layer[grp.layers[0]]
            out.append(t if rows is None else t[:rows])
        return out


def _finish(groups, layer_group, tensor_idx, num_blocks, max_seq_len):
    for g in groups:
        g.table_width = math.ceil(max_seq_len / g.block_size)
    return KVLayout(
        num_blocks=num_blocks, groups=groups, layer_group=layer_group, tensor_idx=tensor_idx, max_seq_len=max_seq_len
    )


def layout_from_per_layer_specs(per_layer_specs, max_seq_len: int) -> KVLayout:
    """Derive the group partition from the plugin's ``[(shape, dtype, tensor_idx)]`` per layer.

    vLLM forms each group from consecutive layers of one type and shares buffer j between the j-th layer of every
    group, so the k-th layer of a type that names buffer j belongs to the k-th group of that type.
    """
    if len(per_layer_specs) != N_LAYERS:
        raise ValueError(f"expected {N_LAYERS} per-layer KV specs, got {len(per_layer_specs)}")
    num_blocks = {spec[0][0] for spec in per_layer_specs}
    if len(num_blocks) != 1:
        raise ValueError(f"layers disagree on num_blocks: {num_blocks}")
    num_blocks = num_blocks.pop()
    seen: dict[tuple[str, int], int] = {}
    key_of_layer = []
    for i, (shape, _dtype, tidx) in enumerate(per_layer_specs):
        kind = layer_kind(i)
        heads, head_dim = (shape[1], shape[3])
        want = FULL_KV if kind == "full" else SLIDING_KV
        if (heads, head_dim) != want:
            raise ValueError(f"layer {i} ({kind}) spec {shape} does not match {want}")
        rank = seen.get((kind, tidx), 0)
        seen[(kind, tidx)] = rank + 1
        key_of_layer.append((kind, rank, shape[2]))
    keys = sorted(set(key_of_layer), key=lambda k: (k[0] != "full", k[1]))
    groups = []
    for kind, rank, bs in keys:
        layers = [i for i, k in enumerate(key_of_layer) if k == (kind, rank, bs)]
        heads, head_dim = FULL_KV if kind == "full" else SLIDING_KV
        groups.append(KVGroup(kind, bs, layers, heads, head_dim))
    gidx = {(g.kind, r): n for n, (g, (_, r, _)) in enumerate(zip(groups, keys))}
    layer_group = [gidx[(k[0], k[1])] for k in key_of_layer]
    tensor_idx = [spec[2] for spec in per_layer_specs]
    # Every buffer must carry the same bytes per block in every view sharing it.
    for i, (shape, _d, t) in enumerate(per_layer_specs):
        for j, (shape2, _d2, t2) in enumerate(per_layer_specs):
            if t == t2 and math.prod(shape[1:]) != math.prod(shape2[1:]):
                raise ValueError(f"layers {i} and {j} share buffer {t} with different block sizes")
    return _finish(groups, layer_group, tensor_idx, num_blocks, max_seq_len)


def standalone_layout(num_blocks: int, max_seq_len: int, block_size: int = 32) -> KVLayout:
    """The layout vLLM builds at ``--block-size block_size``, for tests and benchmarks without vLLM."""
    ratio = (SLIDING_KV[0] * SLIDING_KV[1]) // (FULL_KV[0] * FULL_KV[1])  # 4
    full = [i for i in range(N_LAYERS) if layer_kind(i) == "full"]
    sliding = [i for i in range(N_LAYERS) if layer_kind(i) == "sliding"]
    gs = len(full)
    per_layer = [None] * N_LAYERS
    for j, i in enumerate(full):
        per_layer[i] = ((num_blocks, FULL_KV[0], block_size * ratio, FULL_KV[1]), "bf16", j % gs)
    for j, i in enumerate(sliding):
        per_layer[i] = ((num_blocks, SLIDING_KV[0], block_size, SLIDING_KV[1]), "bf16", j % gs)
    return layout_from_per_layer_specs(per_layer, max_seq_len)


def check_tables_consistent(layout: KVLayout, per_layer_tables) -> None:
    """Layers of one group must receive one page table; a mismatch means the derived partition is wrong."""
    import torch

    for g, grp in enumerate(layout.groups):
        ref = per_layer_tables[grp.layers[0]]
        for i in grp.layers[1:]:
            t = per_layer_tables[i]
            if t is ref:
                continue
            if t.shape != ref.shape or not torch.equal(t, ref):
                raise RuntimeError(
                    f"page table of layer {i} differs from layer {grp.layers[0]} although both are in KV group {g}: "
                    "the KV group partition derived from per_layer_specs does not match vLLM's"
                )


SPARE_BLOCKS = 1  # blocks past layout.num_blocks: prefill writes its padding rows there (never in a page table)


def allocate_shared_kv(mesh_device, layout: KVLayout, dtype, layers=None):
    """One K and one V buffer per shared ``tensor_idx`` in the sliding geometry, plus per-layer views.

    Each buffer has ``SPARE_BLOCKS`` blocks past ``layout.num_blocks``: a prefill fills whole padded segments and
    sends the padding rows to the spare block, so its fill op has one shape per padded length (Gemma4Prefill).

    Returns ``list[(K, V)]`` indexed by layer (``None`` for layers outside ``layers``). Full layers get a view
    ``[num_blocks, 1, 4*bs, 512]`` of the shared buffer. Zero-initialized so unwritten (null) blocks are finite.
    """
    import ttnn

    sliding = next(g for g in layout.groups if g.kind == "sliding")
    nb = layout.num_blocks + SPARE_BLOCKS
    shape = (nb, SLIDING_KV[0], sliding.block_size, SLIDING_KV[1])
    want = range(N_LAYERS) if layers is None else layers
    buffers: dict[int, tuple] = {}
    out = [None] * N_LAYERS
    for i in want:
        t = layout.tensor_idx[i]
        if t not in buffers:
            buffers[t] = tuple(
                ttnn.zeros(
                    shape,
                    dtype=dtype,
                    layout=ttnn.TILE_LAYOUT,
                    device=mesh_device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                for _ in range(2)
            )
        grp = layout.group_of(i)
        k, v = buffers[t]
        if grp.kind == "full":
            vshape = (nb, grp.num_kv_heads, grp.block_size, grp.head_dim)
            k, v = ttnn.experimental.view(k, vshape), ttnn.experimental.view(v, vshape)
        out[i] = (k, v)
    return out, buffers


def kv_bytes_per_block(layout_block_size: int = 32, bytes_per_tile: int = 1088) -> int:
    """Device bytes of one pool block over all 8 shared buffers, K and V (bfloat8_b tiles)."""
    tiles = SLIDING_KV[0] * (layout_block_size // 32) * (SLIDING_KV[1] // 32)
    return 8 * 2 * tiles * bytes_per_tile

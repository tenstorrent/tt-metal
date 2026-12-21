# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""
GPT-OSS chunked-prefill KV cache. Mirrors ``minimax_m3/tt/attention/kv_cache.py`` but for GQA
(not MLA): the cache holds head-sharded K and V (no MLA latent, no MSA ``index_k``).

Layout is otherwise identical to M3 / DeepSeek: two persistent device caches, each per-chip shape
``[num_users*num_layers, 1, seq_local, head_dim]`` (the DeepSeek chunked-KV NdShard DRAM layout),
written by ``ttnn.experimental.deepseek_prefill.update_padded_kv_cache(slot_idx, layer_idx, ...)``.
Under TP=cols each chip holds exactly ONE KV head (8 KV heads sharded on the 8 TP cols at write
time); the sequence is SP-sharded block-cyclic on the ``sp`` rows.

The batch dim is user-major: ``slot = user_id * num_layers + layer_idx`` so each user's layers stay
contiguous, matching ``update_padded_kv_cache``'s ``slot_idx`` / ``layer_idx`` indexing.

**Bounded sliding-window KV (``bounded_sliding_kv_cache=True``)**: GPT-OSS alternates sliding
(window 128) and full attention per ``hf_config.layer_types``; on a sliding layer, positions older
than window+halo are never read, so packing them at full ``max_seq_len`` wastes DRAM. With the flag
on, allocation splits into TWO packed caches — full layers keep the full-length slots
(``num_users * n_full`` batch), sliding layers get small circular slots (``num_users * n_slide``
batch, ``sliding_capacity`` tokens = 2 chunk slabs) — remapped per layer via
:func:`build_layer_map` / :meth:`GptOssKVCache.layer_view`. Sliding writes wrap via a host-side
modulo on ``kv_actual`` (see :func:`write_kv_chunk`); the on-device cache-READ of a bounded layer
wraps the same slab addressing inside the ring op (``circular_kv_cache`` on
``ring_joint_scaled_dot_product_attention``, threaded by prefill.py from :meth:`layer_view`). Flag
off => byte-identical to the legacy single packed cache.

**Paged full layers (``pool_slots`` > 0, bounded split only)**: the full layers' K/V become a pool of blocks of one
chunk (the largest served chunk size), ``[(pool_blocks + 1) * n_full, 1, block_local, head_dim]`` with
``pool_blocks = pool_slots * max_seq_len / block``: one batch entry per (block, full layer), so one block id covers
every full layer, and the last block is the trash block unmapped table entries read and write. Slot s's logical block
b lives in pool block ``page_table[s][b]`` (int32 ``[num_users, max_seq_len / block]`` on device, all trash until
:meth:`GptOssKVCache.bind_block` installs the engine's row). A chunk is written whole into its block
(``update_padded_kv_cache`` at slot = the block, start 0: the device scalars ``block_id`` / ``block_start``), and the
ring SDPA reads a slot's blocks through the table, so a chunk must start on the block grid.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch
from loguru import logger

import ttnn
from models.demos.common.prefill.adapter import KvCaches
from models.demos.common.prefill.runners.kv_bank_alignment import (
    NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK,
    check_kv_bank_aligned,
)
from models.demos.common.prefill.runners.migration import get_num_dram_banks
from models.demos.deepseek_v3_d_p.tt.mla.utils import blockcyclic_positions

# Tokens per reported KV slot unit: a pool of N blocks holds N * block / this many request-sized slots.
KV_SLOT_UNIT_TOKENS = 524_288


def build_layer_map(layer_types) -> List[Tuple[bool, int, int]]:
    """Per-layer ``(is_sliding, ordinal, n_type)`` remap for the split full/sliding packed caches.

    ``layer_types`` is this rank's slice of ``hf_config.layer_types``: "sliding_attention" marks a
    sliding layer, anything else is full. ``ordinal`` is the layer's index WITHIN its type and
    ``n_type`` the total layers of that type, so a layer's batch slot in its type's cache is
    ``user * n_type + ordinal`` (user-major per type, mirroring the legacy ``user * num_layers +
    layer`` packing). Pure host math — unit-tested in tests/unit/test_bounded_kv_math.py.
    """
    flags = [t == "sliding_attention" for t in layer_types]
    n_slide = sum(flags)
    n_full = len(flags) - n_slide
    counts = {True: 0, False: 0}
    layer_map = []
    for is_sliding in flags:
        ordinal = counts[is_sliding]
        counts[is_sliding] += 1
        layer_map.append((is_sliding, ordinal, n_slide if is_sliding else n_full))
    return layer_map


def sliding_capacity_tokens(max_seq_len, chunk_sizes, sliding_window=128) -> int:
    """Global token capacity of one bounded sliding-layer cache slot: two slabs of the largest served
    chunk size (the chunk being written plus the previous one, which always holds the whole window +
    halo), capped at ``max_seq_len`` so a bounded slot is never larger than a full-length one.

    Every served chunk size must divide the capacity (the circular write lands each chunk on a whole
    slab) and the window must fit the smallest chunk (the previous slab holds the whole window).
    Pure host math — unit-tested in tests/unit/test_bounded_kv_math.py.
    """
    sizes = tuple(int(cs) for cs in chunk_sizes)
    assert sizes and all(cs > 0 for cs in sizes), f"bounded_sliding_kv_cache needs chunk sizes, got {chunk_sizes}"
    bad = [cs for cs in sizes if max_seq_len % cs]
    assert not bad, f"max_seq_len ({max_seq_len}) must be a multiple of every chunk size; offending: {bad}"
    assert sliding_window <= min(sizes), (
        f"sliding_window ({sliding_window}) must fit the smallest chunk ({min(sizes)}) so the previous "
        f"slab always holds the whole window"
    )
    capacity = min(2 * max(sizes), max_seq_len)
    bad = [cs for cs in sizes if capacity % cs]
    assert not bad, (
        f"bounded_sliding_kv_cache: every chunk size must divide the sliding capacity ({capacity}); "
        f"offending sizes: {bad}"
    )
    return capacity


def bounded_blockcyclic_positions(sp, chunk_size_global, capacity_global, written_tokens) -> torch.Tensor:
    """Bounded-cache inverse of the block-cyclic writer: the global natural position held by each
    shard row (device-major, ``[sp * cap_local]``), ``-1`` for rows never written.

    The circular write puts chunk group ``g`` into slab ``j = g mod m`` (``m = capacity / chunk``
    slabs), so cache row (chip ``c``, slab ``j``, offset ``o``) holds global position
    ``g*C + c*chunk_local + o`` where ``g`` is the LARGEST chunk-group index with ``g mod m == j``
    among the ``G = ceil(written_tokens / C)`` groups written so far. The unbounded layout is the
    ``G <= m`` degenerate case (matches ``blockcyclic_positions`` on the written rows). Assumes ONE
    chunk size across the whole sequence (the serving contract): mixed-size writes on a bounded slot
    are not recoverable by this inverse. Pure host math — unit-tested in
    tests/unit/test_bounded_kv_math.py.
    """
    assert (
        capacity_global % chunk_size_global == 0
    ), f"capacity ({capacity_global}) must be a multiple of chunk_global ({chunk_size_global})"
    assert chunk_size_global % sp == 0 and capacity_global % sp == 0, "chunk/capacity must SP-shard evenly"
    m = capacity_global // chunk_size_global
    num_groups = -(-int(written_tokens) // chunk_size_global)  # whole (padded) chunks written
    # Unbounded shard layout of the capacity, then substitute each slab by the last group it holds.
    base = blockcyclic_positions(sp, chunk_size_global, capacity_global)
    slab = base // chunk_size_global
    g = slab + m * torch.div(num_groups - 1 - slab, m, rounding_mode="floor")
    pos = base + (g - slab) * chunk_size_global
    pos[slab >= num_groups] = -1  # this slab has never been written
    return pos


@dataclass
class GptOssKVCache(KvCaches):
    """Externally-owned, user-major packed prefill KV caches for the SP chunked-KV path.

    Two persistent device caches, each per-chip shape ``[num_users*num_layers, 1, seq_local, head_dim]``:

      * ``k``, ``v`` — GQA K/V. Under TP=cols each chip holds 1 KV head (heads sharded on the TP cols
        at write time); the sequence is SP-sharded block-cyclic on the ``sp`` rows.

    With ``bounded_sliding=True`` the packing splits per layer TYPE: ``k``/``v`` hold only the
    FULL-attention layers (``num_users * n_full`` slots, full ``max_seq_len``) and ``k_sliding``/
    ``v_sliding`` the sliding layers (``num_users * n_slide`` slots, ``sliding_capacity`` tokens,
    written circularly). :meth:`layer_view` is the single source of truth for where a (user, layer)
    lives; all fields below it are ``None``/``False`` when the flag is off (legacy layout).
    """

    k: ttnn.Tensor
    v: ttnn.Tensor
    num_users: int
    num_layers: int
    max_seq_len: int
    sp: int
    # --- bounded sliding-window split; None/False when the flag is off ---
    k_sliding: Optional[ttnn.Tensor] = None
    v_sliding: Optional[ttnn.Tensor] = None
    sliding_capacity: Optional[int] = None  # global tokens per sliding slot (whole chunk slabs)
    layer_map: Optional[List[Tuple[bool, int, int]]] = None  # per-layer (is_sliding, ordinal, n_type)
    bounded_sliding: bool = False
    # --- paged full layers; None when pool_slots is 0 ---
    pool_blocks: Optional[int] = None  # mapped blocks; block pool_blocks is the trash block
    block_tokens: Optional[int] = None  # global tokens per block (one chunk)
    page_table: Optional[ttnn.Tensor] = None  # int32 [num_users, max_seq_len / block_tokens]
    block_id: Optional[ttnn.Tensor] = None  # uint32 scalar: the block the current chunk writes
    block_start: Optional[ttnn.Tensor] = None  # uint32 scalar 0: a chunk fills its block from row 0
    table_rows: Optional[torch.Tensor] = field(default=None, repr=False)  # host copy of page_table

    @property
    def paged(self) -> bool:
        return self.page_table is not None

    @property
    def pool_slot_units(self) -> float:
        """Pool tokens in units of ``KV_SLOT_UNIT_TOKENS``."""
        return self.pool_blocks * self.block_tokens / KV_SLOT_UNIT_TOKENS

    def bind_block(self, slot: int, start: int, row=None) -> int:
        """Point the paged writes at the block holding ``start`` of ``slot``. ``row`` (the engine's block table row:
        device block ids, negative past the blocks the slot holds) first replaces the slot's table row; then that
        block must be mapped. Without a row (warm-up) an unmapped block writes the trash block. Returns the block."""
        assert start % self.block_tokens == 0, f"paged chunk start {start} is off the {self.block_tokens}-token grid"
        if row is not None:
            width = self.table_rows.shape[1]
            ids = torch.tensor(list(row), dtype=torch.int64)
            assert ids.numel() == width, f"block table row of {ids.numel()} entries, the table is {width} wide"
            assert int(ids.max()) < self.pool_blocks, f"block table row names blocks past the pool: {ids.tolist()}"
            new = torch.where(ids >= 0, ids, self.pool_blocks).to(torch.int32)
            if not torch.equal(new, self.table_rows[slot]):
                self.table_rows[slot] = new
                ttnn.copy_host_to_device_tensor(self._host(self.table_rows, ttnn.int32), self.page_table)
        block = int(self.table_rows[slot, start // self.block_tokens])
        assert row is None or block < self.pool_blocks, f"slot {slot} has no block at {start}: {row}"
        ttnn.copy_host_to_device_tensor(self._host(torch.tensor([[[[block]]]]), ttnn.uint32), self.block_id)
        return block

    def _host(self, values: torch.Tensor, dtype) -> ttnn.Tensor:
        return ttnn.from_torch(
            values,
            dtype=dtype,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.page_table.device()),
        )

    def layer_view(self, user_id, layer_idx):
        """Single source of truth for where a (user, layer) lives.

        Returns ``(k, v, batch_idx, capacity_tokens, bounded)``: the cache tensor pair, the flat
        batch slot inside it (drive ops with ``slot_idx=batch_idx, layer_idx=0, num_layers=1`` — the
        kernels just linearize ``slot*num_layers + layer``), that slot's token capacity, and whether
        it is a bounded (circular) sliding cache. Flag off => the legacy view: the single packed
        all-layers cache at ``slot = user * num_layers + layer`` with ``max_seq_len`` capacity.
        """
        if not self.bounded_sliding:
            return self.k, self.v, user_id * self.num_layers + layer_idx, self.max_seq_len, False
        is_sliding, ordinal, n_type = self.layer_map[layer_idx]
        batch_idx = user_id * n_type + ordinal
        if is_sliding:
            return self.k_sliding, self.v_sliding, batch_idx, self.sliding_capacity, True
        assert not self.paged, "paged full layers live in blocks; address them through page_table"
        return self.k, self.v, batch_idx, self.max_seq_len, False


def allocate_kv_cache(
    mesh_device,
    *,
    num_layers,
    max_seq_len,
    sp_axis=0,
    num_users=1,
    head_dim=64,
    cache_dtype=ttnn.bfloat8_b,
    layer_types=None,
    bounded_sliding_kv_cache=False,
    chunk_sizes=None,
    sliding_window=128,
    bank_aligned=False,
    pool_slots=0,
) -> GptOssKVCache:
    """Allocate the two external prefill KV caches (K, V). See :class:`GptOssKVCache`.

    Deliberately NOT ``init_kvpe_cache`` (that is MLA-specific and allocates a single latent cache):
    this owns the GQA K/V pair and the user-major packing. It reuses the same DRAM NdShard spec (same
    bank grid + 32-token contiguous shard) so ``update_padded_kv_cache`` can write into these tensors
    unchanged.

    Args:
        num_layers: layers per user (full model = 36). All layers allocate K/V slots.
        max_seq_len: per-user cache capacity in tokens, a multiple of ``TILE_SIZE * sp`` so ``seq_local =
            max_seq_len // sp`` is tile-aligned (matches build_indexed_rope + the 32-token DRAM shard).
        sp_axis: mesh axis the sequence is sharded over (rows).
        num_users: independent user slots sharing the cache (1 for bring-up).
        head_dim: per-head width (64 for gpt-oss).
        cache_dtype: on-device cache dtype (bf8 matches the DeepSeek substrate + the device golden check).
        layer_types: this rank's slice of ``hf_config.layer_types`` (required when bounded); ignored
            when the flag is off.
        bounded_sliding_kv_cache: split sliding layers into a small circular cache. Off =>
            byte-identical to the legacy single packed cache.
        sliding_window: the sliding layers' window size (``hf_config.sliding_window``, 128 for gpt-oss).
        chunk_sizes: every prefill chunk size (tokens) this cache will be written with (required when
            bounded — the largest sizes the circular slabs, all must divide the capacity).
        pool_slots: page the full layers over a pool of this many ``max_seq_len`` backing slots, in blocks of
            the largest chunk size (bounded only). 0 => one full-length slot per user.
    """
    sp = mesh_device.shape[sp_axis]
    # seq_local must be tile-aligned: the cache is TILE_LAYOUT and the DRAM NdShard is 32-token; also
    # matches build_indexed_rope's chunk_size % (TILE_SIZE*sp) constraint so cache + rope layouts agree.
    assert (
        max_seq_len % (ttnn.TILE_SIZE * sp) == 0
    ), f"max_seq_len ({max_seq_len}) must be a multiple of TILE_SIZE*sp ({ttnn.TILE_SIZE * sp}); seq_local must be tile-aligned"
    seq_local = max_seq_len // sp

    core_ranges = [
        ttnn.CoreRange(ttnn.CoreCoord(bank_id, 0), ttnn.CoreCoord(bank_id, 0))
        for bank_id in range(get_num_dram_banks(mesh_device))
    ]
    nd_shard_spec = ttnn.NdShardSpec(
        shard_shape=[1, 1, NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK, head_dim],
        grid=ttnn.CoreRangeSet(core_ranges),
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        shard_distribution_strategy=ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D,
    )
    mem_config = ttnn.MemoryConfig(buffer_type=ttnn.BufferType.DRAM, nd_shard_spec=nd_shard_spec)

    def _alloc(batch_slots, slot_seq_local, dtype=cache_dtype):
        if bank_aligned:
            check_kv_bank_aligned(slot_seq_local * sp, slot_seq_local, get_num_dram_banks(mesh_device))
        # Per-chip cache is one head ([.., 1, ..]); WHICH head a chip holds is decided at write time by
        # how the input chunk is mesh-mapped, not here. Allocated zeroed + ReplicateTensorToMesh: every
        # chip gets the same empty buffer; content diverges on the first update_padded_kv_cache write.
        return ttnn.from_torch(
            torch.zeros(batch_slots, 1, slot_seq_local, head_dim),
            dtype=dtype,
            device=mesh_device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=mem_config,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )

    assert not pool_slots or bounded_sliding_kv_cache, "pool_slots needs bounded_sliding_kv_cache"
    if not bounded_sliding_kv_cache:
        # Legacy layout: ONE packed all-layers cache pair. layer_types / chunk_sizes / sliding_window
        # are deliberately ignored so the flag-off allocation stays byte-identical to before.
        return GptOssKVCache(
            k=_alloc(num_users * num_layers, seq_local),
            v=_alloc(num_users * num_layers, seq_local),
            num_users=num_users,
            num_layers=num_layers,
            max_seq_len=max_seq_len,
            sp=sp,
        )

    # --- bounded sliding split ---
    assert layer_types is not None, "bounded_sliding_kv_cache=True needs hf_config.layer_types"
    assert len(layer_types) == num_layers, (
        f"layer_types has {len(layer_types)} entries but num_layers={num_layers}; pass exactly this "
        f"rank's slice (layer_types[first_layer_idx : first_layer_idx + num_layers])"
    )
    layer_map = build_layer_map(list(layer_types))
    n_slide = sum(1 for is_sliding, _, _ in layer_map if is_sliding)
    n_full = num_layers - n_slide
    capacity = cap_local = None
    if n_slide > 0:
        capacity = sliding_capacity_tokens(max_seq_len, chunk_sizes, sliding_window)
        assert (
            capacity % (ttnn.TILE_SIZE * sp) == 0
        ), f"sliding capacity ({capacity}) must be a multiple of TILE_SIZE*sp ({ttnn.TILE_SIZE * sp})"
        cap_local = capacity // sp
    logger.info(
        f"bounded_sliding_kv_cache: {n_full} full layers @ {max_seq_len} tok + {n_slide} sliding "
        f"layers @ {capacity} tok (window {sliding_window}, "
        f"{capacity // max(chunk_sizes) if capacity else 0} slabs of {max(chunk_sizes)}); num_users={num_users}"
    )
    paged = {}
    full_batch, full_seq_local = num_users * n_full, seq_local
    if pool_slots:
        block_tokens = max(chunk_sizes)
        assert n_full > 0, "pool_slots pages the full layers; this rank has none"
        assert max_seq_len % block_tokens == 0, f"max_seq_len ({max_seq_len}) must be whole {block_tokens}-token blocks"
        width = max_seq_len // block_tokens
        pool_blocks = pool_slots * width
        full_batch, full_seq_local = (pool_blocks + 1) * n_full, block_tokens // sp
        rows = torch.full((num_users, width), pool_blocks, dtype=torch.int32)

        def device(values, dtype):
            return ttnn.from_torch(
                values,
                dtype=dtype,
                device=mesh_device,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
            )

        paged = dict(
            pool_blocks=pool_blocks,
            block_tokens=block_tokens,
            page_table=device(rows, ttnn.int32),
            block_id=device(torch.full((1, 1, 1, 1), pool_blocks, dtype=torch.int32), ttnn.uint32),
            block_start=device(torch.zeros(1, 1, 1, 1, dtype=torch.int32), ttnn.uint32),
            table_rows=rows,
        )
        logger.info(
            f"paged full layers: {pool_blocks} blocks of {block_tokens} tok + 1 trash block "
            f"({pool_slots} backing slots, {pool_blocks * block_tokens / KV_SLOT_UNIT_TOKENS:.2f} slots of "
            f"{KV_SLOT_UNIT_TOKENS} tok)"
        )
    return GptOssKVCache(
        k=_alloc(full_batch, full_seq_local) if n_full > 0 else None,
        v=_alloc(full_batch, full_seq_local) if n_full > 0 else None,
        num_users=num_users,
        num_layers=num_layers,
        max_seq_len=max_seq_len,
        sp=sp,
        k_sliding=_alloc(num_users * n_slide, cap_local) if n_slide > 0 else None,
        v_sliding=_alloc(num_users * n_slide, cap_local) if n_slide > 0 else None,
        sliding_capacity=capacity,
        layer_map=layer_map,
        bounded_sliding=True,
        **paged,
    )


def _write_one(cache, tensor, *, slot_idx, layer_idx, num_layers, kv_actual, sp_axis):
    """Write one SP-sharded chunk tensor into a packed cache via update_padded_kv_cache.

    The op requires TILE layout and input.dtype == cache.dtype, so cast a copy to the cache's dtype when
    needed (the original stays live for the attention op that follows). At ``kv_actual % 32 == 0`` chunk
    boundaries the per-device write offset is contiguous (block-cyclic degenerates to a reshape).
    """
    src = tensor if tensor.dtype == cache.dtype else ttnn.typecast(tensor, cache.dtype)
    ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
        cache,
        src,
        slot_idx=slot_idx,
        layer_idx=layer_idx,
        num_layers=num_layers,
        kv_actual_global=kv_actual,
        cluster_axis=sp_axis,
    )
    if src is not tensor:
        src.deallocate(True)


def write_kv_chunk(kv_cache: GptOssKVCache, tt_k, tt_v, *, slot_idx, layer_idx, kv_actual, sp_axis):
    """Write this chunk's post-RoPE K and raw V into the packed cache (every layer).

    tt_k / tt_v are the per-device SP shards [1, n_kv_local, s_local, head_dim] (heads TP-sharded on the
    cols, sequence SP-sharded on the ``sp_axis`` rows) — exactly the per-chip cache layout, so they write
    in place. ``kv_actual`` is the cumulative valid prefix before this chunk (0 for the first/only chunk).

    Bounded sliding layers (``kv_cache.bounded_sliding`` + a sliding ``layer_idx``) write CIRCULARLY
    via a host-side modulo: the writer kernel derives its per-chip offset from ``kv_actual_global``
    and the chunk's OWN size — never the cache capacity — so with ``capacity = m * chunk_global`` and
    chunk-aligned ``kv_actual``, passing ``kv_actual mod capacity`` lands the chunk exactly on slab
    ``(kv_actual / chunk_global) mod m``, overwriting the oldest slab. No C++ change needed.
    """
    # One user per call: update_padded_kv_cache writes a single (slot_idx, layer_idx) and ignores the
    # leading/batch dim, so a batched (batch>1) tt_k/tt_v would silently write only slot_idx and drop the
    # rest. Require batch==1 and fail loud; multi-user prefill loops this per user (slot_idx+b).
    assert tt_k.shape[0] == 1 and tt_v.shape[0] == 1, (
        f"write_kv_chunk writes one user per call, but got leading (batch) dim "
        f"k={tt_k.shape[0]}, v={tt_v.shape[0]}; loop over users (slot_idx + b) at the call site"
    )
    # Fail loud on a bad slot/layer (would otherwise be a silent OOB write into another user's slot) and
    # on a misaligned chunk offset (the block-cyclic per-device write assumes a tile-aligned boundary).
    assert 0 <= slot_idx < kv_cache.num_users, f"slot_idx {slot_idx} out of range [0, {kv_cache.num_users})"
    assert 0 <= layer_idx < kv_cache.num_layers, f"layer_idx {layer_idx} out of range [0, {kv_cache.num_layers})"
    assert (
        kv_actual % ttnn.TILE_SIZE == 0
    ), f"kv_actual ({kv_actual}) must be tile-aligned (multiple of {ttnn.TILE_SIZE})"
    # layer_view resolves both layouts: the legacy packed cache at slot user*num_layers+layer, or the
    # per-type split (the kernel just linearizes slot*num_layers + layer, so slot=batch_idx, layer 0).
    k_cache, v_cache, batch_idx, capacity_tokens, bounded = kv_cache.layer_view(slot_idx, layer_idx)
    if bounded:
        # Circular slab write: chunk-aligned kv_actual lands on slab (kv_actual / chunk) mod n_slabs.
        kv_actual %= capacity_tokens
    for cache, tensor in ((k_cache, tt_k), (v_cache, tt_v)):
        _write_one(
            cache,
            tensor,
            slot_idx=batch_idx,
            layer_idx=0,
            num_layers=1,
            kv_actual=kv_actual,
            sp_axis=sp_axis,
        )

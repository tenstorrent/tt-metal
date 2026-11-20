# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""
Prefill-mode attention forward pass for Gemma4.

Uses HF-style ttnn.experimental.rotary_embedding (no transformation matrices).
"""

import os

import torch
from loguru import logger

import ttnn
from models.common.sdpa_precision import sdpa_precision_for
from models.demos.gemma4.custom_ops.qkv_norm_rope_prefill import QkvNormRopePrefill
from models.demos.gemma4.tt.compute_config import (
    global_prefill_sdpa_fidelity,
    sdpa_fp32_dest_acc_en,
    sdpa_math_fidelity,
)
from models.demos.gemma4.tt.kv_pair_shard import KV_PAIR_SHARD_ENV

from .continuation import (
    align_sdpa_chunks,
    continuation_chunked_sdpa_enabled,
    pad_page_table_cols,
    sliding_continuation_sdpa,
)
from .operations import (
    PREFILL_SDPA_MAX_SEQ,
    _paged_fill_cache,
    apply_allreduce,
    apply_output_projection,
    apply_per_head_norm,
    apply_qkv_projection,
    apply_rope,
    chunked_prefill_sdpa,
    chunked_prefill_sdpa_sliding,
    concat_heads,
    effective_block_size,
    prefill_sdpa_program_config,
    prefill_short_lived_memcfg,
    sdpa_device_grid,
    split_qkv_heads_prefill,
)
from .weights import AttentionWeights

TILE_HEIGHT = 32


def _resolve_valid_seq_len_tensor(config, valid_seq_len, padded_seq_len, mesh_device, force_inline=False):
    """Resolve the per-request fill length as a device tensor for
    ``paged_fill_cache``'s kernel-side bounded-fill cap, or None to fall back
    to the host-side slice.

    Only meaningful for a bounded (circular) cache.

    * Traced prefill (``valid_seq_len is None`` / ``get_last_token=-1``): use the
      persistent tensor stashed on ``config`` by the model
      (``prefill_valid_len_dev``), refreshed by the generator out-of-trace.
    * Eager opt-in (``GEMMA4_KERNEL_FILL_CAP``): build an inline tensor from the
      known real length. Otherwise the caller host-slices the K/V fill input.
    """
    if config.cache_position_modulo is None:
        return None
    # Prefer the persistent per-request tensor only when the host length is
    # unknown (traced prefill, get_last_token=-1). Eager multi-chunk still uses
    # the host-side slice / inline tensor so each chunk can carry its own length.
    dev = getattr(config, "prefill_valid_len_dev", None)
    if dev is not None and valid_seq_len is None:
        return dev
    if not force_inline and os.environ.get("GEMMA4_KERNEL_FILL_CAP", "0").lower() not in ("1", "true", "yes"):
        return None
    if valid_seq_len is None:
        return None
    # Store the raw real length; the writer kernel rounds up to a whole block.
    real_len = min(valid_seq_len, padded_seq_len)
    if not (0 < real_len < padded_seq_len):
        return None
    return ttnn.from_torch(
        torch.tensor([real_len], dtype=torch.int32),
        device=mesh_device,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        dtype=ttnn.int32,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


def continuation_fill_rows(valid_seq_len, rows, host_cut):
    """Rows of the padded chunk the unbounded K/V fill writes, or None for the whole chunk.

    With the continuation's host fill cut (``PrefillContinuation.fill_table`` with ``valid_cols``) the columns
    past the prompt's real blocks are the null block 0, so the chunk is filled whole: one ``paged_fill_cache``
    program per bucket, where the tile-rounded valid length keyed a kernel build per new prompt length (its
    writer compiles per input height; 12B P300X2 2026-10-30: 0.8-2.1 s on the first hit of each length). The
    legacy device-sliced, batched and demo tables may hold real blocks past the prompt, so they keep the
    tile-rounded cap (``0 < cap < rows``; None when the cap covers the chunk or no length is known).
    """
    if valid_seq_len is None or host_cut is not None:
        return None
    rows = int(rows)
    v = min(int(valid_seq_len), rows)
    # Tile-ceil so the writer sees a legal RM height; unused rows inside the last tile sit on pad columns (0).
    tile_end = min(((v + TILE_HEIGHT - 1) // TILE_HEIGHT) * TILE_HEIGHT, rows)
    return tile_end if 0 < tile_end < rows else None


def _merge_bounded_boundary_fill(tt_x, valid_seq_len, modulo):
    """Restore wrap-window rows into the newest tile's padding slots.

    Kernel ``skip_tiles`` is tile-granular: when ``V % 32 != 0`` it commits
    padding rows ``[V, ceil_tile)`` into the ring's newest slots and drops the
    oldest ``V % 32`` in-window tokens. Splice those wrap-window rows into the
    padding slots so the filled tile window matches ``[V - modulo, V)``.
    """
    if tt_x is None or valid_seq_len is None or modulo is None:
        return tt_x
    v = int(valid_seq_len)
    mod = int(modulo)
    s = int(tt_x.shape[-2])
    if v <= 0 or v >= s or v % TILE_HEIGHT == 0 or mod <= 0:
        return tt_x
    pad_rows = TILE_HEIGHT - (v % TILE_HEIGHT)
    tile_end = min(v + pad_rows, s)
    pad_rows = tile_end - v
    if pad_rows <= 0:
        return tt_x
    wrap_start = v - mod
    if wrap_start < 0:
        return tt_x
    b, h, _, d = (int(tt_x.shape[i]) for i in range(4))
    head = ttnn.slice(tt_x, [0, 0, 0, 0], [b, h, v, d])
    wrap = ttnn.slice(tt_x, [0, 0, wrap_start, 0], [b, h, wrap_start + pad_rows, d])
    parts = [head, wrap]
    tail = None
    if tile_end < s:
        tail = ttnn.slice(tt_x, [0, 0, tile_end, 0], [b, h, s, d])
        parts.append(tail)
    out = ttnn.concat(parts, dim=2)
    for t in (head, wrap, tail):
        if t is not None:
            t.deallocate(True)
    return out


def _left_pad_kv_to_hist(tt_k, tt_v, hist, head_dim, *, deallocate_inputs=False):
    """Left-pad K/V with zeros to ``hist`` rows (causal window right-aligned).

    ``ttnn.pad`` cannot front-pad TILE tensors on device. Used by the sliding
    SDPA consumer when a prior short stash is narrower than ``hist``. Avoid
    calling mid-trace-capture (``ttnn.zeros`` host write). When already
    ``>= hist``, returns the last ``hist`` rows (cloned if truncated).
    """
    if tt_k is None or tt_v is None or hist is None or hist <= 0:
        return tt_k, tt_v
    kseq = int(tt_k.shape[-2])
    nkv = int(tt_k.shape[1])
    if kseq == hist:
        return tt_k, tt_v
    if kseq > hist:
        start = kseq - hist
        k_s = ttnn.slice(tt_k, [0, 0, start, 0], [1, nkv, kseq, head_dim])
        v_s = ttnn.slice(tt_v, [0, 0, start, 0], [1, nkv, kseq, head_dim])
        k_out = ttnn.clone(k_s, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        v_out = ttnn.clone(v_s, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        k_s.deallocate(True)
        v_s.deallocate(True)
        if deallocate_inputs:
            tt_k.deallocate(True)
            tt_v.deallocate(True)
        return k_out, v_out
    pad = hist - kseq
    zero_shape = [1, nkv, pad, head_dim]
    k_zeros = ttnn.zeros(
        zero_shape,
        dtype=tt_k.dtype,
        layout=ttnn.TILE_LAYOUT,
        device=tt_k.device(),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    v_zeros = ttnn.zeros(
        zero_shape,
        dtype=tt_v.dtype,
        layout=ttnn.TILE_LAYOUT,
        device=tt_v.device(),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    k_out = ttnn.concat([k_zeros, tt_k], dim=2)
    v_out = ttnn.concat([v_zeros, tt_v], dim=2)
    k_zeros.deallocate(True)
    v_zeros.deallocate(True)
    if deallocate_inputs:
        tt_k.deallocate(True)
        tt_v.deallocate(True)
    return k_out, v_out


def ring_hygiene_rows(modulo, window):
    """``(rows, first_slot)`` of the bounded ring a fresh fill must zero: the slots a query past the fill can
    read stale, ``[modulo - rows, modulo)``.

    Decode at position ``p`` reads slots ``(p - W + 1 .. p) % ring`` (``W`` the
    sliding window); the slots of positions below 0 wrap to the ring's end,
    ``[ring + p - W + 1, ring)``. A slot below ``W`` is read only at a
    position that has written it, so with a ring of exactly the window the
    stale reads are the whole ring past the prompt (zeroed whole, as before),
    and with a ring sized for speculation (``_auto_size_spec_ring``: 2048 for
    the 1024 window) they are the headroom half ``[W, ring)`` alone -- a
    window's worth of zeros either way, not a ring's. No window (or a window
    the ring does not exceed) keeps the whole ring. Pure host arithmetic.
    """
    modulo = int(modulo or 0)
    window = int(window or 0)
    if modulo <= 0:
        return 0, 0
    rows = window if 0 < window < modulo else modulo
    return rows, modulo - rows


def _zero_fill_ring(config, k_cache, v_cache, nkv_local, fill_page_table, user_id, block_size, paged_modulo_kwargs):
    """Zero the slots of the user's bounded ring a query past the fill could read stale (both caches), from a
    persistent zero buffer kept on ``config`` (allocated on the first, eager, call: a trace capture only records
    the fills): the whole ring when it is the window, the headroom half of a ring sized for speculation
    (``ring_hygiene_rows``), steered there by a rotated table (``_ring_fill_page_table``, a device op the capture
    records like the fills). A table not sized to the ring (another block grid) is zeroed whole, as before."""
    modulo = int(paged_modulo_kwargs.get("cache_position_modulo") or 0)
    if modulo <= 0:
        return
    rows, first_slot = ring_hygiene_rows(modulo, getattr(config, "sliding_window", None))
    if first_slot and int(fill_page_table.shape[-1]) != modulo // int(block_size):
        rows, first_slot = modulo, 0
    key = (int(nkv_local), rows, int(config.head_dim), k_cache.dtype)
    cached = getattr(config, "_g4_ring_zero_fill", None)
    if cached is None or cached[0] != key:
        zeros = ttnn.zeros(
            [1, int(nkv_local), rows, int(config.head_dim)],
            dtype=k_cache.dtype,
            layout=ttnn.TILE_LAYOUT,
            device=k_cache.device(),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        config._g4_ring_zero_fill = (key, zeros)
        cached = config._g4_ring_zero_fill
    table = _ring_fill_page_table(fill_page_table, first_slot, modulo, block_size) if first_slot else fill_page_table
    try:
        for cache in (k_cache, v_cache):
            _paged_fill_cache(cache, cached[1], table, batch_idx=user_id, block_size=block_size, **paged_modulo_kwargs)
    finally:
        if table is not fill_page_table:
            table.deallocate(True)


def _deferred_fill_hygiene(cfg, k_fill, v_fill, k_cache, v_cache, page_table, user_id, block_size, paged_modulo_kwargs):
    """The ring hygiene of a deferred fill at ring offset 0, returning the ``(k, v)`` fills to write.

    A ring of exactly the window keeps the fill zero-extended to the window
    (``_zero_extend_ring_fill``: the slots past the prompt are the ones a
    short request's queries wrap onto). A ring sized for speculation has its
    headroom half zeroed instead (``_zero_fill_ring``) and the fill goes in
    as it is: nothing past the fill inside the window is read before this
    request writes it, so extending the fill to the ring (twice the window's
    writes, per sliding layer, per prefill) bought nothing. A fill that
    already covers the window leaves no slot a wrap could read.
    """
    modulo = int(paged_modulo_kwargs.get("cache_position_modulo") or 0)
    rows, first_slot = ring_hygiene_rows(modulo, getattr(cfg, "sliding_window", None))
    if first_slot:
        if int(k_fill.shape[-2]) < rows:
            _zero_fill_ring(
                cfg, k_cache, v_cache, int(k_fill.shape[1]), page_table, user_id, block_size, paged_modulo_kwargs
            )
        return k_fill, v_fill
    return _zero_extend_ring_fill(k_fill, modulo), _zero_extend_ring_fill(v_fill, modulo)


def _copy_sliding_tail_into_persistent(config, k_tail_out, v_tail_out, head_dim):
    """Copy a (possibly short) sliding-tail stash into the persistent ring buffers.

    Traced short buckets stash unpadded tails (``allow_short_pad=False`` mid-
    capture). A prior full-chunk request may have left a hist-wide persistent
    ring (e.g. 1024) on ``config``. Blind ``ttnn.copy(128 → 1024)`` TT_FATALs
    under vLLM APC remnant / preempt-resume (GPQA conc=32 engine death).

    On width mismatch, **rebind** (deallocate old ring, adopt the new stash).
    Do not left-pad here: ``ttnn.zeros`` is illegal mid-trace-capture. Same-
    width path keeps the captured addresses via ``ttnn.copy``. Returns the
    ``(k, v)`` pair to keep as ``sliding_tail_out``.
    """
    del head_dim  # width checks use tensor shapes; kept for call-site symmetry
    persistent = getattr(config, "sliding_prefill_tail_persistent", None)
    if persistent is None:
        config.sliding_prefill_tail_persistent = (k_tail_out, v_tail_out)
        return (k_tail_out, v_tail_out)
    persistent_k, persistent_v = persistent
    pk_seq = int(persistent_k.shape[-2])
    ko_seq = int(k_tail_out.shape[-2])
    if ko_seq != pk_seq:
        for t in (persistent_k, persistent_v):
            try:
                t.deallocate(True)
            except Exception:
                pass
        config.sliding_prefill_tail_persistent = (k_tail_out, v_tail_out)
        return (k_tail_out, v_tail_out)
    ttnn.copy(k_tail_out, persistent_k)
    ttnn.copy(v_tail_out, persistent_v)
    k_tail_out.deallocate(True)
    v_tail_out.deallocate(True)
    return (persistent_k, persistent_v)


def _clone_sliding_prefill_tail(tt_k, tt_v, hist, head_dim, valid_seq_len=None, *, allow_short_pad=True):
    """Clone the last up-to-``hist`` K/V rows for the next sliding prefill chunk.

    vLLM APC / token-chunked prefill often delivers a first scheduler grant
    shorter than ``sliding_window`` (e.g. ``chunk_start`` remnant 128/384 with
    ``hist=1024``). Skipping the stash when ``kseq < hist`` leaves the next
    continuation without ``sliding_tail_in`` (shield QB2 hang / #51186).

    Always clone at least the available rows (safe mid-trace-capture). Eager
    paths may left-pad to ``hist`` here; traced short buckets keep a short
    clone and the consumer pads via ``_left_pad_kv_to_hist``.
    """
    if tt_k is None or tt_v is None or hist is None or hist <= 0:
        return None
    kseq = int(tt_k.shape[-2])
    if valid_seq_len is not None:
        kseq = min(kseq, max(0, int(valid_seq_len)))
    if kseq <= 0:
        return None
    nkv = int(tt_k.shape[1])
    take = min(kseq, hist)
    tail_start = kseq - take
    k_part = ttnn.slice(tt_k, [0, 0, tail_start, 0], [1, nkv, kseq, head_dim])
    v_part = ttnn.slice(tt_v, [0, 0, tail_start, 0], [1, nkv, kseq, head_dim])
    # ``ttnn.slice`` may share storage with ``tt_k``/``tt_v``. Source layers with
    # ``keep_kv=True`` (E2B/E4B: num_kv_shared_layers) must keep those parents
    # alive for later shared layers. Deallocating the slice (or left-pad of it)
    # was freeing keep_kv tensors → SDPA ``input_tensor.is_allocated()`` on the
    # first KV-shared sliding layer during WH N150 warmup (run 31353872112).
    k_owned = ttnn.clone(k_part, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    v_owned = ttnn.clone(v_part, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    if take < hist and allow_short_pad:
        # Eager only: traced capture forbids ttnn.zeros (host write). Safe to
        # deallocate the owned clones inside left-pad — not the keep_kv parents.
        return _left_pad_kv_to_hist(k_owned, v_owned, hist, head_dim, deallocate_inputs=True)
    return (k_owned, v_owned)


def _owner_lane_device_index(mesh_config) -> int:
    """Row-major index of the first chip of the lane that owns the current single-user prefill (0 without lanes).

    ``_g4_single_lane_prefill_owner`` is set by ``prepare_inputs_prefill`` for eager single-user prefills; a
    lane-parallel prefill (owner None) has one user per lane and keeps shard 0, as before.
    """
    if mesh_config is None or not getattr(mesh_config, "lane_sharded", False):
        return 0
    owner = getattr(mesh_config, "_g4_single_lane_prefill_owner", None)
    if owner is None:
        return 0
    rows, cols = (int(x) for x in mesh_config.mesh_shape)
    return int(owner) if int(mesh_config.sp_axis) == 1 else int(owner) * cols


def _paged_tail_block_range(row, chunk_offset, sliding_window, block_size, pool_blocks):
    """Blocks of the paged cache holding the prior window ``[chunk_offset - window, chunk_offset)``.

    Returns ``(start_token, block_ids, first_row)`` or ``None``: the blocks cover ``[p0, p1)`` with
    ``p0 = start_token - first_row`` block-aligned, so the caller takes rows ``[first_row, first_row +
    chunk_offset - start_token)`` of their concatenation. A chunk boundary inside a block is served the
    same way (``first_row > 0`` or a partial last block): vLLM's hybrid groups put the sliding layers on
    256-token blocks while the admission chunks prompts at 128-token granularity, so a continuation at
    128, 384, 640, 2176, ... must not lose its window (it did: every such chunk ran its SDPA without the
    prior K/V). Block 0 is vLLM's null block (never allocated to a request; the lane scratch block here),
    and the hybrid allocator nulls blocks older than the kept window, so leading null blocks are dropped
    and the tail shortened to the real ones: a cached-prefix hit aligned down to the SDPA chunk can start
    one block before the window vLLM guarantees.
    """
    if chunk_offset is None or chunk_offset <= 0 or block_size <= 0:
        return None
    chunk_offset, block_size = int(chunk_offset), int(block_size)
    take = min(int(sliding_window), chunk_offset)
    start = chunk_offset - take
    p0 = (start // block_size) * block_size
    p1 = -(-chunk_offset // block_size) * block_size
    lb0, lb1 = p0 // block_size, p1 // block_size
    if lb1 > int(row.shape[-1]):
        return None
    blocks = [int(b) for b in row[lb0:lb1]]
    while blocks and blocks[0] == 0:
        blocks.pop(0)
        p0 += block_size
        start = max(start, p0)
    if not blocks or start >= chunk_offset or any(b <= 0 or b >= int(pool_blocks) for b in blocks):
        return None
    return start, blocks, start - p0


def _read_sliding_tail_from_paged_cache(
    k_cache,
    v_cache,
    page_table,
    user_id,
    chunk_offset,
    sliding_window,
    head_dim,
    out_dtype,
    kv_local,
    lane_device_index=0,
):
    """Rebuild the prior-window K/V tail from the paged cache (APC cache-hit resumes carry no stash).

    Returns the last ``min(sliding_window, chunk_offset)`` tokens, or None (warned) when the range is not
    block-aligned or the table has no usable blocks for it; a failing slice / concat / typecast raises, since
    a continuation that attends without its window tail returns degenerate text with no error.
    ``lane_device_index`` selects the mesh shard holding the request's page-table row: under lane-sharded
    batches the table is sharded over the lanes and only the owner lane's row carries real block ids (the
    other lanes hold scratch rows), so reading shard 0 for a user on another lane would rebuild the tail
    from the scratch block.
    """
    if page_table is None or chunk_offset is None or chunk_offset <= 0:
        if chunk_offset is not None and chunk_offset > 0:
            logger.warning("Gemma4 sliding prefill: no page table for the paged tail at chunk_start={}", chunk_offset)
        return None
    cache_kv, block_size, cache_hd = (int(k_cache.padded_shape[i]) for i in (1, 2, 3))
    if cache_kv != int(kv_local) or cache_hd != int(head_dim):
        # Shared HMA buffers take the first layer's (sliding) view, which is
        # the layout read here; any other allocation view is a bug upstream.
        raise ValueError(
            f"sliding tail reconstruction needs the layer's own KV view ({kv_local}x{head_dim}); "
            f"the shared buffer is allocated as {tuple(k_cache.padded_shape)}"
        )
    row = page_table
    if isinstance(row, ttnn.Tensor):
        shards = ttnn.get_device_tensors(row)
        row = ttnn.to_torch(shards[min(int(lane_device_index), len(shards) - 1)])
    if row.dim() > 1:
        row = row[user_id]
    tail_range = _paged_tail_block_range(row, chunk_offset, sliding_window, block_size, k_cache.padded_shape[0])
    if tail_range is None:
        logger.warning(
            "Gemma4 sliding prefill: no usable paged tail at chunk_start={} (table row {}, pool {} blocks)",
            chunk_offset,
            [int(b) for b in row[: min(int(row.shape[-1]), 16)]],
            int(k_cache.padded_shape[0]),
        )
        return None
    start, blocks, first_row = tail_range
    if start > chunk_offset - min(int(sliding_window), int(chunk_offset)):
        logger.info(
            "Gemma4 sliding prefill: paged tail shortened to [{}, {}) at chunk_start={} (null blocks before it)",
            start,
            chunk_offset,
            chunk_offset,
        )
    k_parts = [ttnn.slice(k_cache, [b, 0, 0, 0], [b + 1, cache_kv, block_size, cache_hd]) for b in blocks]
    v_parts = [ttnn.slice(v_cache, [b, 0, 0, 0], [b + 1, cache_kv, block_size, cache_hd]) for b in blocks]
    k_tail = ttnn.concat(k_parts, dim=2) if len(k_parts) > 1 else k_parts[0]
    v_tail = ttnn.concat(v_parts, dim=2) if len(v_parts) > 1 else v_parts[0]
    # Block slices are always partial (one block of a many-block pool), so
    # they own fresh storage — safe to free once concat copied them out.
    for p in k_parts + v_parts:
        if p is not k_tail and p is not v_tail:
            p.deallocate(True)
    # A window that starts or ends inside a block: keep exactly the rows [start, chunk_offset) of the covering
    # blocks (the caller left-pads a short tail to the window height).
    length = int(chunk_offset) - int(start)
    if int(first_row) > 0 or int(k_tail.shape[-2]) != length:
        k_cut = ttnn.slice(k_tail, [0, 0, int(first_row), 0], [1, cache_kv, int(first_row) + length, cache_hd])
        v_cut = ttnn.slice(v_tail, [0, 0, int(first_row), 0], [1, cache_kv, int(first_row) + length, cache_hd])
        k_tail.deallocate(True)
        v_tail.deallocate(True)
        k_tail, v_tail = k_cut, v_cut
    # Paged pools may hold bfp8 (GEMMA4_KV_BFP8); the [tail | chunk] concat
    # requires the activations' dtype.
    if out_dtype is not None and k_tail.dtype != out_dtype:
        k_cast = ttnn.typecast(k_tail, out_dtype)
        v_cast = ttnn.typecast(v_tail, out_dtype)
        k_tail.deallocate(True)
        v_tail.deallocate(True)
        k_tail, v_tail = k_cast, v_cast
    return (k_tail, v_tail)


def _bounded_ring_tail_blocks(row, chunk_offset, sliding_window, modulo, block_size):
    """Ring-local block ids, in position order, covering the prior window ``[chunk_offset - take, chunk_offset)`` of a
    bounded ring whose fill wrote position p to slot ``p % modulo`` (``take`` = min(window, offset, modulo)), with the
    window's first row inside that run: ``(blocks, first_row, take)``, or None when the ring table cannot hold it.
    Block 0 is a legal ring block (the remapped sliding table's slot 0 starts at 0). Pure host logic (unit-tested)."""
    chunk_offset, modulo, block_size = int(chunk_offset), int(modulo), int(block_size)
    if chunk_offset <= 0 or modulo <= 0 or block_size <= 0 or modulo % block_size:
        return None
    take = min(int(sliding_window), chunk_offset, modulo)
    if take <= 0:
        return None
    start = chunk_offset - take
    p0 = (start // block_size) * block_size
    blocks = []
    for p in range(p0, chunk_offset, block_size):
        b = (p % modulo) // block_size
        if b >= int(row.shape[-1]):
            return None
        blocks.append(int(row[b]))
    if not blocks or any(b < 0 for b in blocks):
        return None
    return blocks, start - p0, take


def _read_sliding_tail_from_bounded_ring(
    k_cache,
    v_cache,
    page_table,
    user_id,
    chunk_offset,
    sliding_window,
    modulo,
    head_dim,
    out_dtype,
    kv_local,
    lane_device_index=0,
):
    """Rebuild a sliding-window continuation's prior-window K/V tail from the bounded ring (a request whose first
    chunk replayed the traced short bucket carries no stash: that graph records none). Returns the last
    ``min(sliding_window, chunk_offset, modulo)`` positions in the activations' dtype, or None (warned) when the
    ring table cannot hold the window; a failing slice / concat / typecast raises (see
    ``_read_sliding_tail_from_paged_cache``)."""
    if page_table is None or chunk_offset is None or chunk_offset <= 0:
        return None
    cache_kv, block_size, cache_hd = (int(k_cache.padded_shape[i]) for i in (1, 2, 3))
    if cache_kv != int(kv_local) or cache_hd != int(head_dim):
        raise ValueError(
            f"bounded ring tail reconstruction needs the layer's own KV view ({kv_local}x{head_dim}); "
            f"the pool is allocated as {tuple(k_cache.padded_shape)}"
        )
    row = page_table
    if isinstance(row, ttnn.Tensor):
        shards = ttnn.get_device_tensors(row)
        row = ttnn.to_torch(shards[min(int(lane_device_index), len(shards) - 1)])
    if row.dim() > 1:
        row = row[user_id]
    plan = _bounded_ring_tail_blocks(row, chunk_offset, sliding_window, modulo, block_size)
    pool_blocks = int(k_cache.padded_shape[0])
    if plan is None or any(b >= pool_blocks for b in plan[0]):
        logger.warning(
            "Gemma4 sliding prefill: no usable ring tail at chunk_start={} (ring row {}, pool {} blocks)",
            chunk_offset,
            [int(b) for b in row[: min(int(row.shape[-1]), 16)]],
            pool_blocks,
        )
        return None
    blocks, first_row, take = plan
    tails = []
    for cache in (k_cache, v_cache):
        parts = [ttnn.slice(cache, [b, 0, 0, 0], [b + 1, cache_kv, block_size, cache_hd]) for b in blocks]
        run = ttnn.concat(parts, dim=2) if len(parts) > 1 else parts[0]
        for part in parts:
            if part is not run:
                part.deallocate(True)
        # A full-range slice returns the run's own storage, so free the run only after a real crop.
        window_is_whole_run = first_row == 0 and take == int(run.shape[-2])
        if window_is_whole_run:
            tail = run
        else:
            tail = ttnn.slice(run, [0, 0, first_row, 0], [1, cache_kv, first_row + take, cache_hd])
            run.deallocate(True)
        if out_dtype is not None and tail.dtype != out_dtype:
            cast = ttnn.typecast(tail, out_dtype)
            tail.deallocate(True)
            tail = cast
        tails.append(tail)
    return tuple(tails)


def _zero_extend_ring_fill(t, modulo):
    """Right-pad a bounded ring fill with zeros out to the full window.

    A reused ring keeps the previous occupant's KV in ``[L..W)`` when the new
    request's fill is shorter than the window; sliding SDPA's modulo wrap then
    attends that stale tail for short prompts (measured at conc32 small-ISL:
    ~1-3/32 outputs continue the prior request's answer or degenerate). One
    fill of the full window makes ring reuse hygienic. Transient runtime
    alloc, post-lm_head same-step — same contract as the merge/left-pad above.
    Returns the (possibly extended) tensor; deallocates the input when extended.
    """
    if not modulo:
        return t
    cur = int(t.shape[-2])
    if cur >= int(modulo):
        return t
    pad = int(modulo) - cur
    z = ttnn.zeros(
        [1, int(t.shape[1]), pad, int(t.shape[-1])],
        dtype=t.dtype,
        layout=ttnn.TILE_LAYOUT,
        device=t.device(),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    out = ttnn.concat([t, z], dim=2)
    z.deallocate(True)
    try:
        t.deallocate(True)
    except Exception:
        pass
    return out


def _ring_fill_page_table(page_table, chunk_offset, modulo, block_size):
    """Rotate a bounded ring page table so fill row 0 lands in slot ``chunk_offset % modulo``.

    ``paged_fill_cache`` has no start offset: it writes row r to slot r % modulo,
    while decode reads position p from slot p % modulo. A resumed chunk that
    starts off the ring grid (a vLLM scheduler chunk resumed at a ragged offset)
    would otherwise overwrite the ring from slot 0. Returns ``page_table`` itself
    when no rotation is needed, else a new tensor that the caller deallocates.
    """
    shift = int(chunk_offset) % int(modulo)
    if shift == 0:
        return page_table
    if shift % int(block_size) != 0:
        raise ValueError(
            f"bounded ring fill at chunk offset {chunk_offset} needs a rotation of {shift} slots, "
            f"which is not a whole number of {block_size}-token blocks"
        )
    ring_blocks = int(modulo) // int(block_size)
    rows = int(page_table.shape[0])
    ring = page_table
    if int(page_table.shape[-1]) != ring_blocks:
        # Not deallocated: the slice may share storage with the persistent table.
        ring = ttnn.slice(page_table, [0, 0], [rows, ring_blocks])
    return ttnn.roll(ring, -(shift // int(block_size)), -1)


def _restore_resumed_fill_padding(fill, valid_seq_len, chunk_offset, modulo, tail, tail_end):
    """Give a resumed fill's padding rows the K/V the ring already holds in their slots.

    ``paged_fill_cache`` writes whole tiles, so rows ``[valid_seq_len, tile end)``
    overwrite the slots of positions ``modulo`` earlier. When the ring equals the
    window those positions are still being attended. A resumed chunk shorter than
    the ring does not contain them, but the previous chunk's sliding ``tail``
    (positions ``[tail_end - rows, tail_end)``) does. A chunk that reaches the
    ring is repaired by ``_merge_bounded_boundary_fill`` instead. Returns ``fill``
    when nothing needs restoring; otherwise deallocates it and returns a new tensor.
    """
    v = int(valid_seq_len)
    rows = int(fill.shape[-2])
    if not chunk_offset or tail is None or tail_end is None or v >= rows or v >= int(modulo):
        return fill
    first = int(chunk_offset) + v - int(modulo)
    tail_start = int(tail_end) - int(tail.shape[-2])
    if first < tail_start:
        # Older than the tail: with ring headroom these slots are outside the window.
        return fill
    b, h, _, d = (int(fill.shape[i]) for i in range(4))
    head = ttnn.slice(fill, [0, 0, 0, 0], [b, h, v, d])
    # Not deallocated: the slice may share storage with the tail, which the sliding SDPA still reads.
    wrapped = ttnn.slice(tail, [0, 0, first - tail_start, 0], [b, h, first - tail_start + rows - v, d])
    out = ttnn.concat([head, wrapped], dim=2)
    fill.deallocate(True)
    return out


def flush_deferred_bounded_fills(layers):
    """Merge + ``paged_fill_cache`` for stashed bounded ring fills.

    Must run after lm_head (never mid-layer / between layers and lm_head on TP).
    Intermediate generator chunks leave the stash empty (they skip ring fill).
    """
    for layer in layers:
        cfg = getattr(getattr(layer, "self_attn", None), "config", None)
        if cfg is None:
            continue
        # Batched bounded fills deferred per slot (same after-lm_head contract).
        batched_pending = getattr(cfg, "_deferred_bounded_fill_batched", None)
        if batched_pending:
            cfg._deferred_bounded_fill_batched = None
            for p in batched_pending:
                k_f, v_f = _deferred_fill_hygiene(
                    cfg,
                    p["k_fill"],
                    p["v_fill"],
                    p["k_cache"],
                    p["v_cache"],
                    p["page_table"],
                    p["user_id"],
                    p["block_size"],
                    p["paged_modulo_kwargs"],
                )
                try:
                    _paged_fill_cache(
                        p["k_cache"],
                        k_f,
                        p["page_table"],
                        batch_idx=p["user_id"],
                        block_size=p["block_size"],
                        **p["paged_modulo_kwargs"],
                    )
                    _paged_fill_cache(
                        p["v_cache"],
                        v_f,
                        p["page_table"],
                        batch_idx=p["user_id"],
                        block_size=p["block_size"],
                        **p["paged_modulo_kwargs"],
                    )
                finally:
                    for t in (k_f, v_f):
                        try:
                            t.deallocate(True)
                        except Exception:
                            pass
        pending = getattr(cfg, "_deferred_bounded_fill", None)
        if not pending:
            continue
        cfg._deferred_bounded_fill = None
        k_fill = pending["k_fill"]
        v_fill = pending["v_fill"]
        k_merged = k_fill
        v_merged = v_fill
        fill_page_table = pending["page_table"]
        chunk_offset = pending.get("chunk_offset", 0)
        try:
            k_merged = _merge_bounded_boundary_fill(k_fill, pending["valid_seq_len"], pending["modulo"])
            v_merged = _merge_bounded_boundary_fill(v_fill, pending["valid_seq_len"], pending["modulo"])
            # Zeroing the rest of the ring clears a previous occupant's KV; on a
            # resumed chunk those slots hold this request's own in-window KV.
            if chunk_offset == 0:
                k_merged, v_merged = _deferred_fill_hygiene(
                    cfg,
                    k_merged,
                    v_merged,
                    pending["k_cache"],
                    pending["v_cache"],
                    pending["page_table"],
                    pending["user_id"],
                    pending["block_size"],
                    pending["paged_modulo_kwargs"],
                )
            fill_page_table = _ring_fill_page_table(
                pending["page_table"], chunk_offset, pending["modulo"], pending["block_size"]
            )
            _paged_fill_cache(
                pending["k_cache"],
                k_merged,
                fill_page_table,
                batch_idx=pending["user_id"],
                block_size=pending["block_size"],
                **pending["paged_modulo_kwargs"],
            )
            _paged_fill_cache(
                pending["v_cache"],
                v_merged,
                fill_page_table,
                batch_idx=pending["user_id"],
                block_size=pending["block_size"],
                **pending["paged_modulo_kwargs"],
            )
        finally:
            if fill_page_table is not pending["page_table"]:
                fill_page_table.deallocate(True)
            seen = set()
            for t in (k_fill, v_fill, k_merged, v_merged):
                if t is None or id(t) in seen:
                    continue
                seen.add(id(t))
                try:
                    t.deallocate(True)
                except Exception:
                    pass


# ── Prefill attention masks with bidirectional image spans ────────────────────────────────────────────────────
# Prefill attention masks with bidirectional image spans (Gemma 4 ``use_bidirectional_attention="vision"``).
#
# HF treats every contiguous run of vision soft tokens (image or video) as one block: tokens of a block attend
# to each other in both directions, on top of the causal (full layers) or causal-and-windowed (sliding layers)
# text mask. The overlay is OR'ed in, so a block wider than the sliding window still attends to itself fully.
#
# The builders here are host-side (torch) and mirror ``transformers.masking_utils``: ``vision_block_ids`` is
# ``get_block_sequence_ids_for_mask`` applied to the placeholder ids of a prompt, and ``build_mm_prefill_masks``
# is ``create_causal_mask`` / ``create_sliding_window_causal_mask`` with ``block_sequence_ids``. ``_sdpa_single_chunk`` below hands them to ``ttnn.transformer.scaled_dot_product_attention`` as the
# explicit ``attn_mask`` (which replaces both ``is_causal`` and ``sliding_window_size``).


# Additive mask value for disallowed positions. Not -inf: a fully masked row produces NaN in the flash
# softmax; -1e9 underflows to exactly 0 after exp in bf16 and keeps the row finite.
MASK_NEG = -1e9


def vision_placeholder_ids(image_token_id, video_token_id=None) -> list:
    """The placeholder ids that form bidirectional vision blocks: the image id plus the video id when the
    checkpoint has one. Audio placeholders stay causal in HF and are deliberately not included."""
    ids = [int(image_token_id)]
    if video_token_id is not None and int(video_token_id) != int(image_token_id):
        ids.append(int(video_token_id))
    return ids


def vision_block_ids(input_ids: torch.Tensor, vision_token_ids) -> torch.Tensor:
    """Block id per position: contiguous runs of vision placeholder tokens get 0, 1, 2, ...; text gets -1.

    ``vision_token_ids`` is one id or an iterable of ids (image and video placeholders). Audio placeholders
    are NOT vision tokens (HF keeps them causal), so they must not be passed here.
    """
    ids = torch.as_tensor(input_ids).reshape(-1)
    if isinstance(vision_token_ids, int):
        vision_token_ids = [vision_token_ids]
    is_vision = torch.zeros_like(ids, dtype=torch.bool)
    for tok in vision_token_ids:
        is_vision |= ids == int(tok)
    is_prev_vision = torch.roll(is_vision, shifts=1, dims=0)
    is_prev_vision[0] = False
    new_starts = is_vision & ~is_prev_vision
    group_ids = torch.cumsum(new_starts.int(), dim=0) - 1
    return torch.where(is_vision, group_ids, torch.full_like(group_ids, -1))


def mm_allowed_matrix(block_ids: torch.Tensor, seq_len: int, sliding_window: int | None = None) -> torch.Tensor:
    """Boolean [seq_len, seq_len] ``allowed[q, k]``: causal (and within ``sliding_window`` when given) OR same block.

    ``block_ids`` covers the prompt; positions past it (padding) are text (-1) and stay causal.
    """
    blk = torch.full((seq_len,), -1, dtype=torch.long)
    n = min(int(block_ids.shape[0]), seq_len)
    blk[:n] = block_ids[:n].to(torch.long)
    q = torch.arange(seq_len).view(-1, 1)
    k = torch.arange(seq_len).view(1, -1)
    allowed = k <= q
    if sliding_window is not None and sliding_window > 0:
        # HF sliding_window_causal_mask_function: kv_idx > q_idx - sliding_window
        allowed &= k > (q - int(sliding_window))
    same_block = (blk.view(-1, 1) == blk.view(1, -1)) & (blk.view(-1, 1) >= 0)
    return allowed | same_block


def build_mm_prefill_masks(block_ids: torch.Tensor, seq_len: int, sliding_window: int) -> dict:
    """Additive bf16 masks ``[1, 1, seq_len, seq_len]`` per layer type: ``{"full_attention", "sliding_attention"}``.

    Returns None when the prompt has no vision block (plain causal attention is exact and cheaper).
    """
    if block_ids.numel() == 0 or int(block_ids.max()) < 0:
        return None

    def _additive(allowed):
        return torch.where(allowed, torch.zeros((), dtype=torch.float32), torch.full((), MASK_NEG)).to(torch.bfloat16)

    full = _additive(mm_allowed_matrix(block_ids, seq_len, None))
    sliding = _additive(mm_allowed_matrix(block_ids, seq_len, sliding_window))
    return {
        "full_attention": full.view(1, 1, seq_len, seq_len),
        "sliding_attention": sliding.view(1, 1, seq_len, seq_len),
    }


def vision_block_spans(block_ids: torch.Tensor):
    """``[(start, end), ...]`` half-open spans of the vision blocks in ``block_ids`` (a cache key for the masks)."""
    b = torch.as_tensor(block_ids).reshape(-1).tolist()
    spans, i, n = [], 0, len(b)
    while i < n:
        if b[i] >= 0:
            j = i
            while j < n and b[j] == b[i]:
                j += 1
            spans.append((i, j))
            i = j
        else:
            i += 1
    return tuple(spans)


TILE_ROWS = 32


def _vision_q_tiles(tt_q, mm_vision):
    """The Q row tiles the paged recompute needs, taken before the chunked SDPA (which may consume ``tt_q``):
    ``[(r0, r1, cur_pos, q_dec)]`` with ``q_dec`` a row-major ``[1, 32, nqh, hd]`` copy of rows ``[r0, r0 + 32)``
    (one decode batch entry per row), plus the tensor's device."""
    tiles = mm_vision.vision_row_tiles()
    if not tiles:
        return [], None
    nqh, head_dim = int(tt_q.shape[1]), int(tt_q.shape[-1])
    out = []
    for r0, r1, cur_pos in tiles:
        q_rows = ttnn.slice(tt_q, [0, 0, r0, 0], [1, nqh, r0 + TILE_ROWS, head_dim])
        q_rm = ttnn.to_layout(q_rows, ttnn.ROW_MAJOR_LAYOUT)
        q_perm = ttnn.permute(q_rm, (0, 2, 1, 3))  # [1, 32 rows, nqh, hd]
        # The decode op takes an interleaved Q only in TILE layout (the heads dim pads to the tile height).
        # The row-major intermediates are tile-sized and may share storage (ttnn.slice can return a view), so
        # they are left to the reference count rather than freed under their consumers.
        q_dec = ttnn.to_layout(q_perm, ttnn.TILE_LAYOUT)
        out.append((r0, r1, cur_pos, q_dec))
    return out, tt_q.device()


def _recompute_vision_rows_paged(
    q_tiles,
    tt_out,
    k_cache,
    v_cache,
    page_table,
    user_id,
    config,
    nkv_local,
    mesh_device,
):
    """Replace the vision rows of a paged full-attention prefill output with their bidirectional attention.

    The chunked paged SDPA is causal-only, so inside a vision span each row saw only the rows before it.
    Every row of the span must attend the whole span on top of the causal prefix, i.e. the keys
    ``[0, span_end)``: a causal range that ends past the row, which the paged decode SDPA computes for a
    batch of rows with one ``cur_pos`` each (row ``j`` attends ``[0, cur_pos[j]]``). The chunk's K/V are
    already in the cache (the fill precedes the SDPA), so each row tile holding vision rows is recomputed
    that way (text rows of the tile keep their own position: plain causal again) and written over the
    causal output. ``page_table`` is the user's full table (every block of the prompt).
    """
    from models.demos.gemma4.tt.attention.decode import _sdpa_max_cores_per_head_kwargs
    from models.demos.gemma4.tt.attention.operations import effective_block_size

    if not q_tiles:
        return tt_out
    nqh, head_dim = int(tt_out.shape[1]), int(tt_out.shape[-1])
    rows = int(tt_out.shape[-2])
    device_grid = mesh_device.compute_with_storage_grid_size()
    program_config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(device_grid.x, device_grid.y),
        q_chunk_size=32,
        k_chunk_size=int(os.environ.get("GEMMA4_SDPA_DECODE_K_CHUNK", "64")),
        exp_approx_mode=False,
        **_sdpa_max_cores_per_head_kwargs(),
    )
    geometry = ttnn.PagedCacheGeometryOverride(
        block_size=effective_block_size(k_cache, head_dim, nkv_local), num_kv_heads=nkv_local
    )
    is_mesh = hasattr(mesh_device, "shape")
    mapper = ttnn.ReplicateTensorToMesh(mesh_device) if is_mesh else None
    # The user's page-table row, one copy per row of a tile (the decode op takes one row per batch entry).
    # ``table_row`` may be a view of the caller's page table (ttnn.slice): never freed here.
    table_row = ttnn.slice(page_table, [int(user_id), 0], [int(user_id) + 1, int(page_table.shape[-1])])
    table_rows = ttnn.repeat(table_row, ttnn.Shape([TILE_ROWS, 1]))
    pieces, cursor = [], 0
    for r0, r1, cur_pos, q_dec in q_tiles:
        n = r1 - r0
        if r0 > cursor:
            pieces.append(ttnn.slice(tt_out, [0, 0, cursor, 0], [1, nqh, r0, head_dim]))
        positions = list(cur_pos) + [cur_pos[-1]] * (TILE_ROWS - n)  # padded rows: any valid position
        pos = ttnn.from_torch(
            torch.tensor(positions, dtype=torch.int32), device=mesh_device, dtype=ttnn.int32, mesh_mapper=mapper
        )
        out_dec = ttnn.transformer.paged_scaled_dot_product_attention_decode(
            q_dec,
            k_cache,
            v_cache,
            cur_pos_tensor=pos,
            page_table_tensor=table_rows,
            scale=1.0,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            program_config=program_config,
            paged_cache_geometry=geometry,
        )
        q_dec.deallocate(True)
        pos.deallocate(True)
        # Tile-sized intermediates; a slice may be a view of its source, so none is freed under its consumer.
        out_rm = ttnn.to_layout(out_dec, ttnn.ROW_MAJOR_LAYOUT)  # [1, 32, pnh, hd]: the heads dim padded
        heads = ttnn.slice(out_rm, [0, 0, 0, 0], [1, TILE_ROWS, nqh, head_dim])  # [1, 32, nqh, hd]
        perm = ttnn.permute(heads, (0, 2, 1, 3))  # [1, nqh, 32, hd]
        tile_out = ttnn.to_layout(perm, ttnn.TILE_LAYOUT)
        if n < TILE_ROWS:
            tile_out = ttnn.slice(tile_out, [0, 0, 0, 0], [1, nqh, n, head_dim])
        pieces.append(tile_out)
        cursor = r1
    if cursor < rows:
        pieces.append(ttnn.slice(tt_out, [0, 0, cursor, 0], [1, nqh, rows, head_dim]))
    table_rows.deallocate(True)
    if len(pieces) == 1:
        return pieces[0]
    merged = ttnn.concat(pieces, dim=2)
    tt_out.deallocate(True)  # the causal output; its slices in ``pieces`` go with it
    return merged


def _recompute_vision_rows_pair(
    q_tiles, tt_out, k_cache, v_cache, page_table, user_id, config, weights, mesh_config, ccl_manager, mesh_device
):
    """``GEMMA4_KV_PAIR_SHARD``: ``_recompute_vision_rows_paged`` on a pair-sharded global layer's pair view. Each
    tile of rows holding image rows attends ``[0, cur_pos]`` per row (the image span past the row included) through
    the decode pair split (``attention.decode.pair_split_sdpa``: ``SdpaDecodeLse(half_block=True)`` over this chip's
    half of every block, merged with the partner by LSE), whose result is this chip's share like the rest of
    ``tt_out`` (``pair_split_prefill_attention``); it is written over the causal rows. ``q_tiles`` from
    ``_vision_q_tiles`` on the pair view's queries (the q heads of the chip's KV group)."""
    from models.demos.gemma4.tt.attention.decode import _sdpa_max_cores_per_head_kwargs, pair_split_sdpa

    nqh, head_dim = int(tt_out.shape[1]), int(tt_out.shape[-1])
    rows = int(tt_out.shape[-2])
    device_grid = mesh_device.compute_with_storage_grid_size()
    program_config = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(device_grid.x, device_grid.y),
        q_chunk_size=32,
        k_chunk_size=int(os.environ.get("GEMMA4_SDPA_DECODE_K_CHUNK", "64")),
        exp_approx_mode=False,
        **_sdpa_max_cores_per_head_kwargs(),
    )
    mapper = ttnn.ReplicateTensorToMesh(mesh_device)
    # the user's table row, one copy per row of a tile (one decode batch entry per row); a slice may be a view of
    # the caller's table, so only the repeat is freed
    table_row = ttnn.slice(page_table, [int(user_id), 0], [int(user_id) + 1, int(page_table.shape[-1])])
    table_rows = ttnn.repeat(table_row, ttnn.Shape([TILE_ROWS, 1]))
    pieces, cursor = [], 0
    for r0, r1, cur_pos, q_dec in q_tiles:
        n = r1 - r0
        if r0 > cursor:
            pieces.append(ttnn.slice(tt_out, [0, 0, cursor, 0], [1, nqh, r0, head_dim]))
        positions = list(cur_pos) + [cur_pos[-1]] * (TILE_ROWS - n)  # padded rows: any valid position
        pos = ttnn.from_torch(
            torch.tensor(positions, dtype=torch.int32), device=mesh_device, dtype=ttnn.int32, mesh_mapper=mapper
        )
        # no K from V (GEMMA4_SDPA_K_FROM_V): it is measured on the pair / group split's decode call only
        share = pair_split_sdpa(
            q_dec,
            k_cache,
            v_cache,
            pos,
            table_rows,
            config,
            weights,
            program_config,
            mesh_config,
            ccl_manager,
            k_from_v=False,
        )
        q_dec.deallocate(True)
        pos.deallocate(True)
        out_rm = ttnn.to_layout(share, ttnn.ROW_MAJOR_LAYOUT)  # [1, 32, heads (padded), hd]
        heads = ttnn.slice(out_rm, [0, 0, 0, 0], [1, TILE_ROWS, nqh, head_dim])
        perm = ttnn.permute(heads, (0, 2, 1, 3))  # [1, nqh, 32, hd]
        tile_out = ttnn.to_layout(perm, ttnn.TILE_LAYOUT)
        if n < TILE_ROWS:
            tile_out = ttnn.slice(tile_out, [0, 0, 0, 0], [1, nqh, n, head_dim])
        pieces.append(tile_out)
        cursor = r1
    if cursor < rows:
        pieces.append(ttnn.slice(tt_out, [0, 0, cursor, 0], [1, nqh, rows, head_dim]))
    table_rows.deallocate(True)
    if len(pieces) == 1:
        return pieces[0]
    merged = ttnn.concat(pieces, dim=2)
    tt_out.deallocate(True)  # the causal shares; their slices in ``pieces`` go with it
    return merged


def _sdpa_single_chunk(tt_q, tt_k, tt_v, config, seq_len, sliding_window, compute_kernel_config, mm_attn_mask=None):
    """Single-chunk prefill SDPA. With ``mm_attn_mask`` (image-span bidirectional mask, see
    ``build_mm_prefill_masks`` above) the op takes the explicit additive mask instead of ``is_causal`` and
    ``sliding_window_size`` (the op forbids combining them; the window is baked into the mask)."""
    if mm_attn_mask is not None:
        return ttnn.transformer.scaled_dot_product_attention(
            tt_q,
            tt_k,
            tt_v,
            attn_mask=mm_attn_mask,
            is_causal=False,
            scale=1.0,
            program_config=prefill_sdpa_program_config(
                config.head_dim,
                seq_len,
                sliding_window=None,
                num_heads=int(tt_q.shape[1]),
                device_grid=sdpa_device_grid(tt_q),
                masked=True,
            ),
            compute_kernel_config=compute_kernel_config,
            precision=sdpa_precision_for(compute_kernel_config),
        )
    return ttnn.transformer.scaled_dot_product_attention(
        tt_q,
        tt_k,
        tt_v,
        is_causal=True,
        scale=1.0,
        sliding_window_size=sliding_window,
        program_config=prefill_sdpa_program_config(
            config.head_dim,
            seq_len,
            sliding_window=sliding_window,
            num_heads=int(tt_q.shape[1]),
            device_grid=sdpa_device_grid(tt_q),
        ),
        compute_kernel_config=compute_kernel_config,
        precision=sdpa_precision_for(compute_kernel_config),
    )


def _fused_prefill_qkv_ok(tt_q, cos_cache, weights) -> bool:
    """GEMMA4_QKV_NORM_ROPE_PREFILL=1 and the fused op's contract: bf16 TILE interleaved [B, H, S, D] heads with
    S a multiple of 32 and D of 64, the layer's sliced [1, 1, >= S, D] cos cache and the TILE gamma rows."""
    if not QkvNormRopePrefill.enabled():
        return False
    if getattr(weights, "q_norm_tile", None) is None:
        return False
    if tt_q.layout != ttnn.TILE_LAYOUT or tt_q.dtype != ttnn.bfloat16 or tt_q.is_sharded():
        return False
    shape = [int(v) for v in tt_q.shape]
    if len(shape) != 4 or shape[2] % 32 or shape[3] % 64:
        return False
    if shape[0] * shape[2] > 8192:  # per-core unit lists stay well under the runtime-arg limit (64 units)
        return False
    cs = [int(v) for v in cos_cache.shape]
    return len(cs) == 4 and cs[0] == 1 and cs[1] == 1 and cs[2] >= shape[2] and cs[3] == shape[3]


def _sliding_continuation_inputs(continuation, tt_q, k_cache, config, weights, tp, sliding_window):
    """The window frame and SDPA config of a sliding layer's eager continuation (attention/continuation.py):
    ``(window_table, rel_start_tensor, program_config, paged_cache_geometry)``, or None when the group's host
    table is unknown (the caller keeps the device-side gather). The SDPA chunk sizes are capped at the hit alignment
    and fitted to the frame-relative start so every hit offset keys one program."""
    nkv_local = 1 if weights.kv_replicated else config.num_key_value_heads // tp
    block_size = effective_block_size(k_cache, config.head_dim, nkv_local)
    program_config = prefill_sdpa_program_config(
        config.head_dim,
        int(tt_q.shape[-2]),
        sliding_window=sliding_window,
        num_heads=int(tt_q.shape[1]),
        device_grid=sdpa_device_grid(tt_q),
    )
    program_config, align = align_sdpa_chunks(program_config, 0)  # the capped chunks plan the frame
    inputs = continuation.sliding_inputs(block_size, sliding_window, align)
    if inputs is None:
        return None
    window_table, start_tensor, rel_start, _cols = inputs
    program_config, _align = align_sdpa_chunks(program_config, rel_start)  # fitted to the start (a no-op when aligned)
    geometry = None
    if block_size != int(k_cache.padded_shape[2]) or nkv_local != int(k_cache.padded_shape[1]):
        geometry = ttnn.PagedCacheGeometryOverride(block_size=block_size, num_kv_heads=nkv_local)
    return window_table, start_tensor, program_config, geometry


def _global_continuation_sdpa_inputs(continuation, page_table, block_size, chunk_offset):
    """``(page_table, start)`` of a global layer's eager-continuation chunked SDPA.

    The op's tensor-start path compiles its K extent from the page table's width (``Sk = Sq + cols * block``,
    sdpa_program_factory.cpp ``max_prefix_tokens_flexible``) and walks K at run time only up to the start tensor
    plus the chunk (reader_interleaved.cpp ``valid_Skt_bound = min(chunk_start / 32 + valid_Sqt, valid_Skt)``), so
    the group's host table goes in at one width per model and chunk length (``PrefillContinuation.padded_table``:
    the served context's blocks plus the chunk's) with the device start tensor: a program keyed on neither the
    position nor the prompt length, and the null-block columns past the user's blocks are never read. The device
    table at its own width (the prompt's chunk grid, which the generator already pads to the stick multiple) keyed
    one program per 512 prompt tokens: the served 12B QB2's first 5122-token prompt compiled its second chunk for
    1.4 s after a boot warmup of the same start and tail at another width (2026-10-30). Without a host table (a
    device table handed straight through) that table is used as is: with the start tensor when its row is a whole
    number of 32-byte sticks, else with the Python-int start (the legacy path, keyed on the position).
    """
    padded = continuation.padded_table(block_size)
    if padded is not None:
        return padded, continuation.start_tensor
    width = int(page_table.shape[-1])
    if width == pad_page_table_cols(width):
        return page_table, continuation.start_tensor
    return page_table, chunk_offset


def _lse_column(stats):
    """``[1, H, S, 1]`` fp32 row LSE of ``SdpaPrefillSplitK`` statistics (``[1, H, S, 64]`` fp32, ``m`` at column 0,
    ``l`` at column 32, scale 1.0): ``m + ln l``. Does not consume ``stats``."""
    h, s = int(stats.shape[1]), int(stats.shape[2])
    m = ttnn.slice(stats, [0, 0, 0, 0], [1, h, s, 1])
    l = ttnn.slice(stats, [0, 0, 0, 32], [1, h, s, 33])
    ln_l = ttnn.log(l)
    lse = ttnn.add(m, ln_l)
    for t in (m, l, ln_l):
        t.deallocate(True)
    return lse


def pair_prefill_contribution(o_self, lse_self, lse_partner, o_chunk, lse_chunk):
    """One chip's share of a pair-sharded global layer's prefill attention (``pair_split_prefill_attention``):
    ``w_self * O_self + w_chunk / 2 * O_chunk`` with ``w_i = exp(lse_i - LSE)``, ``LSE`` over this chip's half of the
    prefix, the partner's half and the chunk's own keys. ``O_*`` ``[1, H, S, D]`` bf16, each normalised over its own
    keys; the LSEs ``[1, H, S, 1]`` fp32. The partner's share holds its half and the other half of the chunk term, so
    the two add up to the attention over every key (the pair o_proj and the row all-reduce after it do the sum). The
    weights stay fp32 up to the cast that scales the bf16 outputs (as the decode ``pair_merge``). Consumes every
    input. Returns ``[1, H, S, D]`` bf16."""
    top_sp = ttnn.maximum(lse_self, lse_partner)
    top = ttnn.maximum(top_sp, lse_chunk)
    top_sp.deallocate(True)
    exps = []
    for lse in (lse_self, lse_partner, lse_chunk):
        shifted = ttnn.subtract(lse, top)
        lse.deallocate(True)
        exps.append(ttnn.exp(shifted, fast_and_approximate_mode=False))
        shifted.deallocate(True)
    top.deallocate(True)
    a_self, a_partner, a_chunk = exps
    sum_sp = ttnn.add(a_self, a_partner)
    a_partner.deallocate(True)
    total = ttnn.add(sum_sp, a_chunk)
    sum_sp.deallocate(True)
    terms = []
    for a, o, factor in ((a_self, o_self, 1.0), (a_chunk, o_chunk, 0.5)):
        w32 = ttnn.div(a, total)
        a.deallocate(True)
        if factor != 1.0:
            scaled = ttnn.multiply(w32, factor)
            w32.deallocate(True)
            w32 = scaled
        w = ttnn.typecast(w32, o.dtype)
        w32.deallocate(True)
        terms.append(ttnn.multiply(o, w, memory_config=ttnn.DRAM_MEMORY_CONFIG))  # w broadcast over head_dim
        o.deallocate(True)
        w.deallocate(True)
    total.deallocate(True)
    out = ttnn.add(terms[0], terms[1], memory_config=ttnn.DRAM_MEMORY_CONFIG)
    for t in terms:
        t.deallocate(True)
    return out


def _pair_partner_lse(lse_self, selector, mesh_config, ccl_manager):
    """The partner's (column ``c ^ 1`` of the row) ``[1, H, S, 1]`` fp32 LSE, taken as the decode ``pair_merge`` takes
    it: this chip's laid out wide (``[1, 1, H, S]``, H rows of S columns instead of H * S rows each padded to a tile
    column), all-gathered over the row on dim 1, times ``relu(-selector) = e_{c^1}`` (the selector row is ``e_c -
    e_{c^1}``) and summed over the device dim (one non-zero term: the partner's value exactly), then laid out as a
    column again. Does not consume ``lse_self``."""
    from models.demos.gemma4.tt.ccl import ccl_allgather

    h, s = int(lse_self.shape[1]), int(lse_self.shape[2])
    rows = ttnn.transpose(lse_self, -2, -1)  # [1, H, 1, S]
    wide = ttnn.reshape(rows, (1, 1, h, s))
    if int(wide.buffer_address()) == int(rows.buffer_address()):
        wide = ttnn.clone(wide)  # the gather frees its input
    rows.deallocate(True)
    gathered = ccl_allgather(wide, mesh_config, ccl_manager, dim=1)  # [1, tp, H, S]; consumes wide
    negated = ttnn.multiply(selector, -1.0)
    partner = ttnn.relu(negated)  # e_{c^1}
    negated.deallocate(True)
    picked = ttnn.multiply(gathered, partner)
    gathered.deallocate(True)
    partner.deallocate(True)
    summed = ttnn.sum(picked, dim=1, keepdim=True)  # [1, 1, H, S]
    picked.deallocate(True)
    back = ttnn.reshape(summed, (1, h, 1, s))
    column = ttnn.transpose(back, -2, -1)  # [1, H, S, 1]
    if int(back.buffer_address()) != int(summed.buffer_address()):
        back.deallocate(True)
    summed.deallocate(True)
    return column


PAIR_PREFILL_KCHUNK_ENV = "GEMMA4_KV_PAIR_PREFILL_KCHUNK"
PAIR_PREFILL_Q_CHUNK = 128  # the q chunk of both pair-split prefill calls (SdpaPrefillSplitK's default)


def pair_prefill_k_chunk(tokens: int, page: int, q_chunk: int | None = None) -> int:
    """K chunk (tokens) of a pair-sharded global layer's prefill SDPA call over ``tokens`` keys held in ``page``-token
    pages: ``GEMMA4_KV_PAIR_PREFILL_KCHUNK`` (default 128) when it is a multiple of ``page`` that divides ``tokens``
    and, for a causal call, its ``q_chunk`` (the op's causal rule), else one page. A K chunk may span pages: the prefix
    call reads the pages through the table, unmasked, and the causal own-chunk call reads the chunk's contiguous keys.
    A 128-token chunk halves the K-chunk steps (and their softmax rescales) of 64-token pages. One BH chip, 8 Q heads
    x 4096 rows, head_dim 512, bfp8 K/V, HiFi4: the prefix call over 32K keys 35.5 -> 33.0 ms (torch PCC 0.99994 ->
    0.99996), over 64K keys 71.9 -> 63.2 ms; the 4096-key causal own-chunk call 4.39 -> 3.72 ms (torch PCC 0.999991 ->
    0.999995). Read at call time; ``64``: one page per K chunk."""
    want = int(os.environ.get(PAIR_PREFILL_KCHUNK_ENV, "128"))
    if want > 0 and want % page == 0 and tokens % want == 0 and (q_chunk is None or q_chunk % want == 0):
        return want
    return page


def pair_split_prefill_attention(
    tt_q,
    tt_k,
    tt_v,
    k_cache,
    v_cache,
    logical_table,
    row,
    chunk_offset,
    page,
    head_dim,
    selector,
    mesh_config,
    ccl_manager,
):
    """``GEMMA4_KV_PAIR_SHARD``: a pair-sharded global layer's attention for the chunk at ``chunk_offset`` on the
    layer's pair view (``weights.pair``, as the decode pair split): ``tt_q`` holds the q heads of the chip's whole KV
    group, the same on both chips of the pair, and each chip holds the ``page``-token half of every logical block in
    the slot ``logical_table`` names. Each chip:

    1. attends its half of the prefix ``[0, chunk_offset)`` with every head of the group, unmasked (every cached key
       precedes the chunk), read straight from the paged cache in K chunks of ``pair_prefill_k_chunk`` (two pages
       where the page count allows), merged over the splits with statistics (``SdpaPrefillSplitK``);
    2. attends the chunk's own keys, causal: both chips hold the KV head's whole chunk (``tt_k`` / ``tt_v``, viewed as
       ``page``-token pages through an identity table), in K chunks of ``pair_prefill_k_chunk`` within the q chunk;
    3. takes the partner's prefix LSE from the row (``_pair_partner_lse``) and returns its share of the three-way
       merge (``pair_prefill_contribution``).

    The pair o_proj and the row all-reduce after it add the two shares. The pair exchanges one fp32 LSE per head and
    row (an all-gather of ``[1, 1, H, S]``), not the queries and partial outputs: those moved through 24 single-core
    ``point_to_point`` calls per layer and chunk, 28.7 ms at a 4096-row chunk on the (1,8) row. Returns ``[1, H, S,
    head_dim]`` bf16."""
    from models.demos.gemma4.custom_ops.sdpa_prefill_splitk.op import SdpaPrefillSplitK
    from models.demos.gemma4.tt.compute_config import global_prefill_sdpa_fidelity, sdpa_fp32_dest_acc_en

    mesh_device = tt_q.device()
    n = int(tt_q.shape[2])
    if chunk_offset % (2 * page) or n % page:
        raise ValueError(f"{KV_PAIR_SHARD_ENV}: chunk at {chunk_offset} (+{n}) off the {2 * page}-token blocks")
    if int(tt_k.shape[1]) != 1:
        raise ValueError(f"{KV_PAIR_SHARD_ENV}: one KV head per chip expected, got {int(tt_k.shape[1])}")
    ckc = ttnn.init_device_compute_kernel_config(
        mesh_device.arch(),
        math_fidelity=global_prefill_sdpa_fidelity(),
        math_approx_mode=False,
        fp32_dest_acc_en=sdpa_fp32_dest_acc_en(True),
        packer_l1_acc=False,
    )
    width = int(logical_table.shape[-1])
    table = logical_table if int(logical_table.shape[0]) == 1 else ttnn.slice(logical_table, [row, 0], [row + 1, width])
    kw = dict(num_kv_heads=1, block_size=page, q_chunk_size=PAIR_PREFILL_Q_CHUNK, compute_kernel_config=ckc)

    prefix_keys = chunk_offset // 2  # this chip's page of every logical block before the chunk
    k_pre = pair_prefill_k_chunk(prefix_keys, page)
    o_self, st_self = SdpaPrefillSplitK.op(
        tt_q,
        k_cache,
        v_cache,
        table,
        0,
        causal=False,
        k_chunks=prefix_keys // k_pre,
        merge_stats=True,
        k_chunk_size=k_pre,
        **kw,
    )
    if table is not logical_table:
        table.deallocate(True)

    fresh = [ttnn.reshape(x, [n // page, 1, page, head_dim]) for x in (tt_k, tt_v)]
    ident = ttnn.from_torch(
        torch.arange(n // page, dtype=torch.int32).reshape(1, -1),
        device=mesh_device,
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    k_own = pair_prefill_k_chunk(n, page, q_chunk=PAIR_PREFILL_Q_CHUNK)
    o_chunk, st_chunk, _ = SdpaPrefillSplitK.op(
        tt_q, fresh[0], fresh[1], ident, 0, splits=1, merge=False, k_chunk_size=k_own, **kw
    )
    ident.deallocate(True)

    lse_self, lse_chunk = _lse_column(st_self), _lse_column(st_chunk)
    st_self.deallocate(True)
    st_chunk.deallocate(True)
    lse_partner = _pair_partner_lse(lse_self, selector, mesh_config, ccl_manager)
    return pair_prefill_contribution(o_self, lse_self, lse_partner, o_chunk, lse_chunk)


def _prefill_forward_single(
    hidden_states,
    cos_cache,
    sin_cache,
    weights: AttentionWeights,
    kv_cache,
    config,
    mesh_config,
    page_table=None,
    user_id=0,
    ccl_manager=None,
    shared_kv=None,
    keep_kv=False,
    valid_seq_len=None,
    chunk_start_idx=None,
    chunk_page_table=None,
    sliding_tail_in=None,
    sliding_tail_end=None,
    mm_attn_mask=None,
    traced_short_bucket=False,
    continuation=None,
    kv_write_table=None,
):
    """Single-user prefill — matches arg/gemma4_optimizations.

    ``continuation`` (``LayerContinuation``, eager chunks at a Python-int ``chunk_start_idx > 0`` on the unbounded
    substrate, ``GEMMA4_CONTINUATION_CHUNKED_SDPA=1``): the position-independent inputs of the chunk — the fill
    table cut on the host, the global layers' device-tensor chunk start and, for sliding layers without a vision
    mask, the window frame of one chunked paged SDPA with ``sliding_window_size`` in place of the per-block tail
    gather + square SDPA. None keeps the paths below as they were.

    ``traced_short_bucket`` (the traced short single-user bucket under bounded sliding, see
    ``generator_trace.short_prefill_stash_skipped``): the kernel-capped ring fill first zeroes the whole ring from a
    persistent buffer (ring hygiene the eager path gets from its zero-extended deferred fill), and the cross-chunk
    sliding-tail stash after the SDPA is skipped: a replay never runs the Python that keys the stash to a request,
    and the stash's left pad is a host write the capture cannot record.

    Generator-level multi-chunk prefill (``chunk_page_table`` not None): the
    current chunk's K/V is written at its absolute blocks via ``chunk_page_table``.
    FULL-attention layers then read the whole prior prefix from the paged cache
    (cross-chunk, via ``chunked_prefill_sdpa`` + ``base_offset``). SLIDING layers
    only look back ``sliding_window`` tokens, so they attend a square
    ``[prev-window tail | current chunk]`` slice: ``sliding_tail_in`` carries the
    previous chunk's last ``sliding_window`` K/V tokens; this call returns the
    current chunk's last ``sliding_window`` K/V as the tail for the next chunk
    (third return value). Single-chunk prefill (``chunk_page_table`` None) is
    unchanged and returns ``sliding_tail_out=None``.

    Returns ``(tt_out, kept_kv, sliding_tail_out)``.
    """
    tp = mesh_config.tp if mesh_config else 1
    is_chunked = chunk_page_table is not None
    # Host int for control-flow (path selection). Device tensor offsets are used
    # for RoPE / chunked SDPA under traced multi-chunk replay.
    if isinstance(chunk_start_idx, ttnn.Tensor):
        chunk_offset = None  # signal: use tensor path; cross-chunk always on
        chunk_offset_tensor = chunk_start_idx
        need_cross_chunk = is_chunked  # sp1 / middle-chunk traced graph
    else:
        chunk_offset = int(chunk_start_idx) if chunk_start_idx is not None else 0
        chunk_offset_tensor = None
        need_cross_chunk = is_chunked and chunk_offset > 0
    # The eager continuation's position-independent programs (attention/continuation.py): unbounded substrate only
    # (the bounded ring keeps its own path; a device-tensor offset is the traced multi-chunk).
    eager_continuation = (
        continuation is not None
        and is_chunked
        and chunk_offset is not None
        and chunk_offset > 0
        and config.cache_position_modulo is None
    )
    # With the continuation path on, the next eager unbounded chunk reads its window from the paged cache, so the
    # cross-chunk stash (whose slices are keyed on the chunk's real length) is not produced; a vision chunk keeps it
    # for the square SDPA of the chunk after it.
    skip_sliding_stash = (
        continuation_chunked_sdpa_enabled()
        and config.cache_position_modulo is None
        and not isinstance(chunk_start_idx, ttnn.Tensor)
        and mm_attn_mask is None
        and page_table is not None
        and kv_cache is not None
    )
    # Generator-level chunked prefill on a sliding-window layer (any chunk,
    # including the first). Handled via the in-memory window tail below rather
    # than the full-prefix paged read used for full-attention layers.
    sliding_chunked = is_chunked and config.is_sliding and config.sliding_window is not None
    # KV-shared + generator multi-chunk: current-chunk K/V still arrive via
    # ``shared_kv`` (source layer's keep_kv). Cross-chunk full-attention then
    # reads the source's already-filled paged cache (``need_cross_chunk`` path);
    # sliding layers use the in-memory window tail. Do not hard-error here —
    # forcing single-chunk at 64k+ hangs E2B/E4B warmup on P150x8.
    # Fill the current chunk's K/V at its physical blocks. For a single chunk the
    # chunk table equals the (full) page_table, so behavior is unchanged.
    #
    # Bounded sliding (cache_position_modulo set): the writer wraps absolute
    # positions into the window and looks up page_table[wrapped_block]. The
    # layer's hybrid page_table has the correct physical blocks in that prefix.
    # ``chunk_page_table`` is a slice of the *full-attention* table at absolute
    # offsets — using it here would write sliding K/V into the wrong pool.
    # Full-attention layers still need the absolute chunk slice.
    if config.cache_position_modulo is not None:
        fill_page_table = page_table
    else:
        fill_page_table = chunk_page_table if is_chunked else page_table
    # Hybrid kv-cache groups: ``chunk_page_table`` is sliced from the full-attention group's table, but a
    # sliding layer's blocks live in its own ``page_table``; slice that at the chunk's block range (eager only).
    _own_chunk_slice = None
    # The continuation's host fill cut nulls the columns past the chunk's real blocks (``valid_cols``), so the
    # padded chunk is written whole: the pad rows past the prompt land in the null block 0 and the fill runs one
    # ``paged_fill_cache`` program per bucket instead of one per tile-rounded valid length (its writer compiles
    # per input height: every new prompt length past the hit cost a kernel build, ~0.8-2 s, 2026-10-30).
    _host_cut = None
    _valid_cols = None
    if valid_seq_len is not None and not isinstance(valid_seq_len, (list, tuple)):
        try:
            _valid_rows = min(int(valid_seq_len), int(hidden_states.shape[-2]))
        except (TypeError, ValueError):
            _valid_rows = None
        if _valid_rows is not None and _valid_rows > 0:
            _valid_cols = _valid_rows  # rows; converted to this layer's block grid below
    if (
        is_chunked
        and chunk_offset is not None
        and page_table is not None
        and config.cache_position_modulo is None
        and fill_page_table is chunk_page_table
    ):
        _bs = (
            effective_block_size(
                kv_cache[0], config.head_dim, 1 if weights.kv_replicated else max(1, config.num_key_value_heads // tp)
            )
            if kv_cache is not None
            else 0
        )
        # Column count on THIS layer's block grid: the chunk table was sliced on the
        # full-attention group's grid, whose block size can differ (TP=4: 128 vs 64).
        _cols = max(1, -(-int(hidden_states.shape[-2]) // _bs)) if _bs > 0 else int(chunk_page_table.shape[-1])
        _c0 = chunk_offset // _bs if _bs > 0 else -1
        if _c0 >= 0 and _c0 + _cols <= int(page_table.shape[-1]):
            _host_cut = (
                continuation.fill_table(
                    _bs,
                    _c0,
                    _cols,
                    valid_cols=(-(-_valid_cols // _bs) if (_valid_cols is not None and _bs > 0) else None),
                )
                if eager_continuation
                else None
            )
            if _host_cut is not None:
                # The group's table cut on the host (a fixed shape); the device slice is keyed on the column.
                fill_page_table = _host_cut
            else:
                _rows = int(page_table.shape[0])
                _own_chunk_slice = ttnn.slice(page_table, [0, _c0], [_rows, _c0 + _cols])
                fill_page_table = _own_chunk_slice

    if kv_write_table is not None:
        # GEMMA4_KV_PAIR_SHARD: a pair-sharded global layer writes through its per-chip write table (the device
        # page's grid; its own half of every logical block, the partner's into the null block), the chunk's
        # columns of it: the host cut on the eager continuation, else a device slice (chunk 0 / one chunk).
        if _own_chunk_slice is not None:
            _own_chunk_slice.deallocate(True)
            _own_chunk_slice = None
        if chunk_offset is None:
            raise ValueError(f"{KV_PAIR_SHARD_ENV}: the traced multi-chunk prefill is not supported")
        _bs = effective_block_size(kv_cache[0], config.head_dim, 1)
        _n = int(hidden_states.shape[-2])
        # the pair split's own checks (a later chunk), before the fill writes anything: whole logical blocks (two
        # device pages) and the fresh-chunk SDPA's 128-row Q chunks
        if chunk_offset % (2 * _bs) or (chunk_offset > 0 and (_n % _bs or _n % 128)):
            raise ValueError(
                f"{KV_PAIR_SHARD_ENV}: chunk at {chunk_offset} (+{_n} rows) off the {2 * _bs}-token blocks"
            )
        _c0 = chunk_offset // _bs
        _cols = max(1, -(-_n // _bs))
        _hb_cut = (
            continuation.half_block_fill_table(
                _c0, _cols, valid_cols=(-(-_valid_cols // _bs) if _valid_cols is not None else None)
            )
            if eager_continuation
            else None
        )
        if _hb_cut is not None:
            fill_page_table = _hb_cut
        elif _c0 == 0 and not is_chunked:
            fill_page_table = kv_write_table
        else:
            if _c0 + _cols > int(kv_write_table.shape[-1]):
                raise ValueError(
                    f"{KV_PAIR_SHARD_ENV}: chunk columns [{_c0}, {_c0 + _cols}) past the write table's "
                    f"{int(kv_write_table.shape[-1])}"
                )
            _rows = int(kv_write_table.shape[0])
            _own_chunk_slice = ttnn.slice(kv_write_table, [0, _c0], [_rows, _c0 + _cols])
            fill_page_table = _own_chunk_slice

    # GEMMA4_KV_PAIR_SHARD: a later chunk of a pair-sharded global layer runs on the layer's pair view (the pair QKV /
    # o_proj of the decode pair split): every chip computes the q heads of its whole KV group, so the pair exchanges
    # one LSE per head and row instead of the queries and outputs (pair_split_prefill_attention)
    head_tp = tp
    if kv_write_table is not None and need_cross_chunk:
        if weights.pair is None:
            raise ValueError(f"{KV_PAIR_SHARD_ENV}: a pair-sharded global layer without its pair view")
        weights = weights.pair
        head_tp = tp // 2
    xqkv = apply_qkv_projection(hidden_states, weights, prefill=True)

    # Short-lived prefill activations in L1 when GEMMA4_PREFILL_L1_ACT=1 (Qwen36
    # #48861). o_proj / allreduce stay DRAM (CB clash with CCL).
    act_mc = prefill_short_lived_memcfg()
    tt_q, tt_k, tt_v = split_qkv_heads_prefill(
        xqkv,
        config,
        weights.is_global,
        tp=head_tp,
        kv_replicated=weights.kv_replicated,
        memory_config=act_mc,
    )

    if _fused_prefill_qkv_ok(tt_q, cos_cache, weights):
        # GEMMA4_QKV_NORM_ROPE_PREFILL=1: the three per-head norms (with their flatten / unflatten reshapes) and
        # the q / k RoPE as one program (custom_ops/qkv_norm_rope_prefill); KV-shared layers norm + rotate q only
        gq = weights.q_norm_tile
        gk = weights.k_norm_tile if weights.k_norm_tile is not None else gq
        own_kv = shared_kv is None
        nq, nk, nv = QkvNormRopePrefill.op(
            tt_q, tt_k if own_kv else None, tt_v if own_kv else None, gq, gk, cos_cache, sin_cache, config.rms_norm_eps
        )
        for t in (tt_q, tt_k, tt_v):
            t.deallocate(True)
        tt_q = nq
        tt_k, tt_v = (nk, nv) if own_kv else shared_kv
    else:
        tt_q = apply_per_head_norm(
            tt_q,
            weights.q_norm_weight,
            config.rms_norm_eps,
            with_scale=True,
            memory_config=act_mc,
            fp32_accumulate=True,
        )

        if shared_kv is not None:
            tt_k.deallocate(True)
            tt_v.deallocate(True)
            tt_k, tt_v = shared_kv
        else:
            # Do not K→V clone (resync): that produced unicode garbage on LB 12B.
            tt_k = apply_per_head_norm(
                tt_k,
                weights.k_norm_weight,
                config.rms_norm_eps,
                with_scale=True,
                memory_config=act_mc,
                fp32_accumulate=True,
            )
            tt_v = apply_per_head_norm(
                tt_v, None, config.rms_norm_eps, with_scale=False, memory_config=act_mc, fp32_accumulate=True
            )

        # RoPE Q (and K, unless KV-shared — then K comes already-RoPE'd from the
        # source layer). A concat(Q,K)->rope->split fusion was evaluated to collapse
        # the two rotary_embedding calls into one, but it adds concat+split device
        # kernels for no throughput benefit (RoPE is ~1% of the step), so Q and K are
        # rotated separately.
        tt_q = apply_rope(tt_q, cos_cache, sin_cache, memory_config=act_mc)
        if shared_kv is None:
            tt_k = apply_rope(tt_k, cos_cache, sin_cache, memory_config=act_mc)

    # A sliding-window continuation on the bounded substrate without a stash (the request's first chunk replayed the
    # traced short bucket, which records none): rebuild the prior window from the ring before the fill stash below
    # (its padding restore) and the SDPA read it.
    if (
        sliding_tail_in is None
        and sliding_chunked
        and not isinstance(chunk_start_idx, ttnn.Tensor)
        and chunk_offset is not None
        and chunk_offset > 0
        and config.cache_position_modulo is not None
        and kv_cache is not None
        and shared_kv is None
        and page_table is not None
    ):
        _ring_k, _ring_v = kv_cache
        sliding_tail_in = _read_sliding_tail_from_bounded_ring(
            _ring_k,
            _ring_v,
            page_table,
            user_id,
            chunk_offset,
            config.sliding_window,
            int(config.cache_position_modulo),
            config.head_dim,
            tt_k.dtype,
            kv_local=1 if weights.kv_replicated else config.num_key_value_heads // tp,
            lane_device_index=_owner_lane_device_index(mesh_config),
        )
        if sliding_tail_in is not None and sliding_tail_end is None:
            sliding_tail_end = chunk_offset

    if kv_cache is not None and shared_kv is None:
        k_cache, v_cache = kv_cache
        if page_table is not None:
            num_local_kv_heads = 1 if weights.kv_replicated else config.num_key_value_heads // tp
            eff_bs = effective_block_size(k_cache, config.head_dim, num_local_kv_heads)
            paged_modulo_kwargs = (
                {"cache_position_modulo": config.cache_position_modulo}
                if config.cache_position_modulo is not None
                else {}
            )
            if config.cache_position_modulo is not None:
                # Bounded ring fill: never merge/where/paged_fill mid-forward on TP
                # (corrupts token-0). Eager last chunk (valid_seq_len known): stash
                # a tile-ceil K/V clone; model flushes after lm_head. Intermediate
                # chunks (valid_seq_len None + chunked): skip — last chunk overwrites
                # the ring. Traced path (valid_seq_len None, non-chunked / kernel
                # cap): may still kernel-cap-fill in-graph.
                if valid_seq_len is not None:
                    v = min(int(valid_seq_len), int(tt_k.shape[-2]))
                    if os.environ.get("GEMMA4_DEBUG_RING_FILL") == "1":
                        from loguru import logger as _rl

                        _rl.info(f"[ring-fill] DEFERRED-STASH branch: v={v} rows={int(tt_k.shape[-2])}")
                    tile_end = ((v + TILE_HEIGHT - 1) // TILE_HEIGHT) * TILE_HEIGHT
                    tile_end = min(tile_end, int(tt_k.shape[-2]))
                    if tile_end <= 0:
                        pass
                    else:
                        # Drop any prior stash (e.g. re-run) before cloning.
                        old = getattr(config, "_deferred_bounded_fill", None)
                        if old:
                            for t in (old.get("k_fill"), old.get("v_fill")):
                                if t is not None:
                                    try:
                                        t.deallocate(True)
                                    except Exception:
                                        pass
                            config._deferred_bounded_fill = None
                        if tile_end < int(tt_k.shape[-2]):
                            k_slice = ttnn.slice(
                                tt_k,
                                [0, 0, 0, 0],
                                [tt_k.shape[0], tt_k.shape[1], tile_end, tt_k.shape[3]],
                            )
                            v_slice = ttnn.slice(
                                tt_v,
                                [0, 0, 0, 0],
                                [tt_v.shape[0], tt_v.shape[1], tile_end, tt_v.shape[3]],
                            )
                            k_stash = ttnn.clone(k_slice)
                            v_stash = ttnn.clone(v_slice)
                            k_slice.deallocate(True)
                            v_slice.deallocate(True)
                        else:
                            k_stash = ttnn.clone(tt_k)
                            v_stash = ttnn.clone(tt_v)
                        if sliding_tail_in is not None:
                            k_tail_src, v_tail_src = sliding_tail_in
                            modulo = int(config.cache_position_modulo)
                            k_stash = _restore_resumed_fill_padding(
                                k_stash, v, chunk_offset, modulo, k_tail_src, sliding_tail_end
                            )
                            v_stash = _restore_resumed_fill_padding(
                                v_stash, v, chunk_offset, modulo, v_tail_src, sliding_tail_end
                            )
                        config._deferred_bounded_fill = {
                            "k_cache": k_cache,
                            "v_cache": v_cache,
                            "k_fill": k_stash,
                            "v_fill": v_stash,
                            "page_table": fill_page_table,
                            "user_id": user_id,
                            "block_size": eff_bs,
                            "paged_modulo_kwargs": paged_modulo_kwargs,
                            "valid_seq_len": v,
                            "modulo": int(config.cache_position_modulo),
                            "chunk_offset": chunk_offset or 0,
                        }
                elif not is_chunked:
                    # Traced / single-chunk with get_last_token=-1: kernel-cap fill.
                    k_fill, v_fill = tt_k, tt_v
                    fill_kwargs = {}
                    if os.environ.get("GEMMA4_DEBUG_RING_FILL") == "1":
                        from loguru import logger as _rl

                        _rl.info(
                            f"[ring-fill] KERNEL-CAP branch: valid_seq_len={valid_seq_len} "
                            f"rows={int(tt_k.shape[-2])} modulo={config.cache_position_modulo}"
                        )
                    valid_dev = _resolve_valid_seq_len_tensor(config, valid_seq_len, tt_k.shape[-2], k_cache.device())
                    if valid_dev is not None:
                        fill_kwargs["valid_seq_len_tensor"] = valid_dev
                    if traced_short_bucket:
                        # Ring hygiene for the replayed short bucket: the capped fill leaves the slots past the
                        # prompt holding a previous occupant's K/V, which the ring-window SDPA attends (the eager
                        # path zero-extends its deferred fill, flush_deferred_bounded_fills). Fill the whole window
                        # from a persistent zero buffer first; the capture records it as a plain fill.
                        _zero_fill_ring(
                            config,
                            k_cache,
                            v_cache,
                            int(tt_k.shape[1]),
                            fill_page_table,
                            user_id,
                            eff_bs,
                            paged_modulo_kwargs,
                        )
                    _paged_fill_cache(
                        k_cache,
                        k_fill,
                        fill_page_table,
                        batch_idx=user_id,
                        block_size=eff_bs,
                        **paged_modulo_kwargs,
                        **fill_kwargs,
                    )
                    _paged_fill_cache(
                        v_cache,
                        v_fill,
                        fill_page_table,
                        batch_idx=user_id,
                        block_size=eff_bs,
                        **paged_modulo_kwargs,
                        **fill_kwargs,
                    )
                    if valid_dev is not None and valid_dev is not getattr(config, "prefill_valid_len_dev", None):
                        valid_dev.deallocate(True)
                # else: intermediate multi-chunk — skip ring (last chunk overwrites)
            else:
                # Unbounded: in-forward fill. When ``valid_seq_len`` is known
                # (last multi-chunk with true last-token index), slice away
                # power-of-2 pad rows before fill. Pad rows otherwise write
                # through extra page-table columns; valid_seq_len caps the fill.
                # Extra columns pad with 0 (vLLM null block).
                k_fill, v_fill = tt_k, tt_v
                # The host fill cut already routes the rows past the prompt's blocks to the null block, so the
                # padded chunk is filled whole (a fixed height per bucket; ``continuation_fill_rows``).
                tile_end = continuation_fill_rows(valid_seq_len, int(tt_k.shape[-2]), _host_cut)
                if tile_end is not None:
                    k_fill = ttnn.slice(
                        tt_k,
                        [0, 0, 0, 0],
                        [tt_k.shape[0], tt_k.shape[1], tile_end, tt_k.shape[3]],
                    )
                    v_fill = ttnn.slice(
                        tt_v,
                        [0, 0, 0, 0],
                        [tt_v.shape[0], tt_v.shape[1], tile_end, tt_v.shape[3]],
                    )
                _paged_fill_cache(
                    k_cache,
                    k_fill,
                    fill_page_table,
                    batch_idx=user_id,
                    block_size=eff_bs,
                    **paged_modulo_kwargs,
                )
                _paged_fill_cache(
                    v_cache,
                    v_fill,
                    fill_page_table,
                    batch_idx=user_id,
                    block_size=eff_bs,
                    **paged_modulo_kwargs,
                )
        else:
            ttnn.fill_cache(k_cache, tt_k, batch_idx=user_id)
            ttnn.fill_cache(v_cache, tt_v, batch_idx=user_id)
    if _own_chunk_slice is not None:
        _own_chunk_slice.deallocate(True)

    # 6. SDPA (causal prefill, scale=1.0)
    # The non-chunked SDPA silently returns WRONG results at seq_len >= 32768
    # (2^15) — generation degrades to garbage. The cliff is INCLUSIVE of 32768:
    # a power-of-2-padded prompt that lands exactly on 32768 is already broken
    # (empirically garbage at 32768, coherent at 16384 and — via chunking — at
    # 65536). So chunk whenever seq_len >= PREFILL_SDPA_MAX_SEQ:
    #   - full-attention layers: chunk Q and attend the full K prefix from the
    #     (already-filled) paged cache via chunked_scaled_dot_product_attention.
    #   - sliding-window layers: that op is causal-only, so use an overlapping
    #     windowed chunking over the in-memory K/V (each slice stays <32768).
    # Both stay correct at/above 32768 and reduce to the non-chunked op below it.
    #
    # KV-shared layers still take the paged chunked path: ``kv_cache`` points at
    # the source layer's already-filled cache. Do NOT require ``shared_kv is None``
    # here — that used to fall through to non-chunked SDPA and produce garbage
    # (e.g. trailing "la la la") on E2B/E4B long-context.
    seq_len = tt_q.shape[-2]
    long_seq = seq_len >= PREFILL_SDPA_MAX_SEQ
    sliding_window = config.sliding_window if config.is_sliding else None
    sliding_tail_out = None
    if sliding_chunked:
        # Generator-level chunked prefill, sliding-window layer. The chunked
        # paged SDPA op has no window mask, so attend a SQUARE [tail | chunk]
        # slice: prepend the previous chunk's last ``sliding_window`` K/V tokens
        # (sliding_tail_in) and run the normal causal + sliding-window SDPA. Q is
        # padded in front by ``hist`` filler rows (a copy of the chunk's leading
        # rows) so Q.seq == K.seq (the op requires square); those rows' outputs
        # are dropped and — being causal — never influence the kept rows. Kept
        # rows [hist, hist+seq_len) are query positions [chunk_offset,
        # chunk_offset+seq_len) with their full window covered. The current
        # chunk's last ``sliding_window`` K/V become next chunk's tail.
        sdpa_ckc = ttnn.init_device_compute_kernel_config(
            tt_q.device().arch(),
            math_fidelity=sdpa_math_fidelity(ttnn.MathFidelity.HiFi4),
            math_approx_mode=False,
            fp32_dest_acc_en=sdpa_fp32_dest_acc_en(True),
            packer_l1_acc=False,
        )
        hist = ((sliding_window + 31) // 32) * 32
        use_persistent_tail = isinstance(chunk_start_idx, ttnn.Tensor)
        # The eager continuation: one chunked paged SDPA over the window frame (attention/continuation.py) in
        # place of the per-block tail gather + square SDPA below; vision chunks keep the square (the op takes
        # no mask in chunked mode).
        continuation_inputs = None
        if (
            eager_continuation
            and not use_persistent_tail
            and mm_attn_mask is None
            and kv_cache is not None
            and continuation.has_host_table()
        ):
            continuation_inputs = _sliding_continuation_inputs(
                continuation, tt_q, kv_cache[0], config, weights, tp, sliding_window
            )
        # No stash on an APC cache-hit resume (or after a failed stash); on the unbounded substrate the prior
        # window still sits in the paged pool, so rebuild the tail from there. Eager path only.
        if (
            continuation_inputs is None
            and sliding_tail_in is None
            and not use_persistent_tail
            and chunk_offset is not None
            and chunk_offset > 0
            and config.cache_position_modulo is None
            and kv_cache is not None
        ):
            # Use kv_cache directly: for KV-shared layers it already points at the source layer's filled cache.
            _paged_k, _paged_v = kv_cache
            sliding_tail_in = _read_sliding_tail_from_paged_cache(
                _paged_k,
                _paged_v,
                page_table,
                user_id,
                chunk_offset,
                sliding_window,
                config.head_dim,
                tt_k.dtype,
                kv_local=1 if weights.kv_replicated else config.num_key_value_heads // tp,
                lane_device_index=_owner_lane_device_index(mesh_config),
            )
        if continuation_inputs is not None:
            _win_table, _win_start, _win_cfg, _win_geometry = continuation_inputs
            _paged_k, _paged_v = kv_cache
            tt_sdpa = sliding_continuation_sdpa(
                tt_q,
                _paged_k,
                _paged_v,
                _win_table,
                _win_start,
                user_id,
                sliding_window=sliding_window,
                program_config=_win_cfg,
                compute_kernel_config=sdpa_ckc,
                paged_cache_geometry=_win_geometry,
            )
            if sliding_tail_in is not None:
                # An eager stash from the previous chunk; the frame reads the same rows from the paged cache.
                for _t in sliding_tail_in:
                    _t.deallocate(True)
                sliding_tail_in = None
        elif sliding_tail_in is not None:
            k_tail, v_tail = sliding_tail_in
            # Traced short first-buckets stash an unpadded tail (< hist); pad
            # here so concat stays square. Eager APC often already padded.
            if int(k_tail.shape[-2]) != hist:
                k_tail, v_tail = _left_pad_kv_to_hist(
                    k_tail,
                    v_tail,
                    hist,
                    config.head_dim,
                    # Never free persistent ring buffers; eager stashes are owned here.
                    deallocate_inputs=not use_persistent_tail,
                )
            nqh = int(tt_q.shape[1])
            # Filler Q rows (outputs discarded). Prefer the chunk's leading
            # rows when ``seq_len >= hist``; APC remnant chunks can be shorter
            # than ``hist`` (e.g. 128/384), so left-pad with zeros instead of
            # slicing past ``tt_q`` (TT_FATAL Ends hist > tensor seq).
            if seq_len >= hist:
                q_pad = ttnn.slice(tt_q, [0, 0, 0, 0], [1, nqh, hist, config.head_dim])
            else:
                q_zeros = ttnn.zeros(
                    [1, nqh, hist - seq_len, config.head_dim],
                    dtype=tt_q.dtype,
                    layout=ttnn.TILE_LAYOUT,
                    device=tt_q.device(),
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                q_pad = ttnn.concat([q_zeros, tt_q], dim=2)
                q_zeros.deallocate(True)
            q_cat = ttnn.concat([q_pad, tt_q], dim=2)
            k_cat = ttnn.concat([k_tail, tt_k], dim=2)
            v_cat = ttnn.concat([v_tail, tt_v], dim=2)
            q_pad.deallocate(True)
            if mm_attn_mask is not None and os.environ.get("GEMMA4_MM_TAIL_MASK", "1") != "0":
                # Vision spans in this chunk: the causal + window rule and the span overlay baked into one
                # mask over the [tail | chunk] square (the op forbids a mask next to is_causal / window).
                sdpa_full = ttnn.transformer.scaled_dot_product_attention(
                    q_cat,
                    k_cat,
                    v_cat,
                    attn_mask=mm_attn_mask.mask((chunk_offset or 0) - hist, hist + seq_len, sliding_window),
                    is_causal=False,
                    scale=1.0,
                    program_config=prefill_sdpa_program_config(
                        config.head_dim,
                        hist + seq_len,
                        sliding_window=None,
                        num_heads=int(q_cat.shape[1]),
                        device_grid=sdpa_device_grid(q_cat),
                    ),
                    compute_kernel_config=sdpa_ckc,
                    precision=sdpa_precision_for(sdpa_ckc),
                )
            else:
                sdpa_full = ttnn.transformer.scaled_dot_product_attention(
                    q_cat,
                    k_cat,
                    v_cat,
                    is_causal=True,
                    scale=1.0,
                    sliding_window_size=sliding_window,
                    program_config=prefill_sdpa_program_config(
                        config.head_dim,
                        hist + seq_len,
                        sliding_window=sliding_window,
                        num_heads=int(q_cat.shape[1]),
                        device_grid=sdpa_device_grid(q_cat),
                    ),
                    compute_kernel_config=sdpa_ckc,
                    precision=sdpa_precision_for(sdpa_ckc),
                )
            q_cat.deallocate(True)
            k_cat.deallocate(True)
            v_cat.deallocate(True)
            # Persistent ring (traced multi-chunk): keep the buffer addresses so
            # execute_trace can refresh them via ttnn.copy below. Eager path
            # frees the previous chunk's tail.
            if not use_persistent_tail:
                k_tail.deallocate(True)
                v_tail.deallocate(True)
            tt_sdpa = ttnn.slice(sdpa_full, [0, 0, hist, 0], [1, nqh, hist + seq_len, config.head_dim])
            sdpa_full.deallocate(True)
        else:
            # No in-memory tail. Correct for the first chunk (chunk_offset==0).
            # A continuation reaching here could not rebuild the tail from the paged cache; windowed SDPA then
            # misses the prior window for tokens spanning the chunk boundary.
            if chunk_offset is not None and chunk_offset > 0:
                logger.warning(
                    "Gemma4 sliding prefill: chunk_start={} without sliding_tail_in "
                    "and no paged-cache tail; windowed SDPA will miss prior-chunk "
                    "K/V for this chunk.",
                    chunk_offset,
                )
            tt_sdpa = _sdpa_single_chunk(
                tt_q,
                tt_k,
                tt_v,
                config,
                seq_len,
                sliding_window,
                sdpa_ckc,
                mm_attn_mask=(
                    mm_attn_mask.mask(chunk_offset or 0, seq_len, sliding_window) if mm_attn_mask is not None else None
                ),
            )
        # Save this chunk's last ``hist`` K/V tokens as the next chunk's tail.
        # Slices may be views of tt_k/tt_v; clone (+ left-pad if short) so the
        # tail outlives parent dealloc across vLLM cross-call chunked prefill
        # (#51041) and APC short-first-grant continuations.
        sliding_tail_stash = (
            None
            if skip_sliding_stash
            else _clone_sliding_prefill_tail(
                tt_k,
                tt_v,
                hist,
                config.head_dim,
                valid_seq_len=valid_seq_len,
                # Tensor chunk_start_idx ⇒ traced multi-chunk; skip short-pad alloc.
                allow_short_pad=not use_persistent_tail,
            )
        )
        if sliding_tail_stash is None:
            k_tail_out = v_tail_out = None
        else:
            k_tail_out, v_tail_out = sliding_tail_stash
        if use_persistent_tail and k_tail_out is not None:
            # Bind fixed DRAM addresses into the graph so middle-chunk replay
            # sees the previous chunk's window without re-running Python.
            # Prefer the capture-time buffers stashed on config so replay copies
            # into the same addresses the trace recorded. Shape-mismatch safe
            # (short APC remnant vs hist-wide ring from a prior chunk/request).
            if getattr(config, "sliding_prefill_tail_persistent", None) is not None:
                sliding_tail_out = _copy_sliding_tail_into_persistent(config, k_tail_out, v_tail_out, config.head_dim)
            elif sliding_tail_in is not None:
                config.sliding_prefill_tail_persistent = sliding_tail_in
                sliding_tail_out = _copy_sliding_tail_into_persistent(config, k_tail_out, v_tail_out, config.head_dim)
            else:
                # First persistent alloc: clones above already own independent DRAM.
                config.sliding_prefill_tail_persistent = (k_tail_out, v_tail_out)
                sliding_tail_out = (k_tail_out, v_tail_out)
        elif k_tail_out is not None:
            sliding_tail_out = (k_tail_out, v_tail_out)
    elif need_cross_chunk:
        # Full-attention chunk N>0: attend the full prefix already filled in the
        # paged cache. base_offset shifts the causal window to this chunk's
        # absolute positions [chunk_offset, chunk_offset+seq_len).
        k_cache, v_cache = kv_cache
        nkv_local = 1 if weights.kv_replicated else config.num_key_value_heads // tp
        recompute = mm_attn_mask is not None and os.environ.get("GEMMA4_MM_PAGED_RECOMPUTE", "1") != "0"
        q_tiles, q_device = _vision_q_tiles(tt_q, mm_attn_mask) if recompute else ([], None)
        # The eager continuation: the group's table at the served context's width with the device-tensor start
        # (``_global_continuation_sdpa_inputs``), one SDPA program per model and chunk length.
        sdpa_table, base_offset = page_table, chunk_offset_tensor if chunk_offset_tensor is not None else chunk_offset
        if eager_continuation:
            sdpa_table, base_offset = _global_continuation_sdpa_inputs(
                continuation, page_table, effective_block_size(k_cache, config.head_dim, nkv_local), chunk_offset
            )
        sdpa_user = user_id
        if kv_write_table is not None:
            # GEMMA4_KV_PAIR_SHARD: this chip holds half of the cached keys; on the pair view (above) the pair
            # merges per-half attention by LSE instead of moving them (pair_split_prefill_attention)
            if chunk_offset is None or not isinstance(chunk_offset, int):
                raise ValueError(f"{KV_PAIR_SHARD_ENV}: the traced multi-chunk prefill is not supported")
            tt_sdpa = pair_split_prefill_attention(
                tt_q,
                tt_k,
                tt_v,
                k_cache,
                v_cache,
                sdpa_table,
                user_id if int(sdpa_table.shape[0]) > 1 else 0,
                chunk_offset,
                effective_block_size(k_cache, config.head_dim, 1),
                config.head_dim,
                weights.pair_selector,
                mesh_config,
                ccl_manager,
            )
            if q_tiles:
                # image rows: their bidirectional span on top of the causal prefix, on the pair view
                tt_sdpa = _recompute_vision_rows_pair(
                    q_tiles,
                    tt_sdpa,
                    k_cache,
                    v_cache,
                    page_table,
                    user_id,
                    config,
                    weights,
                    mesh_config,
                    ccl_manager,
                    q_device,
                )
        else:
            tt_sdpa = chunked_prefill_sdpa(
                tt_q,
                k_cache,
                v_cache,
                sdpa_table,
                sdpa_user,
                config.head_dim,
                scale=1.0,
                base_offset=base_offset,
                num_kv_heads=nkv_local,
                mesh_config=mesh_config,
                host_offset=chunk_offset if isinstance(chunk_offset, int) else None,
            )
            if q_tiles:
                tt_sdpa = _recompute_vision_rows_paged(
                    q_tiles, tt_sdpa, k_cache, v_cache, page_table, user_id, config, nkv_local, q_device
                )
    elif long_seq and config.is_sliding and sliding_window is not None:
        tt_sdpa = chunked_prefill_sdpa_sliding(
            tt_q,
            tt_k,
            tt_v,
            sliding_window,
            config.head_dim,
            scale=1.0,
            mm_vision=mm_attn_mask,
            abs_start=chunk_offset or 0,
        )
    elif long_seq and not config.is_sliding and page_table is not None and kv_cache is not None:
        if kv_write_table is not None:
            raise ValueError(f"{KV_PAIR_SHARD_ENV}: a single {seq_len}-row prefill call reads the cache unsharded")
        # Full-attention long context (incl. KV-shared layers whose kv_cache is
        # the source layer's already-filled pool).
        k_cache, v_cache = kv_cache
        nkv_local = 1 if weights.kv_replicated else config.num_key_value_heads // tp
        q_tiles, q_device = _vision_q_tiles(tt_q, mm_attn_mask) if mm_attn_mask is not None else ([], None)
        tt_sdpa = chunked_prefill_sdpa(
            tt_q,
            k_cache,
            v_cache,
            page_table,
            user_id,
            config.head_dim,
            scale=1.0,
            num_kv_heads=nkv_local,
            mesh_config=mesh_config,
        )
        if q_tiles:
            tt_sdpa = _recompute_vision_rows_paged(
                q_tiles, tt_sdpa, k_cache, v_cache, page_table, user_id, config, nkv_local, q_device
            )
    elif long_seq:
        raise RuntimeError(
            f"Gemma4 long-context prefill (seq_len={seq_len} >= {PREFILL_SDPA_MAX_SEQ}) requires "
            f"chunked SDPA, but no valid path was selected "
            f"(is_sliding={config.is_sliding}, page_table={page_table is not None}, "
            f"kv_cache={kv_cache is not None}, shared_kv={shared_kv is not None}). "
            f"Non-chunked SDPA silently returns garbage above this length."
        )
    else:
        # HiFi4 + FP32 dest-acc SDPA: restore the softmax-reduce precision #47311 removed
        # (it dropped the reduce's forced-FP32 accumulation). fp32_dest_acc is safe on the
        # prefill SDPA op (unlike the decode op, where it halves dest for head_dim=512).
        sdpa_compute_kernel_config = ttnn.init_device_compute_kernel_config(
            tt_q.device().arch(),
            math_fidelity=(
                global_prefill_sdpa_fidelity() if not config.is_sliding else sdpa_math_fidelity(ttnn.MathFidelity.HiFi4)
            ),
            math_approx_mode=False,
            fp32_dest_acc_en=sdpa_fp32_dest_acc_en(True),
            packer_l1_acc=False,
        )
        tt_sdpa = _sdpa_single_chunk(
            tt_q,
            tt_k,
            tt_v,
            config,
            seq_len,
            sliding_window,
            sdpa_compute_kernel_config,
            mm_attn_mask=(
                mm_attn_mask.mask(chunk_offset or 0, seq_len, sliding_window) if mm_attn_mask is not None else None
            ),
        )
    # Persist sliding-window K/V tail after *any* sliding prefill, not only
    # generator-level ``sliding_chunked``. vLLM token-chunked prefill
    # (``enable_chunked_prefill``) often runs the first scheduler chunk through
    # the single-chunk path (no ``chunk_page_table``); without this stash the
    # next call's sliding SDPA has no prior-window K/V — including when the
    # first grant is shorter than ``sliding_window`` (APC remnant / short
    # ``max_num_batched_tokens`` slice). Left-pad short tails to ``hist`` so
    # the continuation concat stays square (#51186). Clone so the tail
    # outlives tt_k/tt_v dealloc (#51041). Width-mismatch rebind keeps the
    # stash alive after traced 4k grants (see ``_DEFAULT_TRACE_PREFILL_SEQ_LENS``).
    if (
        sliding_tail_out is None
        and not traced_short_bucket
        and not skip_sliding_stash
        and config.is_sliding
        and sliding_window is not None
        and tt_k is not None
        and shared_kv is None
    ):
        hist = ((sliding_window + 31) // 32) * 32
        # Short-pad uses ttnn.zeros (host write) — illegal mid-trace-capture.
        # Cold traced single-chunk prepares chunk_start_idx=None; eager APC /
        # token-chunked prefill passes a host int (incl. 0). Device-tensor
        # offsets are traced multi-chunk (chunk sizes ≥ hist; no short-pad).
        allow_short_pad = chunk_start_idx is not None and not isinstance(chunk_start_idx, ttnn.Tensor)
        sliding_tail_out = _clone_sliding_prefill_tail(
            tt_k,
            tt_v,
            hist,
            config.head_dim,
            valid_seq_len=valid_seq_len,
            allow_short_pad=allow_short_pad,
        )
    tt_q.deallocate(True)
    kept_kv = None
    if shared_kv is None and not keep_kv:
        tt_k.deallocate(True)
        tt_v.deallocate(True)
    elif keep_kv:
        kept_kv = (tt_k, tt_v)

    tt_out = concat_heads(tt_sdpa, is_decode_mode=False, memory_config=act_mc)
    # o_proj + allreduce need DRAM activations (CCL / matmul CB pressure).
    if act_mc == ttnn.L1_MEMORY_CONFIG:
        tt_out_l1 = tt_out
        tt_out = ttnn.to_memory_config(tt_out_l1, ttnn.DRAM_MEMORY_CONFIG)
        tt_out_l1.deallocate(True)
    tt_out = apply_output_projection(tt_out, weights, prefill=True)
    tt_out = apply_allreduce(tt_out, mesh_config, ccl_manager, config.hidden_size)

    return tt_out, kept_kv, sliding_tail_out


def prefill_forward(
    hidden_states,
    cos_cache,
    sin_cache,
    weights: AttentionWeights,
    kv_cache,
    config,
    mesh_config,
    mesh_device,
    page_table=None,
    user_id=0,
    ccl_manager=None,
    shared_kv=None,
    keep_kv=False,
    batch_size=1,
    valid_seq_len=None,
    chunk_start_idx=None,
    chunk_page_table=None,
    sliding_tail_in=None,
    sliding_tail_end=None,
    mm_attn_mask=None,
    traced_short_bucket=False,
    continuation=None,
    kv_write_table=None,
):
    """
    Multi-token prefill attention, fully on device.

    Args:
        hidden_states: [1, 1, seq_len, hidden_size] or [B, 1, S, hidden_size] on device
        batch_size: padded batch for batched prefill (1 for single-user / test_full_model)
        chunk_start_idx: absolute start position of this generator-level prefill
            chunk (None/0 for single-chunk prefill). When >0 the K/V of prior
            chunks already sit in the paged cache and cross-chunk attention must
            read them; ``chunk_page_table`` maps the current chunk's tokens to
            their physical blocks for the offset KV fill.
        chunk_page_table: per-user page-table slice for the current chunk's
            blocks (used for the offset ``paged_fill_cache``). None => single chunk.
        sliding_tail_in: previous chunk's last ``sliding_window`` K/V for
            sliding-window layers under generator chunking (None otherwise).
        sliding_tail_end: absolute position one past the last row of
            ``sliding_tail_in`` (None when unknown).

    Returns ``(tt_out, kept_kv, sliding_tail_out)``; the batched path returns
    ``sliding_tail_out=None`` (it does not chunk the sequence).
    """
    if batch_size <= 1:
        return _prefill_forward_single(
            hidden_states,
            cos_cache,
            sin_cache,
            weights,
            kv_cache,
            config,
            mesh_config,
            page_table=page_table,
            user_id=user_id,
            ccl_manager=ccl_manager,
            shared_kv=shared_kv,
            keep_kv=keep_kv,
            valid_seq_len=valid_seq_len,
            chunk_start_idx=chunk_start_idx,
            chunk_page_table=chunk_page_table,
            sliding_tail_in=sliding_tail_in,
            sliding_tail_end=sliding_tail_end,
            mm_attn_mask=mm_attn_mask,
            traced_short_bucket=traced_short_bucket,
            continuation=continuation,
            kv_write_table=kv_write_table,
        )

    if kv_write_table is not None:
        raise ValueError(f"{KV_PAIR_SHARD_ENV}: the batched prefill does not write a pair-sharded global layer")
    tp = mesh_config.tp if mesh_config else 1
    hidden_states = ttnn.reshape(
        hidden_states, [1, 1, hidden_states.shape[-2] * hidden_states.shape[-3] * hidden_states.shape[0], -1]
    )

    seq_len = hidden_states.shape[-2]
    original_seq_len = seq_len

    xqkv = apply_qkv_projection(hidden_states, weights, prefill=True)
    ttnn.deallocate(hidden_states)

    xqkv = ttnn.reshape(xqkv, [batch_size, 1, seq_len // batch_size, -1])
    seq_len_per_user = seq_len // batch_size

    act_mc = prefill_short_lived_memcfg()
    tt_q, tt_k, tt_v = split_qkv_heads_prefill(
        xqkv,
        config,
        weights.is_global,
        tp=tp,
        kv_replicated=weights.kv_replicated,
        memory_config=act_mc,
    )
    ttnn.deallocate(xqkv)

    if _fused_prefill_qkv_ok(tt_q, cos_cache, weights):
        # GEMMA4_QKV_NORM_ROPE_PREFILL=1: the three per-head norms (with their flatten / unflatten reshapes) and
        # the q / k RoPE as one program (custom_ops/qkv_norm_rope_prefill); KV-shared layers norm + rotate q only
        gq = weights.q_norm_tile
        gk = weights.k_norm_tile if weights.k_norm_tile is not None else gq
        own_kv = shared_kv is None
        nq, nk, nv = QkvNormRopePrefill.op(
            tt_q, tt_k if own_kv else None, tt_v if own_kv else None, gq, gk, cos_cache, sin_cache, config.rms_norm_eps
        )
        for t in (tt_q, tt_k, tt_v):
            t.deallocate(True)
        tt_q = nq
        tt_k, tt_v = (nk, nv) if own_kv else shared_kv
    else:
        tt_q = apply_per_head_norm(
            tt_q,
            weights.q_norm_weight,
            config.rms_norm_eps,
            with_scale=True,
            memory_config=act_mc,
            fp32_accumulate=True,
        )

        if shared_kv is not None:
            tt_k.deallocate(True)
            tt_v.deallocate(True)
            tt_k, tt_v = shared_kv
        else:
            # Do not K→V clone (resync): that produced unicode garbage on LB 12B.
            tt_k = apply_per_head_norm(
                tt_k,
                weights.k_norm_weight,
                config.rms_norm_eps,
                with_scale=True,
                memory_config=act_mc,
                fp32_accumulate=True,
            )
            tt_v = apply_per_head_norm(
                tt_v, None, config.rms_norm_eps, with_scale=False, memory_config=act_mc, fp32_accumulate=True
            )

        # RoPE Q (and K, unless KV-shared — then K comes already-RoPE'd from the
        # source layer). A concat(Q,K)->rope->split fusion was evaluated to collapse
        # the two rotary_embedding calls into one, but it adds concat+split device
        # kernels for no throughput benefit (RoPE is ~1% of the step), so Q and K are
        # rotated separately.
        tt_q = apply_rope(tt_q, cos_cache, sin_cache, memory_config=act_mc)
        if shared_kv is None:
            tt_k = apply_rope(tt_k, cos_cache, sin_cache, memory_config=act_mc)

    if kv_cache is not None and shared_kv is None:
        k_cache, v_cache = kv_cache
        if page_table is not None:
            num_local_kv_heads = 1 if weights.kv_replicated else config.num_key_value_heads // tp
            eff_bs = effective_block_size(k_cache, config.head_dim, num_local_kv_heads)
            paged_modulo_kwargs = (
                {"cache_position_modulo": config.cache_position_modulo}
                if config.cache_position_modulo is not None
                else {}
            )
            page_len = page_table.shape[1] * eff_bs
            valid_slots = user_id if isinstance(user_id, (list, tuple)) else list(range(batch_size))
            # Per-slot real lengths (hetero prompts in one pad bucket). Without
            # this, zero-pad rows are written into KV and corrupt decode — B=1
            # already slices via scalar ``valid_seq_len``; batched used to skip it.
            for slot_idx in valid_slots:
                k_user = tt_k[slot_idx : slot_idx + 1, :, :, :]
                v_user = tt_v[slot_idx : slot_idx + 1, :, :, :]
                fill_len = seq_len_per_user
                if isinstance(valid_seq_len, (list, tuple)):
                    if 0 <= int(slot_idx) < len(valid_seq_len) and valid_seq_len[int(slot_idx)] is not None:
                        fill_len = min(fill_len, max(0, int(valid_seq_len[int(slot_idx)])))
                elif valid_seq_len is not None:
                    fill_len = min(fill_len, max(0, int(valid_seq_len)))
                # Bounded ring (cache_position_modulo set): the writer WRAPS rows
                # (row r -> slot r % modulo), so the fill must cover the FULL real
                # length and let the last writer win — that is how the ring ends
                # holding the newest window, exactly like the B=1 bounded path.
                # Capping at page_len (= ring capacity) writes only tokens
                # [0, page_len) and leaves the ring holding the OLDEST window —
                # the root cause of batched-prefill degeneration under bounded
                # sliding (every batched user decodes against its first 1024
                # tokens instead of its last).
                if not paged_modulo_kwargs:
                    fill_len = min(fill_len, page_len)
                # Tile-ceil so the writer sees a legal RM height (match B=1 path).
                # Zero-length slots must skip fill — tile_end==0 used to fall into
                # the else branch and write the full pad into KV.
                tile_end = ((fill_len + TILE_HEIGHT - 1) // TILE_HEIGHT) * TILE_HEIGHT
                if fill_len > 0:
                    tile_end = (
                        min(tile_end, seq_len_per_user)
                        if paged_modulo_kwargs
                        else min(tile_end, seq_len_per_user, page_len)
                    )
                else:
                    tile_end = 0
                if tile_end <= 0:
                    continue
                if tile_end < seq_len_per_user:
                    k_user_sliced = ttnn.slice(
                        k_user,
                        [0, 0, 0, 0],
                        [1, k_user.shape[1], tile_end, k_user.shape[3]],
                    )
                    v_user_sliced = ttnn.slice(
                        v_user,
                        [0, 0, 0, 0],
                        [1, v_user.shape[1], tile_end, v_user.shape[3]],
                    )
                elif paged_modulo_kwargs:
                    # Bounded ring: the writer wraps rows, so it must see the FULL
                    # real length (capping at page_len = ring capacity would fill
                    # the ring with the OLDEST window — tokens [0, page_len) —
                    # value-verified as the exact wrap-regime corruption).
                    k_user_sliced = k_user
                    v_user_sliced = v_user
                else:
                    k_user_sliced = k_user[:, :, :page_len, :] if page_len < seq_len_per_user else k_user
                    v_user_sliced = v_user[:, :, :page_len, :] if page_len < seq_len_per_user else v_user
                # Bounded (cache_position_modulo set): tile-ceil pad rows past the
                # real length WRAP around the ring (row r writes slot r % modulo)
                # and clobber the newest real K/V slots — the mechanism behind
                # batched-prefill degeneration under bounded sliding (fingerprint-
                # proven: block/ring placement is correct; tile-ALIGNED lengths
                # decode clean). Fix the wrap boundary per slot exactly as the B=1
                # bounded path does before its fill.
                _k_merged, _v_merged = k_user_sliced, v_user_sliced
                if paged_modulo_kwargs and fill_len < tile_end:
                    _mod = int(config.cache_position_modulo)
                    _k_merged = _merge_bounded_boundary_fill(k_user_sliced, fill_len, _mod)
                    _v_merged = _merge_bounded_boundary_fill(v_user_sliced, fill_len, _mod)
                if paged_modulo_kwargs:
                    # Bounded: a mid-forward paged_fill_cache with
                    # cache_position_modulo corrupts the live activations on TP —
                    # the exact hazard the B=1 bounded path avoids by DEFERRING
                    # its ring fills to after lm_head (see
                    # flush_deferred_bounded_fills: "must run after lm_head").
                    # Measured here: batched bounded prefill returned garbage
                    # first-token logits for batch rows; with the fills removed
                    # the logits are correct. Defer per-slot fills the same way.
                    # Clone so the stash outlives the forward's activations.
                    _k_stash = ttnn.clone(_k_merged, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    _v_stash = ttnn.clone(_v_merged, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    pending = getattr(config, "_deferred_bounded_fill_batched", None)
                    if pending is None:
                        pending = []
                        config._deferred_bounded_fill_batched = pending
                    pending.append(
                        {
                            "k_cache": k_cache,
                            "v_cache": v_cache,
                            "k_fill": _k_stash,
                            "v_fill": _v_stash,
                            "page_table": page_table,
                            "user_id": slot_idx,
                            "block_size": eff_bs,
                            "paged_modulo_kwargs": paged_modulo_kwargs,
                        }
                    )
                    for _t, _orig in ((_k_merged, k_user_sliced), (_v_merged, v_user_sliced)):
                        if _t is not _orig:
                            _t.deallocate(True)
                    continue
                _paged_fill_cache(
                    k_cache,
                    _k_merged,
                    page_table,
                    batch_idx=slot_idx,
                    block_size=eff_bs,
                    **paged_modulo_kwargs,
                )
                _paged_fill_cache(
                    v_cache,
                    _v_merged,
                    page_table,
                    batch_idx=slot_idx,
                    block_size=eff_bs,
                    **paged_modulo_kwargs,
                )
                for _t, _orig in ((_k_merged, k_user_sliced), (_v_merged, v_user_sliced)):
                    if _t is not _orig:
                        _t.deallocate(True)
        else:
            valid_slots = user_id if isinstance(user_id, (list, tuple)) else list(range(batch_size))
            for slot_idx in valid_slots:
                ttnn.fill_cache(k_cache, tt_k[slot_idx : slot_idx + 1], batch_idx=slot_idx)
                ttnn.fill_cache(v_cache, tt_v[slot_idx : slot_idx + 1], batch_idx=slot_idx)

    sliding_window = config.sliding_window if config.is_sliding else None
    # HiFi4 + FP32 dest-acc SDPA: restore softmax-reduce precision lost after #47311
    # (forced-FP32 reduce accumulation removed).
    sdpa_compute_kernel_config = ttnn.init_device_compute_kernel_config(
        tt_q.device().arch(),
        # global layers take GEMMA4_PREFILL_SDPA_GLOBAL_FIDELITY as the single-user paths do (hifi4 unless set)
        math_fidelity=global_prefill_sdpa_fidelity()
        if not config.is_sliding
        else sdpa_math_fidelity(ttnn.MathFidelity.HiFi4),
        math_approx_mode=False,
        fp32_dest_acc_en=sdpa_fp32_dest_acc_en(True),
        packer_l1_acc=False,
    )
    # Batched path previously omitted program_config → op default q/k=32
    # (#51911, ~3x SDPA slowdown on Gemma4 shapes). Match the single-user path.
    tt_sdpa = ttnn.transformer.scaled_dot_product_attention(
        tt_q,
        tt_k,
        tt_v,
        is_causal=True,
        scale=1.0,
        sliding_window_size=sliding_window,
        program_config=prefill_sdpa_program_config(
            config.head_dim,
            int(tt_q.shape[-2]),
            sliding_window=sliding_window,
            num_heads=int(tt_q.shape[1]),
            device_grid=sdpa_device_grid(tt_q),
        ),
        compute_kernel_config=sdpa_compute_kernel_config,
        precision=sdpa_precision_for(sdpa_compute_kernel_config),
    )
    tt_q.deallocate(True)
    kept_kv = None
    if shared_kv is None and not keep_kv:
        tt_k.deallocate(True)
        tt_v.deallocate(True)
    elif keep_kv:
        kept_kv = (tt_k, tt_v)

    tt_out = concat_heads(tt_sdpa, is_decode_mode=False, memory_config=act_mc)
    if act_mc == ttnn.L1_MEMORY_CONFIG:
        tt_out_l1 = tt_out
        tt_out = ttnn.to_memory_config(tt_out_l1, ttnn.DRAM_MEMORY_CONFIG)
        tt_out_l1.deallocate(True)
    tt_out = apply_output_projection(tt_out, weights, prefill=True)
    tt_out = apply_allreduce(tt_out, mesh_config, ccl_manager, config.hidden_size)

    tt_out = ttnn.reshape(tt_out, [1, 1, original_seq_len, -1])

    return tt_out, kept_kv, None

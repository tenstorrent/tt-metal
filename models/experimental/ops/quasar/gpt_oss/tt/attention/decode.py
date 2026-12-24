# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.common.utility_functions import is_quasar
from models.experimental.ops.quasar.gpt_oss.tt import prefetch
from models.experimental.ops.quasar.gpt_oss.utils.general_utils import get_compute_grid_size

from .config import AttentionConfig, ProgramConfig
from .kv_cache import get_kv_memory_config
from .operations import apply_rope
from .weights import AttentionWeights


def _decode_forward_batch(
    hidden_states,
    rope_mats,
    weights: AttentionWeights,
    kv_cache,
    config: AttentionConfig,
    mesh_config,
    mesh_device,
    program_config: ProgramConfig,
    transformation_mat,
    kv_mem_cfg,
    position_idx,
    page_table,
    ccl_manager,
):
    _, seq_len, batch_size, hidden_size = hidden_states.shape

    # QKV projection. With TP>1 the per-device QKV is small enough to fit in
    # an L1 width-sharded layout that nlp_create_qkv_heads_decode consumes
    # directly. With TP=1 (e.g. single Blackhole card) the per-device QKV is
    # TP× larger and overflows the per-core CB if width-sharded, so we use
    # DRAM interleaved instead. The kernel-side aligned-read fix in
    # nlp_create_qkv_heads_decode (PR #43292) handles the BH NOC alignment
    # constraint for DRAM-interleaved inputs; before that fix this path
    # produced silent corruption (every odd Q/K/V head returned the previous
    # user's row).
    qkv_memory_config = ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG if mesh_config.tp > 1 else ttnn.DRAM_MEMORY_CONFIG
    xqkv_fused = prefetch.experimental_matmul(
        hidden_states, weights.wqkv, dtype=ttnn.bfloat16, memory_config=qkv_memory_config
    )
    ttnn.add(xqkv_fused, weights.wqkv_bias, output_tensor=xqkv_fused)

    # Split into Q, K, V heads
    num_local_heads = mesh_config.shard_size(config.num_heads)
    num_local_kv_heads = mesh_config.shard_size(config.num_kv_heads)
    head_dim = config.head_dim

    tt_q, tt_k, tt_v = ttnn.experimental.nlp_create_qkv_heads_decode(
        xqkv_fused,
        num_heads=num_local_heads,
        num_kv_heads=num_local_kv_heads,
        memory_config=ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG,
    )

    xqkv_fused.deallocate(True)

    # Apply RoPE
    tt_q_orig = tt_q
    tt_k_orig = tt_k
    tt_q = apply_rope(tt_q, rope_mats, transformation_mat, is_decode_mode=True)
    tt_k = apply_rope(tt_k, rope_mats, transformation_mat, is_decode_mode=True)
    tt_q_orig.deallocate(True)
    tt_k_orig.deallocate(True)

    # Update KV cache
    k_cache, v_cache = kv_cache
    tt_k = ttnn.to_memory_config(tt_k, kv_mem_cfg)
    tt_v = ttnn.to_memory_config(tt_v, kv_mem_cfg)

    ttnn.experimental.paged_update_cache(
        k_cache,
        tt_k,
        update_idxs_tensor=position_idx,
        page_table=page_table,
    )
    ttnn.experimental.paged_update_cache(
        v_cache,
        tt_v,
        update_idxs_tensor=position_idx,
        page_table=page_table,
    )

    tt_k.deallocate(True)
    tt_v.deallocate(True)
    grid_size = get_compute_grid_size(mesh_device)
    grid_cores = grid_size.x * grid_size.y
    needs_height_sharded = not (is_quasar() and grid_cores < num_local_heads)

    height_sharded_mem_config = None
    if needs_height_sharded:
        batch_grid = ttnn.num_cores_to_corerangeset(batch_size, grid_size, row_wise=True)
        padded_heads = ((num_local_heads + 31) // 32) * 32
        height_sharded_mem_config = ttnn.create_sharded_memory_config(
            shape=(padded_heads, head_dim),
            core_grid=batch_grid,
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )

    # Scaled dot-product attention
    if page_table is not None:
        tt_sdpa_tensor = ttnn.transformer.paged_scaled_dot_product_attention_decode(
            tt_q,
            k_cache,
            v_cache,
            cur_pos_tensor=position_idx,
            sliding_window_size=config.sliding_window,
            attention_sink=weights.decode_sinks,
            page_table_tensor=page_table,
            scale=config.scaling,
            program_config=program_config.get_decode_sdpa_config(mesh_device),
            compute_kernel_config=program_config.get_compute_kernel_config(),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
    else:
        tt_sdpa_tensor = ttnn.transformer.scaled_dot_product_attention_decode(
            tt_q,
            k_cache,
            v_cache,
            cur_pos_tensor=position_idx,
            sliding_window_size=config.sliding_window,
            attention_sink=weights.decode_sinks,
            scale=config.scaling,
            program_config=program_config.get_decode_sdpa_config(mesh_device),
            compute_kernel_config=program_config.get_compute_kernel_config(),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
    if height_sharded_mem_config is not None:
        tt_sdpa_tensor = ttnn.to_memory_config(tt_sdpa_tensor, height_sharded_mem_config)
    tt_q.deallocate(True)

    # Concat heads and apply output projection
    tt_sdpa_out = ttnn.experimental.nlp_concat_heads_decode(tt_sdpa_tensor, num_heads=num_local_heads)
    tt_sdpa_tensor.deallocate(True)

    o_proj_mem_cfg = (
        ttnn.DRAM_MEMORY_CONFIG if (is_quasar() and batch_size > 1) else ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG
    )
    tt_out = prefetch.experimental_linear(
        tt_sdpa_out, weights.o_proj, dtype=ttnn.bfloat16, memory_config=o_proj_mem_cfg
    )

    tt_sdpa_out.deallocate(True)
    tt_out = ttnn.add(tt_out, weights.o_proj_bias, memory_config=ttnn.L1_MEMORY_CONFIG)
    tt_out = ttnn.typecast(tt_out, ttnn.bfloat8_b)

    # Calculate padded hidden size for tile-aligned CCL operations.
    local_hidden = hidden_size // mesh_config.tp
    padded_local_hidden = ((local_hidden + 31) // 32) * 32
    padded_hidden = padded_local_hidden * mesh_config.tp if mesh_config.tp > 1 else hidden_size

    tt_out = ttnn.reshape(
        tt_out,
        (1, 1, batch_size, padded_hidden),
        (1, 1, 32, padded_hidden),
    )

    # Slice padding AFTER bias: [1,1,B,3072] -> [1,1,B,2880].
    if padded_hidden != hidden_size and mesh_config.tp > 1:
        tt_out = ttnn.slice(
            tt_out,
            starts=[0, 0, 0, 0],
            ends=[1, 1, batch_size, hidden_size],
            steps=[1, 1, 1, 1],
        )
        tt_out = ttnn.to_memory_config(tt_out, ttnn.DRAM_MEMORY_CONFIG)
        tt_out = ttnn.to_memory_config(tt_out, ttnn.L1_MEMORY_CONFIG)

    if mesh_config.tp > 1:
        tt_out = ttnn.all_reduce(
            tt_out,
            num_links=ccl_manager.num_links,
            topology=ttnn.Topology.Ring,
            cluster_axis=mesh_config.tp_axis,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )

    return tt_out


def decode_forward(
    hidden_states,
    rope_mats,
    weights: AttentionWeights,
    kv_cache,
    config: AttentionConfig,
    mesh_config,
    mesh_device,
    program_config: ProgramConfig,
    transformation_mat,
    kv_mem_cfg,
    position_idx,
    page_table,
    ccl_manager,
):
    """
    Decode forward pass - optimized for single token (seq_len=1).

    When ``batch_size`` exceeds the compute grid's core count (e.g. B=4 on a 2x1 test grid or
    Saturn's 1x3 3-core grid), ``nlp_create_qkv_heads_decode`` and ``rotary_embedding_llama``
    require ``batch <= num_cores``; in that case attention micro-batches in chunks of at most
    ``num_cores`` users while MoE experts still process all B users together.
    """
    _, seq_len, batch_size, hidden_size = hidden_states.shape

    if seq_len != 1:
        raise ValueError(f"Decode mode requires seq_len=1, got {seq_len}")

    grid_size = get_compute_grid_size(mesh_device)
    grid_cores = grid_size.x * grid_size.y
    if batch_size <= grid_cores:
        return _decode_forward_batch(
            hidden_states=hidden_states,
            rope_mats=rope_mats,
            weights=weights,
            kv_cache=kv_cache,
            config=config,
            mesh_config=mesh_config,
            mesh_device=mesh_device,
            program_config=program_config,
            transformation_mat=transformation_mat,
            kv_mem_cfg=kv_mem_cfg,
            position_idx=position_idx,
            page_table=page_table,
            ccl_manager=ccl_manager,
        )

    if page_table is None:
        raise NotImplementedError(
            f"Attention decode micro-batching (batch_size={batch_size} > grid_cores={grid_cores}) "
            "requires paged attention (page_table != None)."
        )

    num_local_kv_heads = mesh_config.shard_size(config.num_kv_heads)
    rope_dram = [ttnn.to_memory_config(r, ttnn.DRAM_MEMORY_CONFIG) if r.is_sharded() else r for r in rope_mats]
    trans_dram = (
        ttnn.to_memory_config(transformation_mat, ttnn.DRAM_MEMORY_CONFIG)
        if (transformation_mat is not None and transformation_mat.is_sharded())
        else transformation_mat
    )
    trans_tile = (
        ttnn.slice(trans_dram, (0, 0, 0, 0), (1, 1, ttnn.TILE_SIZE, ttnn.TILE_SIZE))
        if (trans_dram is not None and trans_dram.shape[2] > ttnn.TILE_SIZE)
        else trans_dram
    )
    outs = []
    for start in range(0, batch_size, grid_cores):
        end = min(start + grid_cores, batch_size)
        chunk_b = end - start
        chunk_grid = ttnn.num_cores_to_corerangeset(chunk_b, grid_size, row_wise=True)
        rope_sharded_cfg = ttnn.create_sharded_memory_config(
            shape=(ttnn.TILE_SIZE, config.head_dim),
            core_grid=chunk_grid,
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
        hs_chunk = ttnn.slice(hidden_states, (0, 0, start, 0), (1, 1, end, hidden_size))
        rope_slices = [
            ttnn.slice(rope_dram[0], (0, start, 0, 0), (1, end, rope_dram[0].shape[2], rope_dram[0].shape[3])),
            ttnn.slice(rope_dram[1], (0, start, 0, 0), (1, end, rope_dram[1].shape[2], rope_dram[1].shape[3])),
        ]
        rope_chunk = [ttnn.interleaved_to_sharded(r, rope_sharded_cfg) for r in rope_slices]
        for r in rope_slices:
            r.deallocate(True)

        if trans_tile is not None:
            trans_sharded_cfg = ttnn.create_sharded_memory_config(
                shape=(ttnn.TILE_SIZE, ttnn.TILE_SIZE),
                core_grid=chunk_grid,
                strategy=ttnn.ShardStrategy.HEIGHT,
                orientation=ttnn.ShardOrientation.ROW_MAJOR,
                use_height_and_width_as_shard_shape=True,
            )
            trans_chunk = ttnn.repeat(trans_tile, (1, 1, chunk_b, 1)) if chunk_b > 1 else trans_tile
            trans_chunk_sharded = ttnn.interleaved_to_sharded(trans_chunk, trans_sharded_cfg)
            if chunk_b > 1:
                trans_chunk.deallocate(True)
        else:
            trans_chunk_sharded = None

        if len(position_idx.shape) == 1:
            pos_chunk = ttnn.slice(position_idx, (start,), (end,))
        else:
            starts = (0,) * (len(position_idx.shape) - 1) + (start,)
            ends = tuple(position_idx.shape[:-1]) + (end,)
            pos_chunk = ttnn.slice(position_idx, starts, ends)
        pt_chunk = ttnn.slice(page_table, (start, 0), (end, page_table.shape[1])) if page_table is not None else None
        chunk_kv_cfg = get_kv_memory_config(mesh_device, chunk_b, num_local_kv_heads, config.head_dim)
        out_chunk = _decode_forward_batch(
            hidden_states=hs_chunk,
            rope_mats=rope_chunk,
            weights=weights,
            kv_cache=kv_cache,
            config=config,
            mesh_config=mesh_config,
            mesh_device=mesh_device,
            program_config=program_config,
            transformation_mat=trans_chunk_sharded,
            kv_mem_cfg=chunk_kv_cfg,
            position_idx=pos_chunk,
            page_table=pt_chunk,
            ccl_manager=ccl_manager,
        )
        outs.append(out_chunk)
        hs_chunk.deallocate(True)
        for r in rope_chunk:
            r.deallocate(True)
        if trans_chunk_sharded is not None:
            trans_chunk_sharded.deallocate(True)
        pos_chunk.deallocate(True)
        if pt_chunk is not None:
            pt_chunk.deallocate(True)

    for r_d, r_orig in zip(rope_dram, rope_mats):
        if r_d is not r_orig:
            r_d.deallocate(True)
    if trans_tile is not None and trans_tile is not trans_dram:
        trans_tile.deallocate(True)
    if trans_dram is not None and trans_dram is not transformation_mat:
        trans_dram.deallocate(True)

    tt_out = ttnn.concat(outs, dim=2)
    for o in outs:
        o.deallocate(True)
    return tt_out

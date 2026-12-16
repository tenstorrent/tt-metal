# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import os

from loguru import logger

import ttnn

from ..batched_prefill import fill_batch_idx
from ..sdpa import chunked_scaled_dot_product_attention
from .config import PREFILL_PROJ_BF16_COMPUTE, AttentionConfig, ProgramConfig
from .operations import (
    apply_allgather_and_slice,
    apply_allreduce,
    apply_output_projection,
    apply_output_projection_allreduce_prefill,
    apply_output_projection_fused_rs,
    apply_qkv_projection,
    apply_rope,
    is_shape_fused_mm_rs_supported,
    split_qkv_heads_prefill,
)
from .weights import AttentionWeights, has_unpadded_o_proj

# (seq_len, sliding window, prefill_l1_end, tuned q / k chunks) -> index of the prefill SDPA candidate that builds
_SDPA_FIT = {}
OPTIME = os.environ.get("DFLASH_PF_OPTIME", "0") == "1"  # (diagnosis) device time of the resumed SDPA, synced
OPT_ACC = {}
FRESH_OT = int(
    os.environ.get("DFLASH_PF_OPTIME_FRESH", "0")
)  # (diagnosis) per-part timing of fresh prompts of at least this many rows (untraced)
FRESH_ON = False
# (DFLASH_PF_NOPAD) a fresh batch-1 prompt padded to a bucket: rows at or past NOPAD_REAL (an upper bound on the real
# length, set per call by model.ttnn_prefill_forward) never feed a real row under causal attention. The fresh SDPA then
# runs on the first NOPAD_GRID-aligned rows only (same chunk config, so every real row is computed the same way) and the
# routed MoE skips the rows past them; the skipped rows' outputs are zeros (finite, never read by a real row).
NOPAD = os.environ.get("DFLASH_PF_NOPAD", "0") == "1"
NOPAD_GRID = int(os.environ.get("DFLASH_PF_NOPAD_GRID", "4096"))
NOPAD_REAL = None


def nopad_rows(seq_len, multiple=1):
    """Rows to compute for a seq_len-row fresh prefill (seq_len when NOPAD is off or it saves nothing): NOPAD_REAL
    rounded up to a multiple of NOPAD_GRID and of `multiple`."""
    if NOPAD_REAL is None:
        return seq_len
    import math as _m

    g = NOPAD_GRID * multiple // _m.gcd(NOPAD_GRID, multiple)
    r = -(-int(NOPAD_REAL) // g) * g
    return r if r < seq_len else seq_len


_RFID = os.environ.get("DFLASH_RESUME_SDPA_FID")  # a resumed prompt's full-attention SDPA math fidelity (e.g. LoFi)


def prefill_sequence_parallel_supported(mesh_config, weights: AttentionWeights, x) -> bool:
    """Whether the prefill attention of x ([1, 1, S, *]) can end in a reduce-scatter over the sequence: TP > 1 on the
    unpadded o_proj + all_reduce path (Blackhole; not the fused matmul + reduce-scatter op) and S % (32 * TP) == 0,
    the condition under which ttnn.all_reduce itself scatters the rows."""
    tp = mesh_config.tp
    return (
        tp > 1
        and has_unpadded_o_proj(weights)
        and not is_shape_fused_mm_rs_supported(x)
        and x.padded_shape[-2] % (ttnn.TILE_SIZE * tp) == 0
    )


# (chunk page table, cached length S) while a resumed prompt's prefill runs (model.py ttnn_prefill_forward), else None
CHUNK = None
SWR = None  # (dflash/vllm_batched.py _SlidingRings: the sliding-window layers' page tables)
PCD = {}  # (diagnostic: program cache growth per op in the resumed path)


def prefill_forward(
    hidden_states,
    rope_mats,
    weights: AttentionWeights,
    kv_cache,
    config: AttentionConfig,
    mesh_config,
    mesh_device,
    program_config: ProgramConfig,
    transformation_mat,
    position_idx,
    page_table,
    ccl_manager,
    user_id=0,
    batch_size=1,
    sequence_parallel=False,
    fused_decode=False,
):
    """
    Prefill forward pass - optimized for sequence processing (seq_len>1).

    sequence_parallel: return the o_proj partial sums reduce-scattered over the sequence (each device its S / TP
    rows) instead of all-reduced; needs the unpadded o_proj + all_reduce path (prefill_sequence_parallel_supported).

    Args:
        hidden_states: Input tensor [batch, seq_len, hidden_size]
        rope_mats: Tuple of (cos, sin) matrices for RoPE
        weights: Attention weights
        kv_cache: KV cache [k_cache, v_cache]
        config: Attention configuration
        mesh_config: Mesh parallelization config
        mesh_device: TTNN mesh device
        program_config: Model-specific program configs
        transformation_mat: Transformation matrix for RoPE
        position_idx: Position indices (unused in prefill)
        page_table: Page table for paged attention (optional)
        ccl_manager: Communication manager
        fused_decode: the model runs the fused decode path (gpt-oss-20b on QuietBox 2): the output all-reduce is
            ttnn.all_reduce (apply_allreduce use_all_reduce)

    Returns:
        Attention output [batch, seq_len, hidden_size]
    """
    activation_dtype = ttnn.bfloat16
    total_seq_len = hidden_states.shape[-2]
    hidden_size = hidden_states.shape[-1]
    seq_len = total_seq_len // batch_size  # Per-user sequence length
    # On the unpadded o_proj + all_reduce path (Blackhole, weights.o_proj_prefill) the o_proj output / all-reduce
    # payload is bf8 at every length (was bf16 up to 32K): the all-reduce moves half the bytes (measured [S, 2880]
    # 1.36 -> 0.94 ms at S = 8192). Up to 32K the decoder layer adds it to the residual into a bf16 output
    # (DecoderLayer.__call__); a bf8 post-attention residual fails the v4 per-prompt guard. Other paths keep bf16 up to
    # 32K. Both 32K gates use the per-user length seq_len (DecoderLayer.__call__ also divides by batch_size), not the
    # total token count.
    if seq_len > 32 * 1024 or has_unpadded_o_proj(weights):
        activation_dtype = ttnn.bfloat8_b
    else:
        activation_dtype = ttnn.bfloat16

    # Validate prefill mode
    if seq_len <= 1:
        raise ValueError(f"Prefill mode requires seq_len>1, got {seq_len}. Use decode mode for single tokens.")

    # QKV projection (batch-1 fused model: on the decode stream itself, apply_qkv_projection)
    qkv_program_config = (
        None
        if weights.qkv_prefill_op is not None
        else program_config.get_prefill_proj_config(mesh_device, "qkv", hidden_states, weights.wqkv, mesh_config.tp)
    )
    xqkv_fused = apply_qkv_projection(
        hidden_states,
        weights,
        qkv_program_config,
        # a bf16 input keeps ttnn's no-config fidelity (HiFi2) under the 2D config (PREFILL_PROJ_BF16_COMPUTE)
        PREFILL_PROJ_BF16_COMPUTE if qkv_program_config is not None and hidden_states.dtype == ttnn.bfloat16 else None,
    )
    hidden_states.deallocate(True)  # Free input activations after projection

    # Reshape for batch: [1, 1, B*S, QKV] -> [B, 1, S, QKV]
    if batch_size > 1:
        xqkv_fused = ttnn.reshape(xqkv_fused, [batch_size, 1, seq_len, -1])

    # Split into Q, K, V heads
    num_local_heads = mesh_config.shard_size(config.num_heads)
    num_local_kv_heads = mesh_config.shard_size(config.num_kv_heads)

    tt_q, tt_k, tt_v = split_qkv_heads_prefill(xqkv_fused, num_local_heads, num_local_kv_heads)
    xqkv_fused.deallocate(True)

    # Apply RoPE (use per-user seq_len positions; Model.prepare_inputs_prefill already slices them to seq_len)
    if batch_size > 1 and rope_mats[0].shape[-2] != seq_len:
        rope_mats_sliced = [rope_mats[0][:, :, :seq_len, :], rope_mats[1][:, :, :seq_len, :]]
    else:
        rope_mats_sliced = rope_mats
    tt_q_orig = tt_q
    tt_k_orig = tt_k
    tt_q = apply_rope(tt_q, rope_mats_sliced, transformation_mat, is_decode_mode=False)
    tt_k = apply_rope(tt_k, rope_mats_sliced, transformation_mat, is_decode_mode=False)
    tt_q_orig.deallocate(True)
    tt_k_orig.deallocate(True)

    # Fill KV cache
    k_cache, v_cache = kv_cache
    tt_k_pre_cast = tt_k
    tt_v_pre_cast = tt_v
    tt_k = ttnn.typecast(tt_k, k_cache.dtype)
    tt_v = ttnn.typecast(tt_v, v_cache.dtype)
    tt_k_pre_cast.deallocate(True)
    tt_v_pre_cast.deallocate(True)

    # sliding-window rings (dflash/vllm_batched.py DFLASH_SWR): this layer's KV is a small ring / snapshot pool, not
    # the full-length cache: its own page tables (or all-zero tables outside a request: warmups)
    chunk, swr_fill2, swr_fill3 = CHUNK, None, None
    if SWR is not None and config.sliding_window:
        tabs = SWR.prefill_tables(mesh_device, CHUNK, seq_len, batch_size, page_table)
        page_table = tabs["pt"]
        if tabs.get("user0"):
            user_id = 0
        if CHUNK is not None:
            chunk = (tabs["fill1"], CHUNK[1], CHUNK[2], tabs["sdpa"])
        swr_fill2 = tabs.get("fill2")
        swr_fill3 = tabs.get("fill3")
    if chunk is not None:
        # resumed prompt: these rows are positions S .. (the chunk's own blocks: chunk_page_table)
        _n0 = mesh_device.num_program_cache_entries()
        ttnn.experimental.paged_fill_cache(k_cache, tt_k, chunk[0], batch_idx=0)
        ttnn.experimental.paged_fill_cache(v_cache, tt_v, chunk[0], batch_idx=0)
        PCD["fill"] = PCD.get("fill", 0) + mesh_device.num_program_cache_entries() - _n0
    elif page_table is not None:
        block_size = k_cache.shape[2]
        page_len = page_table.shape[-1] * block_size
        if batch_size > 1:
            # One batched paged fill: input batch b ([B, kv_heads, S, head_dim]) goes through page-table row b
            # (batch_idx_tensor 0..B-1); rows of padded users hold -1 and write nothing.
            assert page_table.shape[0] == batch_size, f"page table rows {page_table.shape[0]} != batch {batch_size}"
            batch_idx = fill_batch_idx(ccl_manager, batch_size)
            tt_k_fill = tt_k[:, :, :page_len, :] if page_len < tt_k.shape[2] else tt_k
            tt_v_fill = tt_v[:, :, :page_len, :] if page_len < tt_v.shape[2] else tt_v
            ttnn.experimental.paged_fill_cache(k_cache, tt_k_fill, page_table, batch_idx_tensor=batch_idx)
            ttnn.experimental.paged_fill_cache(v_cache, tt_v_fill, page_table, batch_idx_tensor=batch_idx)
            if tt_k_fill is not tt_k:
                tt_k_fill.deallocate(True)
                tt_v_fill.deallocate(True)
        else:
            tt_k_sliced = tt_k[:, :, :page_len, :] if page_len < tt_k.shape[2] else tt_k
            tt_v_sliced = tt_v[:, :, :page_len, :] if page_len < tt_v.shape[2] else tt_v
            ttnn.experimental.paged_fill_cache(k_cache, tt_k_sliced, page_table, batch_idx=user_id)
            ttnn.experimental.paged_fill_cache(v_cache, tt_v_sliced, page_table, batch_idx=user_id)
            if page_len < tt_k.shape[2]:
                tt_k_sliced.deallocate(True)
            if page_len < tt_v.shape[2]:
                tt_v_sliced.deallocate(True)

    else:
        # Non-paged attention
        if batch_size > 1:
            for b in range(batch_size):
                k_b = ttnn.slice(tt_k, (b, 0, 0, 0), (b + 1, tt_k.shape[1], tt_k.shape[2], tt_k.shape[3]))
                v_b = ttnn.slice(tt_v, (b, 0, 0, 0), (b + 1, tt_v.shape[1], tt_v.shape[2], tt_v.shape[3]))
                ttnn.fill_cache(k_cache, k_b, batch_idx=b)
                ttnn.fill_cache(v_cache, v_b, batch_idx=b)
                k_b.deallocate(True)
                v_b.deallocate(True)
        else:
            ttnn.fill_cache(k_cache, tt_k, batch_idx=user_id)
            ttnn.fill_cache(v_cache, tt_v, batch_idx=user_id)

    # Scaled dot-product attention. With L1 held resident (prefill_l1_floor), the tuned chunks' circular
    # buffers may not fit below it: the first candidate config that builds is used (remembered per shape and L1 end).
    candidates = program_config.prefill_sdpa_config_candidates(mesh_device, seq_len, config.sliding_window)
    _rs = os.environ.get(
        "DFLASH_RESUME_SDPA"
    )  # "q,k": the resumed prefill's full-attention SDPA chunks (long cached prefix)
    if chunk is not None and _rs and not config.sliding_window:
        q_, k_ = (int(x) for x in _rs.split(","))
        candidates = [
            ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=mesh_device.compute_with_storage_grid_size(),
                exp_approx_mode=False,
                q_chunk_size=q_,
                k_chunk_size=k_,
            )
        ] + candidates
    _rm = os.environ.get(
        "DFLASH_RESUME_MIN_CHUNK"
    )  # "q,k": a resumed suffix below 2048 rows (the regimes give 32 x 32)
    if chunk is not None and _rm and seq_len < 2048:
        q_, k_ = (int(x) for x in _rm.split(","))
        candidates = [
            ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=mesh_device.compute_with_storage_grid_size(),
                exp_approx_mode=False,
                q_chunk_size=q_,
                k_chunk_size=k_,
            )
        ] + candidates
    _rmap = os.environ.get("DFLASH_RESUME_SDPA_MAP")  # "S1:q,k[,s];S2:q,k[,s]": the first entry with seq_len <= S wins
    if chunk is not None and _rmap and not config.sliding_window:
        for ent_ in _rmap.replace("/", ";").split(";"):
            b_, qk_ = ent_.split(":")
            if seq_len <= int(b_):
                # (s: K split, SDPAProgramConfig.k_splits: s adjacent cores share each (head, Q chunk), each over 1/s of
                # the cached prefix, so a short suffix over a long prefix fills the grid without re-reading the prefix)
                v_ = [int(x) for x in qk_.split(",")]
                candidates = [
                    ttnn.SDPAProgramConfig(
                        compute_with_storage_grid_size=mesh_device.compute_with_storage_grid_size(),
                        exp_approx_mode=False,
                        q_chunk_size=v_[0],
                        k_chunk_size=v_[1],
                        k_splits=v_[2] if len(v_) > 2 else 1,
                    )
                ] + candidates
                break
    _fs = os.environ.get("DFLASH_FRESH_SDPA_MAP")  # "S1:q,k[,a];S2:q,k[,a]": a fresh prompt's full-attention chunks
    _ff = os.environ.get("DFLASH_FRESH_SDPA_FILE")  # (diagnosis) the same, read from this file on every call
    if _ff and os.path.exists(_ff):
        _fs = open(_ff).read().strip() or _fs
    _ffid = None  # (a fresh prompt's full-attention SDPA math fidelity: the map entry's 4th field, e.g. LoFi)
    if chunk is None and _fs and not config.sliding_window:
        for ent_ in _fs.replace("/", ";").split(";"):
            b_, qk_ = ent_.split(":")
            if seq_len <= int(b_):
                f_ = qk_.split(",")
                _ffid = f_[3] if len(f_) > 3 else None
                v_ = [int(x) for x in f_[:3]]
                if v_[0] == 0:  # (q 0: the tuned chunks, only the fidelity)
                    break
                candidates = [
                    ttnn.SDPAProgramConfig(
                        compute_with_storage_grid_size=mesh_device.compute_with_storage_grid_size(),
                        exp_approx_mode=len(v_) > 2 and bool(v_[2]),
                        q_chunk_size=v_[0],
                        k_chunk_size=v_[1],
                    )
                ] + candidates
                break
    if chunk is not None and not config.sliding_window and os.environ.get("DFLASH_RESUME_QODD", "0") == "1":
        # (the chunked SDPA hands out q chunks in pairs when their count is even (sdpa_program_factory.cpp
        # global_q_pair_distribute): with every chunk over the same long cached prefix that only halves the cores in
        # use, e.g. 2048 rows x q256 = 8 chunks -> 64 pairs, 2x the time of 7 chunks. An odd count of at most
        # cores / heads chunks, q a multiple of 32; the k chunk (the accumulation order) is unchanged)
        g_ = mesh_device.compute_with_storage_grid_size()
        C_, H_ = g_.x * g_.y, max(1, tt_q.shape[1])
        q0_, k0_ = candidates[0].q_chunk_size, candidates[0].k_chunk_size

        def _cost(q):  # (rows the busiest core runs: chunks per core x q; pairs when the chunk count is even)
            n = -(-seq_len // q)
            per = 2 * -(-(n * H_ // 2) // C_) if n % 2 == 0 else -(-(n * H_) // C_)
            return per * q

        best_ = min(range(256, 513, 32), key=lambda q: (_cost(q), q))
        if _cost(best_) < _cost(q0_):
            candidates = [
                ttnn.SDPAProgramConfig(
                    compute_with_storage_grid_size=g_, exp_approx_mode=False, q_chunk_size=best_, k_chunk_size=k0_
                )
            ] + candidates
    c0 = candidates[0]
    l1_floor = program_config.prefill_l1_floor(mesh_device)
    fit_key = (seq_len, config.sliding_window, l1_floor, c0.q_chunk_size, c0.k_chunk_size, c0.exp_approx_mode)
    fits = _SDPA_FIT
    i = fits.get(fit_key, 0)
    while chunk is not None:
        # resumed prompt: causal attention over the cached prefix + these rows, read from the paged cache
        _n0 = mesh_device.num_program_cache_entries()
        try:
            if OPTIME:
                import time as _t

                ttnn.synchronize_device(mesh_device)
                _t0 = _t.perf_counter()
            # (a K split, DFLASH_RESUME_SDPA_MAP s > 1: the model-local op in tt/sdpa; otherwise ttnn)
            heads = chunked_scaled_dot_product_attention(
                tt_q,
                k_cache,
                v_cache,
                page_table if chunk[3] is None else chunk[3],
                chunk_start_idx_tensor=chunk[2],
                program_config=candidates[i],
                compute_kernel_config=(
                    program_config.get_compute_kernel_config(_RFID)
                    if _RFID and not config.sliding_window
                    else program_config.get_prefill_sdpa_compute_kernel_config(mesh_device)
                ),
                sliding_window_size=config.sliding_window,
                attention_sink=weights.sinks,
            )
            if OPTIME:
                ttnn.synchronize_device(mesh_device)
                _k = f"sdpa{config.sliding_window}"
                OPT_ACC[_k] = OPT_ACC.get(_k, 0.0) + (_t.perf_counter() - _t0) * 1e3
            _n1 = mesh_device.num_program_cache_entries()
            PCD[f"sdpa{config.sliding_window}"] = PCD.get(f"sdpa{config.sliding_window}", 0) + _n1 - _n0
            tt_sdpa_out = ttnn.experimental.nlp_concat_heads(heads)
            PCD["concat"] = PCD.get("concat", 0) + mesh_device.num_program_cache_entries() - _n1
            heads.deallocate(True)
            break
        except RuntimeError as e:
            if ("clash with L1 buffers" not in str(e) and "beyond max L1 size" not in str(e)) or i + 1 >= len(
                candidates
            ):
                raise
            i += 1
    _np_q = _np_k = _np_v = None
    _np_rows = seq_len
    while chunk is None:
        if NOPAD_REAL is not None and _np_q is None:
            _np_rows = nopad_rows(seq_len, max(candidates[i].q_chunk_size, candidates[i].k_chunk_size))
            if _np_rows < seq_len:
                _np_q, _np_k, _np_v = (
                    ttnn.slice(t_, (0, 0, 0, 0), (t_.shape[0], t_.shape[1], _np_rows, t_.shape[3]))
                    for t_ in (tt_q, tt_k, tt_v)
                )
        try:
            tt_sdpa_out = ttnn.transformer.scaled_dot_product_attention(
                tt_q if _np_q is None else _np_q,
                tt_k if _np_k is None else _np_k,
                tt_v if _np_v is None else _np_v,
                is_causal=True,
                sliding_window_size=config.sliding_window,
                program_config=candidates[i],
                compute_kernel_config=(
                    program_config.get_compute_kernel_config(_ffid)
                    if _ffid
                    else program_config.get_prefill_sdpa_compute_kernel_config(mesh_device)
                ),
                attention_sink=weights.sinks,
                # Heads written side by side, [B, 1, S, nh * dh]: what nlp_concat_heads makes of the default layout,
                # without that op (measured 8K 182.6 -> 179.7 ms TTFT, bit-identical).
                output_concat_heads=True,
            )
            break
        except RuntimeError as e:  # (raised when the program is built, before anything is enqueued)
            if "clash with L1 buffers" not in str(e) or i + 1 >= len(candidates):
                raise
            i += 1
            if _np_q is not None:  # (the next candidate's chunks may round to another row count)
                for t_ in (_np_q, _np_k, _np_v):
                    t_.deallocate(True)
                _np_q = _np_k = _np_v = None
    if _np_q is not None:
        for t_ in (_np_q, _np_k, _np_v):
            t_.deallocate(True)
        # rows past _np_rows: zeros (o_proj gives them its bias; no real row reads them)
        _np_pad = ttnn.zeros(
            [tt_sdpa_out.shape[0], tt_sdpa_out.shape[1], seq_len - _np_rows, tt_sdpa_out.shape[3]],
            dtype=tt_sdpa_out.dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=tt_sdpa_out.memory_config(),
        )
        _np_full = ttnn.concat([tt_sdpa_out, _np_pad], dim=2)
        tt_sdpa_out.deallocate(True)
        _np_pad.deallocate(True)
        tt_sdpa_out = _np_full
        PCD["nopad_sdpa"] = PCD.get("nopad_sdpa", 0) + 1
    if FRESH_ON and _ff:
        logger.info(
            f"DFLASH_FSDPA {seq_len} used q {candidates[i].q_chunk_size} k {candidates[i].k_chunk_size} approx {candidates[i].exp_approx_mode} (candidate {i})"
        )
    if swr_fill2 is not None:  # (sliding-window rings: the chunk's last blocks into the request's ring, snapshots)
        ttnn.experimental.paged_fill_cache(k_cache, tt_k, swr_fill2, batch_idx=0)
        ttnn.experimental.paged_fill_cache(v_cache, tt_v, swr_fill2, batch_idx=0)
    if swr_fill3 is not None:  # (snapshots of blocks that went to the ring: other blocks to the null block 0)
        ttnn.experimental.paged_fill_cache(k_cache, tt_k, swr_fill3, batch_idx=0)
        ttnn.experimental.paged_fill_cache(v_cache, tt_v, swr_fill3, batch_idx=0)
    if fits.get(fit_key) != i:
        fits[fit_key] = i
        if i:
            logger.info(
                f"prefill SDPA at {seq_len} tokens (window {config.sliding_window}): q / k chunks "
                f"{candidates[i].q_chunk_size} / {candidates[i].k_chunk_size} fit below the resident L1"
            )
    tt_q.deallocate(True)
    tt_k.deallocate(True)
    tt_v.deallocate(True)

    # Every o_proj path casts its input to bf8 first; casting here instead is the same per-tile cast.
    tt_sdpa_out_bf8 = ttnn.typecast(tt_sdpa_out, ttnn.bfloat8_b)
    tt_sdpa_out.deallocate(True)
    tt_sdpa_out = tt_sdpa_out_bf8

    # Flatten back for output projection: [B, 1, S, H] -> [1, 1, B*S, H]
    if batch_size > 1:
        tt_sdpa_out = ttnn.reshape(tt_sdpa_out, [1, 1, total_seq_len, -1])

    # Output projection + tensor-parallel allreduce.
    # When TP > 1 we use the fused matmul + reduce-scatter op; the trailing
    # all-gather + padding slice stay as separate ops. See
    # apply_output_projection_fused_rs for the per-shape tuned configs.
    if sequence_parallel:
        assert prefill_sequence_parallel_supported(
            mesh_config, weights, tt_sdpa_out
        ), "sequence-parallel prefill needs the unpadded o_proj + all_reduce path"
    if mesh_config.tp > 1 and is_shape_fused_mm_rs_supported(tt_sdpa_out):
        rs_out = apply_output_projection_fused_rs(tt_sdpa_out, weights, mesh_config, ccl_manager)
        tt_sdpa_out.deallocate(True)
        tt_out_result = apply_allgather_and_slice(rs_out, mesh_config, ccl_manager, hidden_size)
    elif mesh_config.tp > 1 and has_unpadded_o_proj(weights):
        tt_out_result = apply_output_projection_allreduce_prefill(
            tt_sdpa_out,
            weights,
            activation_dtype,
            mesh_config,
            ccl_manager,
            # apply_output_projection casts its input to bf8 before the matmul (batch-1 fused model: the matmul reads
            # the decode stream itself, no program config).
            None
            if weights.o_proj_prefill_op is not None
            else program_config.get_prefill_proj_config(
                mesh_device, "o", tt_sdpa_out, weights.o_proj_prefill, mesh_config.tp, in0_dtype=ttnn.bfloat8_b
            ),
            scatter=sequence_parallel,
            batch_size=batch_size,
        )
        tt_sdpa_out.deallocate(True)
    else:
        tt_out = apply_output_projection(
            tt_sdpa_out,
            weights,
            activation_dtype,
            program_config=program_config.get_prefill_proj_config(
                mesh_device, "o", tt_sdpa_out, weights.o_proj, mesh_config.tp, in0_dtype=ttnn.bfloat8_b
            ),
        )
        tt_sdpa_out.deallocate(True)
        tt_out_result = apply_allreduce(tt_out, mesh_config, ccl_manager, hidden_size, use_all_reduce=fused_decode)
    return tt_out_result

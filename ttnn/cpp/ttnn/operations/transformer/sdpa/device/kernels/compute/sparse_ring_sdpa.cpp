// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#define REDUCE_OP (PoolType::MAX)
#define REDUCE_DIM (ReduceDim::REDUCE_ROW)

// The LLK Src zero-flag DEFAULT configurator is reached from many reconfig sites: outlined to fit the kernel config
// buffer.
#define LLK_ZEROFLAG_OUTLINE 1

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/tile_constants.h"
#include "compute_common.hpp"
#include "sparse_ring_streaming.hpp"
#include "cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/fused_op_indexer.hpp"

// Sparse ring attention compute: every core keeps the Q chunks of its current pass and their flash state in L1, and
// applies each K/V piece the reader streams to every resident chunk that keeps a block of it (sdpa_ring_resident,
// once per ring iteration). The core's chunks are split evenly into num_q_passes passes; each pass runs the ring
// order from the start.
void kernel_main() {
    // Positional compile-time args (shared layout with the reader and writer; unused slots are not read).
    constexpr uint32_t NH = get_compile_time_arg_val(0);
    constexpr uint32_t DHt = get_compile_time_arg_val(1);
    constexpr uint32_t vDHt = get_compile_time_arg_val(2);
    constexpr uint32_t Sq_chunk_t = get_compile_time_arg_val(3);
    // K chunk ceiling in tiles (the K/V CB entry); Sk_chunk_t below is the call's chunk in tiles.
    constexpr uint32_t Sk_max_t = get_compile_time_arg_val(4);
    // Mask block size in tiles; the Q block is the q chunk (one mask row each).
    constexpr uint32_t block_tiles = get_named_compile_time_arg_val("block_tiles");
    static_assert(Sq_chunk_t == block_tiles, "one Q block (q chunk) per mask row");
    static_assert(Sk_max_t % block_tiles == 0, "a K/V piece holds whole blocks");
    constexpr uint32_t q_local_padded_Nt = get_compile_time_arg_val(5);
    constexpr uint32_t kv_local_padded_Nt_ct = get_compile_time_arg_val(6);
    constexpr uint32_t logical_n_compile = get_compile_time_arg_val(7);
    constexpr uint32_t num_local_k_chunks_ct = get_compile_time_arg_val(12);
    constexpr uint32_t num_q_chunks_ct = get_compile_time_arg_val(14);
    constexpr uint32_t ring_size = get_compile_time_arg_val(15);
    constexpr uint32_t qk_subblock_w = get_compile_time_arg_val(17);
    constexpr uint32_t scale_fp32 = get_compile_time_arg_val(26);
    constexpr bool use_streaming_compute = get_compile_time_arg_val(27) == 1;
#if defined(SPARSE_LOGICAL_N_TENSOR)
    constexpr bool kLogicalNTensor = true;
    constexpr uint32_t kLengthWordsOffset = SPARSE_LOGICAL_N_TENSOR;
#else
    constexpr bool kLogicalNTensor = false;
    constexpr uint32_t global_n_partial_col = get_compile_time_arg_val(28);
#endif
    constexpr uint32_t chunk_size_t = get_compile_time_arg_val(34);
    // One KV region per ring rank (no split KV).
    constexpr uint32_t kv_region_Nt = q_local_padded_Nt;
    static_assert(kv_region_Nt * ring_size == chunk_size_t, "chunk_size_t must span one KV region per ring rank");
    static_assert(use_streaming_compute, "the resident step runs on the streaming compute path (fp32_dest_acc_en off)");
    // dynamic_local_n: the row-derived compile-time slots hold the gathered capacity's values; the call's per-device
    // tiles, the busiest core's Q block count and whether load balancing runs for the call are the common args at
    // dynamic_args (Q and K/V share the rows).
    constexpr bool dynamic_local_n = get_named_compile_time_arg_val("dynamic_local_n") == 1;
    constexpr uint32_t dynamic_args = get_named_compile_time_arg_val("dynamic_args");
    // The call's K chunk: Sk_max_t, or derived from the call's rows (derived_k_chunk), as the reader derives it.
    constexpr bool derived_k_chunk = get_named_compile_time_arg_val("derived_k_chunk") == 1;
    uint32_t kv_local_padded_Nt = kv_local_padded_Nt_ct;
    uint32_t Sk_chunk_t =
        sparse_ring_k_chunk::call_k_chunk_tiles<derived_k_chunk, Sk_max_t, block_tiles>(kv_local_padded_Nt_ct);
    uint32_t num_local_k_chunks = num_local_k_chunks_ct;
    uint32_t num_q_chunks = num_q_chunks_ct;
    if constexpr (dynamic_local_n) {
        kv_local_padded_Nt = get_common_arg_val<uint32_t>(dynamic_args);
        Sk_chunk_t =
            sparse_ring_k_chunk::call_k_chunk_tiles<derived_k_chunk, Sk_max_t, block_tiles>(kv_local_padded_Nt);
        num_local_k_chunks = (kv_local_padded_Nt + Sk_chunk_t - 1) / Sk_chunk_t;
        num_q_chunks = (kv_local_padded_Nt + Sq_chunk_t - 1) / Sq_chunk_t;
    }

    // Padding of the last K chunk of a shard (local padded tail) and of the shard holding logical_n. Under
    // dynamic_local_n the tail is masked whenever the call's rows leave one.
    constexpr bool local_n_has_padding = dynamic_local_n || kv_local_padded_Nt_ct % Sk_max_t != 0;
    constexpr bool global_n_has_padding =
        logical_n_compile % (Sk_max_t * tt::constants::TILE_HEIGHT) != 0 || kLogicalNTensor;
    constexpr uint32_t local_n_padded_tiles_ct =
        kv_local_padded_Nt_ct % Sk_max_t != 0 ? Sk_max_t - (kv_local_padded_Nt_ct % Sk_max_t) : 0;
    const uint32_t local_n_padded_tiles =
        kv_local_padded_Nt % Sk_chunk_t != 0 ? Sk_chunk_t - (kv_local_padded_Nt % Sk_chunk_t) : 0;

    uint32_t argidx = 0;
    // With load balancing, replaced by positions in the core's unit table.
    uint32_t global_q_start = get_arg_val<uint32_t>(argidx++);
    uint32_t global_q_end = get_arg_val<uint32_t>(argidx++);
    const uint32_t ring_size_runtime = get_arg_val<uint32_t>(argidx++);
    const uint32_t ring_index_runtime = get_arg_val<uint32_t>(argidx++);
    const uint32_t forward_writes_expected = get_arg_val<uint32_t>(argidx++);
    const uint32_t backward_writes_expected = get_arg_val<uint32_t>(argidx++);
    uint32_t logical_nt = get_arg_val<uint32_t>(argidx++);
    argidx += 4;  // KV-pad rotation words (unused: no KV cache)
    uint32_t active_ring_iter_mask = get_arg_val<uint32_t>(argidx++);

    // CB indices: the block starts at positional slot 49.
    constexpr uint32_t cb_arg_offset = 49;
    constexpr uint32_t cb_q_in = get_compile_time_arg_val(cb_arg_offset + 0);
    constexpr uint32_t cb_k_in = get_compile_time_arg_val(cb_arg_offset + 1);
    constexpr uint32_t cb_v_in = get_compile_time_arg_val(cb_arg_offset + 2);
    constexpr uint32_t cb_identity_scale_in = get_compile_time_arg_val(cb_arg_offset + 5);
    constexpr uint32_t cb_max_in = get_compile_time_arg_val(cb_arg_offset + 6);    // slot state: running max
    constexpr uint32_t cb_prev_out = get_compile_time_arg_val(cb_arg_offset + 7);  // slot state: output accumulator
    constexpr uint32_t cb_col_identity = get_compile_time_arg_val(cb_arg_offset + 8);
    constexpr uint32_t cb_recip_scratch =
        get_compile_time_arg_val(cb_arg_offset + 9);  // 1-tile scratch for normalize_row_streaming
    constexpr uint32_t cb_sum_in = get_compile_time_arg_val(cb_arg_offset + 11);  // slot state: running sum
    constexpr uint32_t cb_out = get_compile_time_arg_val(cb_arg_offset + 13);
    constexpr uint32_t cb_qk_im = get_compile_time_arg_val(cb_arg_offset + 15);
    constexpr uint32_t cb_max_A = get_compile_time_arg_val(cb_arg_offset + 18);  // new-max scratch of the step
    constexpr uint32_t cb_exp_max_diff = get_compile_time_arg_val(cb_arg_offset + 22);

    // Sparse-specific named args.
    constexpr uint32_t cb_sparse_plan = get_named_compile_time_arg_val("cb_sparse_plan");
    constexpr uint32_t cb_pooled_bias = get_named_compile_time_arg_val("cb_pooled_bias");
    constexpr uint32_t pooled_chunks = get_named_compile_time_arg_val("pooled_chunks");
    constexpr uint32_t pooled_last_tiles = get_named_compile_time_arg_val("pooled_last_tiles");
    constexpr bool pooled_route = get_named_compile_time_arg_val("pooled_route") == 1;
    constexpr uint32_t resident_slots = get_named_compile_time_arg_val("resident_slots");
    constexpr uint32_t plan_block_words = get_named_compile_time_arg_val("plan_block_words");
    constexpr uint32_t plan_header_words = get_named_compile_time_arg_val("plan_header_words");
    // Plan layout: one plan page per ring iteration (record base word), or 0 for a page per resident chunk. The
    // reader takes the same arg.
    constexpr uint32_t plan_rec_base = get_named_compile_time_arg_val("plan_rec_base");
    constexpr uint32_t num_q_passes_ct = get_named_compile_time_arg_val("num_q_passes");
    const uint32_t num_q_passes =
        dynamic_local_n ? (get_common_arg_val<uint32_t>(dynamic_args + 1) + resident_slots - 1) / resident_slots
                        : num_q_passes_ct;
    // Pair steps: one step over two consecutive pieces of a head (halves the per-step fixed cost); needs the K/V CB
    // depth to keep a pair from wrapping the CB end.
    constexpr bool pair_steps = get_named_compile_time_arg_val("pair_steps") == 1;
    constexpr uint32_t kv_cb_pages = get_named_compile_time_arg_val("kv_cb_pages");
    // Real tokens per block (the reader's byte table, read in place for the whole op; geometric without the
    // block_counts input) and the key-bias tiles of blocks whose real tokens end inside a tile.
    constexpr bool has_block_counts = get_named_compile_time_arg_val("has_block_counts") == 1;
    constexpr uint32_t cb_block_counts = get_named_compile_time_arg_val("cb_block_counts");
    constexpr uint32_t cb_key_bias = get_named_compile_time_arg_val("cb_key_bias");
    constexpr uint32_t key_bias_tiles = get_named_compile_time_arg_val("key_bias_tiles");
    // The step's row-sum operand: an identity tile (the writer generates it), so the sum slots keep one partial sum
    // per column; cb_col_identity collapses them at normalization.
    constexpr uint32_t cb_sum_identity = get_named_compile_time_arg_val("cb_sum_identity");

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q_in, cb_k_in, cb_qk_im);
    matmul_init(cb_q_in, cb_k_in);
    // PACK_DONE capacity 15: the resident step posts one token per S5 batch.
    init_sdpa_streaming_semaphores<15>();

    // The identity scale stays fronted for the whole op.
    CircularBuffer(cb_identity_scale_in).wait_front(1);
    [[maybe_unused]] const volatile uint8_t* block_counts = nullptr;
    if constexpr (has_block_counts || kLogicalNTensor) {
        CircularBuffer(cb_block_counts).wait_front(1);
        block_counts = reinterpret_cast<const volatile uint8_t*>(ckernel::get_tile_address(cb_block_counts, 0));
        invalidate_l1_cache();
    }
#if defined(SPARSE_LOGICAL_N_TENSOR)
    const volatile uint32_t* length_words =
        reinterpret_cast<const volatile uint32_t*>(block_counts + kLengthWordsOffset);
    const uint32_t global_n_partial_col = length_words[0] % tt::constants::TILE_HEIGHT;
    logical_nt = length_words[1];
    active_ring_iter_mask = length_words[2];
#endif

    constexpr bool balance = get_named_compile_time_arg_val("balance") == 1;
    [[maybe_unused]] constexpr uint32_t cb_balance = get_named_compile_time_arg_val("cb_balance");
    // Null when the call keeps its static split (dynamic_local_n calls beyond the balance bounds).
    [[maybe_unused]] const volatile uint32_t* unit_table = nullptr;
    if constexpr (balance) {
        CircularBuffer(cb_balance).wait_front(1);
        if (!dynamic_local_n || get_common_arg_val<uint32_t>(dynamic_args + 2) != 0) {
            unit_table = reinterpret_cast<const volatile uint32_t*>(ckernel::get_tile_address(cb_balance, 0));
            invalidate_l1_cache();
            global_q_start = 0;
            global_q_end = unit_table[0];
            ++unit_table;
        }
    }
    const uint32_t q_per_core = global_q_end - global_q_start;
    // The K/V CBs' read position in entries, carried across ring iterations and passes (the CBs are never reset).
    uint32_t kv_pos = 0;
    // The key-bias CB's read position in pages, carried the same way (the reader tracks the same).
    uint32_t kb_pos = 0;
    for (uint32_t q_pass = 0; q_pass < num_q_passes; ++q_pass) {
        const uint32_t pass_q_start = global_q_start + (q_pass * q_per_core) / num_q_passes;
        const uint32_t pass_q_end = global_q_start + ((q_pass + 1) * q_per_core) / num_q_passes;
        RingSDPAOpIndexer fused_op_indexer(
            ring_size_runtime, ring_index_runtime, forward_writes_expected, backward_writes_expected);
        // Which resident chunks have state in their slot, carried across the pass's ring iterations.
        uint32_t initialized_slots = 0;
        // The pass's first active iteration starts with fresh slots.
        bool seen_active_iter = false;
        for (uint32_t ring_iter = 0; ring_iter < ring_size; ++ring_iter) {
            const uint32_t ring_id = fused_op_indexer.get_next_ring_id_and_sync();
            // Host precomputes which ring iterations have useful work; the ring-id sequencing above still advances so
            // compute stays aligned with the reader, the writer and the all-gather.
            if (((active_ring_iter_mask >> ring_iter) & 1u) == 0) {
                continue;
            }
            const bool is_first_active_iter = !seen_active_iter;
            seen_active_iter = true;
            const bool is_last_ring_iter = is_last_active_ring_iter(active_ring_iter_mask, ring_iter);

            // Global logical_n tail: the shard-relative K chunk holding the last real tile and the fully padded tiles
            // after it, on the shard where logical_n lands. Anchored on the last real tile, so a chunk-final sub-tile
            // partial column also counts as a masked chunk.
            const int32_t global_nt_within_ring_iter =
                static_cast<int32_t>(logical_nt) - static_cast<int32_t>(ring_id * kv_local_padded_Nt);
            const bool global_n_is_within_ring_iter =
                global_nt_within_ring_iter > 0 && global_nt_within_ring_iter <= (int32_t)kv_local_padded_Nt;
            const uint32_t global_n_mask_chunk_id =
                global_n_is_within_ring_iter ? (uint32_t)(global_nt_within_ring_iter - 1) / Sk_chunk_t : 0;
            const uint32_t global_n_valid_tiles_in_chunk =
                global_n_is_within_ring_iter
                    ? (uint32_t)global_nt_within_ring_iter - global_n_mask_chunk_id * Sk_chunk_t
                    : 0;
            const uint32_t global_n_padded_tiles_iter =
                global_n_is_within_ring_iter ? Sk_chunk_t - global_n_valid_tiles_in_chunk : 0;
            const bool ring_iter_needs_global_n_mask =
                global_n_is_within_ring_iter && (global_n_padded_tiles_iter > 0 || global_n_partial_col > 0);
            const uint32_t global_n_padded_tiles = ring_iter_needs_global_n_mask ? global_n_padded_tiles_iter : 0;
            // Local padded tail of the shard (masked whenever local_n_has_padding).
            const uint32_t local_n_mask_chunk_id = kv_local_padded_Nt / Sk_chunk_t;

            sdpa_ring_resident<
                Sq_chunk_t,
                Sk_max_t,
                DHt,
                vDHt,
                NH,
                scale_fp32,
                qk_subblock_w,
                cb_q_in,
                cb_k_in,
                cb_v_in,
                cb_qk_im,
                cb_identity_scale_in,
                cb_exp_max_diff,
                cb_max_A,
                cb_col_identity,
                cb_recip_scratch,
                cb_max_in,
                cb_prev_out,
                cb_out,
                cb_sum_in,
                kv_local_padded_Nt_ct,
                kv_region_Nt,
                chunk_size_t,
                vDHt,  // V CB row width in tiles (V is a separate tensor)
                global_n_has_padding,
                local_n_has_padding,
                local_n_padded_tiles_ct,
                cb_sparse_plan,
                cb_pooled_bias,
                pooled_chunks,
                pooled_last_tiles,
                pooled_route,
                resident_slots,
                plan_block_words,
                plan_header_words,
                plan_rec_base,
                num_q_passes_ct,
                pair_steps,
                kv_cb_pages,
                has_block_counts,
                cb_key_bias,
                key_bias_tiles,
                cb_sum_identity,
                balance,
                dynamic_local_n>(
                pass_q_start,
                pass_q_end,
                num_q_chunks,
                ring_id,
                num_local_k_chunks,
                Sk_chunk_t,
                logical_nt,
                ring_iter_needs_global_n_mask,
                global_n_mask_chunk_id,
                local_n_mask_chunk_id,
                global_n_padded_tiles,
                initialized_slots,
                kv_pos,
                kb_pos,
                is_last_ring_iter,
                is_first_active_iter,
                block_counts,
                unit_table,
                kv_local_padded_Nt,
                local_n_padded_tiles);
        }
    }
    if constexpr (has_block_counts || kLogicalNTensor) {
        CircularBuffer(cb_block_counts).pop_front(1);
    }
    if constexpr (balance) {
        CircularBuffer(cb_balance).pop_front(1);
    }
}

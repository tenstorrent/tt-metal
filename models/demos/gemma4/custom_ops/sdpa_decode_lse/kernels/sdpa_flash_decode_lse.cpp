// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// sdpa_decode_lse compute: a copy of the stock
// ttnn/cpp/ttnn/operations/transformer/sdpa_decode/device/kernels/compute/sdpa_flash_decode.cpp
// (tt-metal 298c06426a8) with these edits, marked [sdpa_decode_lse]: the tree root copies its final row statistics
// -- m (cb_prev_max: the row max of the RAW scores q.k, before the scale) and l (cb_prev_sum: the sum of
// exp((s - m) * scale) over the row's keys) -- into cb_out_m / cb_out_l before l is inverted, and the writer
// stores them in the stats output. The row's log-sum-exp of the scaled scores is scale * m + ln(l). Under
// SDPA_LSE_PAIR_SPLIT (the op's pair_split mode only; the half index is compile-time arg 28) the K-chunk range is
// this device's half of the row (pair_split.hpp), a child "has data" when its member index is below the half's chunk
// count, and the causal mask goes on the root's last chunk only when that chunk is the row's last one. Everything
// else, including the O the root writes, is the stock computation.

// This kernel reconfigs ~30x; force the Src zero-flag DEFAULT configurator out-of-line (one shared copy
// reached by a call at each reconfig/init site, instead of an inlined fast path at every one) to reclaim
// kernel-config-buffer space. Must be defined before the compute API includes. Perf-neutral (init-time only).
#define LLK_ZEROFLAG_OUTLINE 1

#include <cstdint>
#include <optional>

#define REDUCE_OP (PoolType::MAX)
#define REDUCE_DIM (ReduceDim::REDUCE_ROW)
#define MAX_TREE_REDUCTION_ROUNDS 6

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/reduce.h"
#include "api/compute/tilize.h"
#include "api/compute/pack_untilize.h"
#include "ttnn/operations/transformer/sdpa_decode/device/kernels/rt_args_common.hpp"
#include "ttnn/operations/transformer/sdpa/device/kernels/compute/compute_common.hpp"
#include "ttnn/kernel_lib/tilize_helpers.hpp"
#include "ttnn/kernel_lib/untilize_helpers.hpp"
#if defined(SDPA_LSE_PAIR_SPLIT) || defined(SDPA_LSE_HALF_BLOCK)
#include "pair_split.hpp"  // [sdpa_decode_lse] pair split / half-block mode
#endif

// Code size: the tree-reduction / finalize move_block calls run once per head, not per K chunk.
// Without noclone, GCC IPA-CP emits a separate constprop clone of move_block<true> (~0.3-1.7 KB per
// TRISC each) for every distinct constant CB/tile-count combination. Routing those cold sites
// through one non-cloneable out-of-line copy saves ~4-6 KB of kernel-config buffer under LLK
// asserts. The per-K-chunk moves in the flash-attention loop keep calling move_block<true> directly.
__attribute__((noinline, noclone)) void move_block_ool(uint32_t in_cb, uint32_t out_cb, uint32_t num_tiles) {
    move_block<true>(in_cb, out_cb, num_tiles);
}

// [sdpa_decode_lse] in_cb -> out_cb WITHOUT popping in_cb (one out-of-line copy, same rationale as above).
__attribute__((noinline, noclone)) void copy_block_keep_ool(uint32_t in_cb, uint32_t out_cb, uint32_t num_tiles) {
    move_block<false>(in_cb, out_cb, num_tiles);
}

void kernel_main() {
    // Compile time arguments

    // Input dimensions in tiles
    constexpr uint32_t St = get_compile_time_arg_val(0);
    constexpr uint32_t DHt = get_compile_time_arg_val(1);
    constexpr uint32_t vDHt = get_compile_time_arg_val(2);
    constexpr uint32_t Sq_chunk_t = get_compile_time_arg_val(3);
    constexpr uint32_t Sk_chunk_t = get_compile_time_arg_val(4);

    // Matmul configs
    constexpr uint32_t qk_in0_block_w = get_compile_time_arg_val(5);
    constexpr uint32_t qk_subblock_w = get_compile_time_arg_val(6);
    constexpr uint32_t qk_subblock_h = get_compile_time_arg_val(7);
    constexpr uint32_t qk_in0_num_subblocks = get_compile_time_arg_val(8);
    constexpr uint32_t qk_in1_num_subblocks = get_compile_time_arg_val(9);

    constexpr uint32_t out_in0_block_w = get_compile_time_arg_val(10);
    constexpr uint32_t out_subblock_w = get_compile_time_arg_val(11);
    constexpr uint32_t out_subblock_h = get_compile_time_arg_val(12);
    constexpr uint32_t out_in0_num_subblocks = get_compile_time_arg_val(13);
    constexpr uint32_t out_in1_num_subblocks = get_compile_time_arg_val(14);

    constexpr uint32_t num_cores_per_head = get_compile_time_arg_val(15);
    constexpr uint32_t num_heads_per_core = get_compile_time_arg_val(16);

    // Attention-specific parameters
    constexpr bool is_causal = get_compile_time_arg_val(17) == 1;
    constexpr bool use_attention_mask = get_compile_time_arg_val(18) == 1;
    constexpr bool use_attention_sink = get_compile_time_arg_val(19) == 1;
    constexpr uint32_t max_dynamic_chunk_size = get_compile_time_arg_val(20);
    constexpr bool tilize_q = get_compile_time_arg_val(21) == 1;
    constexpr uint32_t q_heads_parallel_factor = get_compile_time_arg_val(22);
    constexpr bool use_half_tile = get_compile_time_arg_val(23);
    constexpr uint32_t scale_fp32 = get_compile_time_arg_val(24);
    constexpr uint32_t sliding_window_size = get_compile_time_arg_val(25);
    constexpr uint32_t original_block_size = get_compile_time_arg_val(26);
    constexpr bool has_block_padding = original_block_size > 0 && original_block_size < 32;
    // Speculative multi-position mode: Tg candidates per batch row (Sq_chunk_t == PNHt == Tg),
    // each row-tile carrying its own causal bound from this row's group of Tg entries in the
    // [B*Tg] cur_pos vector (group base = cur_batch*Tg). 0 = off.
    constexpr uint32_t spec_multi_pos_T = get_compile_time_arg_val(27);
    constexpr bool spec_multi_pos = spec_multi_pos_T > 0;
    // [sdpa_decode_lse] the (m, l) export below is the plain causal row statistics: an attention sink would change
    // m and l after the export point, and the speculative mode packs several positions per row tile.
    static_assert(!use_attention_sink, "sdpa_decode_lse: no attention sink");
    static_assert(!spec_multi_pos, "sdpa_decode_lse: no speculative multi-position mode");
#if defined(SDPA_LSE_PAIR_SPLIT) || defined(SDPA_LSE_HALF_BLOCK)
    // [sdpa_decode_lse] pair split / half-block mode: this device's pair half (its mesh column's parity)
    constexpr uint32_t pair_half = get_compile_time_arg_val(28);
    static_assert(sliding_window_size == 0, "sdpa_decode_lse pair split: no sliding window");
#endif

    // get_workload_for_core assigns at most one chunk per participating core when
    // the fixed non-causal chunk count does not exceed num_cores_per_head. Its
    // local online-softmax correction is then unreachable; tree reduction still runs.
    constexpr bool single_local_chunk = !is_causal && sliding_window_size == 0 && Sk_chunk_t > 0 &&
                                        ((St + Sk_chunk_t - 1) / Sk_chunk_t <= num_cores_per_head);
    constexpr uint32_t q_chunk_tiles = Sq_chunk_t * DHt;
    constexpr uint32_t out_chunk_tiles = Sq_chunk_t * vDHt;
    constexpr bool untilize_output = tilize_q;

    // CB index definitions
    constexpr uint32_t cb_q_in = tt::CBIndex::c_0;
    constexpr uint32_t cb_k_in = tt::CBIndex::c_1;
    constexpr uint32_t cb_v_in = tt::CBIndex::c_2;
    constexpr uint32_t cb_mask_in = tt::CBIndex::c_3;
    constexpr uint32_t cb_sliding_window_mask_in = tt::CBIndex::c_13;  // Separate buffer for sliding window mask
    constexpr uint32_t cb_block_pad_mask = tt::CBIndex::c_14;          // Block padding mask (block_size < TILE_HEIGHT)
    constexpr uint32_t cb_attention_sink = tt::CBIndex::c_4;
    constexpr uint32_t cb_identity_scale_in = tt::CBIndex::c_5;
    constexpr uint32_t cb_m_in = tt::CBIndex::c_6;
    constexpr uint32_t cb_l_in = tt::CBIndex::c_7;
    constexpr uint32_t cb_q_rm = tt::CBIndex::c_10;
    constexpr uint32_t cb_zero_in = tt::CBIndex::c_12;
    // #44366: compute reads cur_pos from c_15 (writer reads from c_8) — see reader_decode_all.cpp.
    constexpr uint32_t cb_cur_pos = tt::CBIndex::c_15;

    constexpr uint32_t cb_qk_im = tt::CBIndex::c_24;
    constexpr uint32_t cb_out_im = tt::CBIndex::c_25;
    constexpr uint32_t cb_out_accumulate_im = tt::CBIndex::c_26;
    constexpr uint32_t cb_max_1 = tt::CBIndex::c_27;
    constexpr uint32_t cb_max_2 = tt::CBIndex::c_28;
    constexpr uint32_t cb_sum_1 = tt::CBIndex::c_29;
    constexpr uint32_t cb_sum_2 = tt::CBIndex::c_30;
    constexpr uint32_t cb_exp_max_diff = tt::CBIndex::c_31;
    constexpr uint32_t cb_prev_sum_2 = tt::CBIndex::c_21;
    constexpr uint32_t cb_exp_max_diff_2 = tt::CBIndex::c_22;
    constexpr uint32_t cb_out_accumulate_im_2 = tt::CBIndex::c_23;

    constexpr uint32_t cb_out_o = tt::CBIndex::c_16;
    constexpr uint32_t cb_out_m = tt::CBIndex::c_17;
    constexpr uint32_t cb_out_l = tt::CBIndex::c_18;
    constexpr uint32_t cb_out_final = tt::CBIndex::c_20;

    // Runtime arguments
    uint32_t arg_idx = 0;
    const bool do_reduce = get_arg_val<uint32_t>(arg_idx++) == 1;
#ifndef SDPA_LSE_PAIR_SPLIT
    const bool apply_mask_at_last_chunk = do_reduce && is_causal;
#endif
    const uint32_t cur_batch = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t core_num_in_reduce = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t cur_pos_arg = get_arg_val<uint32_t>(arg_idx++);

    // Tree reduction runtime arguments
    const bool is_tree_root = get_arg_val<uint32_t>(arg_idx++) == 1;
    const uint32_t parent_core_in_group = get_arg_val<uint32_t>(arg_idx++);
    const bool has_parent = parent_core_in_group != UINT32_MAX;

    // Read children_per_round array
    // get_tree_reduction_params() only ever assigns children in rounds [0, ceil(log2(N))), so the
    // remaining slots are always UINT32_MAX; bound every round loop by the compile-time count.
    constexpr uint32_t num_tree_rounds =
        num_cores_per_head <= 1 ? 0 : 32 - __builtin_clz(num_cores_per_head - 1);  // ceil(log2(N))
    static_assert(num_tree_rounds <= MAX_TREE_REDUCTION_ROUNDS);
    uint32_t children_per_round[MAX_TREE_REDUCTION_ROUNDS];
    for (uint32_t r = 0; r < num_tree_rounds; ++r) {
        children_per_round[r] = get_arg_val<uint32_t>(arg_idx + r);
    }

    // Idle core
    // get_arg_val<uint32_t>(0) can go from 0-63 for the core_num; for active cores 65 is out of range so 65 indicates
    // an idle_core
    if (get_arg_val<uint32_t>(0) == 65) {
        return;
    }

    // Get cur_pos
    constexpr uint32_t cur_pos_base = St * 32 - 1;
    uint32_t cur_pos = cur_pos_base;  // default to non-causal, which we do attention on the entire kv cache. In this
                                      // case we set cur_pos to the last position
    // Spec mode: smallest of THIS batch row's Tg candidate bounds. Any chunk whose last
    // covered position is past it needs the per-row-tile mask (see the mask predicate in the
    // chunk loop).
    uint32_t spec_pos_min = 0;
    if constexpr (is_causal) {
        // using UINT32_MAX as a flag to indicate that cur_pos is not provided as a list
        // Spec mode requires a cur_pos tensor, so the scalar arg is always UINT32_MAX there.
        if (!spec_multi_pos && cur_pos_arg != UINT32_MAX) {
            cur_pos = cur_pos_arg;
        } else {
            // Read cur_pos from CB using mailbox-based synchronization (issue #27979).
            CircularBuffer(cb_cur_pos).wait_front(1);
            if constexpr (spec_multi_pos) {
                // cur_pos holds B*Tg bounds; this batch row owns the group starting at
                // cur_batch*Tg. Within a group positions are ascending: entry 0 is the
                // smallest bound (mask predicate), entry Tg-1 the largest (KV scan range).
                const uint32_t spec_pos_base = cur_batch * spec_multi_pos_T;
                spec_pos_min = read_tile_value(cb_cur_pos, 0, spec_pos_base);
                cur_pos = read_tile_value(cb_cur_pos, 0, spec_pos_base + spec_multi_pos_T - 1);
            } else {
                cur_pos = read_tile_value(cb_cur_pos, 0, cur_batch / q_heads_parallel_factor);
            }
            CircularBuffer(cb_cur_pos).pop_front(1);
        }
#ifdef SDPA_LSE_HALF_BLOCK
        // [sdpa_decode_lse] half-block mode (pair-sharded global KV): this device holds chunk half pair_half of
        // every logical block (chunks of SDPA_LSE_HALF_BLOCK tokens), entry i of the page table being its half of
        // the row's block i; its keys are the chunks c with c % 2 == pair_half, attended as one compacted sequence
        // whose last index is the effective cur_pos (-1 when this device owns none of the row's keys).
        if (cur_pos != UINT32_MAX) {
            constexpr uint32_t hb = SDPA_LSE_HALF_BLOCK;
            const uint32_t n = cur_pos / hb;
            const uint32_t len = ((n + 1 - pair_half) / 2) * hb + ((n % 2) == pair_half ? cur_pos % hb + 1 : 0);
            cur_pos = len == 0 ? UINT32_MAX : len - 1;
        }
#endif
        if (cur_pos == UINT32_MAX) {
            // cur_pos of -1 indicates that the user should be skipped
            return;
        }
    }

    // When block_size < TILE_HEIGHT, convert cur_pos to padded tile space.
    // Only for causal mode; non-causal cur_pos is already in padded space.
    if constexpr (has_block_padding && is_causal) {
        cur_pos = (cur_pos / original_block_size) * 32 + (cur_pos % original_block_size);
    }

    // Get dynamic chunk size for K in tiles
    auto Sk_chunk_t_dynamic = get_dynamic_Sk_chunk_t<Sk_chunk_t, max_dynamic_chunk_size>(cur_pos);
    auto k_chunk_size_dynamic = Sk_chunk_t_dynamic * tt::constants::TILE_HEIGHT;

    // Get the sequence length assignment
#ifdef SDPA_LSE_PAIR_SPLIT
    // [sdpa_decode_lse] pair split: this core's chunks within this device's half of the row. The causal mask
    // belongs to the chunk holding cur_pos, the row's last; the reversed split puts it on member 0 of the half that
    // holds it (half 1, or half 0 of a one-chunk row), so the other half's root must not mask its last chunk.
    auto [PSt, k_num_chunks, k_chunk_start, k_chunk_end, window_start_unaligned, window_start_chunk, half_num_chunks] =
        get_pair_workload_for_core<pair_half>(cur_pos, core_num_in_reduce, num_cores_per_head, k_chunk_size_dynamic);
    const bool apply_mask_at_last_chunk = do_reduce && is_causal && k_chunk_end == k_num_chunks;
#else
    auto [PSt, k_num_chunks, k_chunk_start, k_chunk_end, window_start_unaligned, window_start_chunk] =
        get_workload_for_core(
            cur_pos,
            core_num_in_reduce,
            num_cores_per_head,
            k_chunk_size_dynamic,
            sliding_window_size > 0 ? std::optional<uint32_t>(sliding_window_size) : std::nullopt);
#endif

    // Check if this core has local data to process
    const bool has_local_data = (k_chunk_start != k_chunk_end);

    // Cores without data don't participate in tree reduction at all
    // They just exit early - no sending, no receiving
    if (!has_local_data) {
        return;
    }

    // Determine which children actually participate in reduction (based on chunk allocation)
    // A child at core_num is active or has data if core_num < k_num_chunks
    // E.g. k_num_chunks = 2, num_cores_per_head = 4
    // | core 0 | core 1 | core 2 | core 3 |
    //   chunk 0  chunk 1   NA       NA
    // core 0 would have core 1 and core 2 as children, but only core 1 is active to perform reduction with
    uint32_t num_active_children = 0;
    uint32_t active_children_per_round[MAX_TREE_REDUCTION_ROUNDS];
    uint32_t num_active_rounds = 0;

    for (uint32_t r = 0; r < num_tree_rounds; ++r) {
        uint32_t child_id = children_per_round[r];
#ifdef SDPA_LSE_PAIR_SPLIT
        // [sdpa_decode_lse] pair split: member c of this device has data iff c < the half's chunk count
        if (child_id != UINT32_MAX && child_id < half_num_chunks) {
#else
        if (child_id != UINT32_MAX && child_id < k_num_chunks) {
#endif
            // This child has data
            active_children_per_round[r] = child_id;
            num_active_children++;
            num_active_rounds = r + 1;
        } else {
            active_children_per_round[r] = UINT32_MAX;
        }
    }

    std::optional<DataflowBufferAnyPattern> dfb_q_rm, dfb_q_in, dfb_out_acc, dfb_out_final;
    if constexpr (tilize_q) {
        dfb_q_rm.emplace(cb_q_rm);
        dfb_q_in.emplace(cb_q_in);
        dfb_out_acc.emplace(cb_out_accumulate_im);
        dfb_out_final.emplace(cb_out_final);
    }

    // We tilize input Q if it is in ROW MAJOR layout
    if constexpr (tilize_q) {
        compute_kernel_hw_startup(cb_q_rm, cb_q_in);
        // Keep InitAndUninit: the helper picks fast- vs regular-tilize at compile time and its
        // teardown must match (fast_tilize_uninit vs tilize_uninit). tilize_q with a FULL-tile Q
        // (use_half_tile==false, e.g. >16 heads) can take the fast-tilize path, so we must not
        // hand-roll the uninit here.
        compute_kernel_lib::tilize<
            q_chunk_tiles,
            cb_q_rm,
            cb_q_in,
            compute_kernel_lib::tilize_config::InitUninitMode::InitAndUninit,
            compute_kernel_lib::tilize_config::WaitMode::WaitBlock,
            compute_kernel_lib::tilize_config::ReconfigureRegisterDatatypeMode::NoReconfigure>(*dfb_q_rm, *dfb_q_in, 1);
        matmul_init(cb_q_in, cb_k_in);
        // #49266: the Q tilize runs on SrcA, and on galaxy Q is a half-tile (num_faces=2).
        // tilize_uninit leaves SrcA at Q's geometry, but the QK matmul reads operands reversed
        // (SrcA <- cb_k_in, num_faces=4) and the per-chunk reconfig below is format-only.
        // Reprogram SrcA/SrcB geometry once here so K is unpacked with the right num_faces.
        // One-time, not per-chunk: nothing after this re-establishes Q's geometry on SrcA (K and V
        // are both full tiles), so the per-chunk reconfig can stay IGNORE. Without this, SrcA stays
        // at num_faces=2 and the matmul reads K wrong -> Top-1 0%. (Full-tile Q: this is a no-op
        // re-assert of num_faces=4.)
        reconfig_full_operand(cb_k_in, cb_q_in);
    } else {
        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q_in, cb_k_in, cb_qk_im);
        matmul_init(cb_q_in, cb_k_in);
    }
    CircularBuffer(cb_q_in).wait_front(q_chunk_tiles);

    // Wait for block padding mask (generated once by writer, reused every chunk without popping)
    if constexpr (has_block_padding) {
        uint32_t block_pad_mask_tiles = Sq_chunk_t * Sk_chunk_t_dynamic;
        CircularBuffer(cb_block_pad_mask).wait_front(block_pad_mask_tiles);
    }

    // Define dynamic matmul configs
#ifdef DYNAMIC_CHUNK_SIZE
    const uint32_t qk_subblock_h_dynamic = 1;
    const uint32_t qk_subblock_w_dynamic = Sk_chunk_t_dynamic;  // Guaranteed < DST
    // matmul_blocks() wants in0_num_subblocks == M / subblock_h; with subblock_h fixed at 1
    // that is Sq_chunk_t, not a literal 1. The literal was correct for every configuration
    // that reaches the dynamic-chunk path today (all of which have Sq_chunk_t == 1, so this
    // is byte-for-byte identical for them), but it silently produced only the first row-tile
    // of QK for Sq_chunk_t > 1 — which is exactly what spec multi-position mode needs
    // (Sq_chunk_t == PNHt == T).
    const uint32_t qk_in0_num_subblocks_dynamic = Sq_chunk_t;
    const uint32_t qk_in1_num_subblocks_dynamic = 1;
    const uint32_t out_in0_block_w_dynamic = Sk_chunk_t_dynamic;
    const uint32_t qk_chunk_tiles_dynamic = Sq_chunk_t * Sk_chunk_t_dynamic;
#else
    constexpr uint32_t qk_subblock_h_dynamic = qk_subblock_h;
    constexpr uint32_t qk_subblock_w_dynamic = qk_subblock_w;
    constexpr uint32_t qk_in0_num_subblocks_dynamic = qk_in0_num_subblocks;
    constexpr uint32_t qk_in1_num_subblocks_dynamic = qk_in1_num_subblocks;
    constexpr uint32_t out_in0_block_w_dynamic = out_in0_block_w;
    constexpr uint32_t qk_chunk_tiles_dynamic = Sq_chunk_t * Sk_chunk_t;
#endif

    // - VectorMode::RC is equivalent to 32x32 tiles
    // - VectorMode::R is equivalent to 16x32 tiles
    // NOTE: Using VectorMode::RC for 16x32 tiles will be correct accuracy, just slower due to unnecessary math
    constexpr VectorMode vector_mode = use_half_tile ? VectorMode::R : VectorMode::RC;

    // We set up Ping Pong intermediate buffers between loops
    uint32_t cb_cur_max = cb_max_1;
    uint32_t cb_prev_max = cb_max_2;
    uint32_t cb_cur_sum = cb_sum_1;
    uint32_t cb_prev_sum = cb_sum_2;

    // Loop through all heads assigned to core
    for (uint32_t cur_head_work = 0; cur_head_work < num_heads_per_core; ++cur_head_work) {
        // Reset ping-pong buffer assignments at the start of each head iteration
        cb_cur_max = cb_max_1;
        cb_prev_max = cb_max_2;
        cb_cur_sum = cb_sum_1;
        cb_prev_sum = cb_sum_2;

        /******************************************************************************
         *                           FLASH ATTENTION LOOP                             *
         ******************************************************************************/
        /**
         * Compute Parameters (most are compile time but some are dynamic):
         * @tparam St - Total sequence length in tiles
         * @tparam DHt - Head dimension in tiles
         * @tparam Sq_chunk_t - Query chunk size in tiles
         * @tparam Sk_chunk_t - Key chunk size in tiles (dynamic)
         * @tparam qk_in0_block_w - QK matmul block width
         * @tparam qk_subblock_w - QK matmul subblock width (dynamic)
         * @tparam qk_subblock_h - QK matmul subblock height (dynamic)
         * @tparam qk_in0_num_subblocks - QK input0 subblocks (dynamic)
         * @tparam qk_in1_num_subblocks - QK input1 subblocks (dynamic)
         * @tparam out_in0_block_w - Output matmul block width (dynamic)
         * @tparam out_subblock_w - Output matmul subblock width
         * @tparam out_subblock_h - Output matmul subblock height
         * @tparam out_in0_num_subblocks - Output input0 subblocks
         * @tparam out_in1_num_subblocks - Output input1 subblocks
         * @tparam is_causal - Whether to use causal attention (if mask is applied)
         * @tparam use_attention_mask - Whether to use attention mask for non-causal attention
         *
         * Circular Buffer Parameters:
         * @tparam cb_q_in - Query input buffer
         * @tparam cb_k_in - Key input buffer
         * @tparam cb_v_in - Value input buffer
         * @tparam cb_mask_in - Mask input buffer
         * @tparam cb_scale_in - Scale input buffer
         * @tparam cb_identity_scale_in - Identity scale buffer
         * @tparam cb_qk_im - QK intermediate buffer
         * @tparam cb_out_im - Output intermediate buffer
         * @tparam cb_out_accumulate_im - Output accumulate buffer
         * @tparam cb_cur_max - Current max buffer
         * @tparam cb_prev_max - Previous max buffer
         * @tparam cb_cur_sum - Current sum buffer
         * @tparam cb_prev_sum - Previous sum buffer
         * @tparam cb_exp_max_diff - Exp max diff buffer
         * @tparam cb_out_o - Output O buffer
         * @tparam cb_out_m - Output M buffer
         * @tparam cb_out_l - Output L buffer
         *
         * Runtime Parameters:
         * @param k_chunk_start - Start index of key chunk
         * @param k_chunk_end - End index of key chunk
         * @param do_reduce - Whether to perform reduction
         * @param qk_chunk_tiles - Number of QK chunk tiles (dynamic)
         * @param out_chunk_tiles - Number of output chunk tiles
         */
        /* START OF FLASH ATTENTION LOOP */
        uint32_t cb_out_mm = cb_out_accumulate_im;

        // Loop through all K chunks
        for (uint32_t k_chunk = k_chunk_start; k_chunk < k_chunk_end; ++k_chunk) {
            // Reconfig register DF
            reconfig_data_format(cb_k_in, cb_q_in);
            pack_reconfig_data_format(cb_qk_im);

            // Spec mode mask predicate, evaluated by EVERY core for EVERY chunk it owns: a
            // chunk needs the per-row-tile mask iff its last covered position is past this
            // batch row's smallest candidate bound. Since a group's Tg bounds span <= Tg-1
            // consecutive positions and a chunk is >= 32 positions wide, at most two chunks in
            // the group's scan qualify — but the reversed chunk distribution can put them on
            // two different cores, so this cannot be reduced to "the reducer core's last
            // chunk" the way the legacy single-bound mask is. The writer generates one mask
            // block per chunk that satisfies the identical predicate, in the same ascending
            // chunk order.
            const bool spec_chunk_needs_mask =
                spec_multi_pos && (k_chunk * k_chunk_size_dynamic + k_chunk_size_dynamic - 1) > spec_pos_min;

            // OPTIMIZATION: Add the attention mask directly on top of DST if chunk sizes are dynamic
#ifdef DYNAMIC_CHUNK_SIZE
            // Spec mode never fuses the causal mask into the matmul: the fused path
            // wait_front()s the mask without popping it, which can only serve one masked
            // chunk. The non-fused add below pops, so several masked chunks can flow
            // through the single-buffered mask CB. At <= 2 masked chunks per core per
            // call the extra eltwise add is noise.
            bool add_causal_mask_fusion =
                !spec_multi_pos && is_causal && k_chunk == k_chunk_end - 1 && apply_mask_at_last_chunk;
            // sliding_window_size is a compile-time arg; the guard lets GCC drop the window path
            // (and, with it, the fused-mask matmul path in spec mode) when there is no window.
            bool add_sliding_window_mask_fusion =
                sliding_window_size > 0 && k_chunk == window_start_chunk && window_start_unaligned > 0;
            bool add_mask_fusion = add_causal_mask_fusion || use_attention_mask || add_sliding_window_mask_fusion;
#else
                bool add_mask_fusion = false;
                bool add_sliding_window_mask_fusion = false;
#endif

                /* QK = Q_CHUNK @ K_CHUNK */
                // Determine which mask buffer to use for fusion
                uint32_t mask_cb_to_use = cb_mask_in;  // Default to causal mask buffer
                if (add_sliding_window_mask_fusion) {
                    mask_cb_to_use = cb_sliding_window_mask_in;  // Use sliding window mask buffer
                }

                matmul_blocks(
                    cb_q_in,
                    cb_k_in,
                    cb_qk_im,
                    Sq_chunk_t,
                    Sk_chunk_t_dynamic,
                    DHt,
                    qk_in0_num_subblocks_dynamic,
                    qk_in1_num_subblocks_dynamic,
                    qk_in0_block_w,
                    qk_subblock_h_dynamic,
                    qk_subblock_w_dynamic,
                    true,
                    add_mask_fusion,
                    mask_cb_to_use,
                    cb_zero_in);

                /* QK += MASK */
                // Apply block padding mask for every chunk when block_size < TILE_HEIGHT.
                // Uses <false> to NOT pop the mask CB so it can be reused for subsequent chunks.
                // Applied outside mask_fusion conditional since it's always needed independently.
                if constexpr (has_block_padding) {
                    reconfig_data_format(cb_qk_im, cb_block_pad_mask);
                    add_block_inplace<false>(cb_qk_im, cb_block_pad_mask, qk_chunk_tiles_dynamic);
                }

                if (!add_mask_fusion) {
                    if constexpr (spec_multi_pos) {
                        // One mask block per qualifying chunk, popped after use so the next
                        // masked chunk's block can be produced into the same CB.
                        if (spec_chunk_needs_mask) {
                            reconfig_data_format(cb_qk_im, cb_mask_in);
                            add_block_inplace<true>(cb_qk_im, cb_mask_in, qk_chunk_tiles_dynamic);
                        }
                    } else if constexpr (is_causal) {
                        // For decode, we only apply mask at the last chunk for causal mode
                        if (k_chunk == k_chunk_end - 1 && apply_mask_at_last_chunk) {
                            reconfig_data_format(cb_qk_im, cb_mask_in);
                            add_block_inplace<false>(cb_qk_im, cb_mask_in, qk_chunk_tiles_dynamic);
                        }
                    } else {
                        if constexpr (use_attention_mask) {
                            reconfig_data_format(cb_qk_im, cb_mask_in);
                            add_block_inplace<true>(cb_qk_im, cb_mask_in, qk_chunk_tiles_dynamic);
                        }
                    }

                    // Apply sliding window mask to the first chunk (only on the core that processes it)
                    if (sliding_window_size > 0 && k_chunk == window_start_chunk && window_start_unaligned > 0) {
                        reconfig_data_format(cb_qk_im, cb_sliding_window_mask_in);
                        add_block_inplace<false>(cb_qk_im, cb_sliding_window_mask_in, qk_chunk_tiles_dynamic);
                    }
                }

                /**
                 * OPTIMIZATION
                 * Typically, scores are multiplied by a scalar here, but an optimization was employed
                 * where the scaling is fused into exp both in exp(x - max) and exp(prev_max - cur_max).
                 * This gives us scaling for free on the performance-critical exp(x - max) computation.
                 */

                reconfig_data_format(cb_qk_im, cb_identity_scale_in);
                pack_reconfig_data_format(cb_cur_max);

                /**
                 * OPTIMIZATION
                 * reduce_c can perform both reduce_max and eltwise max with previous result.
                 * if do_eltwise_max:
                 *  cur_max = eltwise_max(prev_max, max(qk, dim=-1))
                 * else:
                 *  cur_max = max(qk, dim=-1)
                 */
                reduce_c<PoolType::MAX, ReduceDim::REDUCE_ROW, cb_qk_im, cb_identity_scale_in, Sq_chunk_t, vector_mode>(
                    cb_cur_max, cb_prev_max, Sk_chunk_t_dynamic, k_chunk > k_chunk_start);
                /* QK -= cb_cur_max */
                /* QK = exp(QK)*/
                reconfig_data_format(cb_qk_im, cb_cur_max);
                pack_reconfig_data_format(cb_qk_im);

                /**
                 * sub_exp performs `QK = exp((QK - cur_max) * scale)`
                 */
                sub_exp_block_bcast_cols_inplace<cb_qk_im, Sq_chunk_t, scale_fp32, true, false, vector_mode>(
                    cb_cur_max, cb_cur_sum, Sk_chunk_t_dynamic);
                CircularBuffer(cb_qk_im).wait_front(qk_chunk_tiles_dynamic);

                // Reconfig register DF
                reconfig_data_format(cb_qk_im, cb_identity_scale_in);
                pack_reconfig_data_format(cb_cur_sum);

                /* reduce_c performs CUR_SUM = sum(QK, dim = -1) */
                reduce_c<PoolType::SUM, ReduceDim::REDUCE_ROW, cb_qk_im, cb_identity_scale_in, Sq_chunk_t, vector_mode>(
                    cb_cur_sum, cb_cur_sum, Sk_chunk_t_dynamic, false);

                /* OUT_IM = QK @ V_CHUNK */
                reconfig_data_format(cb_v_in, cb_qk_im);  // DEBUG
                pack_reconfig_data_format(cb_out_im);
                matmul_blocks(
                    cb_qk_im,
                    cb_v_in,
                    cb_out_mm,
                    Sq_chunk_t,
                    vDHt,
                    Sk_chunk_t_dynamic,
                    out_in0_num_subblocks,
                    out_in1_num_subblocks,
                    out_in0_block_w_dynamic,
                    out_subblock_h,
                    out_subblock_w,
                    false /*transpose*/,
                    false,
                    cb_mask_in,
                    cb_zero_in);

                // Reconfig register DF
                reconfig_data_format_srca(cb_out_im);
                CircularBuffer(cb_qk_im).pop_front(qk_chunk_tiles_dynamic);

                /* OUT_ACC += OUT_IM */
                if (k_chunk == k_chunk_start) {
                    cb_out_mm = cb_out_im;
                } else if constexpr (!single_local_chunk) {
                    // When there is more than 1 chunk, we perform Lazy Softmax
                    // Reconfig register DF
                    reconfig_data_format(cb_prev_max, cb_cur_max);
                    pack_reconfig_data_format(cb_exp_max_diff);

                    /* EXP_MAX_DIFF = exp(PREV_MAX - CUR_MAX) */
                    sub_exp_block<scale_fp32>(cb_prev_max, cb_cur_max, cb_exp_max_diff, Sq_chunk_t);
                    CircularBuffer(cb_prev_max).pop_front(Sq_chunk_t);

                    /* PREV_SUM *= EXP_MAX_DIFF */
                    mul_block_inplace(cb_prev_sum, cb_exp_max_diff, Sq_chunk_t);

                    /* OUT_ACC *= EXP_MAX_DIFF */
                    reconfig_data_format(cb_out_accumulate_im, cb_exp_max_diff);
                    pack_reconfig_data_format(cb_out_accumulate_im);
                    mul_block_bcast_cols<Sq_chunk_t, vDHt, true, false>(
                        cb_out_accumulate_im, cb_exp_max_diff, cb_out_accumulate_im);

                    /* CUR_SUM += PREV_SUM */
                    reconfig_data_format(cb_cur_sum, cb_prev_sum);
                    pack_reconfig_data_format(cb_cur_sum);
                    add_block_inplace<true>(cb_cur_sum, cb_prev_sum, Sq_chunk_t);

                    /* OUT_ACC += OUT_IM */
                    reconfig_data_format(cb_out_accumulate_im, cb_out_im);
                    pack_reconfig_data_format(cb_out_accumulate_im);
                    add_block_inplace<true>(cb_out_accumulate_im, cb_out_im, out_chunk_tiles);
                }

                // More local chunks to process - move intermediate sum and max values to ping-pong buffers
                reconfig_data_format(cb_cur_max, cb_cur_max);
                pack_reconfig_data_format(cb_prev_max);

                // PREV_MAX <- CUR_MAX
                move_block<true>(cb_cur_max, cb_prev_max, Sq_chunk_t);

                // PREV_SUM <- CUR_SUM
                move_block<true>(cb_cur_sum, cb_prev_sum, Sq_chunk_t);
        }

        /* END OF FLASH ATTENTION LOOP */

        /******************************************************************************
         *                      TREE REDUCTION LOGIC                                  *
         ******************************************************************************/
        /**
         * Tree reduction reduces the online softmax results in O(log n) rounds.
         *
         * For each round r (0 to num_active_rounds-1):
         *   - If children_per_round[r] != UINT32_MAX, receive from that child
         *   - Combine received data with local accumulator using softmax correction
         *
         * After all receives:
         *   - If is_tree_root: finalize (1/sum normalization) and output
         *   - Else: output intermediate results for writer to send to parent
         */
        // Tree reduction: receive from children and combine
        // Buffer state entering tree reduction:
        //   - cb_out_accumulate_im: local O (output accumulator)
        //   - cb_prev_max: local M (max of logits)
        //   - cb_prev_sum: local L (sum of exp)
        // Only receive from children that actually have data
        if (num_active_children > 0) {
            // Iterate through each round and receive from child if one exists AND has data
            for (uint32_t round = 0; round < num_active_rounds; ++round) {
                uint32_t child_id = active_children_per_round[round];
                if (child_id != UINT32_MAX) {
                    // Writer kernel handles the semaphore wait and data transfer to cb_m_in, cb_l_in, cb_out_o
                    // Data arrives in order: l, m, o

                    // Combine child with existing local/accumulated data
                    // Move child's L to cb_prev_sum_2 for correction
                    move_block_ool(cb_l_in, cb_prev_sum_2, Sq_chunk_t);
                    // Fused Softmax Correction
                    // * Fused Correction is a fused operation that performs the following steps:
                    // * 1. CUR_MAX = max(PREV_MAX, WORKER_MAX)
                    // * 2. EXP_MAX_DIFF_2 = exp((WORKER_MAX - CUR_MAX)*scale)
                    // * 3. PREV_SUM_2 *= EXP_MAX_DIFF_2
                    // * 4. EXP_MAX_DIFF = exp((PREV_MAX - CUR_MAX)*scale)
                    // * 5. PREV_SUM *= EXP_MAX_DIFF
                    // * 6. CUR_SUM = PREV_SUM_2 + PREV_SUM
                    correction_block<scale_fp32, vector_mode>(
                        cb_m_in,        // cb child max
                        cb_prev_sum_2,  // cb child sum
                        cb_cur_max,
                        cb_prev_max,
                        cb_cur_sum,
                        cb_prev_sum,
                        cb_exp_max_diff,
                        cb_exp_max_diff_2,
                        Sq_chunk_t);

                    // OUT_ACC_2 <- CHILD_OUT
                    move_block_ool(cb_out_o, cb_out_accumulate_im_2, out_chunk_tiles);

                    // OUT_ACC *= EXP_MAX_DIFF (scale local accumulator)
                    // OUT_ACC_2 *= EXP_MAX_DIFF_2 (scale child's accumulator)
                    mul_block_bcast_cols_inplace<Sq_chunk_t, vDHt>(cb_out_accumulate_im, cb_exp_max_diff);
                    mul_block_bcast_cols_inplace<Sq_chunk_t, vDHt>(cb_out_accumulate_im_2, cb_exp_max_diff_2);

                    // OUT_ACC = OUT_ACC + OUT_ACC_2
                    add_block_inplace<true>(cb_out_accumulate_im, cb_out_accumulate_im_2, out_chunk_tiles);

                    // Update prev buffers for next round
                    // PREV_MAX <- CUR_MAX
                    // PREV_SUM <- CUR_SUM
                    CircularBuffer(cb_prev_max).pop_front(Sq_chunk_t);
                    CircularBuffer(cb_m_in).pop_front(Sq_chunk_t);
                    move_block_ool(cb_cur_max, cb_prev_max, Sq_chunk_t);
                    move_block_ool(cb_cur_sum, cb_prev_sum, Sq_chunk_t);
                }
            }
        }

        // Finalize output based on tree role
        if (is_tree_root) {
            // Root node: perform final normalization and output
            // Determine which sum/max buffer to use based on whether we did tree reduction
            // If we had children with data, results are in cb_prev_sum/cb_prev_max after tree reduction
            // If single core (no children with data), results are in cb_cur_sum/cb_cur_max from FA loop

            /* SUM = 1.0 / SUM */
            reconfig_data_format(cb_prev_sum, cb_prev_sum);
            pack_reconfig_data_format(cb_prev_sum);

            // Handle attention sink here
            if constexpr (use_attention_sink) {
                // Use appropriate max buffer based on tree reduction
                uint32_t max_cb_for_sink = cb_prev_max;

                // m_new
                max_block<vector_mode>(cb_attention_sink, max_cb_for_sink, cb_cur_max, Sq_chunk_t);

                // exp(m - m_new)
                sub_exp_block<scale_fp32>(max_cb_for_sink, cb_cur_max, cb_exp_max_diff, Sq_chunk_t);

                // l -> l * exp(m - m_new)
                mul_block_inplace(cb_prev_sum, cb_exp_max_diff, Sq_chunk_t);

                // exp(sink - m_new)
                sub_exp_block<scale_fp32>(cb_attention_sink, cb_cur_max, cb_exp_max_diff_2, Sq_chunk_t);
                CircularBuffer(cb_cur_max).pop_front(Sq_chunk_t);

                // l -> l + exp(sink - m_new)
                add_block_inplace<true>(cb_prev_sum, cb_exp_max_diff_2, Sq_chunk_t);

                // O -> O * exp(m - m_new)
                mul_block_bcast_cols_inplace<Sq_chunk_t, vDHt>(cb_out_accumulate_im, cb_exp_max_diff);
            }

            // [sdpa_decode_lse] Export the root's final (m, l) before l is inverted. After the tree reduction
            // (or the single core's chunk loop) m sits in cb_prev_max and l in cb_prev_sum, Sq_chunk_t column tiles
            // each (column 0 holds the rows' values). Copy both without popping -- the stock normalization below
            // consumes them unchanged -- into cb_out_m / cb_out_l: a non-root core sends its partial (m, l) to its
            // parent through these two CBs, the root never used them. Same formats and tile shapes on both sides
            // (the statistics CBs), the same copy the non-root path does with move_block_ool.
            reconfig_data_format(cb_prev_max, cb_prev_max);
            pack_reconfig_data_format(cb_out_m);
            copy_block_keep_ool(cb_prev_max, cb_out_m, Sq_chunk_t);
            reconfig_data_format(cb_prev_sum, cb_prev_sum);
            pack_reconfig_data_format(cb_out_l);
            copy_block_keep_ool(cb_prev_sum, cb_out_l, Sq_chunk_t);

            reconfig_data_format(cb_prev_sum, cb_prev_sum);
            pack_reconfig_data_format(cb_prev_sum);
            recip_block_inplace(cb_prev_sum, Sq_chunk_t);

            /* OUT_ACC *= 1/SUM */
            reconfig_data_format(cb_out_accumulate_im, cb_prev_sum);
            pack_reconfig_data_format(cb_out_accumulate_im);

            // cb_prev_sum is consumed and popped by mul_block_bcast_cols_inplace
            mul_block_bcast_cols_inplace<Sq_chunk_t, vDHt>(cb_out_accumulate_im, cb_prev_sum);
            pack_reconfig_data_format(cb_out_final);

            // Pop the max buffer that still has data
            CircularBuffer(cb_prev_max).pop_front(Sq_chunk_t);

            // Untilize output to ROW MAJOR if input Q was also ROW MAJOR
            if constexpr (untilize_output) {
                // Unified untilize - auto-dispatches based on out_chunk_tiles vs DEST limit
                compute_kernel_lib::untilize<
                    out_chunk_tiles,
                    cb_out_accumulate_im,
                    cb_out_final,
                    compute_kernel_lib::untilize_config::InitUninitMode::InitAndUninit,
                    compute_kernel_lib::untilize_config::WaitMode::WaitBlock,
                    compute_kernel_lib::untilize_config::ReconfigureRegisterDatatypeMode::NoReconfigure>(
                    *dfb_out_acc, *dfb_out_final, 1);
            } else {
                // Move output to buffer for the writer
                move_block_ool(cb_out_accumulate_im, cb_out_final, out_chunk_tiles);
            }

        } else if (has_parent) {
            // Non-root node with parent: send intermediate results
            // We have data (checked at function start), so send it
            // After tree reduction (if any), results are in:
            //   - cb_out_accumulate_im: O
            //   - cb_prev_sum: L
            //   - cb_prev_max: M
            // Move O to output CB
            move_block_ool(cb_out_accumulate_im, cb_out_o, out_chunk_tiles);
            // Move M to output CB
            move_block_ool(cb_prev_max, cb_out_m, Sq_chunk_t);
            // Move L to output CB
            move_block_ool(cb_prev_sum, cb_out_l, Sq_chunk_t);
        }
    }

    // Free up cb_q_in after Q chunks
    CircularBuffer(cb_q_in).pop_front(q_chunk_tiles);
}

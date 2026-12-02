// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#define REDUCE_OP (PoolType::MAX)
#define REDUCE_DIM (ReduceDim::REDUCE_ROW)

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/tile_constants.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "compute_common.hpp"
#include "compute_streaming.hpp"
#include "cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/exp_fused_op_indexer.hpp"
#include "ttnn/operations/transformer/sdpa/device/kernels/ring_joint_derived_slots.hpp"

namespace ring_joint = ttnn::operations::transformer::sdpa::ring_joint;

void kernel_main() {
    constexpr uint32_t DHt = get_arg(args::DHt);
    constexpr uint32_t Sq_chunk_t = get_arg(args::Sq_chunk_t);
    constexpr uint32_t Sk_chunk_t = get_arg(args::Sk_chunk_t);
    constexpr uint32_t local_padded_N = get_arg(args::local_padded_N);
    constexpr uint32_t local_padded_Nt = get_arg(args::local_padded_Nt);
    constexpr uint32_t logical_n_ct = get_arg(args::logical_n_ct);
    constexpr uint32_t logical_nt_ct = get_arg(args::logical_nt_ct);
    constexpr uint32_t Lt = get_arg(args::Lt);
    constexpr uint32_t L = get_arg(args::L);
    constexpr uint32_t num_local_k_chunks = get_arg(args::num_local_k_chunks);
    constexpr uint32_t num_joint_k_chunks = get_arg(args::num_joint_k_chunks);
    constexpr uint32_t ring_size = get_arg(args::ring_size_ct);

    constexpr uint32_t qk_subblock_w = get_arg(args::qk_subblock_w);
    constexpr uint32_t qk_subblock_h = get_arg(args::qk_subblock_h);
    constexpr uint32_t out_subblock_w = get_arg(args::out_subblock_w);
    constexpr uint32_t out_subblock_h = get_arg(args::out_subblock_h);

    constexpr uint32_t scale_fp32 = get_arg(args::scale_fp32);
    constexpr bool use_streaming_compute = get_arg(args::use_streaming_compute) == 1;
    constexpr uint32_t global_n_partial_col = get_arg(args::global_n_partial_col);
    constexpr uint32_t joint_l_partial_col = get_arg(args::joint_l_partial_col);
    // Streamed Q (host fallback when resident Q does not fit L1): cb_q_in holds one chunk; every
    // pass reads at offset 0 and pops its chunk at pass end so the reader can load the next one.
    constexpr bool stream_q = get_arg(args::stream_q) == 1;
    // Multi-pass programs keep per-pass accumulator state in the L1 FIFO; single-pass programs
    // use the original persist-in-scratch path (no FIFO entry/exit cost per ring iteration).
    constexpr bool use_state_fifo = get_arg(args::use_state_fifo) == 1;
    // When set, logical_n_ct/logical_nt_ct are worst-case placeholders; live values arrive via the
    // reader's derived DFB. The host also defines HAS_LOGICAL_N_TENSOR then, and binds the derived DFB.
    constexpr bool has_logical_n_tensor = get_arg(args::has_logical_n_tensor) == 1;

    // Lightweight mask: all mask tiles live in cb_mask_in.
    // Layout: [neginf(0)] [global_n_partial?(1)] [joint_l_partial?(1 or 2)]
    // Only needed when any K/joint dimension has padding that doesn't fill a chunk.
    constexpr bool local_n_has_padding = local_padded_Nt % Sk_chunk_t != 0;
    constexpr bool global_n_has_padding =
        has_logical_n_tensor || (logical_n_ct % (Sk_chunk_t * tt::constants::TILE_HEIGHT) != 0);
    constexpr bool joint_has_padding = L > 0 && L % (Sk_chunk_t * tt::constants::TILE_HEIGHT) != 0;
    constexpr bool needs_lightweight_mask = local_n_has_padding || global_n_has_padding || joint_has_padding;

    // Tile presence must match the factory's CB sizing and the writer's generation order
    // (partial_tile_present is the one definition of that rule).
    constexpr bool has_global_n_partial_tile =
        ring_joint::partial_tile_present(global_n_partial_col, has_logical_n_tensor);
    constexpr uint32_t neginf_tile_idx = 0;
    constexpr uint32_t global_n_partial_tile_idx = has_global_n_partial_tile ? 1 : 0;
    constexpr uint32_t joint_l_partial_tile_idx =
        (joint_l_partial_col > 0) ? (1 + (has_global_n_partial_tile ? 1 : 0)) : 0;
    constexpr uint32_t total_mask_tiles = 1 + (has_global_n_partial_tile ? 1 : 0) + (joint_l_partial_col > 0 ? 1 : 0);

    // Head-serial passes: this core owns flat Q chunks q_base + p * q_stride for p in [0, q_count),
    // i.e. one chunk of head (p * grid_rows + my_row) per pass. See the program factory.
    const uint32_t q_base = get_arg(args::q_base);
    const uint32_t q_stride = get_arg(args::q_stride);
    const uint32_t q_count = get_arg(args::q_count);

    // Fused-op synchronization: ring size, this device's ring index, and its direction.
    const uint32_t ring_size_rt = get_arg(args::ring_size);
    const uint32_t ring_index = get_arg(args::ring_index);
    const uint32_t direction = get_arg(args::direction);
    RingSDPAOpIndexer fused_op_indexer = RingSDPAOpIndexer(ring_size_rt, ring_index, direction);

    constexpr uint32_t q_chunk_tiles = Sq_chunk_t * DHt;

    constexpr uint32_t cb_q_in = dfb::q_in;
    constexpr uint32_t cb_k_in = dfb::k_in;
    constexpr uint32_t cb_v_in = dfb::v_in;
    constexpr uint32_t cb_scale_in = dfb::scale_in;
    constexpr uint32_t cb_identity_scale_in = dfb::identity_scale_in;
    constexpr uint32_t cb_col_identity = dfb::col_identity;
    constexpr uint32_t cb_max_in = dfb::max_in;  // deferred norm: running max
    constexpr uint32_t cb_prev_out = dfb::prev_out;
    constexpr uint32_t cb_qk_im = dfb::qk_im;
    constexpr uint32_t cb_out_im_A = dfb::out_im_A;
    constexpr uint32_t cb_out_im_B = dfb::out_im_B;
    constexpr uint32_t cb_max_A = dfb::max_A;
    constexpr uint32_t cb_max_B = dfb::max_B;
    constexpr uint32_t cb_sum_A = dfb::sum_A;
    constexpr uint32_t cb_sum_B = dfb::sum_B;
    constexpr uint32_t cb_exp_max_diff = dfb::exp_max_diff;

    constexpr uint32_t cb_out = dfb::out;
    constexpr uint32_t cb_max_out = dfb::max_out;  // deferred norm: running max

    // Streaming compute uses a 1-tile recip scratch for normalize_row_streaming.
    // (cb_scale_in is a separate buffer in ring joint SDPA, unlike regular SDPA.)
    constexpr uint32_t cb_recip_scratch = dfb::recip_scratch;

    // Deferred norm: sum save/restore buffers for multi Q-chunk DRAM round-trip. This op runs every pass with
    // q_per_core == 1, so it never touches sum_out or signal; they are placeholder buffers.
    constexpr uint32_t cb_sum_out = dfb::sum_out;
    constexpr uint32_t cb_sum_in = dfb::sum_in;
    constexpr uint32_t cb_signal = dfb::signal;

#ifdef NEEDS_LIGHTWEIGHT_MASK
    constexpr uint32_t cb_mask_in = dfb::mask_in;
#else
    // No mask buffer: sdpa_ring_v2 does not touch its mask operand when needs_lightweight_mask is false.
    constexpr uint32_t cb_mask_in = dfb::sum_out;  // placeholder
#endif

    // div_up: the last local chunk may be partial (padded Q rows). Matches the factory's
    // num_q_chunks so flat-id decoding stays consistent across host and kernels.
    constexpr uint32_t num_q_chunks =
        (local_padded_Nt + Sq_chunk_t - 1) / Sq_chunk_t + (Lt + Sq_chunk_t - 1) / Sq_chunk_t;

    // Live length from the reader's derived CB, read ONCE so this kernel and the reader derive their
    // chunk-skip decisions from the same single DRAM read. Must precede compute_kernel_hw_startup:
    // read_tile_value rendezvouses UNPACK -> MATH/PACK through the mailboxes, and reading it after
    // hw startup / matmul_init returns garbage.
    uint32_t logical_n = logical_n_ct;
    uint32_t logical_nt = logical_nt_ct;
    uint32_t global_n_partial_col_live = global_n_partial_col;
#ifdef HAS_LOGICAL_N_TENSOR
    {
        DataflowBuffer cb_derived_obj(dfb::derived);
        cb_derived_obj.wait_front(1);
        constexpr uint32_t kDerivedTile = 0;
        logical_nt = cb_derived_obj.read_tile_value<uint32_t>(kDerivedTile, ring_joint::kDerivedLogicalNt);
        global_n_partial_col_live =
            cb_derived_obj.read_tile_value<uint32_t>(kDerivedTile, ring_joint::kDerivedGlobalNPartialCol);
        cb_derived_obj.pop_front(1);
        // Recover the element count: exact inverse of the reader's (logical_nt, partial_col) derivation.
        logical_n = (logical_nt == 0)
                        ? 0u
                        : ((logical_nt - 1) * ring_joint::kTileHeight +
                           (global_n_partial_col_live == 0 ? ring_joint::kTileHeight : global_n_partial_col_live));
    }
#endif

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q_in, cb_k_in, cb_qk_im);
    matmul_init(cb_q_in, cb_k_in);

    DataflowBuffer cb_identity_scale_in_obj(dfb::identity_scale_in);

    // Wait once for identity scale; streaming v2 removes per-call waits inside reduce_c_row_group.
    cb_identity_scale_in_obj.wait_front(1);

    // Wait for all lightweight mask tiles once before the ring loop.
    // Writer generates them once and they stay permanently fronted.
#ifdef NEEDS_LIGHTWEIGHT_MASK
    static_assert(needs_lightweight_mask, "the host and the kernel disagree on the lightweight mask");
    DataflowBuffer cb_mask_in_obj(dfb::mask_in);
    cb_mask_in_obj.wait_front(total_mask_tiles);
#else
    static_assert(!needs_lightweight_mask, "the host and the kernel disagree on the lightweight mask");
#endif

    // Precompute padded tile counts that are constant across ring iterations
    constexpr uint32_t local_n_padded_tiles =
        (local_padded_Nt % Sk_chunk_t != 0) ? (Sk_chunk_t - (local_padded_Nt % Sk_chunk_t)) : 0;
    constexpr uint32_t joint_n_padded_tiles = (Lt % Sk_chunk_t != 0) ? (Sk_chunk_t - (Lt % Sk_chunk_t)) : 0;

    // Fixed scratch halves for the within-pass ping-pong. Unlike the single-head path these are
    // never rewritten: cross-ring-iteration state lives in the L1 state FIFO
    // ({cb_sum_in, cb_max_in, cb_prev_out}), one entry per pass, so every pass
    // starts from the same scratch roles. See sdpa_ring_v2's use_l1_state_fifo.
    RingAccumulatorState scratch_state = {
        {cb_sum_A, cb_max_A, cb_out_im_A},  // prev-scratch
        {cb_sum_B, cb_max_B, cb_out_im_B},  // cur-scratch
    };

    const uint32_t last_active_ring_iter =
        find_last_active_ring_iter(fused_op_indexer.seq, local_padded_Nt, logical_nt, L);

    // First iteration that does work inits accumulators — not necessarily iter 0 (a fully-pad own
    // shard skips it).
    bool seen_active_iter = false;

    for (uint32_t ring_iter = 0; ring_iter < ring_size; ++ring_iter) {
        uint32_t ring_id = fused_op_indexer.get_next_ring_id_and_sync();
        const bool do_joint_kv = ring_id == ring_size - 1;
        const uint32_t num_kv_chunks = do_joint_kv ? num_local_k_chunks + num_joint_k_chunks : num_local_k_chunks;

        // First, find out if this ring iter processes any KV chunks.
        const uint32_t ring_iter_kv_start_tile = ring_id * local_padded_Nt;
        const bool ring_iter_processes_KV_chunks = ring_iter_kv_start_tile < logical_nt;
        const bool ring_iter_does_work = ring_iter_processes_KV_chunks || (do_joint_kv && L != 0);

        if (!ring_iter_does_work) {
            continue;
        }

        const int32_t global_n_within_ring_iter = logical_n - ring_id * local_padded_N;
        // Note the > and <=. This means there is real length of logical_n within this ring iter.
        const bool global_n_is_within_ring_iter =
            global_n_within_ring_iter > 0 && global_n_within_ring_iter <= (int32_t)local_padded_N;
        const bool global_n_needs_masking = global_n_within_ring_iter % (Sk_chunk_t * tt::constants::TILE_HEIGHT) != 0;
        const bool ring_iter_needs_global_n_mask = global_n_is_within_ring_iter && global_n_needs_masking;
        const uint32_t global_n_mask_chunk_id = global_n_within_ring_iter / (Sk_chunk_t * tt::constants::TILE_HEIGHT);

        // LOCAL N MASK
        const bool local_n_needs_masking = local_padded_Nt % Sk_chunk_t != 0;
        const uint32_t local_n_mask_chunk_id = local_padded_Nt / Sk_chunk_t;

        // JOINT L MASK
        const bool joint_n_needs_masking = L % (Sk_chunk_t * tt::constants::TILE_HEIGHT) != 0;
        const bool ring_iter_needs_joint_n_mask = joint_n_needs_masking && do_joint_kv;
        const uint32_t joint_n_mask_chunk_id = L / (Sk_chunk_t * tt::constants::TILE_HEIGHT);

        // Build lightweight mask context for this ring iteration
        LightweightMaskContext lw_mask;
        lw_mask.neginf_tile_idx = neginf_tile_idx;
        lw_mask.local_n_padded_tiles = local_n_padded_tiles;
        lw_mask.joint_n_padded_tiles = joint_n_padded_tiles;
        lw_mask.global_n_partial_col = global_n_partial_col_live;
        lw_mask.joint_l_partial_col = joint_l_partial_col;
        lw_mask.global_n_partial_tile_idx = global_n_partial_tile_idx;
        lw_mask.joint_l_partial_tile_idx = joint_l_partial_tile_idx;
        if (ring_iter_needs_global_n_mask) {
            const uint32_t unpadded_in_chunk = global_n_within_ring_iter % (Sk_chunk_t * tt::constants::TILE_HEIGHT);
            const uint32_t valid_tiles =
                (unpadded_in_chunk + tt::constants::TILE_HEIGHT - 1) / tt::constants::TILE_HEIGHT;
            lw_mask.global_n_padded_tiles = Sk_chunk_t - valid_tiles;
        }

        const bool is_last_ring_iter = (ring_iter == last_active_ring_iter);
        const bool is_first_active_iter = !seen_active_iter;
        static_assert(use_streaming_compute, "Streaming compute must be enabled for ring joint SDPA");

        // Serial passes over this row's heads, same order as the reader and writer. Each pass is a
        // single-Q-chunk sdpa_ring_v2 call (q_per_core == 1), so every L1-residency property of the
        // single-head path holds per pass; the only per-pass state is which Q chunk it reads from
        // cb_q_in (q_base_tiles) and which L1 FIFO entry it merges (handled inside sdpa_ring_v2).
        for (uint32_t pass = 0; pass < q_count; ++pass) {
            const uint32_t global_q_chunk = q_base + pass * q_stride;
            sdpa_ring_v2<
                Sq_chunk_t,
                Sk_chunk_t,
                0,  // Skt — not used for ring
                DHt,
                DHt,  // vDHt = DHt for ring
                scale_fp32,
                qk_subblock_h,
                qk_subblock_w,
                out_subblock_h,  // qktv_subblock_h
                out_subblock_w,  // qktv_subblock_w
                cb_q_in,
                cb_k_in,
                cb_v_in,
                cb_qk_im,
                cb_identity_scale_in,
                cb_exp_max_diff,
                cb_col_identity,
                cb_recip_scratch,
                cb_mask_in,
                cb_scale_in,
                cb_max_in,
                cb_max_out,
                cb_prev_out,
                cb_out,
                cb_out,  // cb_normalized_out — output goes directly to cb_out
                cb_sum_out,
                cb_sum_in,
                cb_signal,
                needs_lightweight_mask,
                false,  // is_causal_sdpa
                false,  // is_balanced_sdpa
                false,  // chunked_enabled
                local_padded_Nt,
                local_padded_Nt,  // q_local_padded_Nt
                0,                // chunk_size_t
                global_n_has_padding,
                local_n_has_padding,
                joint_has_padding,
                false,            // straddle_mask_enabled
                use_state_fifo>(  // use_l1_state_fifo — single-pass programs keep the scratch path
                global_q_chunk,
                global_q_chunk + 1,
                num_kv_chunks,
                num_q_chunks,
                ring_iter,
                ring_id,
                num_local_k_chunks,
                logical_nt,
                ring_iter_needs_global_n_mask,
                ring_iter_needs_joint_n_mask,
                local_n_needs_masking,
                global_n_mask_chunk_id,
                local_n_mask_chunk_id,
                joint_n_mask_chunk_id,
                scratch_state,
                is_last_ring_iter,
                /*q_per_core=*/1,
                lw_mask,
                /*skip_first_half_q=*/false,
                /*use_zigzag_balancing=*/false,
                ChunkedContext{},
                is_first_active_iter,
                /*logical_lt=*/0,
                /*q_base_tiles=*/stream_q ? 0u : pass * q_chunk_tiles);

            if constexpr (stream_q) {
                // This pass's chunk is spent; free the slot so the reader can load the next pass's
                // chunk. Uniform on every core (q_count == 1 rows re-read too).
                sdpa_cb_pop_front_out_of_line(cb_q_in, q_chunk_tiles);
            }
        }

        if constexpr (!stream_q && use_state_fifo) {
            // All q_count Q chunks stay resident in cb_q_in for the whole op (each read once, on the
            // first active ring iteration) and are popped together once the last pass has consumed
            // them. On the scratch path (!use_state_fifo) sdpa_ring_v2 pops the single resident
            // chunk itself on the last ring iteration — popping here too would double-pop.
            if (is_last_ring_iter) {
                sdpa_cb_pop_front_out_of_line(cb_q_in, q_count * q_chunk_tiles);
            }
        }

        seen_active_iter = true;
    }
}

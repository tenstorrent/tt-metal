// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// This kernel reconfigs ~30x; force the Src zero-flag DEFAULT configurator out-of-line (one shared copy
// reached by a call at each reconfig/init site, instead of an inlined fast path at every one) to reclaim
// kernel-config-buffer space. Must be defined before the compute API includes. Perf-neutral (init-time only).
#define LLK_ZEROFLAG_OUTLINE 1

#include <cstdint>
#include <utility>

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
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "ttnn/operations/experimental/quasar/transformer/sdpa_decode/device/kernels/rt_args_common.hpp"
#include "ttnn/operations/experimental/quasar/transformer/sdpa_decode/device/kernels/compute/compute_common.hpp"
#include "api/compute/pack_untilize.h"
constexpr uint32_t MAX_PACK_UNTILIZE_WIDTH = 8;
#include "ttnn/kernel_lib/tilize_helpers.hpp"
#include "ttnn/kernel_lib/untilize_helpers.hpp"

// Pops a constant the writer pushed once and compute read by index without popping. dummy_unpack orders the
// pop after the wait on Quasar (a bare wait_front -> pop_front traps the unpacker).
template <typename DFB>
ALWI void release_writer_constant(DFB& dfb, uint32_t num_tiles) {
    dfb.wait_front(num_tiles);
    dummy_unpack(dfb.get_id());
    dfb.pop_front(num_tiles);
}

void kernel_main() {
    // Quasar: reset the packer-operand tracker so the first pack of this launch re-inits the packer
    // descriptor regardless of any value left over from a prior launch. No-op on WH/BH.
    sdpa_pack_operand_tracker_reset();

    // Compile time arguments

    // Input dimensions in tiles
    constexpr auto St = get_arg(args::St);
    constexpr auto DHt = get_arg(args::DHt);
    constexpr auto vDHt = get_arg(args::vDHt);
    constexpr auto Sq_chunk_t = get_arg(args::Sq_chunk_t);
    constexpr auto Sk_chunk_t = get_arg(args::Sk_chunk_t);

    // Matmul configs
    constexpr auto qk_in0_block_w = get_arg(args::qk_in0_block_w);
    constexpr auto qk_subblock_w = get_arg(args::qk_subblock_w);
    constexpr auto qk_subblock_h = get_arg(args::qk_subblock_h);
    constexpr auto qk_in0_num_subblocks = get_arg(args::qk_in0_num_subblocks);
    constexpr auto qk_in1_num_subblocks = get_arg(args::qk_in1_num_subblocks);
    constexpr auto qk_num_blocks = get_arg(args::qk_num_blocks);
    constexpr auto out_in0_block_w = get_arg(args::out_in0_block_w);
    constexpr auto out_subblock_w = get_arg(args::out_subblock_w);
    constexpr auto out_subblock_h = get_arg(args::out_subblock_h);
    constexpr auto out_in0_num_subblocks = get_arg(args::out_in0_num_subblocks);
    constexpr auto out_in1_num_subblocks = get_arg(args::out_in1_num_subblocks);
    constexpr auto out_num_blocks = get_arg(args::out_num_blocks);
    constexpr auto num_cores_per_head = get_arg(args::num_cores_per_head);
    constexpr auto num_heads_per_core = get_arg(args::num_heads_per_core);

    // Attention-specific parameters
    constexpr auto max_dynamic_chunk_size = get_arg(args::max_dynamic_chunk_size);
    constexpr auto q_heads_parallel_factor = get_arg(args::q_heads_parallel_factor);
    constexpr bool use_half_tile = get_arg(args::use_half_tile);
    constexpr auto scale_fp32 = get_arg(args::scale_fp32);
    constexpr auto sliding_window_size = get_arg(args::sliding_window_size);
    constexpr auto num_tree_reduction_rounds = get_arg(args::num_tree_reduction_rounds);
    constexpr auto original_block_size = get_arg(args::original_block_size);

#ifdef IS_CAUSAL
    constexpr bool is_causal = true;
#else
    constexpr bool is_causal = false;
#endif
#ifdef USE_ATTENTION_MASK
    constexpr bool use_attention_mask = true;
#else
    constexpr bool use_attention_mask = false;
#endif
    constexpr bool has_block_padding = original_block_size > 0 && original_block_size < 32;

    constexpr uint32_t q_chunk_tiles = Sq_chunk_t * DHt;
    constexpr uint32_t out_chunk_tiles = Sq_chunk_t * vDHt;

    // DFB accessors (each exists only where the host bound it — see #ifdef gates).
    constexpr auto dfb_q_in = dfb::q_in;
    constexpr auto dfb_k_in = dfb::k_in;
    constexpr auto dfb_v_in = dfb::v_in;
    constexpr auto dfb_mask_in = dfb::mask_in;
#ifdef SLIDING_WINDOW
    constexpr auto dfb_sliding_window_mask_in = dfb::sliding_window_mask_in;
#endif
#ifdef HAS_BLOCK_PADDING
    constexpr auto dfb_block_pad_mask = dfb::block_pad_mask;
#endif
#ifdef USE_ATTENTION_SINK
    constexpr auto dfb_attention_sink = dfb::attention_sink;
#endif
    constexpr auto dfb_identity_scale_in = dfb::identity_scale_in;
    constexpr auto dfb_m_in = dfb::m_in;
    constexpr auto dfb_l_in = dfb::l_in;
#ifdef TILIZE_Q
    constexpr auto dfb_q_rm = dfb::q_rm;
#endif
#ifdef USE_CUR_POS_TENSOR
    // #44366: compute reads cur_pos from compute_cur_pos (writer reads writer_cur_pos)
    // — see reader_decode_all.cpp.
    constexpr auto dfb_cur_pos = dfb::cur_pos;
#endif

    constexpr auto dfb_qk_im = dfb::qk_im;
    constexpr auto dfb_out_im = dfb::out_im;
    constexpr auto dfb_out_accumulate_im = dfb::out_accumulate_im;
    // Max ping-pong: two separate DFBs (each depth statistics_tiles). cur_max and prev_max are distinct
    // physical buffers whose roles alternate by pointer swap each chunk/round. Merging these into
    // one 2-deep DFB with a cur-offset read is NOT correct multi-chunk: the offset read (fifo_rd_ptr +
    // page_size*tile_index, no ring wrap) desyncs once the ring rotates off base, and reduce_c's prev==out
    // in-place eltwise-max hits a self-aliasing hazard. Kept split (like the prefill sdpa sibling).
    constexpr auto dfb_max_1 = dfb::max_1;
    constexpr auto dfb_max_2 = dfb::max_2;
    // Merged sum buffer (depth 2*statistics_tiles): sum_1/sum_2 collapsed into one DFB to free an
    // intra-Tensix tile-counter slot (Quasar caps at 8). cur_sum and prev_sum alias this one buffer.
    // Within a chunk the "prev" sum block sits at the ring front [0, Sq_chunk_t); reduce_c /
    // correction_block append the freshly computed "cur" block behind it [Sq_chunk_t, 2*Sq_chunk_t) via
    // reserve_back and read prev at the front (no change). The multi-chunk running-sum update
    // (fma_block_merged_sum) reads prev@front + cur@offset from that contiguous layout in one fused pass
    // (sum = cur + prev*exp_max_diff) and RE-BASES the ring: it pops BOTH prev and cur and re-pushes the
    // running sum as the single contiguous front block, leaving rd_ptr at the buffer base for the next
    // chunk, so no copy of cur into prev follows it (an extra rotation would desync the next chunk's cur
    // offset read, which has no ring wrap). Sum has no reduce_c prev==out hazard (do_eltwise=false).
    constexpr auto dfb_sum = dfb::sum;
    constexpr auto dfb_exp_max_diff = dfb::exp_max_diff;

    constexpr auto dfb_out_o = dfb::out_o;
    constexpr auto dfb_out_worker = dfb::out_worker;
    constexpr auto dfb_out_m = dfb::out_m;
    constexpr auto dfb_out_l = dfb::out_l;
    constexpr auto dfb_out_final = dfb::out;

#ifdef TILIZE_Q
    constexpr bool untilize_output = true;
#else
    constexpr bool untilize_output = false;
#endif

    // Runtime arguments

    // Idle core: get_arg(args::do_reduce) is 0 or 1 for active cores; 65 is out of range and marks an
    // idle core (no assigned work). Exit before touching any buffer.
    if (get_arg(args::do_reduce) == 65) {
        return;
    }

    const bool do_reduce = get_arg(args::do_reduce) == 1;
    const bool apply_mask_at_last_chunk = do_reduce && is_causal;
    const bool do_output = get_arg(args::do_output) == 1;
    const uint32_t cur_head = get_arg(args::cur_head);
    const uint32_t cur_batch = get_arg(args::cur_batch);
    const uint32_t core_num_in_reduce = get_arg(args::core_num_in_reduce);
    const uint32_t core_num_in_output = get_arg(args::core_num_in_output);
    const uint32_t cur_pos_arg = get_arg(args::cur_pos_arg);

    // Tree reduction runtime arguments
    const bool is_tree_root = get_arg(args::is_tree_root) == 1;
    const uint32_t parent_core_in_group = get_arg(args::parent_core_in_group);
    const uint32_t send_at_round = get_arg(args::send_at_round);
    const uint32_t num_children = get_arg(args::num_children);
    const uint32_t my_active_rounds = get_arg(args::my_active_rounds);
    const bool has_parent = parent_core_in_group != UINT32_MAX;

    // Read children_per_round array
    uint32_t children_per_round[MAX_TREE_REDUCTION_ROUNDS] = {
        get_arg(args::children_per_round_0),
        get_arg(args::children_per_round_1),
        get_arg(args::children_per_round_2),
        get_arg(args::children_per_round_3),
        get_arg(args::children_per_round_4),
        get_arg(args::children_per_round_5)};

    // Get cur_pos
    constexpr uint32_t cur_pos_base = St * 32 - 1;
    uint32_t cur_pos = cur_pos_base;  // default to non-causal, which we do attention on the entire kv cache. In this
                                      // case we set cur_pos to the last position
    if constexpr (is_causal) {
        // using UINT32_MAX as a flag to indicate that cur_pos is not provided as a list
        if (cur_pos_arg != UINT32_MAX) {
            cur_pos = cur_pos_arg;
        } else {
#ifdef USE_CUR_POS_TENSOR
            // Read cur_pos from the DFB using mailbox-based synchronization (issue #27979).
            DataflowBuffer dfb_cur_pos_buf(dfb_cur_pos);
            dfb_cur_pos_buf.wait_front(1);
            cur_pos = ckernel::read_tile_value(dfb_cur_pos, 0, cur_batch / q_heads_parallel_factor);
            // read_tile_value is a plain L1 load (no UNPACR), so this wait_front->pop_front
            // is bare; dummy_unpack issues an UNPACR_NOP that orders POP after WAIT.
            dummy_unpack(dfb_cur_pos);
            dfb_cur_pos_buf.pop_front(1);
#endif
        }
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
    auto [PSt, k_num_chunks, k_chunk_start, k_chunk_end, window_start_unaligned, window_start_chunk] =
        get_workload_for_core(
            cur_pos,
            cur_batch,
            core_num_in_reduce,
            num_cores_per_head,
            k_chunk_size_dynamic,
            sliding_window_size > 0 ? std::optional<uint32_t>(sliding_window_size) : std::nullopt);

    // Check if this core has local data to process
    const bool has_local_data = (k_chunk_start != k_chunk_end);

    // Cores without data don't participate in tree reduction at all
    // They just exit early - no sending, no receiving
    if (!has_local_data) {
        return;
    }

    // One owning DataflowBuffer per DFB for the whole kernel; helpers take them by reference.
    DataflowBuffer dfb_q_in_buf(dfb_q_in);
    DataflowBuffer dfb_k_in_buf(dfb_k_in);
    DataflowBuffer dfb_v_in_buf(dfb_v_in);
    DataflowBuffer dfb_mask_in_buf(dfb_mask_in);
#ifdef SLIDING_WINDOW
    DataflowBuffer dfb_sliding_window_mask_in_buf(dfb_sliding_window_mask_in);
#endif
#ifdef HAS_BLOCK_PADDING
    DataflowBuffer dfb_block_pad_mask_buf(dfb_block_pad_mask);
#endif
#ifdef USE_ATTENTION_SINK
    DataflowBuffer dfb_attention_sink_buf(dfb_attention_sink);
#endif
    DataflowBuffer dfb_identity_scale_in_buf(dfb_identity_scale_in);
    DataflowBuffer dfb_m_in_buf(dfb_m_in);
    DataflowBuffer dfb_l_in_buf(dfb_l_in);
    DataflowBuffer dfb_qk_im_buf(dfb_qk_im);
    DataflowBuffer dfb_out_im_buf(dfb_out_im);
    DataflowBuffer dfb_out_accumulate_im_buf(dfb_out_accumulate_im);
    DataflowBuffer dfb_max_1_buf(dfb_max_1);
    DataflowBuffer dfb_max_2_buf(dfb_max_2);
    DataflowBuffer dfb_sum_buf(dfb_sum);
    DataflowBuffer dfb_exp_max_diff_buf(dfb_exp_max_diff);
    DataflowBuffer dfb_out_o_buf(dfb_out_o);
    DataflowBuffer dfb_out_worker_buf(dfb_out_worker);
    DataflowBuffer dfb_out_m_buf(dfb_out_m);
    DataflowBuffer dfb_out_l_buf(dfb_out_l);
    DataflowBuffer dfb_out_final_buf(dfb_out_final);
    // The zero tile is entry 1 of identity_scale_in (entry 0 is the reduce scaler); see matmul_blocks.
    auto& dfb_zero_in_buf = dfb_identity_scale_in_buf;
    // Reuse compute-local buffers after the flash loop to stay within Quasar's eight-counter limit:
    // QK holds the child correction factor, which the following multiply consumes.
#ifdef ARCH_QUASAR
    auto& dfb_exp_max_diff_2_buf = dfb_qk_im_buf;
#else
    auto& dfb_exp_max_diff_2_buf = dfb_out_m_buf;
#endif

    // Determine which children actually participate in reduction (based on chunk allocation)
    // A child at core_num is active or has data if core_num < k_num_chunks
    // E.g. k_num_chunks = 2, num_cores_per_head = 4
    // | core 0 | core 1 | core 2 | core 3 |
    //   chunk 0  chunk 1   NA       NA
    // core 0 would have core 1 and core 2 as children, but only core 1 is active to perform reduction with
    uint32_t num_active_children = 0;
    uint32_t active_children_per_round[MAX_TREE_REDUCTION_ROUNDS];
    uint32_t num_active_rounds = 0;

    for (uint32_t r = 0; r < MAX_TREE_REDUCTION_ROUNDS; ++r) {
        uint32_t child_id = children_per_round[r];
        if (child_id != UINT32_MAX && child_id < k_num_chunks) {
            // This child has data
            active_children_per_round[r] = child_id;
            num_active_children++;
            num_active_rounds = r + 1;
        } else {
            active_children_per_round[r] = UINT32_MAX;
        }
    }

    // We tilize input Q if it is in ROW MAJOR layout
#ifdef TILIZE_Q
    {
        DataflowBuffer dfb_q_rm_buf(dfb_q_rm);
        compute_kernel_hw_startup(dfb_q_rm, dfb_q_in);
        // Keep InitAndUninit: the helper picks fast- vs regular-tilize at compile time and its
        // teardown must match (fast_tilize_uninit vs tilize_uninit). tilize_q with a FULL-tile Q
        // (use_half_tile==false, e.g. >16 heads) can take the fast-tilize path, so we must not
        // hand-roll the uninit here.
        compute_kernel_lib::tilize<
            q_chunk_tiles,
            dfb_q_rm,
            dfb_q_in,
            compute_kernel_lib::tilize_config::InitUninitMode::InitAndUninit,
            compute_kernel_lib::tilize_config::WaitMode::WaitBlock,
            compute_kernel_lib::tilize_config::ReconfigureRegisterDatatypeMode::NoReconfigure>(
            dfb_q_rm_buf, dfb_q_in_buf, 1);
        matmul_init(dfb_q_in, dfb_k_in);
        // #49266: The Q tilize runs on SrcA; on galaxy Q is a half-tile (num_faces=2), and
        // tilize_uninit correctly restores SrcA to Q's geometry. But the QK matmul reads operands
        // REVERSED (SrcA <- in1 = dfb_k_in, num_faces=4), and the per-k_chunk reconfig below is
        // IGNORE (format-only). Reprogram SrcA/SrcB tile geometry ONCE here for the matmul
        // operands (is_tile_dim_reconfig_en=true) so K is unpacked with the correct num_faces.
        // One-time, not per-chunk: nothing after this re-establishes Q's geometry on SrcA (K and V
        // are both full tiles), so the per-chunk reconfig can stay IGNORE. Without this, SrcA stays
        // at num_faces=2 and the matmul reads K wrong -> Top-1 0%. (Full-tile Q: this is a no-op
        // re-assert of num_faces=4.)
        reconfig_full_operand(dfb_k_in, dfb_q_in);
    }
#else
    {
        compute_kernel_hw_startup<SrcOrder::Reverse>(dfb_q_in, dfb_k_in, dfb_qk_im);
        matmul_init(dfb_q_in, dfb_k_in);
    }
#endif
    dfb_q_in_buf.wait_front(q_chunk_tiles);

    // Wait for block padding mask (generated once by writer, reused every chunk without popping)
#ifdef HAS_BLOCK_PADDING
    {
        uint32_t block_pad_mask_tiles = Sq_chunk_t * Sk_chunk_t_dynamic;
        dfb_block_pad_mask_buf.wait_front(block_pad_mask_tiles);
    }
#endif

    // Define dynamic matmul configs
#ifdef DYNAMIC_CHUNK_SIZE
    const uint32_t qk_subblock_h_dynamic = 1;
    const uint32_t qk_subblock_w_dynamic = Sk_chunk_t_dynamic;  // Guaranteed < DST
    const uint32_t qk_in0_num_subblocks_dynamic = 1;
    const uint32_t qk_in1_num_subblocks_dynamic = 1;
    const uint32_t out_in0_block_w_dynamic = Sk_chunk_t_dynamic;
    const uint32_t out_num_blocks_dynamic = 1;
    const uint32_t qk_chunk_tiles_dynamic = Sq_chunk_t * Sk_chunk_t_dynamic;
#else
    constexpr uint32_t qk_subblock_h_dynamic = qk_subblock_h;
    constexpr uint32_t qk_subblock_w_dynamic = qk_subblock_w;
    constexpr uint32_t qk_in0_num_subblocks_dynamic = qk_in0_num_subblocks;
    constexpr uint32_t qk_in1_num_subblocks_dynamic = qk_in1_num_subblocks;
    constexpr uint32_t out_in0_block_w_dynamic = out_in0_block_w;
    constexpr uint32_t out_num_blocks_dynamic = out_num_blocks;
    constexpr uint32_t qk_chunk_tiles_dynamic = Sq_chunk_t * Sk_chunk_t;
#endif

    // - VectorMode::RC is equivalent to 32x32 tiles
    // - VectorMode::R is equivalent to 16x32 tiles
    // NOTE: Using VectorMode::RC for 16x32 tiles will be correct accuracy, just slower due to unnecessary math
    constexpr VectorMode vector_mode = use_half_tile ? VectorMode::R : VectorMode::RC;

    // The last K chunk runs only over its tiles that hold positions <= cur_pos (reader and writer agree).
    constexpr bool shorten_tail =
        shorten_k_tail(Sq_chunk_t, num_heads_per_core, sliding_window_size, is_causal, use_attention_mask);
    const uint32_t Sk_tail_t = shorten_tail
                                   ? get_tail_Sk_chunk_t<Sk_chunk_t, has_block_padding>(cur_pos, Sk_chunk_t_dynamic)
                                   : Sk_chunk_t_dynamic;

    // We set up Ping Pong intermediate buffers between loops.
    // max is a two-buffer ping-pong: cur and prev are distinct DFBs whose pointers swap each chunk.
    auto* dfb_cur_max = &dfb_max_1_buf;
    auto* dfb_prev_max = &dfb_max_2_buf;
    // sum is a single merged buffer: cur and prev alias the same DFB (prev at front, cur behind). The
    // running-sum update re-bases the ring each chunk.
    auto* dfb_cur_sum = &dfb_sum_buf;
    auto* dfb_prev_sum = &dfb_sum_buf;

    // Loop through all heads assigned to core
    for (uint32_t cur_head_work = 0; cur_head_work < num_heads_per_core; ++cur_head_work) {
        // Reset ping-pong buffer assignments at the start of each head iteration
        dfb_cur_max = &dfb_max_1_buf;
        dfb_prev_max = &dfb_max_2_buf;
        dfb_cur_sum = &dfb_sum_buf;
        dfb_prev_sum = &dfb_sum_buf;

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
         * @tparam qk_num_blocks - QK number of blocks
         * @tparam out_in0_block_w - Output matmul block width (dynamic)
         * @tparam out_subblock_w - Output matmul subblock width
         * @tparam out_subblock_h - Output matmul subblock height
         * @tparam out_in0_num_subblocks - Output input0 subblocks
         * @tparam out_in1_num_subblocks - Output input1 subblocks
         * @tparam out_num_blocks - Output number of blocks (dynamic)
         * @tparam is_causal - Whether to use causal attention (if mask is applied)
         * @tparam use_attention_mask - Whether to use attention mask for non-causal attention
         *
         * Circular Buffer Parameters:
         * @tparam dfb_q_in - Query input buffer
         * @tparam dfb_k_in - Key input buffer
         * @tparam dfb_v_in - Value input buffer
         * @tparam dfb_mask_in - Mask input buffer
         * @tparam dfb_scale_in - Scale input buffer
         * @tparam dfb_identity_scale_in - Identity scale buffer
         * @tparam dfb_qk_im - QK intermediate buffer
         * @tparam dfb_out_im - Output intermediate buffer
         * @tparam dfb_out_accumulate_im - Output accumulate buffer
         * @tparam dfb_cur_max - Current max buffer
         * @tparam dfb_prev_max - Previous max buffer
         * @tparam dfb_cur_sum - Current sum buffer
         * @tparam dfb_prev_sum - Previous sum buffer
         * @tparam dfb_exp_max_diff - Exp max diff buffer
         * @tparam dfb_out_o - Output O buffer
         * @tparam dfb_out_m - Output M buffer
         * @tparam dfb_out_l - Output L buffer
         *
         * Runtime Parameters:
         * @param k_chunk_start - Start index of key chunk
         * @param k_chunk_end - End index of key chunk
         * @param do_reduce - Whether to perform reduction
         * @param qk_chunk_tiles - Number of QK chunk tiles (dynamic)
         * @param out_chunk_tiles - Number of output chunk tiles
         */
        /* START OF FLASH ATTENTION LOOP */
        // The running output and the chunk output swap buffers each lazy-softmax step (see below).
        auto* dfb_acc = &dfb_out_accumulate_im_buf;
        auto* dfb_im = &dfb_out_im_buf;
        auto* dfb_out_mm = dfb_acc;

        // Loop through all K chunks
        for (uint32_t k_chunk = k_chunk_start; k_chunk < k_chunk_end; ++k_chunk) {
            const bool is_tail = shorten_tail && k_chunk == k_num_chunks - 1;
            const uint32_t Sk_cur = is_tail ? Sk_tail_t : Sk_chunk_t_dynamic;
            const uint32_t qk_chunk_tiles_cur = is_tail ? Sk_tail_t : qk_chunk_tiles_dynamic;
            const uint32_t qk_subblock_w_cur =
                is_tail ? std::min<uint32_t>(Sk_tail_t, qk_subblock_w_dynamic) : qk_subblock_w_dynamic;
            const uint32_t qk_in1_num_subblocks_cur =
                is_tail ? Sk_tail_t / qk_subblock_w_cur : qk_in1_num_subblocks_dynamic;
            // Reconfig register DF
            reconfig_data_format(dfb_k_in, dfb_q_in);

            // OPTIMIZATION: Add the attention mask directly on top of DST if chunk sizes are dynamic
#ifdef DYNAMIC_CHUNK_SIZE
            bool add_causal_mask_fusion = is_causal && k_chunk == k_chunk_end - 1 && apply_mask_at_last_chunk;
            bool add_sliding_window_mask_fusion = k_chunk == window_start_chunk && window_start_unaligned > 0;
            bool add_mask_fusion = add_causal_mask_fusion || use_attention_mask || add_sliding_window_mask_fusion;
#else
            // A shortened last chunk fits one QK subblock, so its causal mask is added in DST by the matmul.
            bool add_mask_fusion = is_tail && apply_mask_at_last_chunk && qk_in1_num_subblocks_cur == 1;
            bool add_sliding_window_mask_fusion = false;
#endif

            /* QK = Q_CHUNK @ K_CHUNK */
            // Determine which mask buffer to use for fusion
            auto* mask_dfb_to_use = &dfb_mask_in_buf;  // Default to causal mask buffer
#ifdef SLIDING_WINDOW
            if (add_sliding_window_mask_fusion) {
                mask_dfb_to_use = &dfb_sliding_window_mask_in_buf;  // Use sliding window mask buffer
            }
#endif

            // QK = Q @ K^T via the matmul's native SrcA transpose (transpose=true), reading dfb_k_in directly.
            // matmul_blocks packs via pack_tile naming dfb_qk_im but does not itself reconfig the packer, so
            // re-point the packer to the QK output here first (mirrors prefill sdpa).
            pack_reconfig_out(dfb_qk_im);
            if (is_tail) {
                matmul_blocks(
                    dfb_q_in_buf,
                    dfb_k_in_buf,
                    dfb_qk_im_buf,
                    Sq_chunk_t,
                    Sk_cur,
                    DHt,
                    qk_num_blocks,
                    qk_in0_num_subblocks_dynamic,
                    qk_in1_num_subblocks_cur,
                    qk_in0_block_w,
                    1,
                    qk_subblock_w_cur,
                    true /*transpose*/,
                    add_mask_fusion,
                    mask_dfb_to_use,
                    &dfb_zero_in_buf);
            } else {
                matmul_blocks(
                    dfb_q_in_buf,
                    dfb_k_in_buf,
                    dfb_qk_im_buf,
                    Sq_chunk_t,
                    Sk_chunk_t_dynamic,
                    DHt,
                    qk_num_blocks,
                    qk_in0_num_subblocks_dynamic,
                    qk_in1_num_subblocks_dynamic,
                    qk_in0_block_w,
                    qk_subblock_h_dynamic,
                    qk_subblock_w_dynamic,
                    true /*transpose*/,
                    add_mask_fusion,
                    mask_dfb_to_use,
                    &dfb_zero_in_buf);
            }

            /* QK += MASK */
            // Apply block padding mask for every chunk when block_size < TILE_HEIGHT.
            // Uses <false> to NOT pop the mask DFB so it can be reused for subsequent chunks.
            // Applied outside mask_fusion conditional since it's always needed independently.
#ifdef HAS_BLOCK_PADDING
            reconfig_data_format(dfb_qk_im, dfb_block_pad_mask);
            add_block_inplace<false>(dfb_qk_im_buf, dfb_block_pad_mask_buf, qk_chunk_tiles_cur);
#endif

            if (!add_mask_fusion) {
                if constexpr (is_causal) {
                    // For decode, we only apply mask at the last chunk for causal mode
                    if (k_chunk == k_chunk_end - 1 && apply_mask_at_last_chunk) {
                        reconfig_data_format(dfb_qk_im, dfb_mask_in);
                        add_block_inplace<false>(dfb_qk_im_buf, dfb_mask_in_buf, qk_chunk_tiles_cur);
                    }
                } else {
                    if constexpr (use_attention_mask) {
                        reconfig_data_format(dfb_qk_im, dfb_mask_in);
                        add_block_inplace<true>(dfb_qk_im_buf, dfb_mask_in_buf, qk_chunk_tiles_cur);
                    }
                }

                // Apply sliding window mask to the first chunk (only on the core that processes it)
#ifdef SLIDING_WINDOW
                if (k_chunk == window_start_chunk && window_start_unaligned > 0) {
                    reconfig_data_format(dfb_qk_im, dfb_sliding_window_mask_in);
                    add_block_inplace<false>(dfb_qk_im_buf, dfb_sliding_window_mask_in_buf, qk_chunk_tiles_cur);
                }
#endif
            }

            /**
             * OPTIMIZATION
             * Typically, scores are multiplied by a scalar here, but an optimization was employed
             * where the scaling is fused into exp both in exp(x - max) and exp(prev_max - cur_max).
             * This gives us scaling for free on the performance-critical exp(x - max) computation.
             */

            reconfig_data_format(dfb_qk_im, dfb_identity_scale_in);
            pack_reconfig_out(dfb_cur_max->get_id());

            /**
             * OPTIMIZATION
             * reduce_c can perform both reduce_max and eltwise max with previous result.
             * if do_eltwise_max:
             *  cur_max = eltwise_max(prev_max, max(qk, dim=-1))
             * else:
             *  cur_max = max(qk, dim=-1)
             */
            reduce_c<
                PoolType::MAX,
                ReduceDim::REDUCE_ROW,
                dfb_qk_im,
                dfb_identity_scale_in,
                Sq_chunk_t,
                col0_vector_mode<vector_mode>()>(
                dfb_qk_im_buf, dfb_identity_scale_in_buf, *dfb_cur_max, *dfb_prev_max, Sk_cur, k_chunk > k_chunk_start);
            /* QK -= dfb_cur_max */
            /* QK = exp(QK)*/
            reconfig_data_format(dfb_qk_im, dfb_cur_max->get_id());
            pack_reconfig_out(dfb_qk_im);

            /**
             * sub_exp performs `QK = exp((QK - cur_max) * scale)`
             */
            // Split max: cur_max is the front block of its own DFB, so no cur offset (defaults to 0).
            sub_exp_block_bcast_cols_inplace<dfb_qk_im, Sq_chunk_t, scale_fp32, true, false, vector_mode>(
                dfb_qk_im_buf, *dfb_cur_max, *dfb_cur_sum, Sk_cur);
            dfb_qk_im_buf.wait_front(qk_chunk_tiles_cur);

            // Reconfig register DF
            reconfig_data_format(dfb_qk_im, dfb_identity_scale_in);
            pack_reconfig_out(dfb_cur_sum->get_id());

            /* reduce_c performs CUR_SUM = sum(QK, dim = -1) */
            reduce_c<PoolType::SUM, ReduceDim::REDUCE_ROW, dfb_qk_im, dfb_identity_scale_in, Sq_chunk_t, vector_mode>(
                dfb_qk_im_buf, dfb_identity_scale_in_buf, *dfb_cur_sum, *dfb_cur_sum, Sk_cur, false);

            /* OUT_IM = QK @ V_CHUNK */
            reconfig_data_format(dfb_v_in, dfb_qk_im);  // DEBUG
            // Re-point the packer to the ACTUAL matmul output (dfb_out_mm), not a hardcoded buffer: dfb_out_mm
            // alternates between dfb_acc and dfb_im, so a fixed pack_init sends this chunk's OUT to the wrong ring
            // and its contribution is lost. Must match the matmul's out arg.
            pack_reconfig_out(dfb_out_mm->get_id());
            if (is_tail) {
                matmul_blocks(
                    dfb_qk_im_buf,
                    dfb_v_in_buf,
                    *dfb_out_mm,
                    Sq_chunk_t,
                    vDHt,
                    Sk_cur,
                    out_num_blocks_dynamic,
                    out_in0_num_subblocks,
                    out_in1_num_subblocks,
                    Sk_cur,
                    out_subblock_h,
                    out_subblock_w,
                    false /*transpose*/,
                    false,
                    &dfb_mask_in_buf,
                    &dfb_zero_in_buf);
            } else {
                matmul_blocks(
                    dfb_qk_im_buf,
                    dfb_v_in_buf,
                    *dfb_out_mm,
                    Sq_chunk_t,
                    vDHt,
                    Sk_chunk_t_dynamic,
                    out_num_blocks_dynamic,
                    out_in0_num_subblocks,
                    out_in1_num_subblocks,
                    out_in0_block_w_dynamic,
                    out_subblock_h,
                    out_subblock_w,
                    false /*transpose*/,
                    false,
                    &dfb_mask_in_buf,
                    &dfb_zero_in_buf);
            }

            // Reconfig register DF
            reconfig_data_format_srca(dfb_out_im);
            dfb_qk_im_buf.pop_front(qk_chunk_tiles_cur);

            /* OUT_ACC += OUT_IM */
            if (k_chunk == k_chunk_start) {
                dfb_out_mm = dfb_im;
            } else {
#ifdef ARCH_QUASAR
                if constexpr (Sq_chunk_t == 1) {
                    lazy_stats_tile<scale_fp32, vector_mode>(
                        *dfb_prev_max, *dfb_cur_max, *dfb_cur_sum, dfb_exp_max_diff_buf);
                } else
#endif
                {
                    reconfig_data_format(dfb_prev_max->get_id(), dfb_cur_max->get_id());
                    pack_reconfig_out(dfb_exp_max_diff);
                    sub_exp_block<scale_fp32>(*dfb_prev_max, *dfb_cur_max, dfb_exp_max_diff_buf, Sq_chunk_t);
                    dfb_prev_max->pop_front(Sq_chunk_t);
                    fma_block_merged_sum<vector_mode>(*dfb_cur_sum, dfb_exp_max_diff_buf, Sq_chunk_t, Sq_chunk_t);
                }

                /* OUT_IM += OUT_ACC * EXP_MAX_DIFF (packer L1 accumulation), then OUT_IM is the running output */
                mul_block_bcast_cols<Sq_chunk_t, vDHt, false /*immediate_pop*/, true /*pack_accumulate*/>(
                    *dfb_acc, dfb_exp_max_diff_buf, *dfb_im);
                std::swap(dfb_acc, dfb_im);
                dfb_out_mm = dfb_im;
            }

            // The running max becomes prev for the next chunk / the tree correction.
            std::swap(dfb_cur_max, dfb_prev_max);
        }

        /* END OF FLASH ATTENTION LOOP */

        /******************************************************************************
         *                      TREE REDUCTION LOGIC                                  *
         ******************************************************************************/
        /**
         * Tree reduction reduces the online softmax results in O(log n) rounds.
         *
         * For each round r (0 to my_active_rounds-1):
         *   - If children_per_round[r] != UINT32_MAX, receive from that child
         *   - Combine received data with local accumulator using softmax correction
         *
         * After all receives:
         *   - If is_tree_root: finalize (1/sum normalization) and output
         *   - Else: output intermediate results for writer to send to parent
         */
        // Tree reduction: receive from children and combine
        // Buffer state entering tree reduction:
        //   - *dfb_acc: local O (output accumulator)
        //   - dfb_prev_max: local M (max of logits)
        //   - dfb_prev_sum: local L (sum of exp)
        // Only receive from children that actually have data
        if (num_active_children > 0) {
            // Iterate through each round and receive from child if one exists AND has data
            for (uint32_t round = 0; round < num_active_rounds; ++round) {
                uint32_t child_id = active_children_per_round[round];
                if (child_id != UINT32_MAX) {
                    // Writer kernel handles the semaphore wait and data transfer to dfb_m_in, dfb_l_in, dfb_out_o
                    // Data arrives in order: l, m, o

                    // Combine child with existing local/accumulated data
                    // Fused Softmax Correction
                    // * Fused Correction is a fused operation that performs the following steps:
                    // * 1. CUR_MAX = max(PREV_MAX, WORKER_MAX)
                    // * 2. EXP_MAX_DIFF_2 = exp((WORKER_MAX - CUR_MAX)*scale)
                    // * 3. PREV_SUM_2 *= EXP_MAX_DIFF_2
                    // * 4. EXP_MAX_DIFF = exp((PREV_MAX - CUR_MAX)*scale)
                    // * 5. PREV_SUM *= EXP_MAX_DIFF
                    // * 6. CUR_SUM = PREV_SUM_2 + PREV_SUM
                    correction_block<scale_fp32, vector_mode>(
                        dfb_m_in_buf,  // child max
                        dfb_l_in_buf,  // child sum (read in place, popped by correction_block)
                        *dfb_cur_max,
                        *dfb_prev_max,
                        *dfb_cur_sum,
                        *dfb_prev_sum,
                        dfb_exp_max_diff_buf,
                        dfb_exp_max_diff_2_buf,
                        Sq_chunk_t);

                    // OUT_ACC *= EXP_MAX_DIFF, then OUT_ACC += CHILD_OUT * EXP_MAX_DIFF_2 by packer L1 accumulation
                    // (consumes the child's O straight out of out_o).
                    mul_block_bcast_cols_inplace<Sq_chunk_t, vDHt>(*dfb_acc, dfb_exp_max_diff_buf);
                    mul_block_bcast_cols<Sq_chunk_t, vDHt, false /*immediate_pop*/, true /*pack_accumulate*/>(
                        dfb_out_o_buf, dfb_exp_max_diff_2_buf, *dfb_acc);

                    // Update prev buffers for next round.
                    // Split max: pop the consumed prev_max, then cur_max becomes prev.
                    dfb_prev_max->pop_front(Sq_chunk_t);
                    dfb_m_in_buf.pop_front(Sq_chunk_t);
                    std::swap(dfb_cur_max, dfb_prev_max);
                }
            }
        }

        // Finalize output based on tree role
        if (is_tree_root) {
            // Root node: perform final normalization and output
            // Determine which sum/max buffer to use based on whether we did tree reduction
            // If we had children with data, results are in dfb_prev_sum/dfb_prev_max after tree reduction
            // If single core (no children with data), results are in dfb_cur_sum/dfb_cur_max from FA loop

            /* SUM = 1.0 / SUM */
            reconfig_data_format(dfb_prev_sum->get_id(), dfb_prev_sum->get_id());
            pack_reconfig_out(dfb_prev_sum->get_id());

            // Handle attention sink here
#ifdef USE_ATTENTION_SINK
            {
                // Use appropriate max buffer based on tree reduction
                auto& max_dfb_for_sink = *dfb_prev_max;

                // max_block, sub_exp_block and mul_block_inplace pack via a bare pack_tile, so each is
                // preceded by a pack_reconfig_out naming its output (Quasar packer re-point).

                // m_new: max_block writes cur (m_new) into dfb_cur_max (max_1, its own DFB); split max
                // means the two exp reads below take cur at its own front (no offset).
                pack_reconfig_out(dfb_cur_max->get_id());
                max_block<vector_mode>(dfb_attention_sink_buf, max_dfb_for_sink, *dfb_cur_max, Sq_chunk_t);

                // exp(m - m_new)
                pack_reconfig_out(dfb_exp_max_diff);
                sub_exp_block<scale_fp32>(max_dfb_for_sink, *dfb_cur_max, dfb_exp_max_diff_buf, Sq_chunk_t);

                // l -> l * exp(m - m_new)
                pack_reconfig_out(dfb_prev_sum->get_id());
                mul_block_inplace(*dfb_prev_sum, dfb_exp_max_diff_buf, Sq_chunk_t);

                // exp(sink - m_new)
                pack_reconfig_out(dfb_exp_max_diff_2_buf.get_id());
                sub_exp_block<scale_fp32>(dfb_attention_sink_buf, *dfb_cur_max, dfb_exp_max_diff_2_buf, Sq_chunk_t);
                // Pop the front block (prev/max_dfb_for_sink); the trailing pop below drains cur.
                dfb_cur_max->pop_front(Sq_chunk_t);

                // l -> l + exp(sink - m_new)
                add_block_inplace<true>(*dfb_prev_sum, dfb_exp_max_diff_2_buf, Sq_chunk_t);

                // O -> O * exp(m - m_new)
                mul_block_bcast_cols_inplace<Sq_chunk_t, vDHt>(*dfb_acc, dfb_exp_max_diff_buf);
            }
#endif

            reconfig_data_format(dfb_prev_sum->get_id(), dfb_prev_sum->get_id());
            pack_reconfig_out(dfb_prev_sum->get_id());
            recip_block_inplace(*dfb_prev_sum, Sq_chunk_t);

            /* OUT_ACC *= 1/SUM */
            reconfig_data_format(dfb_acc->get_id(), dfb_prev_sum->get_id());
            pack_reconfig_out(dfb_acc->get_id());

            // dfb_prev_sum is consumed and popped by mul_block_bcast_cols_inplace
            if constexpr (untilize_output || use_half_tile) {
                mul_block_bcast_cols_inplace<Sq_chunk_t, vDHt>(*dfb_acc, *dfb_prev_sum);
                if (untilize_output && dfb_acc != &dfb_out_accumulate_im_buf) {
                    move_block<true>(*dfb_acc, dfb_out_accumulate_im_buf, out_chunk_tiles);
                }
            } else {
                // OUT = OUT_ACC * (1/SUM), packed straight into the writer's output buffer.
                mul_block_bcast_cols<Sq_chunk_t, vDHt, false /*immediate_pop*/, false /*pack_accumulate*/>(
                    *dfb_acc, *dfb_prev_sum, dfb_out_final_buf);
            }
            pack_reconfig_out(dfb_out_final);

            // Pop the max buffer that still has data
            dfb_prev_max->pop_front(Sq_chunk_t);

            // Untilize output to ROW MAJOR if input Q was also ROW MAJOR
            if constexpr (untilize_output) {
                // Unified untilize - auto-dispatches based on out_chunk_tiles vs DEST limit
                compute_kernel_lib::untilize<
                    out_chunk_tiles,
                    dfb_out_accumulate_im,
                    dfb_out_final,
                    compute_kernel_lib::untilize_config::InitUninitMode::InitAndUninit,
                    compute_kernel_lib::untilize_config::WaitMode::WaitBlock,
                    compute_kernel_lib::untilize_config::ReconfigureRegisterDatatypeMode::NoReconfigure>(
                    dfb_out_accumulate_im_buf, dfb_out_final_buf, 1);
            } else if constexpr (use_half_tile) {
                // The output buffer holds 32x32 tiles, so a 16x32 result moves through Dest.
                move_block<true>(*dfb_acc, dfb_out_final_buf, out_chunk_tiles);
            }

        } else if (has_parent) {
            // Non-root node with parent: send intermediate results
            // We have data (checked at function start), so send it
            // After tree reduction (if any), results are in:
            //   - *dfb_acc: O
            //   - dfb_prev_sum: L
            //   - dfb_prev_max: M
            // Move O to the output DFB for the writer to send to parent
            move_block<true>(*dfb_acc, dfb_out_worker_buf, out_chunk_tiles);
            // Move M to the output DFB
            move_block<true>(*dfb_prev_max, dfb_out_m_buf, Sq_chunk_t);
            // Move L to the output DFB
            move_block<true>(*dfb_prev_sum, dfb_out_l_buf, Sq_chunk_t);
        }
    }

    // Free up dfb_q_in after Q chunks
    dfb_q_in_buf.pop_front(q_chunk_tiles);

    // The writer pushes these constant tiles once on every core with local data; compute reads them by index
    // (add_block_inplace<false>, the fused-mask matmul, reduce_c) without popping. Release them so the buffers
    // are left balanced.
    release_writer_constant(dfb_identity_scale_in_buf, 2);  // reduce scaler + zero tile
#ifdef HAS_BLOCK_PADDING
    release_writer_constant(dfb_block_pad_mask_buf, Sq_chunk_t * Sk_chunk_t_dynamic);
#endif
    if constexpr (is_causal) {
        release_writer_constant(dfb_mask_in_buf, Sq_chunk_t * Sk_chunk_t_dynamic);
    }
#ifdef SLIDING_WINDOW
    if (k_chunk_start == window_start_chunk && window_start_unaligned > 0) {
        release_writer_constant(dfb_sliding_window_mask_in_buf, Sq_chunk_t * Sk_chunk_t_dynamic);
    }
#endif
#ifdef USE_ATTENTION_SINK
    // The reader pushes the attention sink (Sq_chunk_t tiles) on every core with local data; only the core
    // that finalizes the output reads it (by index, never popped). Release it on every core.
    release_writer_constant(dfb_attention_sink_buf, Sq_chunk_t);
#endif
}

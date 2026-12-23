// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "moe_ring_common.h"
#include "mz_prof.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/dataflow/circular_buffer.h"

#include "moe_activation.h"

// per-chunk wait accumulators of the zone profile (UNPACK thread only)
static uint32_t mz_t, mz_ww, mz_w2w, mz_ring;

namespace detail {

FORCE_INLINE
void noc_semaphore_wait_min(volatile tt_l1_ptr uint32_t* sem_addr, uint32_t val) {
    WAYPOINT("NSMW");
    do {
        invalidate_l1_cache();
    } while ((*sem_addr) < val);
    WAYPOINT("NSMD");
}

// in @ {W0, W1} for one gate/up block-column, then the activation, packed to the in2 tiles
// [out_tile, out_tile + kPairs). kPairs = 2: a full block-column, 4 tiles wide (W0 c, W1 c, W0 c+1, W1 c+1);
// kPairs = 1: the half block-column of a ring core with an odd column count, 2 tiles wide. The caller sets
// matmul_block_init to ct_dim = 2 * kPairs.
template <
    ttnn::experimental::prim::detail::MoEActivationFunction activation,
    uint32_t kPairs,
    uint32_t num_blocks,
    uint32_t tiles_per_block,
    uint32_t Kt,
    bool has_bias>
FORCE_INLINE void compute_w0_w1_block_column(
    uint32_t in_cb_id,
    uint32_t w0_w1_cb_id,
    uint32_t ones_tile_cb_id,
    uint32_t in2_cb_id,
    uint32_t in0_index,
    uint32_t out_tile) {
    constexpr uint32_t ct_dim = 2 * kPairs;
    CircularBuffer cb_w0_w1(w0_w1_cb_id);

    tile_regs_acquire();
    [[maybe_unused]] uint32_t k_tracker = 0;
    for (uint32_t block_id = 0; block_id < num_blocks; ++block_id) {
        UNPACK(mz_t = MZ_WALL());
        cb_w0_w1.wait_front(tiles_per_block);
        UNPACK(mz_ww += MZ_WALL() - mz_t);

        for (uint32_t k = 0; k < tiles_per_block; k += ct_dim) {
            if constexpr (has_bias) {
                if (k_tracker == Kt) {
                    // Bias addition: matmul(ones_tile, bias_row)
                    matmul_block(
                        ones_tile_cb_id,
                        w0_w1_cb_id,
                        0,
                        /*in1_index=*/k,
                        /*idst=*/0,
                        /*transpose=*/false,
                        /*ct_dim=*/ct_dim,
                        /*rt_dim=*/1,
                        /*kt_dim=*/1);
                    k_tracker++;
                    continue;
                } else if (k_tracker > Kt) {
                    k_tracker++;
                    continue;  // skip padding K slots after bias
                }
            }
            if constexpr (!has_bias) {
                if (k_tracker >= Kt) {
                    k_tracker++;
                    continue;  // skip padding K slots
                }
            }
            // MZ_FLAGS bit 8 (diagnostic, wrong output): no matmuls, so the call time is the weight stream and the ring
            // alone.
            if constexpr ((get_named_compile_time_arg_val("mz_flags") & 256u) == 0) {
                matmul_block(
                    in_cb_id,
                    w0_w1_cb_id,
                    in0_index++,
                    /*in1_index=*/k,
                    /*idst=*/0,
                    /*transpose=*/false,
                    /*ct_dim=*/ct_dim,
                    /*rt_dim=*/1,
                    /*kt_dim=*/1);
            }
            k_tracker++;
        }
        cb_w0_w1.pop_front(tiles_per_block);
    }

    tile_regs_commit();

    // The below is equivalent to tile_regs_wait(), but we stall CFG as well, so that the succeeding
    // TT_SETC16 instruction is also stalled until math thread is done with these dest registers.
    PACK(TTI_SEMWAIT(
        p_stall::STALL_TDMA | p_stall::STALL_CFG, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));

    // Make SFPU access the appropriate half of the destination registers
    PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));

    ::moe_activation::PackActivation<activation, kPairs>::compute();

    PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));

    pack_tile</*out_of_order_output=*/true>(0, in2_cb_id, /*output_tile_index=*/out_tile);
    if constexpr (kPairs == 2) {
        pack_tile</*out_of_order_output=*/true>(2, in2_cb_id, /*output_tile_index=*/out_tile + 1);
    }
    tile_regs_release();
}

// Pair mode: compute_w0_w1_block_column for the two row tiles of a 2-chunk pass in one DEST acquire (full-sync DEST, 8
// fp32 tiles): row A at DEST 0..3, row B at DEST 4..7. Every K row issues the same weight tile k for both rows, so each
// row accumulates in the stock K order. Row A packs to in2 (c_6), row B to in2b (c_22), at the same tile indices.
template <
    ttnn::experimental::prim::detail::MoEActivationFunction activation,
    uint32_t kPairs,
    uint32_t num_blocks,
    uint32_t tiles_per_block,
    uint32_t Kt,
    bool has_bias>
FORCE_INLINE void compute_w0_w1_block_column_pair(
    uint32_t in_cb_id,
    uint32_t w0_w1_cb_id,
    uint32_t ones_tile_cb_id,
    uint32_t in2_cb_id,
    uint32_t in2b_cb_id,
    uint32_t in0_index_a,
    uint32_t in0_index_b,
    uint32_t out_tile) {
    constexpr uint32_t ct_dim = 2 * kPairs;
    constexpr uint32_t kRowB = 4;  // DEST tile of row B's first column
    CircularBuffer cb_w0_w1(w0_w1_cb_id);

    tile_regs_acquire();
    [[maybe_unused]] uint32_t k_tracker = 0;
    for (uint32_t block_id = 0; block_id < num_blocks; ++block_id) {
        UNPACK(mz_t = MZ_WALL());
        cb_w0_w1.wait_front(tiles_per_block);
        UNPACK(mz_ww += MZ_WALL() - mz_t);

        for (uint32_t k = 0; k < tiles_per_block; k += ct_dim) {
            if constexpr (has_bias) {
                if (k_tracker == Kt) {
                    // Bias: matmul(ones_tile, bias_row) into both rows
                    matmul_block(ones_tile_cb_id, w0_w1_cb_id, 0, k, /*idst=*/0, false, ct_dim, /*rt_dim=*/1, 1);
                    matmul_block(ones_tile_cb_id, w0_w1_cb_id, 0, k, /*idst=*/kRowB, false, ct_dim, /*rt_dim=*/1, 1);
                    k_tracker++;
                    continue;
                } else if (k_tracker > Kt) {
                    k_tracker++;
                    continue;  // skip padding K slots after bias
                }
            }
            if constexpr (!has_bias) {
                if (k_tracker >= Kt) {
                    k_tracker++;
                    continue;  // skip padding K slots
                }
            }
            if constexpr ((get_named_compile_time_arg_val("mz_flags") & 256u) == 0) {
                matmul_block(
                    in_cb_id,
                    w0_w1_cb_id,
                    in0_index_a++,
                    /*in1_index=*/k,
                    /*idst=*/0,
                    /*transpose=*/false,
                    /*ct_dim=*/ct_dim,
                    /*rt_dim=*/1,
                    /*kt_dim=*/1);
                matmul_block(
                    in_cb_id,
                    w0_w1_cb_id,
                    in0_index_b++,
                    /*in1_index=*/k,
                    /*idst=*/kRowB,
                    /*transpose=*/false,
                    /*ct_dim=*/ct_dim,
                    /*rt_dim=*/1,
                    /*kt_dim=*/1);
            }
            k_tracker++;
        }
        cb_w0_w1.pop_front(tiles_per_block);
    }

    tile_regs_commit();

    // Same CFG-stalling wait as compute_w0_w1_block_column; in full-sync DEST the packer offset is always 0.
    PACK(TTI_SEMWAIT(
        p_stall::STALL_TDMA | p_stall::STALL_CFG, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));
    PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));

    ::moe_activation::PackActivation<activation, kPairs, /*kBase=*/0>::compute();
    ::moe_activation::PackActivation<activation, kPairs, /*kBase=*/kRowB>::compute();

    PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));

    pack_tile</*out_of_order_output=*/true>(0, in2_cb_id, /*output_tile_index=*/out_tile);
    pack_tile</*out_of_order_output=*/true>(kRowB, in2b_cb_id, /*output_tile_index=*/out_tile);
    if constexpr (kPairs == 2) {
        pack_tile</*out_of_order_output=*/true>(2, in2_cb_id, /*output_tile_index=*/out_tile + 1);
        pack_tile</*out_of_order_output=*/true>(kRowB + 2, in2b_cb_id, /*output_tile_index=*/out_tile + 1);
    }
    tile_regs_release();
}

}  // namespace detail
void kernel_main() {
    constexpr bool has_bias = get_named_compile_time_arg_val("has_bias") == 1;
    constexpr uint32_t Ht = get_named_compile_time_arg_val("hidden_tiles");
    constexpr uint32_t Nt = get_named_compile_time_arg_val("intermediate_tiles");
    constexpr uint32_t num_cores = get_named_compile_time_arg_val("num_cores");

    constexpr uint32_t num_experts = get_named_compile_time_arg_val("num_experts");
    [[maybe_unused]] constexpr uint32_t layer_id = get_named_compile_time_arg_val("layer_id");
    constexpr uint32_t num_shared_experts = get_named_compile_time_arg_val("num_shared_experts");
    constexpr uint32_t shared_expert_tp_factor = get_named_compile_time_arg_val("shared_expert_tp_factor");

    constexpr auto activation_type =
        ttnn::experimental::prim::detail::MoEActivationFunction(get_named_compile_time_arg_val("activation_function"));

    // For synchronization with tilize cores
    constexpr uint32_t tokens_per_chunk = get_named_compile_time_arg_val("tokens_per_chunk");

    // Pair mode: same decision as dm0, dm1 and the host (moe_ring::pair_mode_on)
    constexpr bool kPair = moe_ring::pair_mode_on(
        get_named_compile_time_arg_val("mz_pair"), get_named_compile_time_arg_val("mz_flags"), Ht, num_cores);

    // Run-time arguments
    uint32_t argidx = 0;
    [[maybe_unused]] const auto dram_bank_id = get_arg_val<uint32_t>(argidx++);
    [[maybe_unused]] const auto vchannel = get_arg_val<uint32_t>(argidx++);
    [[maybe_unused]] const auto w0_w1_addr = get_arg_val<uint32_t>(argidx++);
    [[maybe_unused]] const auto w2_addr = get_arg_val<uint32_t>(argidx++);
    [[maybe_unused]] const auto out_addr = get_arg_val<uint32_t>(argidx++);
    [[maybe_unused]] const auto ring_semaphore_id = get_arg_val<uint32_t>(argidx++);
    const auto ring_core_id = get_arg_val<uint32_t>(argidx++);
    [[maybe_unused]] const auto ring_neighbor_physical_x = get_arg_val<uint32_t>(argidx++);
    [[maybe_unused]] const auto ring_neighbor_physical_y = get_arg_val<uint32_t>(argidx++);

    // CB ids
    constexpr auto cb_s2c_in_id = tt::CBIndex::c_0;     // tilize_output_cb_id
    constexpr auto cb_r2c_w0_w1_id = tt::CBIndex::c_3;  // cb_r2c_w0
    constexpr auto cb_c2w_rdy_id = tt::CBIndex::c_4;
    constexpr auto cb_w2c_rdy_id = tt::CBIndex::c_5;
    constexpr auto cb_s2c_in2_id = tt::CBIndex::c_6;
    constexpr auto cb_w2c_md_id = tt::CBIndex::c_7;
    // Pair mode only (allocated by the host only then): row tile B of a 2-chunk pass, laid out like cb_s2c_in2
    [[maybe_unused]] constexpr auto cb_s2c_in2b_id = tt::CBIndex::c_22;

    constexpr auto cb_c2s_out_id = tt::CBIndex::c_1;  // matmul_writer_cb_id
    // c_8 is unused on matmul cores when bias is off (CB not allocated); when has_bias, tilize uses c_8 only on
    // tilize cores. Only referenced in if constexpr(has_bias) branches below.
    constexpr auto cb_c2c_ones_tile_id = tt::CBIndex::c_8;

    // CB Aliases
    constexpr auto cb_r2c_w2_id = tt::CBIndex::c_3;  // reuse cb_r2c_w0_w1

    // CircularBuffer typed wrappers
    CircularBuffer cb_s2c_in(cb_s2c_in_id);
    CircularBuffer cb_c2w_rdy(cb_c2w_rdy_id);
    CircularBuffer cb_w2c_rdy(cb_w2c_rdy_id);
    CircularBuffer cb_s2c_in2(cb_s2c_in2_id);
    CircularBuffer cb_w2c_md(cb_w2c_md_id);
    CircularBuffer cb_c2s_out(cb_c2s_out_id);
    CircularBuffer cb_c2c_ones_tile(cb_c2c_ones_tile_id);
    CircularBuffer cb_r2c_w2(cb_r2c_w2_id);

    // Pre-computed shard lookup tables — avoids runtime div/mod in inner loops.
    // ring_core_id is a runtime arg, but Nt/Ht/num_cores are compile-time.
    constexpr auto shard_tiles_lut = moe_ring::make_shard_lut<Nt, num_cores>();
    constexpr auto w2_shard_tiles_lut = moe_ring::make_w2_shard_lut<Ht, Nt, num_cores>();

    // Constants for MoE — derived from compile-time shape args
    constexpr uint32_t num_w0_w1_tiles_h = Ht;
    constexpr uint32_t num_w2_tiles_h = Nt;

    const uint32_t num_w0_w1_tiles_w = shard_tiles_lut[ring_core_id];
    const uint32_t num_w2_tiles_w = w2_shard_tiles_lut[ring_core_id];

    [[maybe_unused]] const uint32_t num_in2_tiles = num_w2_tiles_w;
    [[maybe_unused]] const uint32_t num_mm2_tiles = num_w2_tiles_w;

    //-------------------------------------------------------------------------
    // W0 and W1 reading constants
    //-------------------------------------------------------------------------
    // Per-shape DRAM transaction size of both weight streams (moe_ring::tiles_per_txn_for_shape: 14, or 20)
    constexpr uint32_t txn_tiles = get_named_compile_time_arg_val("tiles_per_txn");
    using Cfg = moe_ring::MoeRingConfig<Ht, Nt, num_cores, has_bias, shared_expert_tp_factor, txn_tiles>;

    // A block is 2 transactions: 28 tiles with 14-tile transactions, 40 with 20-tile ones
    constexpr uint32_t w0_w1_tiles_per_block = Cfg::tiles_per_block;

    // W2 reading constants (base-constant aliases only; derived values come from Cfg)
    constexpr auto w2_tiles_per_iter_w = moe_ring::W2_TILES_PER_A2A_ITER_W;
    constexpr uint32_t w2_tiles_per_block = Cfg::tiles_per_block;
    [[maybe_unused]] constexpr uint32_t w2_tiles_per_iter_h = Cfg::block_tiles_h;

    //-------------------------------------------------------------------------
    // Ring setup
    //-------------------------------------------------------------------------
    constexpr uint32_t w2_blocks_per_a2a_iter = Cfg::w2_blocks_per_a2a_iter;

    [[maybe_unused]] constexpr uint32_t num_a2a_steps_per_iter = num_cores;

    constexpr uint32_t tiles_per_step = Cfg::in2_tiles_per_step;

    //-------------------------------------------------------------------------
    // Compute
    //-------------------------------------------------------------------------
    // compute_kernel_hw_startup must be the first compute API call; the has_bias block below
    // issues compute work, so the startup is hoisted above it (otherwise it would be mid-kernel).
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_s2c_in_id, cb_r2c_w0_w1_id, cb_s2c_in2_id);

    if constexpr (has_bias) {
        // Create a ones-tile for bias addition (matmul with ones × bias_row = bias).
        // Same sequence as moe_gpt compute.cpp for GPT-OSS compatibility.
        // The one-time compute_kernel_hw_startup already ran above; only re-point the packer at the
        // ones-tile CB for this fill (reset to cb_s2c_in2_id after the block) instead of a second startup.
        pack_reconfig_data_format(cb_c2c_ones_tile_id);
        copy_init(cb_c2c_ones_tile_id);
        tile_regs_acquire();
        fill_tile_init();
        constexpr uint32_t dst0 = 0;
        fill_tile(dst0, 1.f);
        tile_regs_commit();
        tile_regs_wait();
        cb_c2c_ones_tile.reserve_back(1);
        pack_tile(dst0, cb_c2c_ones_tile_id);
        tile_regs_release();
        cb_c2c_ones_tile.push_back(1);
        // Synchronize: UNPACK must wait for PACK to finish writing before the first
        // matmul_block read. The tile is never popped so one cb_wait_front suffices.
        cb_c2c_ones_tile.wait_front(1);
    }

    // Pack is always configured to Float16_b
    pack_reconfig_data_format(cb_s2c_in2_id);

    // Unpacker B is for input/activation and eltiwse inputs, so Float16_b
    reconfig_data_format_srcb(cb_s2c_in_id);

    // Unpacker A is for W0,W1 and W2, so Bf4_b
    reconfig_data_format_srca(cb_r2c_w0_w1_id);

    //-------------------------------------------------------------------------
    // Init synchronization with tilize cores
    //-------------------------------------------------------------------------

    // Receive num_tokens_per_expert from the tilize cores, wait for signal from writer that the data has arrived
    // We also use this CB to transfer (from the writer to compute) 2 semaphore addresses:
    // - 0: address of semaphore used to send metadata (number of tokens per expert)
    // - 1: address of semaphore used to notify matmuls cores that tilized chunks have arrived
    cb_w2c_md.wait_front(2);
    cb_w2c_md.pop_front(2);
    volatile tt_l1_ptr uint32_t* cb_w2c_md_read_ptr =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_tile_address(cb_w2c_md_id, 0));

    // Read per-expert token counts from CB
    volatile tt_l1_ptr uint32_t* num_tokens_per_expert_ptr =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_w2c_md_read_ptr[0]);

    // Value we wait on that indicates the next chunk of tiles have arrived from the tilize cores
    uint32_t matmul_chunk_ready_semaphore_wait_value = 1;
    uint32_t matmul_chunk_ready_semaphore_addr = cb_w2c_md_read_ptr[1];

    // Zero out dest registers
    MATH((ckernel::zeroacc()));

    //-------------------------------------------------------------------------
    // Expert loop
    //-------------------------------------------------------------------------

    // This decides which half of the buffer will have the valid data sent by tilize cores
    bool use_second_half_buffer = false;
    for (uint32_t expert_id = 0; expert_id < num_experts; ++expert_id) {
        const uint32_t num_tokens = num_tokens_per_expert_ptr[expert_id];
        const uint32_t num_expert_chunks = (num_tokens + tokens_per_chunk - 1) / tokens_per_chunk;
        for (uint32_t chunk = 0; chunk < num_expert_chunks; ++chunk) {
            // Pair mode, 2-chunk pass: both chunks' row tiles (A = this chunk, B = the next) against ONE weight stream
            // (dm0 streams once per pass). Each row's sums run in the stock K order, so every row equals the 1-chunk
            // result. A 1-chunk pass takes the stock path below.
            if constexpr (kPair) {
                if (moe_ring::pass_chunks<kPair>(chunk, num_expert_chunks) == 2) {
                    if constexpr (activation_type != ttnn::experimental::prim::detail::MoEActivationFunction::GELU) {
                        ::moe_activation::pack_init_activation<activation_type>();
                    }
                    // A 2-chunk pass has more than 16 rows: the MZ bit 4 16x32 views never apply.
                    matmul_block_init(
                        cb_s2c_in_id, cb_r2c_w0_w1_id, /*transpose=*/false, /*ct_dim=*/4, /*rt_dim=*/1, /*kt_dim=*/1);

                    // Both chunks must have landed (the tilize drain sets the semaphore to the chunks sent so far).
                    UNPACK(mz_t = MZ_WALL());
                    ::detail::noc_semaphore_wait_min(
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(matmul_chunk_ready_semaphore_addr),
                        matmul_chunk_ready_semaphore_wait_value + 1);
                    matmul_chunk_ready_semaphore_wait_value += 2;
                    UNPACK(MZ_TS("C_CR", MZ_WALL() - mz_t));
                    mz_ww = mz_w2w = mz_ring = 0;

                    //-----------------------------------------------------------------
                    // in @ {W0,W1}, both row tiles
                    //-----------------------------------------------------------------
                    const bool is_shared_expert = expert_id >= num_experts - num_shared_experts;
                    const uint32_t prod_tiles_per_step = Cfg::w0_w1_prod_cols(ring_core_id, is_shared_expert);
                    const uint32_t prod_pair_tiles = prod_tiles_per_step & ~1u;
                    // The tilize writer alternates halves per chunk, so the next chunk is in the other half.
                    const uint32_t in0_index_a = use_second_half_buffer ? num_w0_w1_tiles_h : 0;
                    const uint32_t in0_index_b = use_second_half_buffer ? 0 : num_w0_w1_tiles_h;
                    for (uint32_t tile_id = 0; tile_id < prod_pair_tiles; tile_id += 2) {
                        ::detail::compute_w0_w1_block_column_pair<
                            activation_type,
                            /*kPairs=*/2,
                            Cfg::w0_w1_blocks_per_col,
                            w0_w1_tiles_per_block,
                            num_w0_w1_tiles_h,
                            has_bias>(
                            cb_s2c_in_id,
                            cb_r2c_w0_w1_id,
                            cb_c2c_ones_tile_id,
                            cb_s2c_in2_id,
                            cb_s2c_in2b_id,
                            in0_index_a,
                            in0_index_b,
                            tile_id);
                    }
                    if (prod_pair_tiles != prod_tiles_per_step) {
                        matmul_block_init(
                            cb_s2c_in_id,
                            cb_r2c_w0_w1_id,
                            /*transpose=*/false,
                            /*ct_dim=*/moe_ring::W0_W1_HALF_BLOCK_TILES_W,
                            /*rt_dim=*/1,
                            /*kt_dim=*/1);
                        ::detail::compute_w0_w1_block_column_pair<
                            activation_type,
                            /*kPairs=*/1,
                            Cfg::w0_w1_blocks_per_half_col,
                            w0_w1_tiles_per_block,
                            num_w0_w1_tiles_h,
                            has_bias>(
                            cb_s2c_in_id,
                            cb_r2c_w0_w1_id,
                            cb_c2c_ones_tile_id,
                            cb_s2c_in2_id,
                            cb_s2c_in2b_id,
                            in0_index_a,
                            in0_index_b,
                            prod_pair_tiles);
                        matmul_block_init(
                            cb_s2c_in_id,
                            cb_r2c_w0_w1_id,
                            /*transpose=*/false,
                            /*ct_dim=*/4,
                            /*rt_dim=*/1,
                            /*kt_dim=*/1);
                    }

                    // Zero-fill the unproduced columns of both rows' in2 slices (see the stock path).
                    if (prod_tiles_per_step < num_w0_w1_tiles_w) {
                        tile_regs_acquire();
                        fill_tile_init();
                        fill_tile(0, 0.0f);
                        tile_regs_commit();
                        tile_regs_wait();
                        for (uint32_t tile_id = prod_tiles_per_step; tile_id < num_w0_w1_tiles_w; ++tile_id) {
                            pack_tile</*out_of_order_output=*/true>(0, cb_s2c_in2_id, /*output_tile_index=*/tile_id);
                            pack_tile</*out_of_order_output=*/true>(0, cb_s2c_in2b_id, /*output_tile_index=*/tile_id);
                        }
                        tile_regs_release();
                    }

                    // One ready token per pass: dm1 rings both rows' pieces together.
                    UNPACK(MZ_TS("C_W01", mz_ww));
                    cb_c2w_rdy.reserve_back(1);
                    cb_c2w_rdy.push_back(1);

                    //-----------------------------------------------------------------
                    // in2 @ W2, both row tiles: row A from in2 to DEST 0..3, row B from in2b to DEST 4..7
                    //-----------------------------------------------------------------
                    // The pass's output is both chunks' c_1 pages: 64 untilized rows from the first chunk's half.
                    cb_c2s_out.reserve_back(2 * num_w0_w1_tiles_h);
                    pack_untilize_dest_init<
                        /*block_ct_dim=*/w2_tiles_per_iter_w,
                        /*full_ct_dim=*/Cfg::w2_tiles_per_expert_w>(cb_c2s_out_id);

                    for (uint32_t iter = 0; iter < Cfg::num_a2a_iters; ++iter) {
                        // Half-width last iteration: DEST tiles 2, 3, 6 and 7 stay zero (full-sync DEST is cleared
                        // at every release) and dm1 copies only the valid tiles.
                        const bool half_iter = Cfg::w2_last_iter_half && iter == Cfg::num_a2a_iters - 1;
                        const uint32_t w2_row_tiles =
                            half_iter ? moe_ring::W2_HALF_A2A_ITER_TILES_W : w2_tiles_per_iter_w;
                        const uint32_t w2_blocks_this_iter =
                            half_iter ? Cfg::w2_blocks_per_half_a2a_iter : w2_blocks_per_a2a_iter;
                        if (half_iter) {
                            matmul_block_init(
                                cb_s2c_in2_id,
                                cb_r2c_w2_id,
                                /*transpose=*/false,
                                /*ct_dim=*/moe_ring::W2_HALF_A2A_ITER_TILES_W,
                                /*rt_dim=*/1,
                                /*kt_dim=*/1);
                        }
                        uint32_t src_core = ring_core_id;
                        uint32_t dm1_tiles_remaining = shard_tiles_lut[ring_core_id];
                        // MZ_FLAGS bit 1: iterations >= 1 take no ring tokens (pair mode never runs the all-gather)
                        const bool mz_sync = !(((get_named_compile_time_arg_val("mz_flags") & 2u) != 0) && iter > 0);
                        UNPACK(mz_t = MZ_WALL());
                        if (mz_sync) {
                            cb_w2c_rdy.wait_front(1);
                        }
                        UNPACK(mz_ring += MZ_WALL() - mz_t);

                        uint32_t in2_offset = 0, in2_index = 0;

                        tile_regs_acquire();

                        uint32_t w2_k_tracker = 0;
                        for (uint32_t block_id = 0; block_id < w2_blocks_this_iter; ++block_id) {
                            UNPACK(mz_t = MZ_WALL());
                            cb_r2c_w2.wait_front(w2_tiles_per_block);
                            UNPACK(mz_w2w += MZ_WALL() - mz_t);
                            for (uint32_t k = 0; k < w2_tiles_per_block; k += w2_row_tiles) {
                                if constexpr (has_bias) {
                                    if (w2_k_tracker == num_w2_tiles_h) {
                                        matmul_block(
                                            cb_c2c_ones_tile_id,
                                            cb_r2c_w2_id,
                                            0,
                                            /*in1_index=*/k,
                                            /*idst=*/0,
                                            /*transpose=*/false,
                                            /*ct_dim=*/w2_row_tiles,
                                            /*rt_dim=*/1,
                                            /*kt_dim=*/1);
                                        matmul_block(
                                            cb_c2c_ones_tile_id,
                                            cb_r2c_w2_id,
                                            0,
                                            /*in1_index=*/k,
                                            /*idst=*/w2_tiles_per_iter_w,
                                            /*transpose=*/false,
                                            /*ct_dim=*/w2_row_tiles,
                                            /*rt_dim=*/1,
                                            /*kt_dim=*/1);
                                        w2_k_tracker++;
                                        continue;
                                    }
                                }
                                if (w2_k_tracker >= num_w2_tiles_h) {
                                    continue;  // padding K slots
                                }
                                if (dm1_tiles_remaining == 0) {
                                    if (mz_sync) {
                                        cb_w2c_rdy.pop_front(1);
                                        UNPACK(mz_t = MZ_WALL());
                                        cb_w2c_rdy.wait_front(1);
                                        UNPACK(mz_ring += MZ_WALL() - mz_t);
                                    }
                                    src_core = (src_core == 0) ? num_cores - 1 : src_core - 1;
                                    dm1_tiles_remaining = shard_tiles_lut[src_core];
                                    in2_offset += tiles_per_step;
                                    in2_index = in2_offset;
                                }
                                dm1_tiles_remaining--;

                                if constexpr ((get_named_compile_time_arg_val("mz_flags") & 256u) == 0) {
                                    matmul_block(
                                        cb_s2c_in2_id,
                                        cb_r2c_w2_id,
                                        in2_index,
                                        /*in1_index=*/k,
                                        /*idst=*/0,
                                        /*transpose=*/false,
                                        /*ct_dim=*/w2_row_tiles,
                                        /*rt_dim=*/1,
                                        /*kt_dim=*/1);
                                    matmul_block(
                                        cb_s2c_in2b_id,
                                        cb_r2c_w2_id,
                                        in2_index++,
                                        /*in1_index=*/k,
                                        /*idst=*/w2_tiles_per_iter_w,
                                        /*transpose=*/false,
                                        /*ct_dim=*/w2_row_tiles,
                                        /*rt_dim=*/1,
                                        /*kt_dim=*/1);
                                }
                                w2_k_tracker++;
                            }
                            cb_r2c_w2.pop_front(w2_tiles_per_block);
                        }
                        if (mz_sync) {
                            cb_w2c_rdy.pop_front(1);
                        }

                        tile_regs_commit();

                        tile_regs_wait();
                        // Row band r of the untilized output comes from DEST tiles r * 4 .. r * 4 + 3.
                        pack_untilize_dest<
                            /*block_ct_dim=*/w2_tiles_per_iter_w,
                            /*full_ct_dim=*/Cfg::w2_tiles_per_expert_w>(
                            cb_c2s_out_id, /*block_rt_dim=*/2, /*block_c_index=*/iter);

                        tile_regs_release();
                    }

                    pack_untilize_uninit(cb_c2s_out_id);

                    UNPACK(MZ_TS("C_W2", MZ_PACK(mz_w2w, mz_ring)));
                    // One push per chunk: a push may not cross the end of c_1, and each Ht push ends on a half.
                    cb_c2s_out.push_back(num_w0_w1_tiles_h);
                    cb_c2s_out.push_back(num_w0_w1_tiles_h);

                    // use_second_half_buffer flips once per chunk: twice for this pass, so it keeps its value.
                    pack_reconfig_data_format(cb_s2c_in2_id);

                    ++chunk;  // the pass took the next chunk too
                    continue;
                }
            }

            // GELU re-inits its SFPU LUT inside PackActivation on every iteration (the
            // trailing MUL there clobbers it), so it's its own initializer — skip the per-chunk
            // init for GELU to avoid a redundant gelu_init. SILU/SWIGLU init once here.
            if constexpr (activation_type != ttnn::experimental::prim::detail::MoEActivationFunction::GELU) {
                ::moe_activation::pack_init_activation<activation_type>();
            }

            // Initialize matmul for W0
            // MZ_FLAGS bit 4: chunks of <= 16 tokens use the 16x32 tile views of the tilized chunk / of in2 (half the
            // MVMULs, only faces 0 and 1 are read)
            const uint32_t mz_chunk_tokens = (num_tokens - chunk * tokens_per_chunk) < tokens_per_chunk
                                                 ? (num_tokens - chunk * tokens_per_chunk)
                                                 : tokens_per_chunk;
            const bool mz_small = ((get_named_compile_time_arg_val("mz_flags") & 16u) != 0) &&
                                  (mz_chunk_tokens <= 16 ||
                                   (get_named_compile_time_arg_val("mz_flags") & 32u) != 0);  // bit 5: force (probe)
            const uint32_t mz_in0cb =
                mz_small ? (((get_named_compile_time_arg_val("mz_flags") & 64u) != 0) ? (uint32_t)tt::CBIndex::c_21
                                                                                      : (uint32_t)tt::CBIndex::c_20)
                         : (uint32_t)cb_s2c_in_id;  // bit 6: probe (wrong CB)
            const uint32_t mz_in2cb = mz_small ? (uint32_t)tt::CBIndex::c_21 : (uint32_t)cb_s2c_in2_id;
            matmul_block_init(mz_in0cb, cb_r2c_w0_w1_id, /*transpose=*/false, /*ct_dim=*/4, /*rt_dim=*/1, /*kt_dim=*/1);

            // Wait for next chunk of tiles to arrive from the tilize cores
            // Min to allow tilize cores to send increment for second expert
            // while first expert still being processed
            UNPACK(mz_t = MZ_WALL());
            ::detail::noc_semaphore_wait_min(
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(matmul_chunk_ready_semaphore_addr),
                matmul_chunk_ready_semaphore_wait_value++);
            UNPACK(MZ_TS("C_CR", MZ_WALL() - mz_t));
            mz_ww = mz_w2w = mz_ring = 0;

            //---------------------------------------------------------------------
            // Compute in @ {W0,W1}
            //---------------------------------------------------------------------
            // Produce this core's gate/up columns (dm0 reads exactly those): the full pairs, then an odd
            // column from its half block-column, in the same K order. Shared experts take the same path:
            // w0_w1_prod_cols gives them only the real TpNt prefix of their front-packed columns, and the
            // zero-fill below covers the rest of the slice.
            const bool is_shared_expert = expert_id >= num_experts - num_shared_experts;
            const uint32_t prod_tiles_per_step = Cfg::w0_w1_prod_cols(ring_core_id, is_shared_expert);
            const uint32_t prod_pair_tiles = prod_tiles_per_step & ~1u;
            const uint32_t in0_index = use_second_half_buffer ? num_w0_w1_tiles_h : 0;
            // MZ_FLAGS bit 2 (all-gather): this core's piece lives in slot ring_core_id of the in2 buffer
            constexpr bool mz_ag = (get_named_compile_time_arg_val("mz_flags") & 4u) != 0;
            const uint32_t mz_own_slot = mz_ag ? ring_core_id * tiles_per_step : 0;
            for (uint32_t tile_id = 0; tile_id < prod_pair_tiles; tile_id += 2) {
                ::detail::compute_w0_w1_block_column<
                    activation_type,
                    /*kPairs=*/2,
                    Cfg::w0_w1_blocks_per_col,
                    w0_w1_tiles_per_block,
                    num_w0_w1_tiles_h,
                    has_bias>(
                    mz_in0cb, cb_r2c_w0_w1_id, cb_c2c_ones_tile_id, cb_s2c_in2_id, in0_index, tile_id + mz_own_slot);
            }
            if (prod_pair_tiles != prod_tiles_per_step) {
                matmul_block_init(
                    mz_in0cb,
                    cb_r2c_w0_w1_id,
                    /*transpose=*/false,
                    /*ct_dim=*/moe_ring::W0_W1_HALF_BLOCK_TILES_W,
                    /*rt_dim=*/1,
                    /*kt_dim=*/1);
                ::detail::compute_w0_w1_block_column<
                    activation_type,
                    /*kPairs=*/1,
                    Cfg::w0_w1_blocks_per_half_col,
                    w0_w1_tiles_per_block,
                    num_w0_w1_tiles_h,
                    has_bias>(
                    mz_in0cb,
                    cb_r2c_w0_w1_id,
                    cb_c2c_ones_tile_id,
                    cb_s2c_in2_id,
                    in0_index,
                    prod_pair_tiles + mz_own_slot);
                // Restore the 4-wide matmul for the W2 phase.
                matmul_block_init(
                    mz_in0cb, cb_r2c_w0_w1_id, /*transpose=*/false, /*ct_dim=*/4, /*rt_dim=*/1, /*kt_dim=*/1);
            }

            // Zero-fill the unproduced columns [prod_tiles_per_step, num_w0_w1_tiles_w) of this core's in2
            // slice (a shared expert's columns past its front-packed prefix), so the full W2 walk reads zeros
            // there (annihilated by the front-packed zero W2 rows) rather than stale data from a prior expert.
            // A routed expert produces all of its columns; the slice tail past them is never read (the W2
            // walk takes shard_tiles(src) tiles from each source's slice).
            if (prod_tiles_per_step < num_w0_w1_tiles_w) {
                tile_regs_acquire();
                fill_tile_init();
                fill_tile(0, 0.0f);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t tile_id = prod_tiles_per_step; tile_id < num_w0_w1_tiles_w; ++tile_id) {
                    pack_tile</*out_of_order_output=*/true>(
                        0, cb_s2c_in2_id, /*output_tile_index=*/tile_id + mz_own_slot);
                }
                tile_regs_release();
            }

            // Signal to DM1 that the output from this core is ready
            UNPACK(MZ_TS("C_W01", mz_ww));
            cb_c2w_rdy.reserve_back(1);
            cb_c2w_rdy.push_back(1);

            //---------------------------------------------------------------------
            // Compute in2 @ W2 (in pairs of 4)
            //---------------------------------------------------------------------

            cb_c2s_out.reserve_back(num_w0_w1_tiles_h);

            // Init pack_untilize ONCE before the iter loop (hoisted, mirrors moe_gpt pattern).
            // Cycling init/uninit per-iter triggers BH's MATH reconfig_remap workaround
            // (pack_untilize.h:66-80, tt-metal#17132) which races with in-flight PACR/MOP
            // execution and produces garbage output (NaN/Inf) on BH silicon.
            pack_untilize_dest_init<
                /*block_ct_dim=*/w2_tiles_per_iter_w,
                /*full_ct_dim=*/Cfg::w2_tiles_per_expert_w>(cb_c2s_out_id);

            for (uint32_t iter = 0; iter < Cfg::num_a2a_iters; ++iter) {
                // Half-width last iteration (non-default transaction size): 2 output tiles, blocks of 2 wide x
                // half_block_tiles_h K rows. The pack below stays 4 wide: DEST tiles 2 and 3 are zero
                // (cleared at the previous release of this DEST half) and dm1 copies only the valid tiles.
                const bool half_iter = Cfg::w2_last_iter_half && iter == Cfg::num_a2a_iters - 1;
                const uint32_t w2_row_tiles = half_iter ? moe_ring::W2_HALF_A2A_ITER_TILES_W : w2_tiles_per_iter_w;
                const uint32_t w2_blocks_this_iter =
                    half_iter ? Cfg::w2_blocks_per_half_a2a_iter : w2_blocks_per_a2a_iter;
                if (half_iter) {
                    matmul_block_init(
                        mz_in2cb,
                        cb_r2c_w2_id,
                        /*transpose=*/false,
                        /*ct_dim=*/moe_ring::W2_HALF_A2A_ITER_TILES_W,
                        /*rt_dim=*/1,
                        /*kt_dim=*/1);
                }
                uint32_t src_core = ring_core_id;
                uint32_t dm1_tiles_remaining = shard_tiles_lut[ring_core_id];
                // MZ_FLAGS bit 1 (needs bit 0 in dm1): iterations >= 1 reuse the in2 pieces of iteration 0, no ring
                // tokens bit 2 (all-gather): ONE token per chunk (waited at iteration 0, popped after the last
                // iteration), no per-piece waits
                const bool mz_sync = !(((get_named_compile_time_arg_val("mz_flags") & 2u) != 0) && iter > 0);
                const bool tok_wait = mz_ag ? (iter == 0) : mz_sync;
                const bool tok_piece = !mz_ag && mz_sync;
                const bool tok_pop = mz_ag ? (iter == Cfg::num_a2a_iters - 1) : mz_sync;
                UNPACK(mz_t = MZ_WALL());
                if (tok_wait) {
                    cb_w2c_rdy.wait_front(1);
                }
                UNPACK(mz_ring += MZ_WALL() - mz_t);

                uint32_t in2_offset = mz_own_slot, in2_index = mz_own_slot;

                tile_regs_acquire();

                uint32_t w2_k_tracker = 0;
                for (uint32_t block_id = 0; block_id < w2_blocks_this_iter; ++block_id) {
                    UNPACK(mz_t = MZ_WALL());
                    cb_r2c_w2.wait_front(w2_tiles_per_block);
                    UNPACK(mz_w2w += MZ_WALL() - mz_t);
                    for (uint32_t k = 0; k < w2_tiles_per_block; k += w2_row_tiles) {
                        if constexpr (has_bias) {
                            if (w2_k_tracker == num_w2_tiles_h) {
                                // Bias addition: matmul(ones_tile, bias_row); padding K slots do not consume in2/dm1.
                                matmul_block(
                                    cb_c2c_ones_tile_id,
                                    cb_r2c_w2_id,
                                    0,
                                    /*in1_index=*/k,
                                    /*idst=*/0,
                                    /*transpose=*/false,
                                    /*ct_dim=*/w2_row_tiles,
                                    /*rt_dim=*/1,
                                    /*kt_dim=*/1);
                                w2_k_tracker++;
                                continue;
                            }
                        }
                        if (w2_k_tracker >= num_w2_tiles_h) {
                            continue;  // skip padding K slots (bias: after bias tile; no_bias: at/past logical K)
                        }
                        if (dm1_tiles_remaining == 0) {
                            if (tok_piece) {
                                cb_w2c_rdy.pop_front(1);
                                UNPACK(mz_t = MZ_WALL());
                                cb_w2c_rdy.wait_front(1);
                                UNPACK(mz_ring += MZ_WALL() - mz_t);
                            }
                            src_core = (src_core == 0) ? num_cores - 1 : src_core - 1;
                            dm1_tiles_remaining = shard_tiles_lut[src_core];
                            in2_offset = mz_ag ? src_core * tiles_per_step : in2_offset + tiles_per_step;
                            in2_index = in2_offset;
                        }
                        dm1_tiles_remaining--;

                        if constexpr ((get_named_compile_time_arg_val("mz_flags") & 256u) == 0) {
                            matmul_block(
                                mz_in2cb,
                                cb_r2c_w2_id,
                                in2_index++,
                                /*in1_index=*/k,
                                /*idst=*/0,
                                /*transpose=*/false,
                                /*ct_dim=*/w2_row_tiles,
                                /*rt_dim=*/1,
                                /*kt_dim=*/1);
                        }
                        w2_k_tracker++;
                    }
                    cb_r2c_w2.pop_front(w2_tiles_per_block);
                }
                if (tok_pop) {
                    cb_w2c_rdy.pop_front(1);
                }

                tile_regs_commit();

                tile_regs_wait();
                pack_untilize_dest</*block_ct_dim=*/w2_tiles_per_iter_w, /*full_ct_dim=*/Cfg::w2_tiles_per_expert_w>(
                    cb_c2s_out_id, /*block_rt_dim=*/1, /*block_c_index=*/iter);

                tile_regs_release();
            }

            // Uninit pack_untilize ONCE after the iter loop (hoisted, mirrors moe_gpt pattern).
            pack_untilize_uninit(cb_c2s_out_id);

            UNPACK(MZ_TS("C_W2", MZ_PACK(mz_w2w, mz_ring)));
            cb_c2s_out.push_back(num_w0_w1_tiles_h);

            // Toggle the buffer to use
            use_second_half_buffer = !use_second_half_buffer;
            // Restore packer data format for next chunk's activation pipeline (mirrors moe_gpt:342).
            pack_reconfig_data_format(cb_s2c_in2_id);

        }  // end for (chunk)
    }  // end for (expert_id)

    // Drain the pipeline - the last dummy push
    cb_r2c_w2.wait_front(w2_tiles_per_block);
    cb_r2c_w2.pop_front(w2_tiles_per_block);
}

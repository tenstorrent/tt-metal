// SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/compute/compute_kernel_api.h"
#include "api/compute/tilize.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/operations/common/shared_with_host/runtime_length.hpp"
#include "grouped_n_split.hpp"
#ifdef GATHER_IN1
#include "api/compute/experimental/matmul_custom.h"
#endif
#if defined(FUSE_SWIGLU) || defined(GROUPED_N)
// The GLU of a (gate, up) tile pair: the MoE experts' (common/kernels/expert_activation.hpp) - its kind the named
// compile-time arg "expert_activation" (SiLU, SiTU), its constants the expert_activation_*_bits named args
#include "api/compute/pack.h"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/expert_activation.hpp"
#endif
#include <type_traits>

#ifdef FUSE_SWIGLU
constexpr uint32_t out_glu_div = 2;  // a gate/up tile pair packs one output tile
#else
constexpr uint32_t out_glu_div = 1;
#endif

// Program factory options: Blackhole row MOP (one math MOP per reuse row of a subblock), in1 in column chunks of
// in1_chunk_w columns (0: whole blocks, multicast only), the last K block packed straight to the output.
constexpr bool row_mop = get_named_compile_time_arg_val("row_mop");
constexpr uint32_t in1_chunk_w = get_named_compile_time_arg_val("in1_chunk_w");
constexpr bool direct_out = get_named_compile_time_arg_val("direct_out");

#if defined(FUSE_SWIGLU) || defined(GROUPED_N)
constexpr expert_activation::Kind glu_activation =
    static_cast<expert_activation::Kind>(get_named_compile_time_arg_val("expert_activation"));

// Fused GLU output stage. The matmul produced an interleaved gate/up block in `in_cb`: within each M row, column tile
// 2p is the gate projection and 2p+1 the up projection (the weight was tile-pair interleaved on the host). Each pair
// emits one output tile = act(gate, up) (expert_activation: silu(gate) * up, or SiTU-GLU), so the block shrinks from
// N_block_tiles to N_block_tiles/2 along N. No extra CB / DRAM round-trip. N_block_tiles must be even (enforced
// host-side). The MATH thread moves the pair into DEST; the activation runs on the PACK thread's SFPU, as the MoE
// experts run it, so the MATH thread goes on to the next pair.
//
// With FUSE_BIAS: bias is interleaved identically (tile 2p = gate bias, 2p+1 = up bias)
// and added via row-broadcast before the activation: out = act(gate + bias_gate, up + bias_up).
//
// This epilogue serves where the direct output does not run (bias, a single K block, odd subblocks, ...); with the
// direct output, the last K block applies the GLU itself (matmul_blocks_k), overlapped with the matmul.
void swiglu_block(uint32_t in_cb, uint32_t bias_cb, uint32_t out_cb, uint32_t M_block_tiles, uint32_t N_block_tiles) {
#ifdef FUSE_BIAS
    reconfig_data_format(in_cb, bias_cb);
    add_bcast_rows_init(in_cb, bias_cb);
#else
    reconfig_data_format_srca(in_cb);
    copy_init(in_cb);
#endif
    pack_reconfig_data_format(out_cb);
    expert_activation::init<glu_activation>();

    constexpr uint32_t GATE_DST = 0;
    constexpr uint32_t UP_DST = 1;  // expert_activation::tile_pair: up at gate + 1
    const uint32_t out_N_block_tiles = N_block_tiles >> 1;

    for (uint32_t m = 0; m < M_block_tiles; m++) {
        const uint32_t row_base = m * N_block_tiles;
        for (uint32_t p = 0; p < out_N_block_tiles; p++) {
            const uint32_t gate_n = p << 1;
            const uint32_t up_n = gate_n + 1;
            const uint32_t gate_tile_id = row_base + gate_n;
            const uint32_t up_tile_id = gate_tile_id + 1;

            tile_regs_acquire();
#ifdef FUSE_BIAS
            add_tiles_bcast<BroadcastType::ROW>(in_cb, bias_cb, gate_tile_id, gate_n, GATE_DST);
            add_tiles_bcast<BroadcastType::ROW>(in_cb, bias_cb, up_tile_id, up_n, UP_DST);
#else
            copy_tile(in_cb, gate_tile_id, GATE_DST);
            copy_tile(in_cb, up_tile_id, UP_DST);
#endif
            tile_regs_commit();

            tile_regs_wait();
            // the PACK thread's SFPU on this DEST half: the pair's activation in place, then the pack
            PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
            expert_activation::tile_pair<glu_activation>(GATE_DST);
            PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
            pack_tile(GATE_DST, out_cb);
            tile_regs_release();
        }
        cb_push_back(out_cb, out_N_block_tiles);
    }
}
#endif  // FUSE_SWIGLU || GROUPED_N

void copy_block(CircularBuffer& in_cb, CircularBuffer& out_cb, uint32_t M_block_tiles, uint32_t N_block_tiles) {
    copy_init(in_cb.get_cb_id());
    reconfig_data_format_srca(in_cb.get_cb_id());
    pack_reconfig_data_format(out_cb.get_cb_id());
    uint32_t fused_act_dst_id = 0;

    uint32_t tile_id = 0;
    for (uint32_t m = 0; m < M_block_tiles; m++) {
        for (uint32_t n = 0; n < N_block_tiles; n++) {
            tile_regs_acquire();
            copy_tile(in_cb.get_cb_id(), tile_id, fused_act_dst_id /*dst*/);
#ifdef SFPU_OP_INIT_ACTIVATION
            SFPU_OP_FUNC_ACTIVATION
#endif
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(fused_act_dst_id, out_cb.get_cb_id());
            tile_regs_release();
            tile_id++;
        }
        out_cb.push_back(N_block_tiles);
    }
}

// For caller: if FUSE_TERNARY defined then out_cb == in_cb
/**
 * Add bias to input block
 * Performs: output = input + bias (row broadcast)
 *
 * stream_output:
 *   - true: Pushes tiles one row at a time (for intermediate output to next stage)
 *   - false: Pushes all tiles at end (for final output)
 */
void add_bias_block(
    CircularBuffer& in_cb,
    CircularBuffer& bias_cb,
    CircularBuffer& out_cb,
    uint32_t M_block_tiles,
    uint32_t N_block_tiles) {
    add_bcast_rows_init(in_cb.get_cb_id(), bias_cb.get_cb_id());
    reconfig_data_format(in_cb.get_cb_id(), bias_cb.get_cb_id());
    pack_reconfig_data_format(out_cb.get_cb_id());
    uint32_t fused_act_dst_id = 0;

    uint32_t tile_id = 0;
    for (uint32_t m = 0; m < M_block_tiles; m++) {
        for (uint32_t n = 0; n < N_block_tiles; n++) {
            tile_regs_acquire();
            add_tiles_bcast<BroadcastType::ROW>(
                in_cb.get_cb_id(), bias_cb.get_cb_id(), tile_id, n, fused_act_dst_id /*dst*/);
#ifdef SFPU_OP_INIT_ACTIVATION
            SFPU_OP_FUNC_ACTIVATION
#endif
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(fused_act_dst_id, out_cb.get_cb_id());
            tile_regs_release();
            tile_id++;
        }
        out_cb.push_back(N_block_tiles);
    }
}

void add_bias_and_addcmul_block(
    CircularBuffer& intermediate_cb,
    CircularBuffer& bias_cb,
    CircularBuffer& ternary_a_cb,
    CircularBuffer& ternary_b_cb,
    uint32_t scalar_value,
    CircularBuffer& out_cb,
    uint32_t M_block_tiles,
    uint32_t N_block_tiles,
    uint32_t broadcast_ternary_b) {
    // Note: unary_bcast_tile does not work with fp32_acc_to_dest=True.
    // As a workaround, we perform addcmul through multiple LLKs calls (mul_tiles, mul_unary_tile, add_tiles_bcast).

    const uint32_t out_block_num_tiles = M_block_tiles * N_block_tiles;

    constexpr uint32_t DST_ID = 0;
#ifdef FUSE_BIAS
    // ============================================
    // STEP 1: Add bias block
    // Read from intermediate_cb and write back to intermediate_cb
    // ============================================

    add_bcast_rows_init(intermediate_cb.get_cb_id(), bias_cb.get_cb_id());
    reconfig_data_format(intermediate_cb.get_cb_id(), bias_cb.get_cb_id());
    pack_reconfig_data_format(intermediate_cb.get_cb_id());

    // Wait for ALL input data ONCE at the beginning
    bias_cb.wait_front(N_block_tiles);

    // Unpacker waits for intermediate_cb to be ready
    intermediate_cb.wait_front(out_block_num_tiles);

    for (uint32_t m = 0; m < M_block_tiles; m++) {
        for (uint32_t n = 0; n < N_block_tiles; n++) {
            uint32_t tile_id = m * N_block_tiles + n;

            tile_regs_acquire();
            add_tiles_bcast<BroadcastType::ROW>(intermediate_cb.get_cb_id(), bias_cb.get_cb_id(), tile_id, n, DST_ID);

            tile_regs_commit();
            tile_regs_wait();
            pack_tile(DST_ID, intermediate_cb.get_cb_id());
            tile_regs_release();
        }
    }

    // Pop input and push output ONCE at the end
    // intermediate_cb.wait_front(out_block_num_tiles); // Unpacker-Packer sync
    // intermediate_cb.pop_front(out_block_num_tiles);
    bias_cb.pop_front(N_block_tiles);

    intermediate_cb.pop_front(out_block_num_tiles);

    // Restore intermediate_cb to ready (+ sync packer/unpacker)
    intermediate_cb.reserve_back(out_block_num_tiles);
    intermediate_cb.push_back(out_block_num_tiles);
#endif  // FUSE_BIAS

    // ============================================
    // STEP 2: Multiply by ternary_b and scalar
    // Read from intermediate_cb and write back to intermediate_cb
    // broadcast_ternary_b: 1 = single row broadcast, 0 = row-by-row streaming
    // ============================================

    intermediate_cb.wait_front(out_block_num_tiles);

    uint32_t tile_id = 0;

    if (broadcast_ternary_b) {
        // === BROADCAST: single row, wait/pop once ===
        ternary_b_cb.wait_front(N_block_tiles);

#ifndef TERNARY_B_IS_FLOAT32
        mul_bcast_rows_init(intermediate_cb.get_cb_id(), ternary_b_cb.get_cb_id());
#else
        // Full re-arm (hw_configure + pack_dest/math_pack_sync), matching the pre-cleanup
        // 2-arg unary_bcast_init(ternary_b_cb, intermediate_cb); this runs after matmul_blocks_k
        // regardless of FUSE_BIAS, so a plain reconfig would drop the MATH<->PACK DST re-arm.
        // TODO(#52395): compute_kernel_hw_startup is a call-once API; this mid-kernel re-init (preserving the
        // pre-cleanup full-init behaviour) should become a targeted DST re-arm.
        compute_kernel_hw_startup(ternary_b_cb.get_cb_id(), intermediate_cb.get_cb_id());
        unary_bcast_init<BroadcastType::ROW>(ternary_b_cb.get_cb_id());
#endif  // TERNARY_B_IS_FLOAT32

        binop_with_scalar_tile_init();
        reconfig_data_format(intermediate_cb.get_cb_id(), ternary_b_cb.get_cb_id());
        pack_reconfig_data_format(intermediate_cb.get_cb_id());

        tile_id = 0;
        for (uint32_t m = 0; m < M_block_tiles; m++) {
            for (uint32_t n = 0; n < N_block_tiles; n++) {
                tile_regs_acquire();

#ifndef TERNARY_B_IS_FLOAT32
                // LLK BUG: unary_bcast gives bad values if mixing fp32_acc_to_dest=True and bfloat16 circular buffer
                // (https://github.com/tenstorrent/tt-llk/issues/1338)
                // To avoid the bug, we use:
                // - unary_bcast/mul_binary_tile for fp32 (more accurate)
                // - mul_tiles_bcast for bfloat16 (LLK bug workaround).

                // ternary_b_cb is [1, N], broadcast across M rows
                mul_tiles_bcast<BroadcastType::ROW>(
                    intermediate_cb.get_cb_id(), ternary_b_cb.get_cb_id(), tile_id, n, DST_ID);
#else
                constexpr uint32_t TERNARY_B_DST_ID = 1;
                // TODO(#52395): compute_kernel_hw_startup is a call-once API; this mid-kernel re-init (preserving the pre-cleanup full-init behaviour) should become a targeted DST re-arm.
                compute_kernel_hw_startup(ternary_b_cb.get_cb_id(), intermediate_cb.get_cb_id());
                unary_bcast_init<BroadcastType::ROW>(ternary_b_cb.get_cb_id());
                unary_bcast<BroadcastType::ROW>(ternary_b_cb.get_cb_id(), n, TERNARY_B_DST_ID);

                copy_init(intermediate_cb.get_cb_id());
                copy_tile(intermediate_cb.get_cb_id(), tile_id, DST_ID);

                mul_binary_tile_init();
                mul_binary_tile(DST_ID, TERNARY_B_DST_ID, DST_ID);
#endif  // TERNARY_B_IS_FLOAT32

                mul_unary_tile(DST_ID, scalar_value);

                tile_regs_commit();
                tile_regs_wait();
                pack_tile(DST_ID, intermediate_cb.get_cb_id());
                tile_regs_release();
                tile_id++;
            }
        }

        ternary_b_cb.pop_front(N_block_tiles);
    } else {
        // === NO BROADCAST: row-by-row, wait/pop per M row ===
#ifndef TERNARY_B_IS_FLOAT32
        mul_init(intermediate_cb.get_cb_id(), ternary_b_cb.get_cb_id());
#endif
        binop_with_scalar_tile_init();
        reconfig_data_format(intermediate_cb.get_cb_id(), ternary_b_cb.get_cb_id());
        pack_reconfig_data_format(intermediate_cb.get_cb_id());

        tile_id = 0;
        for (uint32_t m = 0; m < M_block_tiles; m++) {
            ternary_b_cb.wait_front(N_block_tiles);
            for (uint32_t n = 0; n < N_block_tiles; n++) {
                tile_regs_acquire();

#ifndef TERNARY_B_IS_FLOAT32
                mul_tiles(intermediate_cb.get_cb_id(), ternary_b_cb.get_cb_id(), tile_id, n, DST_ID);
#else
                constexpr uint32_t TERNARY_B_DST_ID = 1;
                copy_init(ternary_b_cb.get_cb_id());
                copy_tile(ternary_b_cb.get_cb_id(), n, TERNARY_B_DST_ID);

                copy_init(intermediate_cb.get_cb_id());
                copy_tile(intermediate_cb.get_cb_id(), tile_id, DST_ID);

                mul_binary_tile_init();
                mul_binary_tile(DST_ID, TERNARY_B_DST_ID, DST_ID);
#endif  // TERNARY_B_IS_FLOAT32

                mul_unary_tile(DST_ID, scalar_value);

                tile_regs_commit();
                tile_regs_wait();
                pack_tile(DST_ID, intermediate_cb.get_cb_id());
                tile_regs_release();
                tile_id++;
            }
            ternary_b_cb.pop_front(N_block_tiles);
        }
    }

    intermediate_cb.pop_front(out_block_num_tiles);

    // 'refill' intermediate_cb (also synchronize packer/unpacker)
    intermediate_cb.reserve_back(out_block_num_tiles);
    intermediate_cb.push_back(out_block_num_tiles);

    intermediate_cb.wait_front(out_block_num_tiles);

    add_init(intermediate_cb.get_cb_id(), ternary_a_cb.get_cb_id());
    reconfig_data_format(intermediate_cb.get_cb_id(), ternary_a_cb.get_cb_id());
    pack_reconfig_data_format(out_cb.get_cb_id());

    tile_id = 0;
    for (uint32_t m = 0; m < M_block_tiles; m++) {
        // Wait for one row of ternary_a tiles
        ternary_a_cb.wait_front(N_block_tiles);

        for (uint32_t n = 0; n < N_block_tiles; n++) {
            tile_regs_acquire();

            // ternary_a_cb is pushed one row at a time, so use column index n
            add_tiles(intermediate_cb.get_cb_id(), ternary_a_cb.get_cb_id(), tile_id, n, DST_ID);

            tile_regs_commit();
            tile_regs_wait();
            pack_tile(DST_ID, out_cb.get_cb_id());
            tile_regs_release();
            tile_id++;
        }

        ternary_a_cb.pop_front(N_block_tiles);
        out_cb.push_back(N_block_tiles);
    }

    intermediate_cb.pop_front(out_block_num_tiles);
}

#ifdef GATHER_IN1
// The gathered tiles (in0_cb) are the right-hand operand of the tile multiply, which needs them as [K, N] tiles. With
// TRANSPOSE_B the shard is [N, K / n] and the unpacker transposes them; otherwise they are [K, N] tiles already.
#ifdef TRANSPOSE_B
constexpr bool transpose_gathered = true;
#else
constexpr bool transpose_gathered = false;
#endif
#endif

// One K block of an output block (adapted from compute_common.hpp). DIRECT_OUT (last K block) reloads the partials,
// adds this block and packs to out_cb a subblock at a time. With in1 chunks, accumulating blocks go chunk-major.
//
// With FUSE_SWIGLU, DIRECT_OUT also applies the GLU: the subblock's gate/up pairs (DEST 2q, 2q + 1) go through the
// activation on the PACK thread's SFPU, which packs the subblock_w / 2 results. The MATH thread meanwhile reloads and
// multiplies the next subblock in the other DEST half, so the activation overlaps the matmul (the flat routed expert's
// gate/up compute does the same) and the block needs no epilogue pass.
template <bool DIRECT_OUT>
void matmul_blocks_k(
    CircularBuffer& in0_cb,
    CircularBuffer& in1_cb,
    CircularBuffer& partials_cb,
    CircularBuffer& out_cb,
    const uint32_t M_block_tiles,
    const uint32_t N_block_tiles,
    const uint32_t full_M_block_tiles,
    const uint32_t full_N_block_tiles,
    const uint32_t K_block_tiles,
    const uint32_t subblock_h,
    const uint32_t subblock_w) {
    if constexpr (DIRECT_OUT) {
        partials_cb.wait_front(full_M_block_tiles * full_N_block_tiles);
    }
    const uint32_t num_m = ((DIRECT_OUT ? full_M_block_tiles : M_block_tiles) + subblock_h - 1) / subblock_h;
    const uint32_t num_n = ((DIRECT_OUT ? full_N_block_tiles : N_block_tiles) + subblock_w - 1) / subblock_w;
    constexpr bool chunk_major = !DIRECT_OUT && in1_chunk_w > 0;
    const uint32_t num_outer = chunk_major ? num_n : num_m;
    const uint32_t num_inner = chunk_major ? num_m : num_n;
    for (uint32_t outer = 0; outer < num_outer; outer++) {
        for (uint32_t inner = 0; inner < num_inner; inner++) {
            const uint32_t M_start = (chunk_major ? inner : outer) * subblock_h;
            const uint32_t N_start = (chunk_major ? outer : inner) * subblock_w;
            if constexpr (DIRECT_OUT) {
                out_cb.reserve_back(subblock_w / out_glu_div);
                if (M_start >= M_block_tiles || N_start >= N_block_tiles) {
                    out_cb.push_back(subblock_w / out_glu_div);
                    continue;
                }
            }
            uint32_t in1_index = N_start;
            uint32_t in1_k_stride = full_N_block_tiles;
            if constexpr (in1_chunk_w > 0) {
                constexpr uint32_t chunk_w = in1_chunk_w > 0 ? in1_chunk_w : 1;  // never 0: no division by zero
                const uint32_t in1_chunk_tiles = chunk_w * K_block_tiles;
                const uint32_t in1_chunk = N_start / chunk_w;
                if (M_start == 0 && N_start % chunk_w == 0) {
                    in1_cb.wait_front((in1_chunk + 1) * in1_chunk_tiles);
                }
                in1_index = in1_chunk * in1_chunk_tiles + (N_start % chunk_w);
                in1_k_stride = chunk_w;
            }
            tile_regs_acquire();
            if constexpr (DIRECT_OUT) {
                // The earlier K blocks' FP32 partials into DEST, then srcA's format and the matmul init back.
                reconfig_data_format_srca(in1_cb.get_cb_id(), partials_cb.get_cb_id());
                copy_init(partials_cb.get_cb_id());
                copy_block(partials_cb.get_cb_id(), M_start * full_N_block_tiles + N_start, 0, subblock_w);
                reconfig_data_format_srca(partials_cb.get_cb_id(), in1_cb.get_cb_id());
                matmul_block_init<row_mop>(
                    in0_cb.get_cb_id(), in1_cb.get_cb_id(), false /*transpose*/, subblock_w, subblock_h, K_block_tiles);
            }
#ifdef GATHER_IN1
            // in0_cb holds the gathered tiles (the caller's in1) and in1_cb the activation's. Each output tile is the
            // sum over k of (activation tile) @ (in1 tile): in1_cb on the left and in0_cb on the right, a K step at a
            // time. kernel_main sets the in1 column stride and keeps subblock_h >= subblock_w or subblock_h == 1.
            for (uint32_t k = 0; k < K_block_tiles; k++) {
                matmul_block(
                    in1_cb.get_cb_id(),
                    in0_cb.get_cb_id(),
                    in1_index + k * in1_k_stride,
                    M_start * K_block_tiles + k,
                    0 /*dst_index*/,
                    transpose_gathered /*transpose*/,
                    subblock_h /*ct_dim*/,
                    subblock_w /*rt_dim*/,
                    1 /*kt_dim*/);
            }
#else
            matmul_block_k<row_mop>(
                in0_cb.get_cb_id(),
                in1_cb.get_cb_id(),
                M_start * K_block_tiles /*in0_index*/,
                in1_index,
                0 /*dst_index*/,
                false /*transpose*/,
                subblock_w,
                subblock_h,
                K_block_tiles /*kt_dim*/,
                K_block_tiles /*k_steps*/,
                in1_k_stride);
#endif
            tile_regs_commit();
            tile_regs_wait();
            if constexpr (DIRECT_OUT) {
#ifdef FUSE_SWIGLU
                // the PACK thread's SFPU on this DEST half: each pair's activation in place, then the packs
                PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
                for (uint32_t q = 0; q < subblock_w / 2; q++) {
                    expert_activation::tile_pair<glu_activation>(2 * q);
                }
                PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
                for (uint32_t q = 0; q < subblock_w / 2; q++) {
                    pack_tile<true>(2 * q, out_cb.get_cb_id(), q);
                }
#else
                for (uint32_t w = 0; w < subblock_w; w++) {
                    pack_tile<true>(w, out_cb.get_cb_id(), w);
                }
#endif
            } else {
                uint32_t dst = 0;
#ifdef GATHER_IN1  // DST holds subblock_w rows of subblock_h tiles
                for (uint32_t w = 0; w < subblock_w; w++) {
                    for (uint32_t h = 0; h < subblock_h; h++) {
#else
                for (uint32_t h = 0; h < subblock_h; h++) {
                    for (uint32_t w = 0; w < subblock_w; w++) {
#endif
                        pack_tile<true>(
                            dst++, partials_cb.get_cb_id(), (M_start + h) * full_N_block_tiles + N_start + w);
                    }
                }
            }
            tile_regs_release();
            if constexpr (DIRECT_OUT) {
                out_cb.push_back(subblock_w / out_glu_div);
            }
        }
    }
    if constexpr (DIRECT_OUT) {
        partials_cb.pop_front(full_M_block_tiles * full_N_block_tiles);
    }
}

void kernel_main() {
    constexpr uint32_t K_num_blocks = get_compile_time_arg_val(0);
    constexpr uint32_t M_block_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t K_block_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t N_block_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t N_blocks_per_core = get_compile_time_arg_val(4);
    constexpr uint32_t subblock_h = get_compile_time_arg_val(5);
    constexpr uint32_t subblock_w = get_compile_time_arg_val(6);
    static_assert(
        !direct_out || get_named_compile_time_arg_val("out_piece_w") == subblock_w / out_glu_div,
        "the writers take the output in the pieces the compute packs");
    constexpr uint32_t in0_parallel_axis_cores = get_compile_time_arg_val(7);

    // Same uniform M split as the data-movement kernels (see dm_in0_sender.cpp).
    const uint32_t M_tiles = get_common_arg_val<uint32_t>(0);
    // This core's M and N ranges, from its logical coordinates (see AgmmCore in matmul_dataflow_common.hpp)
    constexpr bool transpose_grid = get_named_compile_time_arg_val("transpose_grid");
    constexpr uint32_t N_tiles_per_core = get_named_compile_time_arg_val("N_tiles_per_core");
    const uint32_t in0_idx = transpose_grid ? get_absolute_logical_x() : get_absolute_logical_y();
    const uint32_t in1_idx = transpose_grid ? get_absolute_logical_y() : get_absolute_logical_x();
    const uint32_t N_start_tile = N_tiles_per_core * in1_idx;
    const uint32_t N_end_tile = N_start_tile + N_tiles_per_core;
    [[maybe_unused]] const auto [M_tiles_per_core, M_blocks_per_core, padded_M_tiles, M_start_tile, M_end_tile] =
        ttnn::runtime_length::uniform_split(M_tiles, in0_parallel_axis_cores, in0_idx, M_block_tiles);

#ifdef FUSE_TERNARY
    const uint32_t fused_ternary_scalar_uint = get_common_arg_val<uint32_t>(1);
    const uint32_t broadcast_ternary_b = get_common_arg_val<uint32_t>(2);
#else
    // Default value when ternary is not fused (not used, helps compiler optimize)
    constexpr uint32_t fused_ternary_scalar_uint = 0;
    constexpr uint32_t broadcast_ternary_b = 1;
#endif

    constexpr uint32_t in0_cb_id = tt::CBIndex::c_0;
    constexpr uint32_t in1_cb_id = tt::CBIndex::c_1;
    constexpr uint32_t out_cb_id = tt::CBIndex::c_2;
    constexpr uint32_t intermediate_cb_id = tt::CBIndex::c_3;
    constexpr uint32_t in2_cb_id = tt::CBIndex::c_4;
    constexpr uint32_t ternary_a_cb_id = tt::CBIndex::c_5;
    constexpr uint32_t ternary_b_cb_id = tt::CBIndex::c_6;

    CircularBuffer in0_cb(in0_cb_id);
    CircularBuffer in1_cb(in1_cb_id);
    CircularBuffer out_cb(out_cb_id);
    CircularBuffer intermediate_cb(intermediate_cb_id);
    CircularBuffer in2_cb(in2_cb_id);
    CircularBuffer ternary_a_cb(ternary_a_cb_id);
    CircularBuffer ternary_b_cb(ternary_b_cb_id);

#ifdef SFPU_OP_INIT_ACTIVATION
    SFPU_OP_INIT_ACTIVATION
#endif

#ifdef FUSE_SWIGLU
    static_assert(!direct_out || subblock_w % 2 == 0, "the direct output's GLU takes whole gate/up pairs");
#ifdef FUSE_BIAS
    static_assert(!direct_out, "the direct output adds no bias");
#endif
#endif
#ifdef GATHER_IN1
    static_assert(!direct_out && in1_chunk_w == 0, "gather_in1 takes whole in1 blocks and no direct output");
    compute_kernel_hw_startup<SrcOrder::Reverse>(in1_cb_id, in0_cb_id, intermediate_cb_id);
    matmul_init(in1_cb_id, in0_cb_id, transpose_gathered /*transpose*/);
#else
    compute_kernel_hw_startup<SrcOrder::Reverse>(in0_cb_id, in1_cb_id, intermediate_cb_id);
    matmul_init(in0_cb_id, in1_cb_id);
#endif

    constexpr uint32_t in0_block_num_tiles = M_block_tiles * K_block_tiles;
    constexpr uint32_t in1_block_num_tiles = K_block_tiles * N_block_tiles;
    constexpr uint32_t out_block_num_tiles = M_block_tiles * N_block_tiles;

    constexpr uint32_t M_num_subblocks = M_block_tiles / subblock_h;
    constexpr uint32_t N_num_subblocks = N_block_tiles / subblock_w;

    bool reuse_in0_block = false;

    uint32_t current_M_block_tiles = M_block_tiles;
    uint32_t current_N_block_tiles = N_block_tiles;
    uint32_t current_subblock_h = subblock_h;
    uint32_t current_subblock_w = subblock_w;

    for (uint32_t m_block_iter = 0; m_block_iter < M_blocks_per_core; m_block_iter++) {
        uint32_t m_tile = M_start_tile + m_block_iter * M_block_tiles;
        uint32_t m_tile_end = std::min(m_tile + M_block_tiles, M_end_tile);
        current_M_block_tiles = m_tile_end - m_tile;
        current_subblock_h = std::min(current_M_block_tiles, subblock_h);

        for (uint32_t n_block_iter = 0; n_block_iter < N_blocks_per_core; n_block_iter++) {
            uint32_t n_tile = N_start_tile + n_block_iter * N_block_tiles;
            uint32_t n_tile_end = std::min(n_tile + N_block_tiles, N_end_tile);
            current_N_block_tiles = n_tile_end - n_tile;
#ifdef GROUPED_N
            n_tile = grp_phys_n(n_tile);
            n_tile_end = n_tile + current_N_block_tiles;
#endif
            current_subblock_w = std::min(current_N_block_tiles, subblock_w);

#ifdef GATHER_IN1
            // The multiply takes subblock_h >= subblock_w or subblock_h == 1 (see the column stride). An output block
            // of a short last M block that is neither goes one tile row at a time.
            current_subblock_h = std::min(current_M_block_tiles, subblock_h);
            if (current_subblock_h < current_subblock_w) {
                current_subblock_h = 1;
            }
            // The formats before the init: on Blackhole the matmul init reads the operand's format and tile size.
            reconfig_data_format(in0_cb_id, in1_cb_id);
            matmul_block_init(
                in1_cb_id, in0_cb_id, transpose_gathered /*transpose*/, current_subblock_h, current_subblock_w, 1);
            matmul_set_in1_column_stride(in0_cb_id, K_block_tiles);
#else
            // The formats before the init: on Blackhole the matmul init reads the operand's format and tile size.
            reconfig_data_format(in1_cb_id, in0_cb_id);
            matmul_block_init<row_mop>(
                in0_cb_id,
                in1_cb_id,
                false /*transpose*/,
                current_subblock_w /*ct_dim*/,
                current_subblock_h /*rt_dim*/,
                K_block_tiles /*kt_dim*/);
#endif
            pack_reconfig_data_format(intermediate_cb_id);
            // Accumulation buffer
            intermediate_cb.reserve_back(out_block_num_tiles);
            for (uint32_t k_block = 0; k_block < K_num_blocks; k_block++) {
                in0_cb.wait_front(in0_block_num_tiles);
                if constexpr (in1_chunk_w == 0) {  // chunked: matmul_blocks_k waits for each chunk
                    in1_cb.wait_front(in1_block_num_tiles);
                }

                // The last K block reloads the earlier blocks' partials and packs straight to the output.
                const bool last_direct = direct_out && k_block == K_num_blocks - 1;
                if (last_direct) {
                    intermediate_cb.push_back(out_block_num_tiles);
                    PACK((llk_pack_reconfig_l1_acc(0)));
                    pack_reconfig_data_format(out_cb.get_cb_id());
#ifdef FUSE_SWIGLU
                    expert_activation::init<glu_activation>();
#endif
                }
                auto run = [&](auto direct) {
                    matmul_blocks_k<decltype(direct)::value>(
                        in0_cb,
                        in1_cb,
                        intermediate_cb,
                        out_cb,
                        current_M_block_tiles,
                        current_N_block_tiles,
                        M_block_tiles,
                        N_block_tiles,
                        K_block_tiles,
                        current_subblock_h,
                        current_subblock_w);
                };
                if (last_direct) {
                    run(std::true_type{});
                    pack_reconfig_data_format(intermediate_cb.get_cb_id());
                } else {
                    run(std::false_type{});
                }

                if (k_block == K_num_blocks - 1) {
                    /**
                     * On next iteration we might get reuse on in0.
                     * Only valid for Ring: k_forward toggles each n_block_iter so the last
                     * actual_k_block of n=X equals the first of n=X+1. Linear keeps k_forward
                     * fixed, so reusing would feed the previous iter's last K-block (=
                     * K_num_blocks-1) when the new iter wants K-block 0. Force fresh read.
                     */
#if !defined(IS_LINEAR) && !defined(K_FORWARD_ONLY)
                    if (n_block_iter < N_blocks_per_core - 1) {
                        // going to stride on N, so reuse in0
                        reuse_in0_block = true;
                    }
#endif
                }
                if (!reuse_in0_block) {
                    in0_cb.pop_front(in0_block_num_tiles);
                }
                in1_cb.pop_front(in1_block_num_tiles);
                reuse_in0_block = false;
                if (k_block == 0) {
                    PACK((llk_pack_reconfig_l1_acc(1)));
                }
            }

            if constexpr (!direct_out) {  // direct output: pushed before the last K block
                intermediate_cb.push_back(out_block_num_tiles);
            }
            PACK((llk_pack_reconfig_l1_acc(0)));
#ifdef GATHER_IN1
            matmul_set_in1_column_stride(in0_cb_id, 1);
#endif
            if constexpr (direct_out) {
                continue;  // the last K block already wrote out_cb
            }

#ifdef FUSE_SWIGLU
            // SwiGLU collapses the interleaved gate/up block to half its N width.
            out_cb.reserve_back(out_block_num_tiles >> 1);
            intermediate_cb.wait_front(out_block_num_tiles);
#ifdef FUSE_BIAS
            in2_cb.wait_front(N_block_tiles);
#endif
            swiglu_block(
                intermediate_cb.get_cb_id(), in2_cb.get_cb_id(), out_cb.get_cb_id(), M_block_tiles, N_block_tiles);
#ifdef FUSE_BIAS
            in2_cb.pop_front(N_block_tiles);
#endif
            intermediate_cb.pop_front(out_block_num_tiles);

#elif defined(GROUPED_N)
            // Group B blocks (gate / up pairs) -> SwiGLU at half width; group A: copied as is.
            if (n_tile >= GRP_A_TILES) {
                out_cb.reserve_back(out_block_num_tiles >> 1);
                intermediate_cb.wait_front(out_block_num_tiles);
                swiglu_block(
                    intermediate_cb.get_cb_id(), in2_cb.get_cb_id(), out_cb.get_cb_id(), M_block_tiles, N_block_tiles);
                intermediate_cb.pop_front(out_block_num_tiles);
            } else {
                out_cb.reserve_back(out_block_num_tiles);
                intermediate_cb.wait_front(out_block_num_tiles);
                copy_block(intermediate_cb, out_cb, M_block_tiles, N_block_tiles);
                intermediate_cb.pop_front(out_block_num_tiles);
            }

#elif !defined(FUSE_TERNARY)
            out_cb.reserve_back(out_block_num_tiles);
            intermediate_cb.wait_front(out_block_num_tiles);
#ifndef FUSE_BIAS
            copy_block(intermediate_cb, out_cb, M_block_tiles, N_block_tiles);
#else
            in2_cb.wait_front(N_block_tiles);
            add_bias_block(intermediate_cb, in2_cb, out_cb, M_block_tiles, N_block_tiles);
            in2_cb.pop_front(N_block_tiles);
#endif  // FUSE_BIAS
            intermediate_cb.pop_front(out_block_num_tiles);

#else   // FUSE_TERNARY is set
            out_cb.reserve_back(out_block_num_tiles);
            add_bias_and_addcmul_block(
                intermediate_cb,
                in2_cb,
                ternary_a_cb,
                ternary_b_cb,
                fused_ternary_scalar_uint,
                out_cb,
                M_block_tiles,
                N_block_tiles,
                broadcast_ternary_b);
#endif  // FUSE_TERNARY
        }
    }
}

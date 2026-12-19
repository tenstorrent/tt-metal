// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#define REDUCE_OP (PoolType::MAX)
#define REDUCE_DIM (ReduceDim::REDUCE_ROW)

#include "api/debug/assert.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/eltwise_binary_sfpu.h"
#if defined(SDPA_FP32_ONLINE_STATE) || defined(SDPA_FP32_ROW_SUM)
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/eltwise_unary/typecast.h"
#endif
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/eltwise_unary/negative.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/reduce.h"
#include "api/compute/reduce_custom.h"
#include "api/dataflow/circular_buffer.h"
#ifdef SDPA_FP32_SCORE_MATH
#include "api/compute/experimental/2_0/bcast.h"
#include "api/compute/experimental/2_0/reconfig_data_format.h"
#endif
#include "cpp/ttnn/operations/transformer/sdpa/device/kernels/q_chunk_remapping.hpp"
#include "cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/chunked_prefill_utils.hpp"
#include "cpp/ttnn/kernel_lib/dest_helpers.hpp"
#if defined(TRISC_MATH) || defined(TRISC_PACK)
#include "experimental/llk_sfpu/ckernel_sfpu_sdpa.h"
#endif

ALWI void sdpa_reduce_copy_tile_to_dst_init_short(uint32_t cbid, uint32_t transpose = 0) {
    UNPACK((llk_unpack_A_init<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, UnpackToDestEn>(
        transpose, true /*transpose within 16x16 face*/, cbid)));

    MATH((llk_math_eltwise_unary_datacopy_init<
          DataCopyType::A2D,
          DST_ACCUM_MODE,
          BroadcastType::NONE,
          false,  // is_int_fpu_en
          PackMode::Default>(cbid)));
}

/**
 * in0_cb = max(in0_cb, in1_cb)
 */
template <uint32_t num_tiles>
void max_block_inplace(uint32_t in0, uint32_t in1) {
    CircularBuffer cb_in0(in0);
    CircularBuffer cb_in1(in1);
    // inputs come in full, outputs go out full
    copy_init(in0);
    copy_init(in1);
    binary_max_tile_init();
    constexpr uint32_t dst_reg_0 = 0;
    constexpr uint32_t dst_reg_1 = 1;
    cb_in0.wait_front(num_tiles);
    cb_in1.wait_front(num_tiles);
    for (uint32_t i = 0; i < num_tiles; ++i) {
        tile_regs_acquire();
        copy_tile(in0, i, dst_reg_0);
        copy_tile(in1, i, dst_reg_1);
        binary_max_tile(dst_reg_0, dst_reg_1, dst_reg_0, VectorMode::C);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(dst_reg_0, in0);
        tile_regs_release();
    }
    cb_in0.pop_front(num_tiles);
    cb_in0.reserve_back(num_tiles);
    cb_in0.push_back(num_tiles);
}

#ifdef TRISC_MATH
inline void sdpa_max_sfpi(const std::uint32_t in0, const std::uint32_t in1, const std::uint32_t out) {
    constexpr std::uint32_t dst_tile_size_sfpi = 32;
#pragma GCC unroll 8
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat a = sfpi::dst_reg[in0 * dst_tile_size_sfpi];
        const sfpi::vFloat b = sfpi::dst_reg[in1 * dst_tile_size_sfpi];
        v_if(b > a) { a = b; }
        v_endif;
        sfpi::dst_reg[out * dst_tile_size_sfpi] = a;
        sfpi::dst_reg++;
    }
}
#endif

// max_block without SFPLOADMACRO, whose state races the pack thread's exp when a merge follows the K loop.
void max_block_sfpi(uint32_t in0, uint32_t in1, uint32_t out_cb, uint32_t num_tiles) {
    CircularBuffer cb_in0(in0);
    CircularBuffer cb_in1(in1);
    CircularBuffer cb_out(out_cb);
    copy_init(in0);
    add_binary_tile_init();
    cb_in0.wait_front(num_tiles);
    cb_in1.wait_front(num_tiles);
    cb_out.reserve_back(num_tiles);
    for (uint32_t i = 0; i < num_tiles; ++i) {
        tile_regs_acquire();
        copy_tile(in0, i, 0);
        copy_tile(in1, i, 1);
        MATH((_llk_math_eltwise_binary_sfpu_params_(sdpa_max_sfpi, 0, 1, 0, VectorMode::RC)));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, out_cb, i);
        tile_regs_release();
    }
    cb_out.push_back(num_tiles);
}

// Pushes num_tiles zero tiles to out_cb, made as x - x from the front tile of like_cb (which stays).
void zero_block(uint32_t like_cb, uint32_t out_cb, uint32_t num_tiles) {
    CircularBuffer cb_like(like_cb);
    CircularBuffer cb_out(out_cb);
    sub_init(like_cb, like_cb);
    cb_like.wait_front(1);
    cb_out.reserve_back(num_tiles);
    tile_regs_acquire();
    sub_tiles(like_cb, like_cb, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < num_tiles; ++i) {
        pack_tile(0, out_cb);
    }
    tile_regs_release();
    cb_out.push_back(num_tiles);
}

/**
 * out_cb = eltwise_max(in0, in1)
 */
template <VectorMode vector_mode = VectorMode::RC>
void max_block(uint32_t in0, uint32_t in1, uint32_t out_cb, uint32_t num_tiles) {
    CircularBuffer cb_in0(in0);
    CircularBuffer cb_in1(in1);
    CircularBuffer cb_out(out_cb);
    // inputs come in full, outputs go out full
    copy_init(in0);
    binary_max_tile_init();

    constexpr uint32_t dst_reg_0 = 0;
    constexpr uint32_t dst_reg_1 = 1;
    cb_in0.wait_front(num_tiles);
    cb_in1.wait_front(num_tiles);
    cb_out.reserve_back(num_tiles);
    for (uint32_t i = 0; i < num_tiles; ++i) {
        tile_regs_acquire();
        copy_tile(in0, i, dst_reg_0);
        copy_tile(in1, i, dst_reg_1);
        binary_max_tile(dst_reg_0, dst_reg_1, dst_reg_0, vector_mode);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(dst_reg_0, out_cb, i);
        tile_regs_release();
    }
    cb_out.push_back(num_tiles);
}

/**
 * out_cb = reduce[MAX,SUM](in0_cb * scale_cb)
 */
template <
    PoolType pool_type,
    ReduceDim reduce_dim,
    uint32_t in0_cb,
    uint32_t scale_cb,
    uint32_t rows,
    uint32_t cols,
    VectorMode vector_mode = VectorMode::C>
void reduce_c(uint32_t out_cb, uint32_t prev_cb, bool do_eltwise_max = false) {
    CircularBuffer cb_in0(in0_cb);
    CircularBuffer cb_scale(scale_cb);
    CircularBuffer cb_out(out_cb);
    CircularBuffer cb_prev(prev_cb);
    // Precondition: in0_cb has rows*cols produced. in0_cb has tiles in row-major order
    // Precondition: scale_cb has 1 produced
    // Precondition: out_cb has rows free
    // Postcondition: in0_cb has rows*cols produced
    // Precondition: scale_cb has 1 produced
    // Postcondition: out_cb has rows produced
    // If do_eltwise_max == true, prev_cb has rows produced.

#if defined REDUCE_GRANULARITY
    constexpr uint32_t dst_tiles = (rows < REDUCE_GRANULARITY) ? rows : REDUCE_GRANULARITY;
    constexpr uint32_t granularity = (rows >= REDUCE_GRANULARITY) ? (rows / REDUCE_GRANULARITY) : 1;
#else
    constexpr uint32_t dst_tiles = 1;
    constexpr uint32_t granularity = rows;
#endif

    cb_scale.wait_front(1);
    cb_out.reserve_back(rows);

    const uint32_t num_tiles_to_wait = dst_tiles * cols;
    uint32_t in0_wait_tiles = num_tiles_to_wait;

    uint32_t row_start_idx = 0;
    for (uint32_t g = 0; g < granularity; g++) {
        cb_in0.wait_front(in0_wait_tiles);
        tile_regs_acquire();

        if (do_eltwise_max) {
            cb_prev.wait_front(g * dst_tiles);
            /**
             * Copy previous max values into DST register.
             * Note that this special invocation of copy_tile is necessary to produce
             * tiles in DST with transposed faces, as `reduce_block_max_row` expects.
             */
            reconfig_data_format_srca(prev_cb);
            sdpa_reduce_copy_tile_to_dst_init_short(prev_cb);
            for (uint32_t i = 0; i < dst_tiles; i++) {
                const uint32_t cur_max_dst_idx = i;
                copy_tile(prev_cb, (row_start_idx + i), cur_max_dst_idx);
            }
            reconfig_data_format_srca(in0_cb);
        }

        /**
         * For `dst_tiles` number of rows, compute the max into the even indices of the DST register.
         */
        reduce_block_max_row_init<cols>(out_cb);
        for (uint32_t i = 0; i < dst_tiles; i++) {
            const uint32_t reduce_dst_idx = i;
            reduce_block_max_row<cols>(in0_cb, scale_cb, (row_start_idx + i) * cols, reduce_dst_idx);
        }
        reduce_block_max_row_uninit(in0_cb);

        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(out_cb);
        for (uint32_t i = 0; i < dst_tiles; i++) {
            const uint32_t cur_max_dst_idx = i;
            pack_tile<true>(cur_max_dst_idx, out_cb, (row_start_idx + i));
        }
        tile_regs_release();

        row_start_idx += dst_tiles;
        in0_wait_tiles += num_tiles_to_wait;
    }

    cb_out.push_back(rows);
}

/**
 * out_cb = reduce[MAX,SUM](in0_cb * scale_cb)
 *
 * In this version cols does not have to be a compile-time constant.
 */
template <
    PoolType pool_type,
    ReduceDim reduce_dim,
    uint32_t in0_cb,
    uint32_t scale_cb,
    uint32_t rows,
    VectorMode vector_mode = VectorMode::C>
void reduce_c(uint32_t out_cb, uint32_t prev_cb, uint32_t cols, bool do_eltwise_max = false) {
    CircularBuffer cb_in0(in0_cb);
    CircularBuffer cb_scale(scale_cb);
    CircularBuffer cb_out(out_cb);
    // Precondition: in0_cb has rows*cols produced. in0_cb has tiles in row-major order
    // Precondition: scale_cb has 1 produced
    // Precondition: out_cb has rows free
    // Postcondition: in0_cb has rows*cols produced
    // Precondition: scale_cb has 1 produced
    // Postcondition: out_cb has rows produced

    uint32_t num_tiles = rows * cols;
    cb_scale.wait_front(1);
    cb_in0.wait_front(num_tiles);
    cb_out.reserve_back(rows);

    pack_reconfig_data_format(out_cb);

    binary_max_tile_init();
    constexpr uint32_t reduce_dst_idx = 0;
    constexpr uint32_t prev_max_dst_idx = 1;

    for (uint32_t i = 0; i < rows; i++) {
        reconfig_data_format_srca(in0_cb);
        tile_regs_acquire();
        reduce_init<pool_type, reduce_dim>(in0_cb, scale_cb, out_cb);
        for (uint32_t j = 0; j < cols; j++) {
            reduce_tile<pool_type, reduce_dim>(in0_cb, scale_cb, i * cols + j, 0, reduce_dst_idx);
        }
        reduce_uninit();
        if (do_eltwise_max) {
            reconfig_data_format_srca(prev_cb);
            copy_init(prev_cb);
            copy_tile(prev_cb, i, prev_max_dst_idx);
            binary_max_tile(reduce_dst_idx, prev_max_dst_idx, reduce_dst_idx, vector_mode);
        }

        tile_regs_commit();
        tile_regs_wait();
        pack_tile(reduce_dst_idx, out_cb);
        tile_regs_release();
    }

    cb_out.push_back(rows);
}

#ifdef SDPA_FP32_SCORE_MATH
// Use an explicit Float32 operand only for this load. Setting the CB-wide unpack mode would also
// change the FPU readers of qk_im (including P @ V), losing probability mantissa bits before the matmul.
// NONE is a full-tile copy; COL broadcasts column zero while retaining all 32 bits.
// Blackhole's unary-broadcast LLK handles the hi16/lo16 unpack-to-DEST protocol in both cases.
template <BroadcastType broadcast = BroadcastType::NONE>
ALWI void sdpa_load_fp32(uint32_t cb_id, uint32_t tile_index, uint32_t dst_index) {
    static_assert(DST_ACCUM_MODE, "SDPA FP32 score arithmetic requires FP32 DEST");
    using Operand = ckernel::experimental::LLKOperand<DataFormat::Float32, ckernel::DEFAULT_TENSOR_SHAPE>;
    const auto& cb = get_local_cb_interface(cb_id);
    const Operand operand(cb.fifo_rd_ptr - 1 + cb.fifo_page_size * tile_index);
    ckernel::experimental::reconfig_data_format_srca(operand);
    ckernel::experimental::unary_bcast_init<broadcast>(operand);
    ckernel::experimental::unary_bcast_tile<broadcast>(operand, dst_index);
    // Restore the legacy source format after each isolated load. No CB-wide format table changes.
    reconfig_data_format_srca(cb_id);
}
#endif

#if defined(SDPA_FP32_SCORE_MATH) || defined(SDPA_EXACT_FP32_ROW_MAX) || defined(SDPA_DECODE_QK_FP32)
/**
 * out_cb = max(in0_cb, dim=-1), and eltwise_max(prev_cb, ...) if do_eltwise_max.
 *
 * The FPU max reduce keeps only 8 significant bits, so for an fp32 in0_cb its row max can miss the
 * row's peak by far more than exp's range once scaled. This folds and reduces on the SFPU instead, so
 * the max equals the peak as the FPU later reads it from in0_cb and (in0 - max) peaks at exactly 0.
 * out_cb gets the max in column 0 of each tile, as reduce_c does.
 */
template <uint32_t in0_cb, uint32_t rows>
void reduce_max_row_fp32(uint32_t out_cb, uint32_t prev_cb, uint32_t cols, bool do_eltwise_max = false) {
    CircularBuffer cb_in0(in0_cb);
    CircularBuffer cb_out(out_cb);
    // Precondition: in0_cb has rows*cols produced, in row-major order
    // Precondition: out_cb has rows free
    // Precondition: if do_eltwise_max, prev_cb has rows produced
    // Postcondition: in0_cb has rows*cols produced
    // Postcondition: out_cb has rows produced
    cb_in0.wait_front(rows * cols);
    cb_out.reserve_back(rows);
    pack_reconfig_data_format(out_cb);

    constexpr uint32_t max_dst_idx = 0;
    constexpr uint32_t in_dst_idx = 1;
    for (uint32_t i = 0; i < rows; i++) {
        tile_regs_acquire();
#ifdef SDPA_FP32_SCORE_MATH
        sdpa_load_fp32(in0_cb, i * cols, max_dst_idx);
        for (uint32_t j = 1; j < cols; j++) {
            sdpa_load_fp32(in0_cb, i * cols + j, in_dst_idx);
            binary_max_tile_init();
            binary_max_tile(max_dst_idx, in_dst_idx, max_dst_idx);
        }
#else
        reconfig_data_format_srca(in0_cb);
        copy_init(in0_cb);
        binary_max_tile_init();
        copy_tile(in0_cb, i * cols, max_dst_idx);
        for (uint32_t j = 1; j < cols; j++) {
            copy_tile(in0_cb, i * cols + j, in_dst_idx);
            binary_max_tile(max_dst_idx, in_dst_idx, max_dst_idx);
        }
#endif
        sfpu_reduce_init<PoolType::MAX, DataFormat::Float32>();
        sfpu_reduce<PoolType::MAX, DataFormat::Float32, ReduceDim::REDUCE_ROW>(max_dst_idx);
        if (do_eltwise_max) {
#ifdef SDPA_FP32_SCORE_MATH
            sdpa_load_fp32(prev_cb, i, in_dst_idx);
#else
            reconfig_data_format_srca(prev_cb);
            copy_init(prev_cb);
            copy_tile(prev_cb, i, in_dst_idx);
#endif
            binary_max_tile_init();
            binary_max_tile(max_dst_idx, in_dst_idx, max_dst_idx, VectorMode::C);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(max_dst_idx, out_cb);
        tile_regs_release();
    }

    cb_out.push_back(rows);
}
#endif  // SDPA_FP32_SCORE_MATH

#ifdef TRISC_MATH
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
void recip_tile_first_column(uint32_t idst) {
    SFPU_UNARY_CALL(
        DST_SYNC_MODE, is_fp32_dest_acc_en, calculate_recip_first_column, (is_fp32_dest_acc_en), idst, VectorMode::C);
}
#endif

/**
 * in_cb = 1 / in_cb
 */
void recip_block_inplace(uint32_t in_cb, uint32_t num_tiles) {
    CircularBuffer cb_in(in_cb);
    // Precondition: in_cb has num_tiles produced
    // Postcondition: in_cb has num_tiles produced
    reconfig_data_format_srca(in_cb);
    copy_init(in_cb);
    // The first-column helper uses SFPI, not full-tile LOADMACRO/replay state.
    MATH(SFPU_UNARY_INIT_FN(reciprocal, sfpu::sfpu_reciprocal_init, (APPROX)));
    pack_reconfig_data_format(in_cb);

    cb_in.wait_front(num_tiles);
    for (uint32_t i = 0; i < num_tiles; ++i) {
        tile_regs_acquire();
        copy_tile(in_cb, i, 0);
        MATH((recip_tile_first_column(0)));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, in_cb);
        tile_regs_release();
    }
    cb_in.pop_front(num_tiles);
    cb_in.reserve_back(num_tiles);
    cb_in.push_back(num_tiles);
}

#ifdef SDPA_FAST_EXP
// Opt-in score exponentiation of the legacy kernel (TTNN_SDPA_LEGACY_FAST_EXP). The init runs once per call of
// sub_exp_block_bcast_cols_inplace instead of once per tile: nothing between two exps touches the SFPU state.
// 1: the fp32-accurate exp as before (bit-exact; with a unit scale the per-tile multiply by 1.0 is skipped).
// 2: the exp_21f body (about 3 fp32 ulp, 15 SFPU instructions per row of lanes against 24) with an fp32 result
//    (no bf16 rounding); the scores' exp feeds P, which the PV matmul reads as tf32.
ALWI void sdpa_fast_exp_init() {
#if SDPA_FAST_EXP == 2
    exp_tile_init<false, 0x3F800000, InputClamping::ClampToNegative, false>();  // exp_21f constants, ADDR_MOD_6
#else
    exp_tile_init<false, 0x3F800000, InputClamping::ClampToNegative>();
#endif
}
template <int iterations>
ALWI void sdpa_fast_exp_tile(uint32_t idst, VectorMode vector_mode) {
#if SDPA_FAST_EXP == 2
    MATH((SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        true,
        _sfpu_exp_21f_bf16_tti_,
        (false, true, true, iterations),
        idst,
        vector_mode,
        static_cast<uint16_t>(0x3F80))));
#else
    exp_tile<false, false, InputClamping::ClampToNegative, iterations>(idst, vector_mode);
#endif
}
#endif

/**
 * in0_cb = exp((in0_cb - in1_cb) * scale_fp32)
 */
template <
    uint32_t in0_cb,
    uint32_t rows,
    uint32_t scale_fp32,
    bool write_result_inplace = true,
    bool do_reduce = true,
    VectorMode vector_mode = VectorMode::RC>
void sub_exp_block_bcast_cols_inplace(uint32_t in1_cb, uint32_t reduce_cb, uint32_t cols) {
    CircularBuffer cb_in0(in0_cb);
    CircularBuffer cb_in1(in1_cb);
    CircularBuffer cb_reduce(reduce_cb);
    // Precondition: in0_cb has rows*cols produced
    // Precondition: in1_cb has rows produced
    // Postcondition: in0_cb has rows*cols produced
    // Postcondition: in1_cb has rows produced
    // llk_unpack_AB_init (inside sub_bcast_cols_init) validates the live
    // unpacker configuration.  Reconfigure first: qk_im can be FP32 while the
    // row maximum is BF16, notably after applying a windowed BF16 mask.
#ifndef SDPA_FP32_SCORE_MATH
    reconfig_data_format(in0_cb, in1_cb);
    sub_bcast_cols_init(in0_cb, in1_cb);
#endif

    // Approximate exp skips negative-input clamping for speed. Inputs below about -88 can
    // produce negative outputs, which packer ReLU clears. Keep this path for partial faces.
    // The accurate branch below handles full RC tiles.
    if constexpr (EXP_APPROX_MODE || vector_mode != VectorMode::RC) {
        exp_tile_init<true /* approx */, scale_fp32, InputClamping::None>();
    }
#ifdef SDPA_FAST_EXP
    if constexpr (!(EXP_APPROX_MODE || vector_mode != VectorMode::RC)) {
        sdpa_fast_exp_init();
    }
#endif
    PACK((llk_pack_relu_config(ReluConfig::zero())));

    cb_in0.wait_front(rows * cols);
    cb_in1.wait_front(rows);
    if constexpr (do_reduce) {
        cb_reduce.reserve_back(rows);
    }

#ifdef SDPA_FP32_SCORE_MATH
    // One score plus one broadcast maximum uses two DEST slots. Preserve the original tile order.
    uint32_t dst_tiles = 1;
    uint32_t granularity = cols;
#elif defined(SUB_EXP_GRANULARITY)
    uint32_t dst_tiles = (cols < SUB_EXP_GRANULARITY) ? cols : SUB_EXP_GRANULARITY;
    uint32_t granularity = (cols >= SUB_EXP_GRANULARITY) ? (cols / SUB_EXP_GRANULARITY) : 1;
#else
    uint32_t dst_tiles = cols;
    uint32_t granularity = 1;
#endif

    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t u = 0; u < granularity; u++) {
            tile_regs_acquire();
            for (uint32_t j = 0; j < dst_tiles; ++j) {
#ifdef SDPA_FP32_SCORE_MATH
                static_assert(!EXP_APPROX_MODE && vector_mode == VectorMode::RC && write_result_inplace);
                sdpa_load_fp32(in0_cb, j, j);
                sdpa_load_fp32<BroadcastType::COL>(in1_cb, i, 1);
                sub_binary_tile_init();
                sub_binary_tile(j, 1, j);
#else
                sub_tiles_bcast_cols(in0_cb, in1_cb, j, i, j);
#endif
                // A 32x32 tile has four 16x16 faces, each requiring eight SFPU iterations.
                // None visits the full tile in 32 iterations; R/C traverse faces with eight each.
                constexpr int iterations = (vector_mode == VectorMode::RC) ? 32 /*ITER*/ : 8 /*ITER*/;
                constexpr VectorMode vector_mode_exp = (vector_mode == VectorMode::RC) ? VectorMode::None : vector_mode;
                if constexpr (EXP_APPROX_MODE || vector_mode != VectorMode::RC) {
                    exp_tile<true /* approx */, false /* scale_en */, InputClamping::None, iterations>(
                        j, vector_mode_exp);
                } else {
#ifdef SDPA_FAST_EXP
                    if constexpr (scale_fp32 != 0x3F800000u) {
                        binop_with_scalar_tile_init();
                        mul_unary_tile(j, scale_fp32);
                        sdpa_fast_exp_init();
                    }
                    sdpa_fast_exp_tile<iterations>(j, vector_mode_exp);
#else
                    // Apply the full FP32 attention scale once before accurate exponentiation.
                    // The init scale 0x3F800000 is the IEEE-754 encoding of 1.0f.
                    // Negative clamping protects masked/large-negative scores in accurate BF16 exp.
                    binop_with_scalar_tile_init();
                    mul_unary_tile(j, scale_fp32);
                    exp_tile_init<false, 0x3F800000, InputClamping::ClampToNegative>();
                    exp_tile<false, false, InputClamping::ClampToNegative, iterations>(j, vector_mode_exp);
#endif
                }
            }
            tile_regs_commit();

            if constexpr (write_result_inplace) {
                cb_in0.pop_front(dst_tiles);
                cb_in0.reserve_back(dst_tiles);
            }

            tile_regs_wait();

            if constexpr (write_result_inplace) {
                pack_reconfig_data_format(in0_cb);
                for (uint32_t j = 0; j < dst_tiles; ++j) {
                    pack_tile(j, in0_cb);
                }
                // Granular write output to enable following matmul unpack to start early.
                cb_in0.push_back(dst_tiles);
            }

            if constexpr (do_reduce) {
                pack_reconfig_data_format(reduce_cb);
                // While we have results in DST, take advantage of L1 accumulation
                // to reduce row x cols tiles to rows x 1 tiles.
                if (u > 0) {
                    // If on the same row, keep accumulating
                    PACK((llk_pack_reconfig_l1_acc(1)));
                }
                for (uint32_t j = 0; j < dst_tiles; ++j) {
                    pack_tile<true>(j, reduce_cb, i);
                    if (u == 0 && j == 0) {
                        // If this was the first tile of a row, start accumulating
                        PACK((llk_pack_reconfig_l1_acc(1)));
                    }
                }
            }
            tile_regs_release();
            if constexpr (do_reduce) {
                PACK((llk_pack_reconfig_l1_acc(0)));
            }
        }
    }
    if constexpr (do_reduce) {
        cb_reduce.push_back(rows);
    }

    PACK((llk_pack_relu_config(ReluConfig::none())));
}

#if defined(SDPA_FP32_ONLINE_STATE) || defined(SDPA_FP32_ROW_SUM)
// FP32 online state with full-FP32 copies and SFPU multiply/add (SDPA_FP32_ROW_SUM: the row sum only).
// Accumulating output CBs have exactly rows*cols entries and are already full,
// as in mul_block_bcast_cols's existing L1-accumulate path. Read each old output
// before overwriting that slot; refresh its CB accounting only after all writes.
template <uint32_t rows, uint32_t cols, bool accumulate, bool consume_scale, bool final_output = false>
void online_mul_add_fp32(uint32_t src_cb, uint32_t scale_cb, uint32_t out_cb) {
    CircularBuffer src(src_cb);
    CircularBuffer scale(scale_cb);
    CircularBuffer out(out_cb);
    constexpr uint32_t count = rows * cols;
    src.wait_front(count);
    scale.wait_front(rows);
    if constexpr (accumulate) {
        out.wait_front(count);
    } else {
        out.reserve_back(count);
    }
    pack_reconfig_data_format(out_cb);
    PACK((llk_pack_reconfig_l1_acc(false)));
    for (uint32_t row = 0; row < rows; ++row) {
        for (uint32_t col = 0; col < cols; ++col) {
            const uint32_t index = row * cols + col;
            tile_regs_acquire();
            reconfig_data_format_srca(src_cb);
            copy_init(src_cb);
            copy_tile(src_cb, index, 0);
            reconfig_data_format_srca(scale_cb);
            copy_init(scale_cb);
            copy_tile(scale_cb, row, 1);
            if constexpr (accumulate) {
                reconfig_data_format_srca(out_cb);
                copy_init(out_cb);
                copy_tile(out_cb, index, 2);
            }
            sfpu_bcast_col_init();
            sfpu_mul_bcast_col(0, 1);
            if constexpr (accumulate) {
                add_binary_tile_init();
                add_binary_tile(0, 2, 0);
            }
#ifdef SDPA_FP32_ONLINE_BF16_OUTPUT
            if constexpr (final_output) {
                // Match explicit FP32 -> BF16 round-to-nearest-even, including ties.
                typecast_tile_init<
                    static_cast<uint32_t>(DataFormat::Float32),
                    static_cast<uint32_t>(DataFormat::Float16_b)>();
                typecast_tile<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Float16_b)>(
                    0);
            }
#endif
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, out_cb);
            tile_regs_release();
        }
    }
    src.pop_front(count);
    if constexpr (consume_scale) {
        scale.pop_front(rows);
    }
    if constexpr (accumulate) {
        out.pop_front(count);
        out.reserve_back(count);
    }
    out.push_back(count);
}

// The online denominator is stored as a tile of partial column sums. Its final
// row reduction must also bypass the FPU once those CBs use full-FP32 unpack.
void online_reduce_sum_fp32(uint32_t cb_id, uint32_t rows) {
    CircularBuffer cb(cb_id);
    cb.wait_front(rows);
    reconfig_data_format_srca(cb_id);
    copy_init(cb_id);
    pack_reconfig_data_format(cb_id);
    for (uint32_t row = 0; row < rows; ++row) {
        tile_regs_acquire();
        copy_tile(cb_id, row, 0);
        sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
        sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_id);
        tile_regs_release();
    }
    cb.pop_front(rows);
    cb.reserve_back(rows);
    cb.push_back(rows);
}
#endif

/**
 * out_cb = in0_cb * in1_cb
 * @tparam rows - Number of rows of tiles
 * @tparam cols - Number of columns of tiles
 * @tparam immediate_pop - If true, uses tile-by-tile processing with immediate CB pop after each tile.
 *                         If false, uses batched processing with deferred CB pop, processing multiple tiles in
 * parallel.
 * @tparam pack_accumulate - If true, enables L1 accumulation to accumulate results onto existing tiles
 *                           in out_cb. Only supported when immediate_pop=false.
 */
template <uint32_t rows, uint32_t cols, bool immediate_pop, bool pack_accumulate>
void mul_block_bcast_cols(uint32_t in0_cb, uint32_t in1_cb, uint32_t out_cb) {
    CircularBuffer cb_in0(in0_cb);
    CircularBuffer cb_in1(in1_cb);
    CircularBuffer cb_out(out_cb);
    // Precondition: in0_cb has rows*cols produced
    // Precondition: in1_cb has rows produced
    // Precondition: out_cb has rows*cols produced
    // Postcondition: in0_cb empty
    // Postcondition: in1_cb empty
    // Postcondition: out_cb has rows*cols produced

    constexpr uint32_t num_tiles = rows * cols;

    reconfig_data_format(in0_cb, in1_cb);
    pack_reconfig_data_format(out_cb);
    mul_bcast_cols_init(in0_cb, in1_cb);
    cb_in0.wait_front(num_tiles);
    cb_in1.wait_front(rows);

    if constexpr (immediate_pop) {
        static_assert(!pack_accumulate, "Unsupported parameter configuration");
        for (uint32_t i = 0; i < rows; ++i) {
            for (uint32_t j = 0; j < cols; ++j) {
                tile_regs_acquire();
                mul_tiles_bcast_cols(in0_cb, in1_cb, 0, i, 0);
                tile_regs_commit();
                cb_in0.pop_front(1);
                cb_out.reserve_back(1);
                tile_regs_wait();
                pack_tile(0, out_cb);
                tile_regs_release();
                cb_out.push_back(1);
            }
        }
        cb_in1.pop_front(rows);
    } else {
#ifdef DHT_GRANULARITY
        constexpr uint32_t dst_tiles = (cols < DHT_GRANULARITY) ? cols : DHT_GRANULARITY;
        constexpr uint32_t granularity = (cols >= DHT_GRANULARITY) ? (cols / DHT_GRANULARITY) : 1;
#else
        constexpr uint32_t dst_tiles = 1;
        constexpr uint32_t granularity = cols;
#endif
        PACK((llk_pack_reconfig_l1_acc(pack_accumulate)));
        if (!pack_accumulate) {
            cb_out.reserve_back(num_tiles);
        }
        uint32_t in0_index = 0;
        for (uint32_t i = 0; i < rows; ++i) {
            for (uint32_t u = 0; u < granularity; ++u) {
                tile_regs_acquire();
                for (uint32_t j = 0; j < dst_tiles; ++j) {
                    mul_tiles_bcast_cols(in0_cb, in1_cb, in0_index, i, j);
                    in0_index++;
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < dst_tiles; ++j) {
                    pack_tile(j, out_cb);
                }
                tile_regs_release();
            }
        }
        cb_in1.pop_front(rows);
        cb_in0.pop_front(num_tiles);
        if (pack_accumulate) {
            PACK((llk_pack_reconfig_l1_acc(false)));
            cb_out.pop_front(num_tiles);
            cb_out.reserve_back(num_tiles);
            cb_out.push_back(num_tiles);
        } else {
            cb_out.push_back(num_tiles);
        }
    }
}

/**
 * in0_cb *= in1_cb
 */
template <uint32_t rows, uint32_t cols>
void mul_block_bcast_cols_inplace(uint32_t in0_cb, uint32_t in1_cb) {
    CircularBuffer cb_in0(in0_cb);
    CircularBuffer cb_in1(in1_cb);
    // Precondition: in0_cb has rows*cols produced
    // Precondition: in1_cb has rows produced
    // Postcondition: in0_cb has rows*cols produced
    // Postcondition: in1_cb has rows consumed

    constexpr uint32_t num_tiles = rows * cols;

#ifdef DHT_GRANULARITY
    constexpr uint32_t dst_tiles = (cols < DHT_GRANULARITY) ? cols : DHT_GRANULARITY;
    constexpr uint32_t granularity = (cols >= DHT_GRANULARITY) ? (cols / DHT_GRANULARITY) : 1;
#else
    constexpr uint32_t dst_tiles = 1;
    constexpr uint32_t granularity = cols;
#endif

    reconfig_data_format(in0_cb, in1_cb);
    mul_bcast_cols_init(in0_cb, in1_cb);
    pack_reconfig_data_format(in0_cb);
    cb_in0.wait_front(num_tiles);
    cb_in1.wait_front(rows);
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t u = 0; u < granularity; ++u) {
            tile_regs_acquire();
            for (uint32_t j = 0; j < dst_tiles; ++j) {
                mul_tiles_bcast_cols(in0_cb, in1_cb, j, i, j);
            }
            tile_regs_commit();
            cb_in0.pop_front(dst_tiles);
            cb_in0.reserve_back(dst_tiles);
            tile_regs_wait();
            for (uint32_t j = 0; j < dst_tiles; ++j) {
                pack_tile(j, in0_cb);
            }
            cb_in0.push_back(dst_tiles);
            tile_regs_release();
        }
    }
    cb_in1.pop_front(rows);
    reconfig_data_format_srcb(in0_cb);
}

template <uint32_t in1_scalar_cb, uint32_t num_tiles>
void mul_block_bcast_scalar_inplace(uint32_t in0_cb) {
    CircularBuffer cb_in0(in0_cb);
    CircularBuffer cb_in1_scalar(in1_scalar_cb);
    // Precondition: in0_cb has num_tiles produced
    // Precondition: in1_scalar_cb has 1 produced
    // Postcondition: in0_cb has num_tiles produced
    // Postcondition: in1_scalar_cb has 1 produced

#ifdef STATS_GRANULARITY
    constexpr uint32_t dst_tiles = STATS_GRANULARITY;
    constexpr uint32_t granularity = num_tiles / STATS_GRANULARITY;
#else
    constexpr uint32_t dst_tiles = 1;
    constexpr uint32_t granularity = num_tiles;
#endif

    reconfig_data_format(in0_cb, in1_scalar_cb);
    mul_bcast_scalar_init(in0_cb, in1_scalar_cb);
    cb_in0.wait_front(num_tiles);
    cb_in1_scalar.wait_front(1);
    uint32_t in0_index = 0;
    for (uint32_t g = 0; g < granularity; ++g) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < dst_tiles; ++i) {
            mul_tiles_bcast_scalar(in0_cb, in1_scalar_cb, in0_index, 0, i);
            in0_index++;
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < dst_tiles; ++i) {
            pack_tile(i, in0_cb);
        }
        tile_regs_release();
    }
    cb_in0.pop_front(num_tiles);
    cb_in0.reserve_back(num_tiles);
    cb_in0.push_back(num_tiles);
}

#ifdef SDPA_FP32_SCORE_MATH
// Preserve FP32 scores when adding a BF16 causal mask. The ordinary FPU add
// unpacks scores through TF32, changing even valid entries with a zero mask.
// The mask remains retained, matching decode's last-chunk mask ownership.
void add_mask_block_fp32(uint32_t scores_cb, uint32_t mask_cb, uint32_t num_tiles) {
    CircularBuffer scores(scores_cb);
    CircularBuffer mask(mask_cb);
    scores.wait_front(num_tiles);
    mask.wait_front(num_tiles);
    pack_reconfig_data_format(scores_cb);
    for (uint32_t i = 0; i < num_tiles; ++i) {
        tile_regs_acquire();
        sdpa_load_fp32(scores_cb, i, 0);
        reconfig_data_format_srca(mask_cb);
        copy_init(mask_cb);
        copy_tile(mask_cb, i, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, scores_cb);
        tile_regs_release();
    }
    scores.pop_front(num_tiles);
    scores.reserve_back(num_tiles);
    scores.push_back(num_tiles);
}
#endif

/**
 * in0_cb += in1_cb
 */
template <bool pop_in1 = true>
void add_block_inplace(uint32_t in0_cb, uint32_t in1_cb, uint32_t num_tiles) {
    CircularBuffer cb_in0(in0_cb);
    CircularBuffer cb_in1(in1_cb);
    // Precondition: in0_cb and in1_cb have num_tiles produced
    // Postcondition: in0_cb has num_tiles produced
    // Postcondition: in1_cb has num_tiles consumed

    reconfig_data_format(in0_cb, in1_cb);
    pack_reconfig_data_format(in0_cb);
    add_init(in0_cb, in1_cb);
    cb_in0.wait_front(num_tiles);
    cb_in1.wait_front(num_tiles);
    for (uint32_t i = 0; i < num_tiles; i++) {
        tile_regs_acquire();
        add_tiles(in0_cb, in1_cb, i, i, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, in0_cb);
        tile_regs_release();
    }

    cb_in0.pop_front(num_tiles);
    if (pop_in1) {
        cb_in1.pop_front(num_tiles);
    }
    cb_in0.reserve_back(num_tiles);
    cb_in0.push_back(num_tiles);
}

void mul_tiles_bcast_cols_inplace(uint32_t in0_cb, uint32_t in1_cb, uint32_t num_tiles) {
    CircularBuffer cb_in0(in0_cb);
    CircularBuffer cb_in1(in1_cb);
    /**
     * Given in0_cb and in1_cb, multiply each tile of in0_cb by the corresponding tile of in1_cb
     * and bcast cols of in1_cb.
     */
    // Precondition: in0_cb and in1_cb have num_tiles produced
    // Postcondition: in0_cb has num_tiles produced
    // Postcondition: in1_cb has num_tiles produced

    reconfig_data_format(in0_cb, in1_cb);
    mul_bcast_cols_init(in0_cb, in1_cb);
    pack_reconfig_data_format(in0_cb);
    cb_in0.wait_front(num_tiles);
    cb_in1.wait_front(num_tiles);
    for (uint32_t i = 0; i < num_tiles; i++) {
        tile_regs_acquire();
        mul_tiles_bcast_cols(in0_cb, in1_cb, 0, i, 0);
        tile_regs_commit();
        cb_in0.pop_front(1);
        cb_in0.reserve_back(1);
        tile_regs_wait();
        pack_tile(0, in0_cb);
        tile_regs_release();
        cb_in0.push_back(1);
    }
}

/**
 * in0_cb *= in1_cb
 */
void mul_block_inplace(uint32_t in0_cb, uint32_t in1_cb, uint32_t num_tiles) {
    CircularBuffer cb_in0(in0_cb);
    CircularBuffer cb_in1(in1_cb);
    // Precondition: in0_cb and in1_cb have num_tiles produced
    // Postcondition: in0_cb has num_tiles produced
    // Postcondition: in1_cb has num_tiles produced

    mul_init(in0_cb, in1_cb);
    cb_in0.wait_front(num_tiles);
    cb_in1.wait_front(num_tiles);
    for (uint32_t i = 0; i < num_tiles; i++) {
        invalidate_l1_cache();
        tile_regs_acquire();
        mul_tiles(in0_cb, in1_cb, 0, i, 0);
        tile_regs_commit();
        cb_in0.pop_front(1);
        cb_in0.reserve_back(1);
        tile_regs_wait();
        pack_tile(0, in0_cb);
        tile_regs_release();
        cb_in0.push_back(1);
    }
}

#if defined(TRISC_MATH) || defined(TRISC_PACK)

template <bool SDPA_EXP_APPROX_MODE, uint16_t scale_bf16, bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
void exp_tile_first_column(uint32_t idst) {
    SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_exponential_first_column,
        (SDPA_EXP_APPROX_MODE, scale_bf16, is_fp32_dest_acc_en),
        idst,
        VectorMode::C);
}
#endif  // defined(TRISC_MATH) || defined(TRISC_PACK)

/**
 * out_cb = exp((in0_cb - in1_cb) * scale_fp32)
 */
template <uint32_t scale_fp32>
void sub_exp_block(uint32_t in0_cb, uint32_t in1_cb, uint32_t out_cb, uint32_t num_tiles) {
    CircularBuffer cb_in0(in0_cb);
    CircularBuffer cb_in1(in1_cb);
    CircularBuffer cb_out(out_cb);
    // Precondition: in0_cb and in1_cb have num_tiles produced
    // Postcondition: out_cb has num_tiles produced
    // Postcondition: in0_cb and in1_cb has num_tiles produced

#ifndef SDPA_FP32_SCORE_MATH
    sub_init(in0_cb, in1_cb);
#endif
#if defined(SDPA_FP32_SCORE_MATH) || defined(SDPA_FP32_ONLINE_STATE)
    pack_reconfig_data_format(out_cb);
#endif
    exp_tile_init<EXP_APPROX_MODE>();
    cb_in0.wait_front(num_tiles);
    cb_in1.wait_front(num_tiles);
    cb_out.reserve_back(num_tiles);

    // Convert scale_fp32 to bf16 scale
    constexpr uint16_t scale_bf16 = scale_fp32 >> 16;

    for (uint32_t i = 0; i < num_tiles; i++) {
        invalidate_l1_cache();
        tile_regs_acquire();
#ifdef SDPA_FP32_SCORE_MATH
        sdpa_load_fp32(in0_cb, i, 0);
        sdpa_load_fp32(in1_cb, i, 1);
        sub_binary_tile_init();
        sub_binary_tile(0, 1, 0);
#else
        sub_tiles(in0_cb, in1_cb, i, i, 0);
#endif
#ifdef SDPA_FP32_ONLINE_STATE
        // Use the same full-FP32 scale as the exact score exponentiation.
        binop_with_scalar_tile_init();
        mul_unary_tile(0, scale_fp32);
        exp_tile_init<false>();
        MATH((exp_tile_first_column<false, 0x3F80>(0)));
#else
        MATH((exp_tile_first_column<EXP_APPROX_MODE, scale_bf16>(0)));
#endif
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, out_cb);
        tile_regs_release();
        cb_out.push_back(1);
    }
}

#ifdef TRISC_MATH
template <VectorMode vector_mode = VectorMode::C, bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
void fused_max_sub_exp_add_tile(uint32_t idst, int scale_bf16) {
    constexpr bool reuse_cur_max_tile = is_fp32_dest_acc_en && DST_SYNC_MODE == DstSync::SyncHalf;
    SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_fused_max_sub_exp_add_tile,
        (is_fp32_dest_acc_en, reuse_cur_max_tile),
        idst,
        vector_mode,
        scale_bf16);
}
#endif

template <uint32_t scale_fp32, VectorMode vector_mode = VectorMode::C>
void correction_block(
    uint32_t cb_worker_max,
    uint32_t cb_worker_sum,
    uint32_t cb_cur_max,
    uint32_t cb_prev_max,
    uint32_t cb_cur_sum,
    uint32_t cb_prev_sum,
    uint32_t cb_exp_max_diff,
    uint32_t cb_exp_max_diff_2,
    uint32_t num_head_tiles) {
    CircularBuffer cb_worker_max_obj(cb_worker_max);
    CircularBuffer cb_worker_sum_obj(cb_worker_sum);
    CircularBuffer cb_cur_max_obj(cb_cur_max);
    CircularBuffer cb_prev_max_obj(cb_prev_max);
    CircularBuffer cb_cur_sum_obj(cb_cur_sum);
    CircularBuffer cb_prev_sum_obj(cb_prev_sum);
    CircularBuffer cb_exp_max_diff_obj(cb_exp_max_diff);
    CircularBuffer cb_exp_max_diff_2_obj(cb_exp_max_diff_2);
    cb_worker_max_obj.wait_front(num_head_tiles);
    cb_worker_sum_obj.wait_front(num_head_tiles);
    cb_prev_max_obj.wait_front(num_head_tiles);
    cb_prev_sum_obj.wait_front(num_head_tiles);

    cb_cur_max_obj.reserve_back(num_head_tiles);
    cb_cur_sum_obj.reserve_back(num_head_tiles);
    cb_exp_max_diff_obj.reserve_back(num_head_tiles);
    cb_exp_max_diff_2_obj.reserve_back(num_head_tiles);

    constexpr uint32_t dst_reg_0 = 0;  // dst_reg_0 is used for prev_max
    constexpr uint32_t dst_reg_1 = 1;  // dst_reg_1 is used for worker_max
    constexpr uint32_t dst_reg_2 = 2;  // cur_max output; also worker_sum input in FP32 half-sync
    constexpr uint32_t dst_reg_3 = 3;  // dst_reg_3 is used for prev_sum, returns cur_sum
    constexpr uint32_t dst_reg_4 = 4;  // worker_sum in the five-tile layout
    // #56171: FP32 half-sync only has slots 0..3. Reuse the cur_max output
    // slot for worker_sum, which the SFPU loads before writing cur_max.
    constexpr uint32_t worker_sum_dst = (DST_ACCUM_MODE && DST_SYNC_MODE == DstSync::SyncHalf) ? dst_reg_2 : dst_reg_4;
    static_assert(
        worker_sum_dst < compute_kernel_lib::DEST_AUTO_LIMIT,
        "correction_block DST layout exceeds DEST capacity for this sync/accum mode");

    // convert scale from fp32 to bf16
    constexpr uint16_t scale_bf16 = scale_fp32 >> 16;

    for (uint32_t i = 0; i < num_head_tiles; i++) {
        tile_regs_acquire();
        copy_init(cb_worker_max);
        exp_tile_init<EXP_APPROX_MODE>();
        copy_tile(cb_prev_max, i, dst_reg_0);
        copy_tile(cb_worker_max, i, dst_reg_1);
        copy_tile(cb_prev_sum, i, dst_reg_3);
        copy_tile(cb_worker_sum, i, worker_sum_dst);
        MATH((fused_max_sub_exp_add_tile<vector_mode>(0, scale_bf16)));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(dst_reg_0, cb_exp_max_diff);
        pack_tile(dst_reg_1, cb_exp_max_diff_2);
        pack_tile(dst_reg_2, cb_cur_max);
        pack_tile(dst_reg_3, cb_cur_sum);
        tile_regs_release();
        cb_cur_max_obj.push_back(1);
        cb_cur_sum_obj.push_back(1);
        cb_exp_max_diff_obj.push_back(1);
        cb_exp_max_diff_2_obj.push_back(1);
    }
    cb_prev_sum_obj.pop_front(num_head_tiles);
    cb_worker_sum_obj.pop_front(num_head_tiles);
}

/**
 * in_cb -> out_cb
 */
template <bool pop_in_cb>
void move_block(uint32_t in_cb, uint32_t out_cb, uint32_t num_tiles) {
    CircularBuffer cb_in(in_cb);
    CircularBuffer cb_out(out_cb);
    // Precondition: in_cb has num_tiles produced
    // Precondition: out_cb has num_tiles free
    // Postcondition: in_cb has num_tiles consumed
    // Postcondition: out_cb has num_tiles produced

    copy_init(in_cb);

    cb_in.wait_front(num_tiles);
    cb_out.reserve_back(num_tiles);

#pragma GCC unroll 0
    for (uint32_t i = 0; i < num_tiles; i++) {
        tile_regs_acquire();
        copy_tile(in_cb, i, 0 /*dst*/);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, out_cb);
        tile_regs_release();
        cb_out.push_back(1);
    }
    if (pop_in_cb) {
        cb_in.pop_front(num_tiles);
    }
}

#ifdef SDPA_RETURN_STATS_CB
/**
 * Softmax-statistics output: copy num_tiles of in_cb to the stats CB WITHOUT popping in_cb, one tile per
 * push (the stats CB holds 2 tiles; the writer drains it). Only compiled in when stats are requested.
 */
__attribute__((noinline)) void sdpa_emit_stats_tiles(uint32_t in_cb, uint32_t num_tiles) {
    CircularBuffer cb_in(in_cb);
    CircularBuffer cb_stats(SDPA_RETURN_STATS_CB);
    reconfig_data_format_srca(in_cb);
    pack_reconfig_data_format(SDPA_RETURN_STATS_CB);
    copy_init(in_cb);
    cb_in.wait_front(num_tiles);
#pragma GCC unroll 0
    for (uint32_t i = 0; i < num_tiles; i++) {
        cb_stats.reserve_back(1);
        tile_regs_acquire();
        copy_tile(in_cb, i, 0 /*dst*/);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, SDPA_RETURN_STATS_CB);
        tile_regs_release();
        cb_stats.push_back(1);
    }
}
#endif

void copy_block(uint32_t in_cb, uint32_t out_cb, uint32_t num_tiles) {
    CircularBuffer cb_in(in_cb);
    CircularBuffer cb_out(out_cb);
    // Precondition: in_cb has num_tiles produced
    // Precondition: out_cb has num_tiles free
    // Postcondition: in_cb has num_tiles consumed
    // Postcondition: out_cb has num_tiles produced
    copy_init(in_cb);
    cb_in.wait_front(num_tiles);
    cb_out.reserve_back(num_tiles);
#pragma GCC unroll 0
    for (uint32_t i = 0; i < num_tiles; i++) {
        tile_regs_acquire();
        copy_tile(in_cb, i, 0 /*dst*/);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, out_cb);
        tile_regs_release();
        cb_out.push_back(1);
    }
    cb_in.pop_front(num_tiles);
}

void log_block(uint32_t in_cb, uint32_t out_cb, uint32_t num_tiles) {
    reconfig_data_format_srca(in_cb);
    pack_reconfig_data_format(out_cb);
    CircularBuffer cb_in(in_cb);
    CircularBuffer cb_out(out_cb);
    copy_init(in_cb);
    log_tile_init();
    cb_in.wait_front(num_tiles);
    cb_out.reserve_back(num_tiles);

    for (uint32_t i = 0; i < num_tiles; i++) {
        tile_regs_acquire();
        copy_tile(in_cb, i, 0 /*dst*/);
        log_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, out_cb);
        tile_regs_release();
        cb_out.push_back(1);
    }
}

void sigmoid_sub(uint32_t in0_cb, uint32_t in1_cb, uint32_t out_cb, uint32_t num_tiles) {
    CircularBuffer cb_in0(in0_cb);
    CircularBuffer cb_in1(in1_cb);
    CircularBuffer cb_out(out_cb);
    // out_cb = sigmoid(in0_cb - in1_cb)
    /**
     * sigmoid(x) is accurately implemented as 1 / (1 + exp(-x))
     * This function manually implements the composite, accurate sigmoid.
     *
     * Each input tile has only the first column containing valid data, so VectorMode::C is a useful optimization.
     */
    cb_in0.wait_front(num_tiles);
    cb_in1.wait_front(num_tiles);
    cb_out.reserve_back(num_tiles);
    sub_init(in0_cb, in1_cb);
    exp_tile_init<false>();
    // recip_tile_first_column() calls the scalar sfpu_reciprocal_iter path, so initialize exactly
    // that SFPU state here. Blackhole needs vConstFloatPrgm0 = 2.0 for Newton-Raphson; Wormhole
    // needs vConstFloatPrgm0/1/2 loaded with reciprocal polynomial coefficients.
    // This init programs persistent SFPU constants, not per-tile data. It intentionally comes after
    // exp_tile_init<false>() because the exp call below is the custom exp_tile_first_column<false>(),
    // whose polynomial implementation loads the constants it consumes into LREGs in the tile body; it
    // does not depend on vConstFloatPrgm* state from exp_tile_init. Conversely, that exp body also
    // does not clobber the reciprocal constants, so one reciprocal init before the tile loop is enough.
    // That holds for exp_tile_first_column only. The regular exp_tile (the commented-out call in the
    // loop) takes its constants from the programmable registers exp_tile_init sets (vConstFloatPrgm0..1
    // on a bf16 DEST, 0..2 on a Blackhole fp32 DEST; see the note on exp_tile), and exp_tile_init
    // overwrites the reciprocal constant set here. Restoring that call needs exp_tile_init and
    // sfpu_reciprocal_init re-run inside the loop, each directly before its tile call.
    MATH((ckernel::sfpu::sfpu_reciprocal_init<false>()));

    for (uint32_t i = 0; i < num_tiles; i++) {
        tile_regs_acquire();
        sub_tiles(in0_cb, in1_cb, i, i, 0);
        // Restoring this exp_tile call needs exp_tile_init and sfpu_reciprocal_init re-run per iteration;
        // see the sfpu_reciprocal_init comment above the loop.
        // exp_tile<false, true /*SCALE_EN*/>(0, (int)VectorMode::C, (uint16_t)0xBF80 /*bf16(-1.0) scale*/);
        MATH((exp_tile_first_column<false /*APPROX_MODE*/, (uint16_t)0xBF80 /*bf16(-1.0) scale*/>(0)));
        // add_unary_tile(0 /*dst_index*/, 0x3F800000); // Call the macro directly to get access to VectorMode argument
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_binop_with_scalar,
            (APPROX, ADD_UNARY, 8 /* ITERATIONS */, DST_ACCUM_MODE),
            0 /*dst_index*/,
            VectorMode::C,
            0x3F800000 /*scalar*/));
        MATH((recip_tile_first_column(0 /*dst_index*/)));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, out_cb);
        tile_regs_release();
    }
    cb_out.push_back(num_tiles);
}

#ifdef TRISC_MATH
template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>
void softplus_tile_first_column(uint32_t idst, uint beta, uint beta_reciprocal, uint threshold) {
    SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        calculate_softplus_first_column,
        (is_fp32_dest_acc_en),
        idst,
        VectorMode::C,
        beta,
        beta_reciprocal,
        threshold);
}
#endif

void logsigmoid_sub(uint32_t in0_cb, uint32_t in1_cb, uint32_t out_cb, uint32_t num_tiles) {
    CircularBuffer cb_in0(in0_cb);
    CircularBuffer cb_in1(in1_cb);
    CircularBuffer cb_out(out_cb);
    // out_cb = logsigmoid(in0_cb - in1_cb)
    // Implemented as softplus for numerical stability. logsigmoid(x) = -softplus(-x)
    cb_in0.wait_front(num_tiles);
    cb_in1.wait_front(num_tiles);
    cb_out.reserve_back(num_tiles);
    sub_init(in0_cb, in1_cb);
    softplus_tile_init();
    constexpr uint32_t const_1_fp32 = 0x3F800000;
    constexpr uint32_t const_20_fp32 = 0x41A00000;

    for (uint32_t i = 0; i < num_tiles; i++) {
        tile_regs_acquire();
        // Negate input to softplus by swapping inputs to sub
        sub_tiles(in1_cb, in0_cb, i, i, 0);
        // softplus_tile(0, 0x3F800000, 0x3F800000, 0x41A00000);  // beta, beta_reciprocal, threshold
        // MATH((llk_math_eltwise_unary_sfpu_softplus<APPROX>(
        //     0,
        //     const_1_fp32 /*beta*/,
        //     const_1_fp32 /*beta_reciprocal*/,
        //     const_20_fp32 /*threshold*/,
        //     (int)VectorMode::C)));

        MATH((softplus_tile_first_column(0, const_1_fp32, const_1_fp32, const_20_fp32)));
        // Negate the output of softplus
        negative_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, out_cb);
        tile_regs_release();
    }
    cb_out.push_back(num_tiles);
}

/**
 * out_cb = in0_cb - in1_cb
 * Compile with size optimization to prevent binary size exceeding the limit.
 */
__attribute__((optimize("Os"))) void sub_block(uint32_t in0_cb, uint32_t in1_cb, uint32_t out_cb, uint32_t num_tiles) {
    CircularBuffer cb_in0(in0_cb);
    CircularBuffer cb_in1(in1_cb);
    CircularBuffer cb_out(out_cb);
    cb_in0.wait_front(num_tiles);
    cb_in1.wait_front(num_tiles);
    cb_out.reserve_back(num_tiles);
    sub_init(in0_cb, in1_cb);

    for (uint32_t i = 0; i < num_tiles; i++) {
        tile_regs_acquire();
        sub_tiles(in0_cb, in1_cb, i, i, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, out_cb);
        tile_regs_release();
    }
    cb_out.push_back(num_tiles);
}

/**
 * out_cb = in0_cb @ in1_cb
 */
ALWI void matmul_blocks(
    const uint32_t& in0_cb,
    const uint32_t& in1_cb,
    const uint32_t& out_cb,
    const uint32_t& M,
    const uint32_t& N,
    const uint32_t& K,
    const uint32_t& in0_num_subblocks,
    const uint32_t& in1_num_subblocks,
    const uint32_t& in0_block_w,
    const uint32_t& subblock_h,
    const uint32_t& subblock_w,
    const bool& transpose,
    const bool& add_mask = false,
    const uint32_t& mask_cb = 0,
    const uint32_t& zero_cb = 0) {
    // precondition: in0_cb has M*K produced
    // precondition: in1_cb has K*N produced
    // postcondition: in0_cb is full, in1_cb is empty
    // postcondition: out_cb has M*N produced

    CircularBuffer cb_in0(in0_cb);
    CircularBuffer cb_in1(in1_cb);
    CircularBuffer cb_out(out_cb);
    CircularBuffer cb_mask(mask_cb);
    CircularBuffer cb_zero(zero_cb);

    matmul_block_init(
        in0_cb, in1_cb, transpose /*transpose*/, subblock_w /*ct_dim*/, subblock_h /*rt_dim*/, in0_block_w /*kt_dim*/);

    const uint32_t output_num_tiles = M * N;
    const uint32_t out_subblock_num_tiles = subblock_h * subblock_w;
    const uint32_t in0_subblock_all_cols_num_tiles = subblock_h * N;

    uint32_t in0_index_offset = 0;

    const uint32_t in0_subblock_num_tiles = subblock_h * in0_block_w;
    uint32_t in0_wait_tiles = in0_subblock_num_tiles;

    reconfig_data_format(in1_cb, in0_cb);
    cb_in1.wait_front(K * N);
    cb_out.reserve_back(output_num_tiles);

    for (uint32_t in0_subblock = 0; in0_subblock < in0_num_subblocks; ++in0_subblock) {
        cb_in0.wait_front(in0_wait_tiles);
        uint32_t in1_index_offset = 0;
        for (uint32_t in1_subblock = 0; in1_subblock < in1_num_subblocks; ++in1_subblock) {
            tile_regs_acquire();

            uint32_t dst_index = 0;
            uint32_t in0_index = in0_index_offset;
            uint32_t in1_index = in1_index_offset;

            for (uint32_t inner_dim = 0; inner_dim < in0_block_w; inner_dim++) {
                matmul_block(
                    in0_cb, in1_cb, in0_index, in1_index, dst_index, transpose, subblock_w, subblock_h, in0_block_w);
                in0_index++;
                in1_index += N;
            }
            if (add_mask) {
                cb_mask.wait_front(out_subblock_num_tiles);
                cb_zero.wait_front(1);
                reconfig_data_format(zero_cb, mask_cb);
                add_init(zero_cb, mask_cb, true);
                for (uint32_t i = 0; i < out_subblock_num_tiles; i++) {
                    add_tiles(zero_cb, mask_cb, 0, i, i);
                }
                reconfig_data_format(in1_cb, in0_cb);
                matmul_block_init(in0_cb, in1_cb, transpose, subblock_w, subblock_h, in0_block_w);
            }
            tile_regs_commit();
            tile_regs_wait();
            uint32_t dst_idx = 0;
            uint32_t out_col_offset = in1_subblock * subblock_w;
            for (uint32_t r = 0; r < subblock_h; r++) {
                uint32_t out_row_offset = r * N;
                for (uint32_t c = 0; c < subblock_w; c++) {
                    pack_tile<true>(dst_idx, out_cb, out_row_offset + out_col_offset + c);
                    dst_idx++;
                }
            }
            tile_regs_release();
            in1_index_offset += subblock_w;
        }
        in0_index_offset += subblock_h * in0_block_w;
        in0_wait_tiles += in0_subblock_num_tiles;
        // Somewhat granularize the push of in0 subblocks
        cb_out.push_back(in0_subblock_all_cols_num_tiles);
    }
    cb_in1.pop_front(K * N);
}

template <uint32_t M>
void matmul_reduce(uint32_t in1_cb, const uint32_t& out_cb) {
    CircularBuffer cb_in1(in1_cb);
    CircularBuffer cb_out(out_cb);
    // precondition: in0_cb has M*K produced
    // precondition: in1_cb has K*N produced
    // postcondition: in0_cb is full, in1_cb is empty
    // postcondition: out_cb has M*N produced

    constexpr uint32_t N = 1;  // Result of reduce is 1 column
    constexpr uint32_t in0_block_w = N;
    constexpr uint32_t subblock_w = N;
    // Reuse the Sq_chunk_t granularity chosen for sub_exp_block
#ifdef STATS_GRANULARITY
    constexpr uint32_t subblock_h = STATS_GRANULARITY;
    constexpr uint32_t in0_num_subblocks = M / STATS_GRANULARITY;
#else
    constexpr uint32_t subblock_h = 1;
    constexpr uint32_t in0_num_subblocks = M;
#endif

    /**
     * Use matmul on Mx1 input to reduce rows within tile to produce Mx1 output.
     */

    // matmul_block_init validates the live reverse-order unpacker setup
    // (in1_cb -> SrcA, out_cb -> SrcB), so establish it before init.
    reconfig_data_format(in1_cb, out_cb);
    matmul_block_init(
        out_cb, in1_cb, 0 /*transpose*/, subblock_w /*ct_dim*/, subblock_h /*rt_dim*/, in0_block_w /*kt_dim*/);

    pack_reconfig_data_format(out_cb);
    cb_in1.wait_front(N);
    cb_out.wait_front(M);

    for (uint32_t in0_subblock = 0; in0_subblock < in0_num_subblocks; ++in0_subblock) {
        tile_regs_acquire();

        uint32_t dst_index = 0;
        uint32_t in0_index = 0;
        uint32_t in1_index = 0;

        matmul_block(out_cb, in1_cb, in0_index, in1_index, dst_index, 0, subblock_w, subblock_h, in0_block_w);

        tile_regs_commit();
        cb_out.pop_front(subblock_h);

        tile_regs_wait();
        for (uint32_t i = 0; i < subblock_h; i++) {
            pack_tile(i, out_cb);
        }
        tile_regs_release();
        cb_out.push_back(subblock_h);
    }
}

/**
 * Batch-stamp a single tile onto a range of positions in out_cb using L1 accumulate.
 * Caller must have already called copy_init and llk_pack_reconfig_l1_acc(1).
 *
 * @tparam dst_batch  Max tiles per DST cycle (DST register capacity, typically 8 for fp16b half-sync).
 */
template <uint32_t dst_batch>
void stamp_tile_range_l1_acc(
    uint32_t src_cb, uint32_t src_tile_idx, uint32_t out_cb, uint32_t out_offset, uint32_t count) {
    for (uint32_t base = 0; base < count; base += dst_batch) {
        uint32_t batch = (count - base < dst_batch) ? (count - base) : dst_batch;
        tile_regs_acquire();
        for (uint32_t i = 0; i < batch; i++) {
            copy_tile(src_cb, src_tile_idx, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < batch; i++) {
            pack_tile<true>(i, out_cb, out_offset + base + i);
        }
        tile_regs_release();
    }
}

template <uint32_t dst_batch>
void apply_padded_mask_lightweight_runtime(
    uint32_t neginf_cb,
    uint32_t neginf_tile_idx,
    uint32_t out_cb,
    uint32_t num_padded,
    uint32_t num_cols,
    uint32_t num_rows,
    uint32_t row_base = 0) {  // first out_cb tile-row of this query band; nonzero when heads span >1 DEST band
    uint32_t start = num_cols - num_padded;

    reconfig_data_format_srca(neginf_cb);
    pack_reconfig_data_format(out_cb);
    copy_init(neginf_cb);
    PACK((llk_pack_reconfig_l1_acc(1)));

    for (uint32_t row = 0; row < num_rows; row++) {
        stamp_tile_range_l1_acc<dst_batch>(
            neginf_cb, neginf_tile_idx, out_cb, (row_base + row) * num_cols + start, num_padded);
    }

    PACK((llk_pack_reconfig_l1_acc(0)));
}

/**
 * Lightweight partial mask: L1-accumulate a partial mask tile (0 for valid, -inf for padded columns)
 * onto the boundary tile position in out_cb. The partial tile is permanently fronted in the CB.
 *
 * @param mask_cb          CB holding mask tiles, permanently fronted
 * @param partial_tile_idx Index of the partial tile within the CB
 * @param out_cb           QK intermediate CB (already wait-fronted)
 * @param boundary_col     Column index within the chunk where the boundary tile is
 * @param num_cols         Total K tiles per row (Sk_chunk_t)
 * @param num_rows         Q tiles per chunk (Sq_chunk_t)
 */
void apply_partial_mask_lightweight(
    uint32_t mask_cb,
    uint32_t partial_tile_idx,
    uint32_t out_cb,
    uint32_t boundary_col,
    uint32_t num_cols,
    uint32_t num_rows,
    uint32_t row_base = 0) {  // first out_cb tile-row of this query band; nonzero when heads span >1 DEST band
    reconfig_data_format_srca(mask_cb);
    pack_reconfig_data_format(out_cb);
    copy_init(mask_cb);
    PACK((llk_pack_reconfig_l1_acc(1)));

    for (uint32_t row = 0; row < num_rows; row++) {
        tile_regs_acquire();
        copy_tile(mask_cb, partial_tile_idx, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0, out_cb, (row_base + row) * num_cols + boundary_col);
        tile_regs_release();
    }

    PACK((llk_pack_reconfig_l1_acc(0)));
}

/**
 * Lightweight causal mask: stamps neginf and diagonal tiles onto QKT using L1 accumulate.
 *
 * For Q tile-row i (0..num_rows-1) processing K chunk starting at k_start_tile:
 *   diag_col = q_start_tile + i - k_start_tile
 *   - diag_col < 0:           entire row above diagonal -> stamp neginf on all num_cols tiles
 *   - 0 <= diag_col < num_cols: diagonal tile at col diag_col, neginf at cols diag_col+1..num_cols-1
 *   - diag_col >= num_cols:     entire row below diagonal -> no mask needed
 */
template <uint32_t dst_batch>
void apply_causal_mask_lightweight(
    uint32_t mask_cb,
    uint32_t neginf_idx,
    uint32_t diag_idx,
    uint32_t out_cb,
    uint32_t q_start_tile,
    uint32_t k_start_tile,
    uint32_t num_rows,
    uint32_t num_cols,
    uint32_t straddle_col = 0,
    uint32_t straddle_jump = 0) {
    reconfig_data_format_srca(mask_cb);
    pack_reconfig_data_format(out_cb);
    copy_init(mask_cb);
    PACK((llk_pack_reconfig_l1_acc(1)));

    for (uint32_t row = 0; row < num_rows; row++) {
        uint32_t row_offset = row * num_cols;
        const int32_t q_pos = static_cast<int32_t>(q_start_tile + row);

        if (straddle_col == 0) {
            // Fast path: K coords contiguous across cols.
            int32_t diag_col = q_pos - static_cast<int32_t>(k_start_tile);
            if (diag_col < 0) {
                // Entire row above diagonal -> stamp all neginf
                stamp_tile_range_l1_acc<dst_batch>(mask_cb, neginf_idx, out_cb, row_offset, num_cols);
            } else if (static_cast<uint32_t>(diag_col) < num_cols) {
                // Stamp the diagonal tile
                tile_regs_acquire();
                copy_tile(mask_cb, diag_idx, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile<true>(0, out_cb, row_offset + static_cast<uint32_t>(diag_col));
                tile_regs_release();

                // Stamp neginf tiles to the right of diagonal
                uint32_t neginf_start = static_cast<uint32_t>(diag_col) + 1;
                if (neginf_start < num_cols) {
                    stamp_tile_range_l1_acc<dst_batch>(
                        mask_cb, neginf_idx, out_cb, row_offset + neginf_start, num_cols - neginf_start);
                }
            }
            // else: diag_col >= num_cols -> entire row below diagonal, no mask needed
        } else {
            // Chunked-prefill straddle: K coord jumps by straddle_jump at col >= straddle_col
            // (the K-chunk crosses a slab boundary). Evaluate per-col.
            for (uint32_t col = 0; col < num_cols; col++) {
                int32_t k_pos = static_cast<int32_t>(k_start_tile) + static_cast<int32_t>(col);
                if (col >= straddle_col) {
                    k_pos += static_cast<int32_t>(straddle_jump);
                }
                if (k_pos > q_pos) {
                    stamp_tile_range_l1_acc<dst_batch>(mask_cb, neginf_idx, out_cb, row_offset + col, 1);
                } else if (k_pos == q_pos) {
                    tile_regs_acquire();
                    copy_tile(mask_cb, diag_idx, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile<true>(0, out_cb, row_offset + col);
                    tile_regs_release();
                }
            }
        }
    }

    PACK((llk_pack_reconfig_l1_acc(0)));
}

/**
 * Context for lightweight mask application.
 * All mask tiles reside in a single CB. This struct stores the pre-resolved mask metadata used when
 * lightweight masking is enabled; enablement itself is controlled by the `lightweight_mask_enabled`
 * template parameter(s), not by default-constructing this context.
 */
struct LightweightMaskContext {
    bool is_causal = false;                       // Causal masking active for this context instance
    uint32_t neginf_tile_idx = 0;                 // Index of -inf tile in the mask CB
    uint32_t causal_diag_tile_idx = 0;            // Index of causal diagonal tile in the mask CB
    uint32_t primary_diag_tile_idx = 0;           // Causal diagonal, or sliding-window trailing-primary tile
    uint32_t sliding_leading_prev_tile_idx = 0;   // Index of previous sliding-window leading tile
    uint32_t sliding_leading_tile_idx = 0;        // Index of current sliding-window leading tile in the mask CB
    uint32_t sliding_trailing_next_tile_idx = 0;  // Index of next sliding-window trailing tile
    uint32_t global_n_padded_tiles = 0;           // Fully padded K tile columns for global_n chunk
    uint32_t local_n_padded_tiles = 0;            // Fully padded K tile columns for local_n chunk
    uint32_t joint_n_padded_tiles = 0;            // Fully padded K tile columns for joint_l chunk
    uint32_t global_n_partial_col = 0;            // Column within tile where global_n padding starts (0 = no partial)
    uint32_t joint_l_partial_col = 0;             // Column within tile where joint_l padding starts (0 = no partial)
    uint32_t global_n_partial_tile_idx = 0;       // Index of global_n partial tile in the mask CB
    uint32_t joint_l_partial_tile_idx = 0;        // Index of joint_l partial tile in the mask CB
    uint32_t straddle_num_padded_tiles = 0;       // Trailing -inf tiles on straddle chunk (0 = inactive)
    uint32_t straddle_mask_chunk_id = 0;          // K chunk index where straddle mask applies

    /**
     * Resolve which mask type applies for a given K chunk and return pre-resolved params.
     * Called once per K chunk; the resolved values are then used per subblock.
     */
    void resolve_for_chunk(
        uint32_t Sk_chunk_t,
        uint32_t k_chunk,
        uint32_t num_local_k_chunks,
        bool ring_iter_needs_global_n_mask,
        bool ring_iter_needs_joint_n_mask,
        bool local_n_needs_masking,
        uint32_t global_n_mask_chunk_id,
        uint32_t local_n_mask_chunk_id,
        uint32_t joint_n_mask_chunk_id,
        uint32_t& out_num_padded,
        uint32_t& out_boundary_col,
        uint32_t& out_partial_tile_idx,
        bool& out_has_partial) const {
        out_num_padded = 0;
        out_has_partial = false;
        out_boundary_col = 0;
        out_partial_tile_idx = 0;

        if (ring_iter_needs_global_n_mask && k_chunk == global_n_mask_chunk_id) {
            out_num_padded = global_n_padded_tiles;
            out_has_partial = (global_n_partial_col > 0);
            out_boundary_col = Sk_chunk_t - out_num_padded - (out_has_partial ? 1 : 0);
            out_partial_tile_idx = global_n_partial_tile_idx;
        } else if (local_n_needs_masking && k_chunk == local_n_mask_chunk_id) {
            out_num_padded = local_n_padded_tiles;
        } else if (ring_iter_needs_joint_n_mask && (k_chunk - num_local_k_chunks) == joint_n_mask_chunk_id) {
            out_num_padded = joint_n_padded_tiles;
            out_has_partial = (joint_l_partial_col > 0);
            out_boundary_col = Sk_chunk_t - out_num_padded - (out_has_partial ? 1 : 0);
            out_partial_tile_idx = joint_l_partial_tile_idx;
        } else if (straddle_num_padded_tiles > 0 && k_chunk == straddle_mask_chunk_id) {
            out_num_padded = straddle_num_padded_tiles;
        }
    }

    /**
     * Apply the lightweight mask for a given K chunk (non-streaming path).
     * When is_causal: applies causal stamp, then also applies padding stamp if this K chunk has padding.
     * When !is_causal: applies padding stamp only.
     * L1-accumulate stamps are additive, so applying both is safe (-inf + -inf = -inf, -inf + 0 = -inf).
     *
     * @tparam dst_size  DST register capacity (8 for fp16b half-sync, 4 for fp32_dest_acc).
     */
    template <uint32_t dst_size>
    void apply(
        uint32_t cb_mask_in,
        uint32_t cb_qk_im,
        uint32_t Sk_chunk_t,
        uint32_t Sq_chunk_t,
        uint32_t k_chunk,
        uint32_t num_local_k_chunks,
        bool ring_iter_needs_global_n_mask,
        bool ring_iter_needs_joint_n_mask,
        bool local_n_needs_masking,
        uint32_t global_n_mask_chunk_id,
        uint32_t local_n_mask_chunk_id,
        uint32_t joint_n_mask_chunk_id,
        uint32_t q_start_tile,
        uint32_t k_start_tile,
        uint32_t straddle_col = 0,
        uint32_t straddle_jump = 0) const {
        if (is_causal) {
            apply_causal_mask_lightweight<dst_size>(
                cb_mask_in,
                neginf_tile_idx,
                causal_diag_tile_idx,
                cb_qk_im,
                q_start_tile,
                k_start_tile,
                Sq_chunk_t,
                Sk_chunk_t,
                straddle_col,
                straddle_jump);
        }

        // Apply padding stamp (also when is_causal — the causal stamp doesn't handle K padding).
        uint32_t num_padded, boundary_col, partial_tile_idx;
        bool has_partial;
        resolve_for_chunk(
            Sk_chunk_t,
            k_chunk,
            num_local_k_chunks,
            ring_iter_needs_global_n_mask,
            ring_iter_needs_joint_n_mask,
            local_n_needs_masking,
            global_n_mask_chunk_id,
            local_n_mask_chunk_id,
            joint_n_mask_chunk_id,
            num_padded,
            boundary_col,
            partial_tile_idx,
            has_partial);

        if (has_partial) {
            apply_partial_mask_lightweight(
                cb_mask_in, partial_tile_idx, cb_qk_im, boundary_col, Sk_chunk_t, Sq_chunk_t);
        }
        if (num_padded > 0) {
            apply_padded_mask_lightweight_runtime<dst_size>(
                cb_mask_in, neginf_tile_idx, cb_qk_im, num_padded, Sk_chunk_t, Sq_chunk_t);
        }
    }
};

enum SDPAType {
    STANDARD = 0,
    JOINT = 1,
    RING = 2,
};

/******************************************************************************
 *                             SDPA INNER LOOP                                *
 ******************************************************************************/
/**
 * Use the specialized wrapper functions below instead of calling this directly.
 *
 * Template Parameters:
 * @tparam sdpa_type - SDPA variant: STANDARD, JOINT, or RING
 * @tparam cb_qk_im - QK intermediate buffer
 * @tparam cb_identity_scale_in - Identity scale buffer
 * @tparam cb_attention_sink - Attention sink buffer
 * @tparam cb_scale_in - Scale buffer
 * @tparam Sq_chunk_t - Query chunk size in tiles
 * @tparam Sk_chunk_t - Key chunk size in tiles
 * @tparam DHt - Head dimension in tiles
 * @tparam vDHt - Value head dimension in tiles
 * @tparam use_attention_sink - Whether to use attention sink
 * @tparam is_causal - Whether to use causal masking
 * @tparam use_provided_mask - Whether to use user-provided mask
 * @tparam use_padded_mask - Whether to use padding mask
 * @tparam use_joint_mask - Whether to use joint mask
 * @tparam is_chunked - Whether query is chunked
 * @tparam scale_fp32 - FP32 scale factor
 * @tparam sliding_window_size - Sliding window attention size
 * @tparam lightweight_mask_enabled - Enables the lightweight mask path (compile-time gated)
 *
 * Runtime Parameters:
 * @param Skt - Sequence length in tiles
 * @param qk_in0_block_w - QK matmul block width
 * @param qk_subblock_w - QK matmul subblock width
 * @param qk_subblock_h - QK matmul subblock height
 * @param qk_in0_num_subblocks - QK input0 subblocks
 * @param qk_in1_num_subblocks - QK input1 subblocks
 * @param out_in0_block_w - Output matmul block width
 * @param out_subblock_w - Output matmul subblock width
 * @param out_subblock_h - Output matmul subblock height
 * @param out_in0_num_subblocks - Output input0 subblocks
 * @param out_in1_num_subblocks - Output input1 subblocks
 * @param iter_q_start - Query iteration start
 * @param iter_q_end - Query iteration end
 * @param q_num_chunks - Total query chunks
 * @param local_q_start - Local query start
 * @param chunked_q_chunk_offset - Chunked query offset
 * @param iter_k_chunk_start - Key chunk iteration start
 * @param iter_k_chunk_end - Key chunk iteration end
 * @param q_chunk_tiles - Query chunk tiles
 * @param k_chunk_tiles - Key chunk tiles
 * @param qk_chunk_tiles - QK chunk tiles
 * @param out_chunk_tiles - Output chunk tiles
 * @param mask_chunk_0 - First mask chunk index
 * @param mask_chunk_1 - Second mask chunk index
 * @param ring_iter - Ring iteration index
 * @param ring_id - Ring ID
 * @param num_local_k_chunks - Number of K chunks stored locally on this device (used in Ring SDPA)
 * @param local_padded_Nt - Padded sequence length in tiles for local K/V chunks on this device
 * @param logical_nt - Logical (unpadded) sequence length in tiles for K/V
 * @param ring_iter_needs_global_n_mask - Whether current ring iteration requires global N masking
 * @param ring_iter_needs_joint_n_mask - Whether current ring iteration requires joint N masking
 * @param local_n_needs_masking - Whether local N dimension requires masking
 * @param global_n_mask_chunk_id - K chunk index where global N mask should be applied
 * @param local_n_mask_chunk_id - K chunk index where local N mask should be applied
 * @param joint_n_mask_chunk_id - K chunk index where joint N mask should be applied (relative to joint chunks)
 * @param cb_q_in - Query input buffer
 * @param cb_k_in - Key input buffer
 * @param cb_v_in - Value input buffer
 * @param cb_mask_in - Mask input buffer
 * @param cb_col_identity - Column identity buffer
 * @param cb_out_im_A - Output intermediate buffer A
 * @param cb_out_im_B - Output intermediate buffer B
 * @param cb_max_A - Max buffer A
 * @param cb_max_B - Max buffer B
 * @param cb_sum_A - Sum buffer A
 * @param cb_sum_B - Sum buffer B
 * @param cb_exp_max_diff - Exp max diff buffer
 * @param cb_lse_in - LSE input buffer
 * @param cb_lse_out - LSE output buffer
 * @param cb_prev_out - Previous output buffer
 * @param cb_out - Output buffer
 */
template <
    SDPAType sdpa_type,
    uint32_t cb_qk_im,
    uint32_t cb_identity_scale_in,
    uint32_t cb_attention_sink,
    uint32_t cb_scale_in,
    uint32_t Sq_chunk_t,
    uint32_t Sk_chunk_t,
    uint32_t NH,
    uint32_t DHt,
    uint32_t vDHt,
    bool use_attention_sink,
    bool use_provided_mask,
    bool use_padded_mask,
    bool use_joint_mask,
    bool is_chunked,
    uint32_t scale_fp32,
    uint32_t sliding_window_size,
    bool lightweight_mask_enabled = false,
    bool chunked_enabled = false,
    uint32_t chunked_q_local_padded_Nt = 0,
    uint32_t chunked_chunk_size_t = 0,
    bool use_windowed_narrowing = false,
    uint32_t cb_windowed_k_range = 0,
    bool padded_q_slots_enabled = true>
void sdpa_inner_loop(
    const uint32_t Skt,
    const uint32_t qk_in0_block_w,
    const uint32_t qk_subblock_w,
    const uint32_t qk_subblock_h,
    const uint32_t qk_in0_num_subblocks,
    const uint32_t qk_in1_num_subblocks,
    const uint32_t out_in0_block_w,
    const uint32_t out_subblock_w,
    const uint32_t out_subblock_h,
    const uint32_t out_in0_num_subblocks,
    const uint32_t out_in1_num_subblocks,
    const uint32_t iter_q_start,
    const uint32_t iter_q_end,
    const uint32_t q_num_chunks,
    const uint32_t local_q_start,
    const uint32_t chunked_q_chunk_offset,
    const uint32_t iter_k_chunk_start,
    const uint32_t iter_k_chunk_end,
    const uint32_t q_chunk_tiles,
    const uint32_t k_chunk_tiles,
    const uint32_t v_chunk_tiles,
    const uint32_t qk_chunk_tiles,
    const uint32_t out_chunk_tiles,
    const uint32_t mask_chunk_0,
    const uint32_t mask_chunk_1,
    const uint32_t ring_iter,
    const uint32_t ring_id,
    const uint32_t num_local_k_chunks,
    const uint32_t local_padded_Nt,
    const uint32_t logical_nt,
    const bool ring_iter_needs_global_n_mask,
    const bool ring_iter_needs_joint_n_mask,
    const bool local_n_needs_masking,
    const uint32_t global_n_mask_chunk_id,
    const uint32_t local_n_mask_chunk_id,
    const uint32_t joint_n_mask_chunk_id,
    const uint32_t cb_q_in,
    const uint32_t cb_k_in,
    const uint32_t cb_v_in,
    const uint32_t cb_mask_in,
    const uint32_t cb_col_identity,
    const uint32_t cb_out_im_A,
    const uint32_t cb_out_im_B,
    const uint32_t cb_max_A,
    const uint32_t cb_max_B,
    const uint32_t cb_sum_A,
    const uint32_t cb_sum_B,
    const uint32_t cb_exp_max_diff,
    const uint32_t cb_lse_in,
    const uint32_t cb_lse_out,
    const uint32_t cb_prev_out,
    const uint32_t cb_out,
    const LightweightMaskContext& lw_mask = {},
    const bool is_causal = false,
    const bool is_balanced = false,
    const bool use_zigzag_balancing = false,
    const bool is_last_ring_iter = true,
    const ChunkedContext& chunked = {},
    // RING only: padded multicast slots the reader runs after this core's Q chunks; their K/V are drained.
    [[maybe_unused]] const uint32_t padded_q_slots = 0) {
    // Parameter-stable CB locals. Aliases (cb_sum_A/B, cb_max_A/B, cb_out_im_A/B) are
    // std::swap-mutated below, so they use inline CircularBuffer(alias).method() at the call
    // sites instead. cb_out is constructed conditionally near its consumer (cur.out target).
    CircularBuffer cb_q_in_obj(cb_q_in);
    CircularBuffer cb_k_in_obj(cb_k_in);
    CircularBuffer cb_v_in_obj(cb_v_in);
    CircularBuffer cb_qk_im_obj(cb_qk_im);
    CircularBuffer cb_attention_sink_obj(cb_attention_sink);
    CircularBuffer cb_lse_in_obj(cb_lse_in);
    CircularBuffer cb_prev_out_obj(cb_prev_out);
    constexpr uint32_t dst_size = compute_kernel_lib::DEST_AUTO_LIMIT;
    uint32_t KV_chunks_processed_in_iter = 0;
    const uint32_t q_per_core = iter_q_end - iter_q_start;
    // RING: absolute K-tile index of a local K chunk's start. Chunked: non-monotonic local->abs map.
    auto ring_kv_global_start_tile = [&](uint32_t k_chunk) -> uint32_t {
        if constexpr (chunked_enabled) {
            return kv_global_tile_for_local<true, 0, chunked_chunk_size_t, chunked_q_local_padded_Nt>(
                ring_id, k_chunk * Sk_chunk_t);
        } else {
            return local_padded_Nt * ring_id + k_chunk * Sk_chunk_t;
        }
    };

    for (uint32_t q_iter = iter_q_start; q_iter < iter_q_end; ++q_iter) {
        uint32_t q_start_tile = 0;    // First tile of Q chunk (tile units, both STANDARD and RING)
        uint32_t q_high_tile = 0;     // STANDARD: upper tile bound for K iteration
        uint32_t causal_k_limit = 0;  // RING: K-chunk index beyond which all K is above the diagonal
        if constexpr (sdpa_type == STANDARD) {
            const uint32_t linear_q_chunk = local_q_start + (q_iter - iter_q_start);
            // Mod is a no-op when the input is per-head ([0, q_num_chunks)) and extracts the
            // per-head q_chunk when it's a flat global index (global Q scheduling spans heads).
            uint32_t q_chunk = remap_q_index(linear_q_chunk, q_num_chunks, use_zigzag_balancing) % q_num_chunks;
            // Get Q chunk
            if constexpr (is_chunked) {
                q_chunk = chunked_q_chunk_offset + q_chunk;
            }
            q_start_tile = q_chunk * Sq_chunk_t;
            if (is_causal) {
                // Clamp to total K-tile extent. Mirrors reader_interleaved's clamp; without
                // both, the reader and compute disagree on K-chunk count when Q-chunk extends
                // past total K (Sq_chunk_t > Skt) → CB deadlock.
                const uint32_t q_high_unclamped = q_start_tile + Sq_chunk_t;
                q_high_tile = q_high_unclamped < Skt ? q_high_unclamped : Skt;
            } else {
                q_high_tile = Skt;
            }
        } else if (sdpa_type == RING) {
            uint32_t q_chunk = remap_q_index(q_iter, q_num_chunks, use_zigzag_balancing) % q_num_chunks;

            if constexpr (chunked_enabled) {
                // Absolute Q tile row. Diag stamp masks K past Q's range; logical_n skip handles K past the cache.
                q_start_tile =
                    chunked.q_start_idx_t + chunked.ring_index * chunked_q_local_padded_Nt + q_chunk * Sq_chunk_t;
            } else if (is_causal) {
                q_start_tile = q_chunk * Sq_chunk_t;
                causal_k_limit = (q_start_tile + Sq_chunk_t + Sk_chunk_t - 1) / Sk_chunk_t;
            }
            if (is_balanced && (q_chunk < q_num_chunks / 2)) {
                continue;
            }
        }  // If ring attention

        // Set up ping pong buffers
        uint32_t alias_prev_sum = cb_sum_A;
        uint32_t alias_cur_sum = cb_sum_B;
        uint32_t alias_prev_max = cb_max_A;
        uint32_t alias_cur_max = cb_max_B;
        uint32_t alias_mm2_prev_out = cb_out_im_A;
        uint32_t alias_mm2_cur_out = cb_out_im_B;

        uint32_t k_chunk_end;
        if constexpr (sdpa_type == STANDARD) {
            // loop while k_low < q_high => (k_chunk * Sk_chunk_t) < q_high_tile.
            k_chunk_end = (q_high_tile + Sk_chunk_t - 1) / Sk_chunk_t;
        } else {  // RING or JOINT.
            k_chunk_end = iter_k_chunk_end;
        }

        // Windowed K-range narrowing: this Q chunk's [k_lo, k_hi) comes from the reader's ctrl CB —
        // read via the UNPACK mailbox so all three TRISCs agree — and overrides BOTH bounds. The
        // reader streams exactly this many K/V chunks and the writer produces exactly this many mask
        // chunks; any disagreement deadlocks the CBs.
        uint32_t k_chunk_start = iter_k_chunk_start;
        if constexpr (use_windowed_narrowing) {
            CircularBuffer cb_k_range_obj(cb_windowed_k_range);
            cb_k_range_obj.wait_front(1);
            k_chunk_start = ckernel::read_tile_value(cb_windowed_k_range, 0, 0);
            k_chunk_end = ckernel::read_tile_value(cb_windowed_k_range, 0, 1);
            cb_k_range_obj.pop_front(1);
        }

        uint32_t processed_k_chunks = 0;

        for (uint32_t k_chunk = k_chunk_start; k_chunk < k_chunk_end; ++k_chunk) {
            uint32_t kv_global_start_tile = 0;  // RING only: abs K-tile index of this k_chunk's start
            if constexpr (sdpa_type == RING) {
                const bool kv_chunk_is_joint = k_chunk >= num_local_k_chunks;
                kv_global_start_tile = ring_kv_global_start_tile(k_chunk);
                if (!kv_chunk_is_joint && (kv_global_start_tile >= logical_nt)) {
                    // This is a KV chunk on spatial input beyond the logical N, and not joint KV. Skip it.
                    continue;
                }
            }

            KV_chunks_processed_in_iter++;

            // Chunked-prefill: never take this skip (local-frame causal_k_limit doesn't apply —
            // the diag stamp uses absolute coords every k_chunk instead).
            if (sdpa_type == RING && !chunked_enabled && k_chunk >= causal_k_limit && is_causal) {
                cb_k_in_obj.wait_front(k_chunk_tiles);
                cb_v_in_obj.wait_front(v_chunk_tiles);
                cb_k_in_obj.pop_front(k_chunk_tiles);
                cb_v_in_obj.pop_front(v_chunk_tiles);

                continue;
            }

            /**
             * QK = Q_CHUNK @ K_CHUNK
             *
             * matmul_blocks internally waits on both inputs
             */
            reconfig_data_format(cb_k_in, cb_q_in);
            pack_reconfig_data_format(cb_qk_im);
            matmul_blocks(
                cb_q_in,
                cb_k_in,
                cb_qk_im,
                Sq_chunk_t,
                Sk_chunk_t,
                DHt,
                qk_in0_num_subblocks,
                qk_in1_num_subblocks,
                qk_in0_block_w,
                qk_subblock_h,
                qk_subblock_w,
                true /*transpose*/);

            /**
             * Note
             * Typically, scores is multiplied by a scalar here. We employed an optimization
             * where we fuse the scaling into exp both in exp(x - max) and exp(prev_max - cur_max).
             * This gives us scaling for free on the performance-critical exp(x - max) computation.
             */

            bool apply_mask = false;
            bool needs_padding_mask =
                (sdpa_type == RING) &&
                ((ring_iter_needs_global_n_mask && k_chunk == global_n_mask_chunk_id) ||
                 (local_n_needs_masking && k_chunk == local_n_mask_chunk_id) ||
                 (ring_iter_needs_joint_n_mask && (k_chunk - num_local_k_chunks) == joint_n_mask_chunk_id) ||
                 (lw_mask.straddle_num_padded_tiles > 0 && k_chunk == lw_mask.straddle_mask_chunk_id));
            if (sdpa_type == RING && !is_causal) {
                apply_mask = needs_padding_mask;
            } else if (is_causal || sliding_window_size > 0) {
                // Chunked-prefill (RING): use abs K so the causal-overlap test matches the diag stamp's frame.
                uint32_t k_low_idx;
                uint32_t k_high_idx;
                if constexpr (sdpa_type == RING && chunked_enabled) {
                    k_low_idx = kv_global_start_tile;
                    k_high_idx = k_low_idx + Sk_chunk_t;
                    // Straddle: chunk crosses a per-chunk slab boundary in the local cache. The
                    // tail tiles land in the next slab, so the actual high global K is shifted by
                    // chunk_size_t - q_local_padded_Nt.
                    if (chunked_q_local_padded_Nt > 0) {
                        const uint32_t local_start = k_chunk * Sk_chunk_t;
                        const uint32_t slab_end_local =
                            (local_start / chunked_q_local_padded_Nt + 1) * chunked_q_local_padded_Nt;
                        if (local_start + Sk_chunk_t > slab_end_local) {
                            k_high_idx += (chunked_chunk_size_t - chunked_q_local_padded_Nt);
                        }
                    }
                } else {
                    k_low_idx = k_chunk * Sk_chunk_t;
                    k_high_idx = k_low_idx + Sk_chunk_t;
                }
                // Apply mask if causal overlap, sliding window, or this K chunk has padding
                apply_mask = (q_start_tile < k_high_idx) || (sliding_window_size > 0) || needs_padding_mask;
#ifdef SDPA_EXT_MASK_SKT
                // Chunked SDPA with an additive mask: the reader streams a (mask + causal) block for EVERY
                // K chunk, so every K chunk consumes one.
                apply_mask = true;
#endif
            } else if constexpr (use_provided_mask) {
                apply_mask = true;
            } else if constexpr (use_padded_mask) {
                // Apply mask only on the last K chunk
                apply_mask = (k_chunk == iter_k_chunk_end - 1);
            } else if constexpr (use_joint_mask) {
                // Apply mask for specific chunk combinations
                apply_mask = (k_chunk == mask_chunk_0) || (k_chunk == mask_chunk_1);
            }

            if (apply_mask) {
                /* QK += MASK */
                reconfig_data_format(cb_qk_im, cb_mask_in);
                if constexpr (lightweight_mask_enabled) {
                    // Re-enter reserved state on cb_qk_im so the lightweight mask can be stamped in-place.
                    // matmul_blocks above already pushed the QK tiles, so tiles_received has been bumped;
                    // without the pop+push cycle below, reduce_c's wait-front would return immediately
                    // and unpack could start before the mask stamps land in L1.
                    // Safe because pop-front only moves rd_ptr (L1 data is untouched), and on a
                    // single-buffered CB of size qk_chunk_tiles the re-reserved wr_ptr wraps back to the
                    // same physical region holding the QK scores.
                    // Warning: this won't work if cb_qk_im is double-buffered -- the stamps would land
                    // in the other buffer, leaving the QK scores unmasked.
                    cb_qk_im_obj.wait_front(Sk_chunk_t * Sq_chunk_t);
                    cb_qk_im_obj.pop_front(Sk_chunk_t * Sq_chunk_t);
                    cb_qk_im_obj.reserve_back(Sk_chunk_t * Sq_chunk_t);
                    // Chunked-prefill: feed abs K (matches abs q_start_tile so diag stamp lines up).
                    uint32_t k_start_tile_for_mask;
                    uint32_t lw_straddle_col = 0;
                    uint32_t lw_straddle_jump = 0;
                    if constexpr (sdpa_type == RING && chunked_enabled) {
                        k_start_tile_for_mask = kv_global_start_tile;
                        // Chunked-prefill straddle: a K-chunk can begin in one per-chunk K
                        // region and end in the next when k_chunk_size does not divide
                        // q_local_padded_Nt. Global K is non-contiguous across the K-chunk in
                        // that case (jumps by chunk_size_t - q_local_padded_Nt between regions),
                        // so we signal the column boundary (straddle_col) and the jump
                        // (straddle_jump) to the diag stamp — see same comment block in
                        // compute_streaming.hpp:sdpa_inner_loop_step for the full picture.
                        if (chunked_q_local_padded_Nt > 0) {
                            const uint32_t local_start = k_chunk * Sk_chunk_t;
                            const uint32_t slab_end_local =
                                (local_start / chunked_q_local_padded_Nt + 1) * chunked_q_local_padded_Nt;
                            if (local_start + Sk_chunk_t > slab_end_local) {
                                lw_straddle_col = slab_end_local - local_start;
                                lw_straddle_jump = chunked_chunk_size_t - chunked_q_local_padded_Nt;
                            }
                        }
                    } else {
                        k_start_tile_for_mask = k_chunk * Sk_chunk_t;
                    }
                    lw_mask.template apply<dst_size>(
                        cb_mask_in,
                        cb_qk_im,
                        Sk_chunk_t,
                        Sq_chunk_t,
                        k_chunk,
                        num_local_k_chunks,
                        ring_iter_needs_global_n_mask,
                        ring_iter_needs_joint_n_mask,
                        local_n_needs_masking,
                        global_n_mask_chunk_id,
                        local_n_mask_chunk_id,
                        joint_n_mask_chunk_id,
                        q_start_tile,
                        k_start_tile_for_mask,
                        lw_straddle_col,
                        lw_straddle_jump);
                    cb_qk_im_obj.push_back(Sk_chunk_t * Sq_chunk_t);
                } else {
                    add_block_inplace(cb_qk_im, cb_mask_in, qk_chunk_tiles);
                }
            }

            /**
             * reduce_c can perform both reduce_max and eltwise max with previous result.
             * if do_eltwise_max:
             *  cur_max = eltwise_max(prev_max, max(qk, dim=-1))
             * else:
             *  cur_max = max(qk, dim=-1)
             *
             * Use the reduce_c overload with cols as a runtime arg which uses standard
             * reduce_tile + binary_max_tile. The overload with cols as a template arg
             * is bf16-only but cb_qk_im could be fp32.
             */
#if defined(SDPA_FP32_SCORE_MATH) || defined(SDPA_EXACT_FP32_ROW_MAX)
            // Opt-in FP32 score math / exact FP32 row max (upstream #65746): qk_im and the max CBs are
            // fp32; fold and reduce on the SFPU so the row max equals the fp32 peak exactly.
            reduce_max_row_fp32<cb_qk_im, Sq_chunk_t>(
                alias_cur_max, alias_prev_max, Sk_chunk_t, processed_k_chunks > 0);
#else
            reconfig_data_format(cb_qk_im, cb_identity_scale_in);
            reduce_c<PoolType::MAX, ReduceDim::REDUCE_ROW, cb_qk_im, cb_identity_scale_in, Sq_chunk_t>(
                alias_cur_max, alias_prev_max, Sk_chunk_t, processed_k_chunks > 0);
#endif

            /**
             * sub_exp fuses a few operations.
             * In-place it performs `QK = exp((QK - cur_max) * scale)`
             *
             * It also partially performs reduce_sum on the output using L1 accumulation.
             * `cur_sum = sum_tiles(exp((QK - cur_max) * scale), dim=-1)`
             *
             * Partial reduce_sum is used to push the final row_reduction within a tile
             * outside of the loop over K chunks.
             */
            sub_exp_block_bcast_cols_inplace<cb_qk_im, Sq_chunk_t, scale_fp32, true>(
                alias_cur_max, alias_cur_sum, Sk_chunk_t);

            // Reconfigure unpackers: srcA (context 0) = cb_v_in, srcB (context 1) = cb_qk_im (operands are swapped in
            // matmul)
            reconfig_data_format(cb_v_in, cb_qk_im);
            pack_reconfig_data_format(alias_mm2_cur_out);

            /* OUT_IM = QK @ V_CHUNK */
            matmul_blocks(
                cb_qk_im,
                cb_v_in,
                alias_mm2_cur_out,
                Sq_chunk_t,
                vDHt,
                Sk_chunk_t,
                out_in0_num_subblocks,
                out_in1_num_subblocks,
                out_in0_block_w,
                out_subblock_h,
                out_subblock_w,
                false /*transpose*/);

            cb_qk_im_obj.pop_front(qk_chunk_tiles);
            reconfig_data_format(alias_prev_max, alias_cur_max);

            /* OUT_ACC += OUT_IM */
            if (processed_k_chunks > 0) {
                /**
                 * cb_exp_max_diff = torch.exp((cb_prev_max - cb_cur_max) * scale)
                 * Scale is fused into exp again since max is the max of unscaled scores.
                 */
                sub_exp_block<scale_fp32>(alias_prev_max, alias_cur_max, cb_exp_max_diff, Sq_chunk_t);
                CircularBuffer(alias_prev_max).pop_front(Sq_chunk_t);

                /**
                 * cb_prev_sum *= cb_exp_max_diff
                 * This is a bcast_cols since max_diff is a column vector and prev_sum is a partial
                 * reduction, containing the sum of tiles in dim=-1 of QK.
                 */
#if defined(SDPA_FP32_ONLINE_STATE) || defined(SDPA_FP32_ROW_SUM)
                online_mul_add_fp32<Sq_chunk_t, 1, true, false>(alias_prev_sum, cb_exp_max_diff, alias_cur_sum);
#else
                mul_tiles_bcast_cols_inplace(alias_prev_sum, cb_exp_max_diff, Sq_chunk_t);

                /* cb_cur_sum += cb_prev_sum */
                add_block_inplace(alias_cur_sum, alias_prev_sum, Sq_chunk_t);
#endif

                /**
                 * alias_mm2_cur_out += alias_mm2_prev_out * cb_exp_max_diff
                 * This uses L1 accumulation to accumulate onto mm2_cur_out.
                 */
#ifdef SDPA_FP32_ONLINE_STATE
                online_mul_add_fp32<Sq_chunk_t, vDHt, true, true>(
                    alias_mm2_prev_out, cb_exp_max_diff, alias_mm2_cur_out);
#else
                mul_block_bcast_cols<Sq_chunk_t, vDHt, false, true>(
                    alias_mm2_prev_out, cb_exp_max_diff, alias_mm2_cur_out);
#endif
            }

            // Swap CB handles to prepare for next iteration
            std::swap(alias_prev_sum, alias_cur_sum);
            std::swap(alias_mm2_prev_out, alias_mm2_cur_out);
            std::swap(alias_prev_max, alias_cur_max);

            processed_k_chunks++;
        }

        /**
         * Performs final row-reduction on the partial sum.
         */
#if defined(SDPA_FP32_ONLINE_STATE) || defined(SDPA_FP32_ROW_SUM)
        online_reduce_sum_fp32(alias_prev_sum, Sq_chunk_t);
#else
        matmul_reduce<Sq_chunk_t>(cb_col_identity, alias_prev_sum);
#endif

        /**
         * Process attention sink as a virtual K chunk.
         * The attention sink provides additional logits that are included in the softmax
         * denominator but don't contribute to the output (no S @ V computation).
         * This effectively allows some attention probability to be "absorbed" by the sink,
         * reducing attention weights on actual tokens.
         *
         * Shape of attention_sink: [Sq_chunk_t, 1] tiles
         * Each head has one sink logit value that is broadcast to all query positions in the chunk.
         * The reader kernel replicates the per-head value across all Sq_chunk_t positions.
         */
        if constexpr (use_attention_sink) {
            // Treat attention_sink as scores (already scaled)
            // Shape: [Sq_chunk_t, 1] tiles - same per-head sink value broadcast to all query positions

            // 1. Update running max: cur_max = max(prev_max, attention_sink)
            //    This compares the previous max with the sink logit
            reconfig_data_format(cb_attention_sink, cb_identity_scale_in);

            reduce_c<PoolType::MAX, ReduceDim::REDUCE_ROW, cb_attention_sink, cb_identity_scale_in, Sq_chunk_t, 1>(
                alias_cur_max, alias_prev_max, true);

            // 2. Compute exp((prev_max - cur_max) * scale) to rescale previous statistics
#ifdef SDPA_EXACT_FP32_ROW_MAX_SINK
            //    The max CBs can be fp32 while exp_max_diff stays at the stats format.
            reconfig_data_format(alias_prev_max, alias_cur_max);
            pack_reconfig_data_format(cb_exp_max_diff);
#endif
            sub_exp_block<scale_fp32>(alias_prev_max, alias_cur_max, cb_exp_max_diff, Sq_chunk_t);
            CircularBuffer(alias_prev_max).pop_front(Sq_chunk_t);

            // 3. Rescale previous sum: prev_sum *= exp(prev_max - cur_max)
            mul_tiles_bcast_cols_inplace(alias_prev_sum, cb_exp_max_diff, Sq_chunk_t);
            // 4. Compute exp((attention_sink - cur_max) * scale) and accumulate in cur_sum
            //    This adds the attention sink's contribution to the softmax denominator
            sub_exp_block_bcast_cols_inplace<cb_attention_sink, Sq_chunk_t, scale_fp32, false>(
                alias_cur_max, alias_cur_sum, 1);

            // 5. Add rescaled previous sum to current sum: cur_sum += prev_sum
            add_block_inplace(alias_cur_sum, alias_prev_sum, Sq_chunk_t);

            // 6. Update running statistics for final normalization
            std::swap(alias_prev_sum, alias_cur_sum);
            std::swap(alias_prev_max, alias_cur_max);

            // 7. Rescale accumulated output: mm2_prev_out *= exp(prev_max - cur_max)
            //    Note: We do NOT compute attention_sink @ V, so output only has real token contributions
            //    But we need to rescale it due to the updated max
            mul_block_bcast_cols<Sq_chunk_t, vDHt, false, false>(
                alias_mm2_prev_out, cb_exp_max_diff, alias_mm2_cur_out);
            std::swap(alias_mm2_prev_out, alias_mm2_cur_out);
        }

        if constexpr (sdpa_type == RING) {
            log_block(alias_prev_sum, alias_cur_max, Sq_chunk_t);

            // Scale prev_max by scale_fp32
            mul_block_bcast_scalar_inplace<cb_scale_in, Sq_chunk_t>(alias_prev_max);
            add_block_inplace(alias_prev_max, alias_cur_max, Sq_chunk_t);

            /* cb_cur_sum = 1.0 / cb_cur_sum */
            recip_block_inplace(alias_prev_sum, Sq_chunk_t);
            /* cb_out_accumulate_im *= cb_cur_sum */
            mul_block_bcast_cols_inplace<Sq_chunk_t, vDHt>(alias_mm2_prev_out, alias_prev_sum);

            if (ring_iter > 0) {
                // Update output according to previous and current LSE
                /**
                 * sig = torch.sigmoid(cur_lse - prev_lse)
                 * out = prev_out - sig * (prev_out - cur_out)
                 * lse = prev_lse - torch.logsigmoid(prev_lse - cur_lse)
                 */
                cb_lse_in_obj.wait_front(Sq_chunk_t);
                cb_prev_out_obj.wait_front(out_chunk_tiles);

                uint32_t alias_cur_lse = alias_prev_max;      // full
                uint32_t alias_sig = alias_cur_max;           // empty
                uint32_t alias_cur_out = alias_mm2_prev_out;  // full
                uint32_t alias_sub = alias_mm2_cur_out;       // empty

                // alias_sig = sigmoid(alias_cur_lse - cb_lse_in)
                sigmoid_sub(alias_cur_lse, cb_lse_in, alias_sig, Sq_chunk_t);

                // alias_sub = cb_prev_out - alias_cur_out
                reconfig_data_format(cb_prev_out, alias_cur_out);
                sub_block(cb_prev_out, alias_cur_out, alias_sub, out_chunk_tiles);
                // alias_sub *= alias_sig
                reconfig_data_format(alias_sub, alias_sig);
                mul_block_bcast_cols_inplace<Sq_chunk_t, vDHt>(alias_sub, alias_sig);
                // cb_out = cb_prev_out - alias_sub
                reconfig_data_format(cb_prev_out, alias_sub);
                pack_reconfig_data_format(cb_out);
                sub_block(cb_prev_out, alias_sub, cb_out, out_chunk_tiles);
                cb_prev_out_obj.pop_front(out_chunk_tiles);
                CircularBuffer(alias_cur_out).pop_front(out_chunk_tiles);
                CircularBuffer(alias_sub).pop_front(out_chunk_tiles);

                // alias_sig = sigmoid(cb_lse_in - alias_cur_lse)
                // alias_cur_lse = log(alias_sig)
                // cb_lse_out = cb_lse_in - alias_cur_lse
                pack_reconfig_data_format(alias_sig);
                reconfig_data_format(cb_lse_in, alias_cur_lse);
                logsigmoid_sub(cb_lse_in, alias_cur_lse, alias_sig, Sq_chunk_t);
                sub_block(cb_lse_in, alias_sig, cb_lse_out, Sq_chunk_t);
                CircularBuffer(alias_sig).pop_front(Sq_chunk_t);
                CircularBuffer(alias_cur_lse).pop_front(Sq_chunk_t);
                cb_lse_in_obj.pop_front(Sq_chunk_t);
            } else {
                pack_reconfig_data_format(cb_out);
                copy_block(alias_mm2_prev_out, cb_out, out_chunk_tiles);

                pack_reconfig_data_format(cb_lse_out);
                copy_block(alias_prev_max, cb_lse_out, Sq_chunk_t);
            }
        } else {
#ifdef SDPA_RETURN_STATS_CB
            // Softmax statistics: final row max M (unscaled logits) and final row sum L, the values the
            // output is normalised with below. M tiles first, then L tiles; the value is in column 0.
            sdpa_emit_stats_tiles(alias_prev_max, Sq_chunk_t);
            sdpa_emit_stats_tiles(alias_prev_sum, Sq_chunk_t);
#endif
            /* cb_cur_sum = 1.0 / cb_cur_sum */
            recip_block_inplace(alias_prev_sum, Sq_chunk_t);

            /* cb_out_accumulate_im *= cb_cur_sum */
            pack_reconfig_data_format(cb_out);
#if defined(SDPA_FP32_ONLINE_STATE) || defined(SDPA_FP32_ROW_SUM)
            online_mul_add_fp32<Sq_chunk_t, vDHt, false, true, true>(alias_mm2_prev_out, alias_prev_sum, cb_out);
#else
            mul_block_bcast_cols<Sq_chunk_t, vDHt, false, false>(alias_mm2_prev_out, alias_prev_sum, cb_out);
#endif

            // free up cb_prev_max after K chunks
            CircularBuffer(alias_prev_max).pop_front(Sq_chunk_t);
        }

        // When q_per_core == 1, Q is identical across ring iterations so we keep it
        // fronted in the CB and only pop on the last iteration to avoid redundant DRAM re-reads.
        if (q_per_core > 1 || is_last_ring_iter) {
            cb_q_in_obj.pop_front(q_chunk_tiles);
        }

        // Under global Q scheduling the reader pushes one cb_attention_sink slot per Q iter,
        // so we must drain matching slots inside this loop. Pre-PR the push/pop pair was
        // 1:1 outside the loop; the new cadence is 1:1 per iter.
        if constexpr (use_attention_sink) {
            cb_attention_sink_obj.pop_front(Sq_chunk_t);
        }
    }

    if constexpr (sdpa_type == RING) {
        // Padded multicast slots: the reader pushes every K/V entry it receives so this core's CBs advance with
        // the injector's. Drain them with the same skips as a real Q chunk, before the phase-alignment dummy.
        // Compiled only when the factory can schedule padded slots, so configs without them keep their text size.
        if constexpr (padded_q_slots_enabled) {
            for (uint32_t slot = 0; slot < padded_q_slots; ++slot) {
                const uint32_t q_flat = padded_slot_flat_q<false>({}, iter_q_start, q_per_core, q_per_core + slot, 1);
                const uint32_t q_chunk = remap_q_index(q_flat, q_num_chunks, use_zigzag_balancing) % q_num_chunks;
                if (is_balanced && (q_chunk < q_num_chunks / 2)) {
                    continue;
                }
                for (uint32_t k_chunk = iter_k_chunk_start; k_chunk < iter_k_chunk_end; ++k_chunk) {
                    if (k_chunk < num_local_k_chunks && ring_kv_global_start_tile(k_chunk) >= logical_nt) {
                        continue;
                    }
                    KV_chunks_processed_in_iter++;
                    cb_k_in_obj.wait_front(k_chunk_tiles);
                    cb_v_in_obj.wait_front(v_chunk_tiles);
                    cb_k_in_obj.pop_front(k_chunk_tiles);
                    cb_v_in_obj.pop_front(v_chunk_tiles);
                }
            }
        }
        if (KV_chunks_processed_in_iter % 2 == 0) {
            cb_k_in_obj.wait_front(k_chunk_tiles);
            cb_v_in_obj.wait_front(v_chunk_tiles);
            cb_k_in_obj.pop_front(k_chunk_tiles);
            cb_v_in_obj.pop_front(v_chunk_tiles);
        }
    }
}

/******************************************************************************
 *                          SDPA WRAPPER FUNCTIONS                            *
 ******************************************************************************/

/**
 * Standard SDPA with optional causal masking, attention sink, and sliding window.
 */
template <
    uint32_t cb_qk_im,
    uint32_t cb_identity_scale_in,
    uint32_t cb_attention_sink,
    uint32_t Sq_chunk_t,
    uint32_t Sk_chunk_t,
    uint32_t DHt,
    uint32_t vDHt,
    bool use_attention_sink,
    bool is_causal,
    bool use_provided_mask,
    bool use_padded_mask,
    bool is_chunked,
    uint32_t scale_fp32,
    uint32_t sliding_window_size,
    bool lightweight_mask_enabled = false,
    bool use_windowed_narrowing = false,
    uint32_t cb_windowed_k_range = 0>
void sdpa_standard(
    const uint32_t Skt,
    const uint32_t qk_in0_block_w,
    const uint32_t qk_subblock_w,
    const uint32_t qk_subblock_h,
    const uint32_t qk_in0_num_subblocks,
    const uint32_t qk_in1_num_subblocks,
    const uint32_t out_in0_block_w,
    const uint32_t out_subblock_w,
    const uint32_t out_subblock_h,
    const uint32_t out_in0_num_subblocks,
    const uint32_t out_in1_num_subblocks,
    const uint32_t iter_q_start,
    const uint32_t iter_q_end,
    const uint32_t q_num_chunks,
    const uint32_t local_q_start,
    const uint32_t chunked_q_chunk_offset,
    const uint32_t k_num_chunks,
    const uint32_t q_chunk_tiles,
    const uint32_t k_chunk_tiles,
    const uint32_t v_chunk_tiles,
    const uint32_t qk_chunk_tiles,
    const uint32_t out_chunk_tiles,
    const uint32_t cb_q_in,
    const uint32_t cb_k_in,
    const uint32_t cb_v_in,
    const uint32_t cb_mask_in,
    const uint32_t cb_col_identity,
    const uint32_t cb_out_im_A,
    const uint32_t cb_out_im_B,
    const uint32_t cb_max_A,
    const uint32_t cb_max_B,
    const uint32_t cb_sum_A,
    const uint32_t cb_sum_B,
    const uint32_t cb_exp_max_diff,
    const uint32_t cb_out,
    const LightweightMaskContext& lw_mask = {},
    const bool use_zigzag_balancing = false) {
    sdpa_inner_loop<
        STANDARD,
        cb_qk_im,
        cb_identity_scale_in,
        cb_attention_sink,
        0,  // cb_scale_in (not used)
        Sq_chunk_t,
        Sk_chunk_t,
        0,  // NH (not used)
        DHt,
        vDHt,
        use_attention_sink,
        use_provided_mask,
        use_padded_mask,
        false,  // use_joint_mask (not used)
        is_chunked,
        scale_fp32,
        sliding_window_size,
        lightweight_mask_enabled,
        false,  // chunked_enabled (not used)
        0,      // chunked_q_local_padded_Nt (not used)
        0,      // chunked_chunk_size_t (not used)
        use_windowed_narrowing,
        cb_windowed_k_range>(
        Skt,
        qk_in0_block_w,
        qk_subblock_w,
        qk_subblock_h,
        qk_in0_num_subblocks,
        qk_in1_num_subblocks,
        out_in0_block_w,
        out_subblock_w,
        out_subblock_h,
        out_in0_num_subblocks,
        out_in1_num_subblocks,
        iter_q_start,
        iter_q_end,
        q_num_chunks,
        local_q_start,
        chunked_q_chunk_offset,
        0,             // iter_k_chunk_start
        k_num_chunks,  // iter_k_chunk_end
        q_chunk_tiles,
        k_chunk_tiles,
        v_chunk_tiles,
        qk_chunk_tiles,
        out_chunk_tiles,
        0,      // mask_chunk_0 (not used)
        0,      // mask_chunk_1 (not used)
        0,      // ring_iter (not used)
        0,      // ring_id (not used)
        0,      // num_local_k_chunks (not used)
        0,      // local_padded_Nt (not used)
        0,      // logical_nt (not used)
        false,  // ring_iter_needs_global_n_mask (not used)
        false,  // ring_iter_needs_joint_n_mask (not used)
        false,  // local_n_needs_masking (not used)
        0,      // global_n_mask_chunk_id (not used)
        0,      // local_n_mask_chunk_id (not used)
        0,      // joint_n_mask_chunk_id (not used)
        cb_q_in,
        cb_k_in,
        cb_v_in,
        cb_mask_in,
        cb_col_identity,
        cb_out_im_A,
        cb_out_im_B,
        cb_max_A,
        cb_max_B,
        cb_sum_A,
        cb_sum_B,
        cb_exp_max_diff,
        0,  // cb_lse_in (not used)
        0,  // cb_lse_out (not used)
        0,  // cb_prev_out (not used)
        cb_out,
        lw_mask,
        is_causal,
        false,  // is_balanced (not used)
        use_zigzag_balancing);
}

/**
 * Joint SDPA for multi-modal attention.
 */
template <
    uint32_t cb_qk_im,
    uint32_t cb_identity_scale_in,
    uint32_t Sq_chunk_t,
    uint32_t Sk_chunk_t,
    uint32_t DHt,
    bool use_joint_mask,
    uint32_t scale_fp32>
void sdpa_joint(
    const uint32_t Skt,
    const uint32_t qk_in0_block_w,
    const uint32_t qk_subblock_w,
    const uint32_t qk_subblock_h,
    const uint32_t qk_in0_num_subblocks,
    const uint32_t qk_in1_num_subblocks,
    const uint32_t out_in0_block_w,
    const uint32_t out_subblock_w,
    const uint32_t out_subblock_h,
    const uint32_t out_in0_num_subblocks,
    const uint32_t out_in1_num_subblocks,
    const uint32_t local_q_start,
    const uint32_t local_q_end,
    const uint32_t k_num_chunks,
    const uint32_t q_chunk_tiles,
    const uint32_t k_chunk_tiles,
    const uint32_t qk_chunk_tiles,
    const uint32_t out_chunk_tiles,
    const uint32_t mask_chunk_0,
    const uint32_t mask_chunk_1,
    const uint32_t cb_q_in,
    const uint32_t cb_k_in,
    const uint32_t cb_v_in,
    const uint32_t cb_mask_in,
    const uint32_t cb_col_identity,
    const uint32_t cb_out_im_A,
    const uint32_t cb_out_im_B,
    const uint32_t cb_max_A,
    const uint32_t cb_max_B,
    const uint32_t cb_sum_A,
    const uint32_t cb_sum_B,
    const uint32_t cb_exp_max_diff,
    const uint32_t cb_out) {
    sdpa_inner_loop<
        JOINT,
        cb_qk_im,
        cb_identity_scale_in,
        0,  // cb_attention_sink (not used)
        0,  // cb_scale_in (not used)
        Sq_chunk_t,
        Sk_chunk_t,
        0,  // NH (not used)
        DHt,
        DHt,    // vDHt = DHt
        false,  // use_attention_sink (not used)
        false,  // use_provided_mask (not used)
        false,  // use_padded_mask (not used)
        use_joint_mask,
        false,  // is_chunked (not used)
        scale_fp32,
        0>(  // sliding_window_size (not used)
        Skt,
        qk_in0_block_w,
        qk_subblock_w,
        qk_subblock_h,
        qk_in0_num_subblocks,
        qk_in1_num_subblocks,
        out_in0_block_w,
        out_subblock_w,
        out_subblock_h,
        out_in0_num_subblocks,
        out_in1_num_subblocks,
        local_q_start,  // iter_q_start
        local_q_end,    // iter_q_end
        0,              // q_num_chunks (not used)
        local_q_start,
        0,             // chunked_q_chunk_offset (not used)
        0,             // iter_k_chunk_start
        k_num_chunks,  // iter_k_chunk_end
        q_chunk_tiles,
        k_chunk_tiles,
        k_chunk_tiles,
        qk_chunk_tiles,
        out_chunk_tiles,
        mask_chunk_0,
        mask_chunk_1,
        0,      // ring_iter (not used)
        0,      // ring_id (not used)
        0,      // num_local_k_chunks (not used)
        0,      // local_padded_Nt (not used)
        0,      // logical_nt (not used)
        false,  // ring_iter_needs_global_n_mask (not used)
        false,  // ring_iter_needs_joint_n_mask (not used)
        false,  // local_n_needs_masking (not used)
        0,      // global_n_mask_chunk_id (not used)
        0,      // local_n_mask_chunk_id (not used)
        0,      // joint_n_mask_chunk_id (not used)
        cb_q_in,
        cb_k_in,
        cb_v_in,
        cb_mask_in,
        cb_col_identity,
        cb_out_im_A,
        cb_out_im_B,
        cb_max_A,
        cb_max_B,
        cb_sum_A,
        cb_sum_B,
        cb_exp_max_diff,
        0,  // cb_lse_in (not used)
        0,  // cb_lse_out (not used)
        0,  // cb_prev_out (not used)
        cb_out);
}

/**
 * Ring SDPA for distributed multi-device attention.
 */
template <
    uint32_t cb_qk_im,
    uint32_t cb_identity_scale_in,
    uint32_t cb_scale_in,
    uint32_t Sq_chunk_t,
    uint32_t Sk_chunk_t,
    uint32_t NH,
    uint32_t DHt,
    uint32_t vDHt,
    uint32_t scale_fp32,
    bool lightweight_mask_enabled = false,
    bool chunked_enabled = false,
    uint32_t chunked_q_local_padded_Nt = 0,
    uint32_t chunked_chunk_size_t = 0,
    bool padded_q_slots_enabled = true>
void sdpa_ring(
    const uint32_t qk_in0_block_w,
    const uint32_t qk_subblock_w,
    const uint32_t qk_subblock_h,
    const uint32_t qk_in0_num_subblocks,
    const uint32_t qk_in1_num_subblocks,
    const uint32_t out_in0_block_w,
    const uint32_t out_subblock_w,
    const uint32_t out_subblock_h,
    const uint32_t out_in0_num_subblocks,
    const uint32_t out_in1_num_subblocks,
    const uint32_t global_q_start,
    const uint32_t global_q_end,
    const uint32_t q_num_chunks,
    const uint32_t iter_k_chunk_start,
    const uint32_t iter_k_chunk_end,
    const uint32_t q_chunk_tiles,
    const uint32_t k_chunk_tiles,
    const uint32_t v_chunk_tiles,
    const uint32_t qk_chunk_tiles,
    const uint32_t out_chunk_tiles,
    const uint32_t ring_iter,
    const uint32_t ring_id,
    const uint32_t num_local_k_chunks,
    const uint32_t local_padded_Nt,
    const uint32_t logical_nt,
    const bool ring_iter_needs_global_n_mask,
    const bool ring_iter_needs_joint_n_mask,
    const bool local_n_needs_masking,
    const uint32_t global_n_mask_chunk_id,
    const uint32_t local_n_mask_chunk_id,
    const uint32_t joint_n_mask_chunk_id,
    const uint32_t cb_q_in,
    const uint32_t cb_k_in,
    const uint32_t cb_v_in,
    const uint32_t cb_mask_in,
    const uint32_t cb_col_identity,
    const uint32_t cb_out_im_A,
    const uint32_t cb_out_im_B,
    const uint32_t cb_max_A,
    const uint32_t cb_max_B,
    const uint32_t cb_sum_A,
    const uint32_t cb_sum_B,
    const uint32_t cb_exp_max_diff,
    const uint32_t cb_lse_in,
    const uint32_t cb_lse_out,
    const uint32_t cb_prev_out,
    const uint32_t cb_out,
    const LightweightMaskContext& lw_mask,
    const bool is_causal_ring_iter,
    const bool skip_first_half_q,
    const bool is_last_ring_iter,
    const bool use_zigzag_balancing = false,
    const ChunkedContext& chunked = {},
    const uint32_t padded_q_slots = 0) {
    sdpa_inner_loop<
        RING,
        cb_qk_im,
        cb_identity_scale_in,
        0,  // cb_attention_sink (not used)
        cb_scale_in,
        Sq_chunk_t,
        Sk_chunk_t,
        NH,
        DHt,
        vDHt,
        false,  // use_attention_sink (not used)
        false,  // use_provided_mask (not used)
        false,  // use_padded_mask (not used)
        false,  // use_joint_mask (not used)
        false,  // is_chunked (not used)
        scale_fp32,
        0,  // sliding_window_size (not used)
        lightweight_mask_enabled,
        chunked_enabled,
        chunked_q_local_padded_Nt,
        chunked_chunk_size_t,
        false,  // use_windowed_narrowing (not used)
        0,      // cb_windowed_k_range (not used)
        padded_q_slots_enabled>(
        0,  // Skt (not used)
        qk_in0_block_w,
        qk_subblock_w,
        qk_subblock_h,
        qk_in0_num_subblocks,
        qk_in1_num_subblocks,
        out_in0_block_w,
        out_subblock_w,
        out_subblock_h,
        out_in0_num_subblocks,
        out_in1_num_subblocks,
        global_q_start,  // iter_q_start
        global_q_end,    // iter_q_end
        q_num_chunks,    // q_num_chunks (total per-head chunks: local + joint)
        0,               // local_q_start (not used)
        0,               // chunked_q_chunk_offset (not used)
        0,
        iter_k_chunk_end,
        q_chunk_tiles,
        k_chunk_tiles,
        v_chunk_tiles,
        qk_chunk_tiles,
        out_chunk_tiles,
        0,  // mask_chunk_0 (not used)
        0,  // mask_chunk_1 (not used)
        ring_iter,
        ring_id,
        num_local_k_chunks,
        local_padded_Nt,
        logical_nt,
        ring_iter_needs_global_n_mask,
        ring_iter_needs_joint_n_mask,
        local_n_needs_masking,
        global_n_mask_chunk_id,
        local_n_mask_chunk_id,
        joint_n_mask_chunk_id,
        cb_q_in,
        cb_k_in,
        cb_v_in,
        cb_mask_in,
        cb_col_identity,
        cb_out_im_A,
        cb_out_im_B,
        cb_max_A,
        cb_max_B,
        cb_sum_A,
        cb_sum_B,
        cb_exp_max_diff,
        cb_lse_in,
        cb_lse_out,
        cb_prev_out,
        cb_out,
        lw_mask,
        is_causal_ring_iter,
        skip_first_half_q,
        use_zigzag_balancing,
        is_last_ring_iter,
        chunked,
        padded_q_slots);
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "fixed_row_sum.hpp"
#include "face_split.hpp"
#include "tp_partial.hpp"
#include "attention_split.hpp"

#ifdef MAMBA
#include "mamba_compute.hpp"
#elif defined(ATTENTION)
#include "attention_compute.hpp"
#endif

inline void emit() {
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(6, 1);
    pack_tile(0, 6);
    cb_push_back(6, 1);
    tile_regs_release();
}

inline void emit_partial() {
#if defined(TP_FP32) && defined(TP_REDUCE)
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(partial_cb, 1);
    pack_reconfig_data_format(partial_cb);
    pack_tile(0, partial_cb);
    cb_push_back(partial_cb, 1);
    tile_regs_release();
#else
    emit();
#endif
}

// Restrict independent SFPU operations to the active face rows. Each
// two iterations cover four rows of both column parities on one face.
#ifdef ACTIVE_MATH
constexpr int active_iterations = 2 * ((BATCH_SIZE + 3) / 4);
constexpr auto active_rows = VectorMode::R;
#else
constexpr int active_iterations = 8;
constexpr auto active_rows = VectorMode::RC;
#endif

#if defined(MAMBA_WIDE) || defined(WIDE_PROJECTION) || defined(SPLIT_QKV)
#define ROUTER_LO 1
#endif
#if defined(ROUTER_LO) && defined(TRISC_MATH)
namespace ckernel::sfpu {
template <int bands>
inline void split_router_input() {
#ifdef DECODE_PAIR_UP
    split_face_row<bands, 6>();
#elif defined(FACE_SPLIT_BITS)
    split_face_row<bands>();
#else
#pragma GCC unroll 2
    for (int i = 0; i < bands; ++i) {
        const sfpi::vFloat x = sfpi::dst_reg[0];
        const sfpi::vFloat h = sfpi::convert<sfpi::vFloat16b>(x, sfpi::RoundMode::Nearest);
        sfpi::dst_reg[0] = h;
        sfpi::dst_reg[32] = x - h;
        sfpi::dst_reg++;
    }
#endif
}
}  // namespace ckernel::sfpu
#endif

inline void row_mul(uint32_t lhs, uint32_t rhs, uint32_t out) {
    mul_binary_tile<true, active_iterations>(lhs, rhs, out, active_rows);
}

inline void row_add(uint32_t lhs, uint32_t rhs, uint32_t out) {
    add_binary_tile<ckernel::DstRoundingMode::Default, true, active_iterations>(lhs, rhs, out, active_rows);
}

#ifdef NORM_GROUP
// The row sum lives at column zero. A partial visit to face zero
// covers this column in all live rows, through the last even vector.
constexpr int norm_columns = active_iterations - 1;
#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <int n, int bands, bool squares>
inline void cascade_norm_terms() {
#pragma GCC unroll 4
    for (uint32_t i = 0; i < bands; ++i) {
        sfpi::vFloat sum = sfpi::dst_reg[0];
#pragma GCC unroll 3
        for (uint32_t j = 1; j <= n; ++j) {
            const sfpi::vFloat x = sfpi::dst_reg[32 * j];
            if constexpr (squares) {
                // The absolute value is exact and prevents the compiler
                // from contracting these two FP32 rounding points.
                const sfpi::vFloat term = sfpi::abs(x * x);
                sum += term;
            } else {
                sum += x;
            }
        }
        sfpi::dst_reg[0] = sum;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

template <uint32_t cb, uint32_t n, bool squares>
inline void norm_terms(uint32_t first) {
    for (uint32_t j = 1; j <= n; ++j) {
        copy_tile(cb, first + j - 1, j);
    }
    constexpr int bands = squares ? active_iterations : norm_columns;
    constexpr auto visit = squares ? VectorMode::R : VectorMode::None;
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, cascade_norm_terms, (n, bands, squares), 0, visit));
}
#endif

#ifdef PACK_RMS
constexpr int rms_stride = 2 * ((BATCH_SIZE + 3) / 4);
#ifdef TRISC_MATH
namespace ckernel::sfpu {
// Keep only column zero from each four-row stripe. A 256-byte
// stripe spans two SFPU vectors, with column zero in the first.
// Sums stay left-to-right in producer order across tile boundaries.
template <int stride>
inline void cascade_decode_stripes() {
#pragma GCC unroll 4
    for (int i = 0; i < stride; i += 2) {
        sfpi::vFloat sum = sfpi::dst_reg[i];
#pragma GCC unroll 11
        for (int k = 1; k < 12; ++k) {
            sum += sfpi::dst_reg[stride * k + i];
        }
        sfpi::dst_reg[i] = sum;
    }
}
}  // namespace ckernel::sfpu
#endif
#endif

#if defined(EXPERT_FACES) && defined(TRISC_MATH)
namespace ckernel::sfpu {
#include "norm_stripes.hpp"
}  // namespace ckernel::sfpu
#endif

inline void normalize(uint32_t core) {
#ifdef BATCH_ROUTER
    if (core < 48) {
#elif defined(PIPELINE_ROUTER)
    if (core >= 84 && core < 96) {
#else
    if (core < 12) {
#endif
        cb_wait_front(0, 7);
        tile_regs_acquire();
#ifdef FP32_INPUT
        reconfig_data_format_srca(0);
#endif
        copy_init(0);
#if NORM_GROUP >= 3
        copy_tile(0, 0, 0);
        mul_binary_tile_init();
        row_mul(0, 0, 0);
        norm_terms<0, 3, true>(1);
        norm_terms<0, 3, true>(4);
#else
        for (uint32_t i = 0; i < 7; i++) {
            uint32_t dest = i != 0;
            copy_tile(0, i, dest);
            mul_binary_tile_init();
            row_mul(dest, dest, dest);
            if (i != 0) {
                add_binary_tile_init();
                row_add(0, 1, 0);
            }
        }
#endif
#ifdef PROJECTION_ONLY
        fixed_row_sum<32>();
#else
        fixed_row_sum<BATCH_SIZE>();
#endif
        // A BF16 reciprocal amplified the QK error in attention layer 19.
        // Keep the partial sums and scale in FP32 until gamma is applied.
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(33, 1);
        pack_reconfig_data_format(33);
        pack_tile(0, 33);
        cb_push_back(33, 1);
        tile_regs_release();
        cb_pop_front(0, 7);
    }
#ifdef BATCH_ROUTER
    if (core >= 48 && core < 52) {
        cb_wait_front(7, 12);
#else
    if (core < 84) {
        cb_wait_front(7, 12);
        cb_wait_front(49, 1);
        cb_wait_front(1, 1);
#endif
        tile_regs_acquire();
        reconfig_data_format_srca(7);
        copy_init(7);
        copy_tile(7, 0, 0);
#ifdef EXPERT_FACES
        // CB7 still wraps after all twelve slots. The long expert
        // sequence reuses this region for retired activation packets.
        MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, cascade_prompt_stripes, (12), 0, VectorMode::None));
#elif defined(PACK_RMS)
        constexpr int tiles = (12 * rms_stride + 31) / 32;
        static_assert(tiles >= 1 && tiles <= 3);
        for (int i = 1; i < tiles; ++i) {
            copy_tile(7, i, i);
        }
        MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, cascade_decode_stripes, (rms_stride), 0, VectorMode::None));
#elif NORM_GROUP >= 2
        norm_terms<7, 3, false>(1);
        norm_terms<7, 3, false>(4);
        norm_terms<7, 3, false>(7);
        norm_terms<7, 2, false>(10);
#else
        add_binary_tile_init();
        for (uint32_t i = 1; i < 12; i++) {
            copy_tile(7, i, 1);
#ifdef NORM_GROUP
            add_binary_tile<ckernel::DstRoundingMode::Default, true, norm_columns>(0, 1, 0, VectorMode::None);
#else
            row_add(0, 1, 0);
#endif
        }
#endif
        binop_with_scalar_tile_init();
#ifdef NORM_GROUP
        mul_unary_tile<true, norm_columns>(0, 0x39c30c31, VectorMode::None);
        add_unary_tile<true, norm_columns>(0, 0x3727c5ac, VectorMode::None);
        rsqrt_tile_init();
        rsqrt_tile<RsqrtMode::Default, true, norm_columns>(0, VectorMode::None);
#else
        mul_unary_tile(0, 0x39c30c31, VectorMode::C);
        add_unary_tile(0, 0x3727c5ac, VectorMode::C);
        rsqrt_tile_init();
        rsqrt_tile(0, VectorMode::C);
#endif
#ifdef BATCH_ROUTER
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(8, 1);
        pack_reconfig_data_format(8);
        pack_tile(0, 8);
        cb_push_back(8, 1);
        tile_regs_release();
        cb_pop_front(7, 12);
    }
    if (core < 84) {
        cb_wait_front(57, 4);
        cb_wait_front(49, 4);
        cb_wait_front(1, 1);
        for (uint32_t i = 0; i < 4; i++) {
            tile_regs_acquire();
            reconfig_data_format_srca(57);
            copy_init(57);
            copy_tile(57, i, 0);
#endif
            // Reuse the inverse RMS in DST, preserving the same summation order.
            reconfig_data_format_srca(49);
            copy_init(49);
#ifdef BATCH_ROUTER
            copy_tile(49, i, 1);
#else
        copy_tile(49, 0, 1);
#endif
#ifdef FP32_INPUT
            reconfig_data_format_srca(1);
            copy_init(1);
#endif
            copy_tile(1, 0, 2);
            sfpu_bcast_col_init();
            sfpu_mul_bcast_col(1, 0, active_rows);
            mul_binary_tile_init();
            row_mul(1, 2, 0);
#ifdef ROUTER_LO
            MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, split_router_input, (active_iterations), 0, active_rows));
#endif
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(50, 1);
            pack_reconfig_data_format(50);
            pack_tile(0, 50);
#ifdef ROUTER_LO
            cb_reserve_back(61, 1);
            pack_tile(1, 61);
            cb_push_back(61, 1);
#endif
            cb_push_back(50, 1);
            tile_regs_release();
#ifdef BATCH_ROUTER
        }
        cb_pop_front(57, 4);
        cb_pop_front(49, 4);
#else
        cb_pop_front(7, 12);
        cb_pop_front(49, 1);
        cb_pop_front(1, 1);
#endif
    }
}

template <uint32_t weight_cb = 3, bool paired = false>
inline void project(uint32_t input, uint32_t kt) {
#if defined(MAMBA_WIDE) || defined(WIDE_PROJECTION) || defined(SPLIT_QKV) || defined(WIDE_POST)
    const uint32_t low = input == 2 ? 60 : input;
#if defined(SPLIT_QKV) && !defined(SPLIT_GQA_POST)
    const bool split_input = input == 2;
#else
    constexpr bool split_input = true;
#endif
    const uint32_t offset = input == 2 || !split_input ? 0 : kt;
#if WIDE_GATHER == 2 || WIDE_GATHER == 3
    constexpr uint32_t wave = WIDE_GATHER == 2 ? 12 : 28;
    if (input != 2) {
        cb_wait_front(input, kt + offset);
    }
#else
    if (input == 2) {
        cb_wait_front(60, kt);
    }
    cb_wait_front(input, kt + offset);
#endif
#else
    cb_wait_front(input, kt);
#endif
    reconfig_data_format<SrcOrder::Reverse>(input, weight_cb);
    pack_reconfig_data_format(6);
    matmul_init(input, weight_cb);
    tile_regs_acquire();
    // The physical weight FIFO always advances by four tiles. Paired
    // prompt weights interleave two successive planes at each logical K.
    constexpr uint32_t planes = paired ? 2 : 1;
    constexpr uint32_t advance = 4 / planes;
    for (uint32_t k = 0; k < kt; k += advance) {
#ifdef DUAL_INPUT_K
        const uint32_t weights = k * planes >= 84 * planes - DUAL_INPUT_K ? 53 : 3;
#else
        constexpr uint32_t weights = weight_cb;
#endif
#if WIDE_GATHER == 2 || WIDE_GATHER == 3
        if (input == 2 && k % wave == 0) {
            cb_wait_front(60, k + wave);
            cb_wait_front(input, k + wave);
        }
#endif
        cb_wait_front(weights, 4);
        for (uint32_t j = 0; j < advance; j++) {
            matmul_tiles(input, weights, k + j, j * planes, 0);
            if constexpr (paired) {
                matmul_tiles(input, weights, k + j, j * planes + 1, 0);
            }
#if defined(MAMBA_WIDE) || defined(WIDE_PROJECTION) || defined(SPLIT_QKV) || defined(WIDE_POST)
            if (split_input) {
                matmul_tiles(low, weights, k + j + offset, j * planes, 0);
                if constexpr (paired) {
                    matmul_tiles(low, weights, k + j + offset, j * planes + 1, 0);
                }
            }
#endif
        }
        cb_pop_front(weights, 4);
    }
#ifdef LOGIT_CENTER
    // The packed BF16 ULP is coarse near the usual peak. Move the
    // interesting scores toward zero while they are still in FP32.
    static_assert(LOGIT_CENTER == 20 || LOGIT_CENTER == 24);
    binop_with_scalar_tile_init();
    sub_unary_tile<true, active_iterations>(0, LOGIT_CENTER == 20 ? 0x41a00000u : 0x41c00000u, active_rows);
#endif
#ifdef MAMBA_WIDE
    if (input == 2) {
        cascade_ssm::output(8);
        cb_pop_front(60, kt);
        cb_pop_front(input, kt);
        return;
    }
    cb_pop_front(input, kt);
#elif defined(SPLIT_QKV)
    if (input == 2) {
        cb_pop_front(60, kt);
#ifdef SPLIT_QUERY
        if (get_arg_val<uint32_t>(0) < cascade_query::low_columns) {
            emit_query<1>();
            cb_pop_front(input, kt);
            return;
        }
#endif
    } else if (split_input) {
        cb_pop_front(input, kt);
    }
#elif defined(WIDE_PROJECTION)
    cb_pop_front(60, kt);
#elif defined(WIDE_POST)
    cb_pop_front(input, kt);
#endif
#if defined(TP_FP32) && defined(TP_REDUCE)
    if (input == 5) {
        emit_partial();
    } else {
        emit();
    }
#else
    emit();
#endif
#ifndef LM_HEAD
    cb_pop_front(input, kt);
#endif
}

#ifdef MOE
#include "moe_compute.hpp"
#endif

#if defined(TP_REDUCE) || defined(EXPERT_TP)
#include "collective_compute.hpp"
#endif
#ifdef GROUP_PROMPT
#include "moe_prompt_compute.hpp"
#endif
void kernel_main() {
    const uint32_t core = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(0, 1, 6);
#ifdef GROUP_PROMPT
    prompt_compute(core);
    return;
#endif
#ifdef POST_ONLY
    if (core < 84) {
        project(5, 32);
    }
#else
#ifndef FOLDED_INPUT
    normalize(core);
#endif
#ifdef MOE
    expert_math(core);
#else
#ifndef FOLDED_INPUT
#ifdef LM_HEAD
    const auto workers = get_arg_val<uint32_t>(16);
#else
    constexpr uint32_t workers = 100;
#endif
    for (uint32_t col = core; core < workers && col < WIDTH; col += workers) {
#ifdef MIXED_HEAD
        if (col < 64) {
            project<56>(2, 84);
            continue;
        }
#endif
#ifdef DECODE_PAIR_UP
        project<3, true>(2, 84);
#else
        project(2, 84);
#endif
    }
#endif
#if !defined(PROJECTION_ONLY) && !defined(LM_HEAD)
    mixer(core);
    if (core < 84) {
#ifdef DECODE_PAIR_DOWN
        project<3, true>(5, 32);
#else
        project(5, 32);
#endif
    }
#endif
#endif
#endif
#ifdef TP_REDUCE
    collective_sum(core);
#endif
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Adapted from ../kernels/wide_compute.cpp. Retain the mix and RMSNorm for each row.
#pragma once
#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reduce.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/debug/kernel_profiler.hpp"

// SFPU ops on the scalar statistic in element (0, 0) of DST: first rows of faces 0 / 1 only (as the gate|up stream's
// row ops), not the whole tile.
constexpr uint32_t kScalarIters = 1;
template <int OP>
ALWI void scalar_op(uint32_t idst, uint32_t s) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_binop_with_scalar,
        (APPROX, OP, kScalarIters, DST_ACCUM_MODE),
        idst,
        VectorMode::R,
        s));
}
ALWI void rsqrt_scalar(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_rsqrt,
        (APPROX, kScalarIters, DST_ACCUM_MODE, false),
        idst,
        VectorMode::R));
}

#if defined(NEMO_FUSED_MIX) && defined(TRISC_MATH)
inline void shortcut_face(uint32_t a, uint32_t b, uint32_t c) {
    // Full fp32 destination, three residuals plus gamma. Keep the
    // square in tile zero and the normalized numerator in tile one.
    const auto x = sfpi::vFloat(__builtin_bit_cast(float, a));
    const auto y = sfpi::vFloat(__builtin_bit_cast(float, b));
    const auto z = sfpi::vFloat(__builtin_bit_cast(float, c));
#pragma GCC unroll 2
    for (uint32_t i = 0; i < 8; ++i) {
        auto l = sfpi::vFloat(sfpi::dst_reg[0]) * x;
        auto m = sfpi::vFloat(sfpi::dst_reg[32]) * y;
        auto r = sfpi::vFloat(sfpi::dst_reg[64]) * z;
#if NEMO_FUSED_MIX >= 2
        // The standard path rounds three products independently.
        // Each copy takes both its sign and magnitude from one product.
        l = sfpi::copysgn(l, l);
        m = sfpi::copysgn(m, m);
        r = sfpi::copysgn(r, r);
#endif
        auto v = (l + m) + r;
        sfpi::dst_reg[32] = v * sfpi::vFloat(sfpi::dst_reg[96]);
        sfpi::dst_reg[0] = v * v;
        sfpi::dst_reg++;
    }
}
#endif

#ifdef NEMO_GATE_FRACTION
#if !defined(EXACT_MIX) || !defined(NEMO_GATE_CORRECTION)
#error Rebalanced gate requires the full precision shortcut
#endif
#ifdef TRISC_MATH
inline void split_gate_face() {
    // Keep tile 0 unchanged for the latent projection. Reduce the
    // primary significand to leave room for product alignment on the
    // matrix unit. Tile 2 recovers the remainder from the original FP32.
    constexpr uint32_t shift = 23 - NEMO_GATE_FRACTION;
    static_assert(shift >= 16 && shift <= 21);
#pragma GCC unroll 2
    for (uint32_t i = 0; i < 8; ++i) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vUInt bits = sfpi::as<sfpi::vUInt>(x);
#if NEMO_GATE_FRACTION == 7
        sfpi::vUInt odd = (bits >> shift) & 1;
        bits = bits + ((1U << (shift - 1)) - 1) + odd;
#else
        bits = bits + (1U << (shift - 1));
#endif
        sfpi::vFloat hi = sfpi::as<sfpi::vFloat>(bits & (0xffffffffU << shift));
        sfpi::dst_reg[32] = hi;
        sfpi::dst_reg[64] = x - hi;
        sfpi::dst_reg++;
    }
}
#endif
#endif

#ifdef NEMO_REGISTER_RMS
#ifndef EXACT_MIX
#error "Register RMS requires precise residual squares"
#endif
#if NEMO_REGISTER_RMS == 2
#include "row_mix.hpp"
#endif
#endif

// Prompt helpers call once per row, keeping gamma and the scalar for
// later rows. A router read can use a second set of residual scalars.
template <uint32_t batch, bool retain, uint32_t base = 0, bool reuse = false, uint32_t offset = 0>
ALWI void normalize_residual() {
    constexpr uint32_t cb_res = offset + 3, cb_gamma = offset + 5, cb_scaler = offset + 6;
    constexpr uint32_t cb_res_out = offset + 7, cb_sq = offset + 8, cb_rs = offset + 9, cb_x = offset + 10,
                       cb_y = offset + 11;
    constexpr uint32_t tiles = 3;
    constexpr uint32_t inv_n = 0x39aaaaab, eps = 0x3727c5ac;
    cb_wait_front(cb_gamma, tiles);
    cb_wait_front(cb_scaler, 1);
    for (uint32_t r = 0; r < batch; ++r) {
        compute_kernel_hw_startup(cb_res, cb_res, cb_res_out);
        cb_wait_front(cb_res, 9);
#ifdef NEMO_REGISTER_RMS
        static_assert(reuse && !retain && batch == 1 && offset == 0);
#endif
#if NEMO_REGISTER_RMS == 2
        cb_reserve_back(cb_y, 3);
        tile_regs_acquire();
        copy_init(cb_res);
        row_part<0, base>();
        row_part<1, base>();
        row_part<2, base>();
#else
        cb_reserve_back(cb_res_out, 3);
#ifdef EXACT_MIX
        cb_reserve_back(cb_y, 3);
#endif
        for (uint32_t t = 0; t < tiles; ++t) {
            tile_regs_acquire();
#ifdef NEMO_FP32_IN
            reconfig_data_format_srca(cb_res);
#endif
            copy_init(cb_res);
            for (uint32_t j = 0; j < 3; ++j) {
                copy_tile(cb_res, j * tiles + t, j);
            }
#ifdef NEMO_FUSED_MIX
            if constexpr (
                NEMO_FUSED_MIX <= 2 || (NEMO_FUSED_MIX == 3 && base == 10) || (NEMO_FUSED_MIX == 4 && base == 0)) {
                static_assert(reuse && tiles == 3);
#ifdef NEMO_FP32_IN
                reconfig_data_format_srca(cb_gamma);
                copy_init(cb_gamma);
#endif
                copy_tile(cb_gamma, t, 3);
                binop_with_scalar_tile_init();
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    shortcut_face,
                    0,
                    VectorMode::RC,
                    get_arg_val<uint32_t>(base),
                    get_arg_val<uint32_t>(base + 1),
                    get_arg_val<uint32_t>(base + 2))));
            } else
#endif
            {
                binop_with_scalar_tile_init();
                for (uint32_t j = 0; j < 3; ++j) {
                    mul_unary_tile(j, get_arg_val<uint32_t>(base + j));
                }
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
                add_binary_tile(0, 2, 0);
#ifdef EXACT_MIX
                // Preserve the three-way sum through both products. Repacking it
                // to BF16 before gamma shifted near-tied top-ten decisions.
#ifdef NEMO_FP32_IN
                reconfig_data_format_srca(cb_gamma);
#endif
                copy_init(cb_gamma);
                copy_tile(cb_gamma, t, 1);
                mul_binary_tile_init();
                mul_binary_tile(0, 1, 1);
                mul_binary_tile(0, 0, 0);
#endif
            }
            tile_regs_commit();
            tile_regs_wait();
#ifdef EXACT_MIX
            pack_tile(1, cb_y);
#endif
            pack_tile(0, cb_res_out);
            tile_regs_release();
        }
        cb_push_back(cb_res_out, 3);
        // 2. y = residual' * gamma (FPU, FP32, packed to cb_y) and the per-position sum over the tiles of residual'^2
        //    (FPU squares of the BF16-rounded residual, summed in DST by the SFPU, packed to cb_sq).
        cb_wait_front(cb_res_out, tiles);
        {
            DeviceZoneScopedN("BND_C2_SQ");
#ifdef EXACT_MIX
            cb_push_back(cb_y, tiles);
            compute_kernel_hw_startup(cb_res_out, cb_res_out, cb_sq);
            tile_regs_acquire();
            copy_init(cb_res_out);
            for (uint32_t t = 0; t < tiles; ++t) {
                copy_tile(cb_res_out, t, t);
            }
#else
            tile_regs_acquire();
#ifdef NEMO_FP32_IN
            reconfig_data_format(cb_res_out, cb_gamma);
#endif
            mul_init(cb_res_out, cb_gamma);
            for (uint32_t t = 0; t < tiles; ++t) {
                mul_tiles(cb_res_out, cb_gamma, t, t, t);
            }
            tile_regs_commit();
            cb_reserve_back(cb_y, tiles);
            tile_regs_wait();
            pack_reconfig_data_format(cb_y);
            for (uint32_t t = 0; t < tiles; ++t) {
                pack_tile(t, cb_y);
            }
            tile_regs_release();
            cb_push_back(cb_y, tiles);

            tile_regs_acquire();
            mul_init(cb_res_out, cb_res_out);
            for (uint32_t t = 0; t < tiles; ++t) {
                mul_tiles(cb_res_out, cb_res_out, t, t, t);
            }
#endif
            add_binary_tile_init();
            for (uint32_t t = 1; t < tiles; ++t) {
                add_binary_tile(0, t, 0);
            }
#ifndef NEMO_REGISTER_RMS
            tile_regs_commit();
            cb_reserve_back(cb_sq, 1);
            tile_regs_wait();
            pack_tile(0, cb_sq);
            tile_regs_release();
            cb_push_back(cb_sq, 1);
#endif
        }
#endif

        // 3. rs = rsqrt(sum / hidden + eps). Register variants retain
        // the completed FP32 sum tile through the two SFPU reductions.
#ifndef NEMO_REGISTER_RMS
        cb_wait_front(cb_sq, 1);
#endif
        {
            DeviceZoneScopedN("BND_C3_RS");
#ifndef NEMO_REGISTER_RMS
            compute_kernel_hw_startup(cb_sq, cb_scaler, cb_rs);
            tile_regs_acquire();
#ifdef EXACT_MIX
            // The scalar FPU reduction narrows its source. Preserve the
            // statistic in DST through both dimensions of the sum.
            copy_init(cb_sq);
            copy_tile(cb_sq, 0, 0);
#endif
#endif
#ifdef EXACT_MIX
            sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
            sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_COL>(0);
            sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0);
#else
            reduce_init<PoolType::SUM, ReduceDim::REDUCE_SCALAR>(cb_sq, cb_scaler, cb_rs);
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_SCALAR>(cb_sq, cb_scaler, 0, 0, 0);
            reduce_uninit(cb_sq);
#endif
            binop_with_scalar_tile_init();
            scalar_op<MUL_UNARY>(0, inv_n);
            scalar_op<ADD_UNARY>(0, eps);
            rsqrt_tile_init();
            rsqrt_scalar(0);
            tile_regs_commit();
            cb_reserve_back(cb_rs, 1);
            tile_regs_wait();
#if NEMO_REGISTER_RMS == 2
            for (uint32_t t = 0; t < tiles; ++t) {
                pack_tile(1 + t, cb_y);
            }
#endif
            pack_tile(0, cb_rs);
            tile_regs_release();
            cb_push_back(cb_rs, 1);
#if NEMO_REGISTER_RMS == 2
            cb_push_back(cb_y, 3);
#endif
        }
#ifndef NEMO_REGISTER_RMS
        cb_pop_front(cb_sq, 1);
#endif

        // 4. x = y * rs (FPU scalar broadcast).
        cb_wait_front(cb_rs, 1);
        cb_wait_front(cb_y, tiles);
#if defined(NEMO_GATE_FRACTION) || defined(NEMO_RMS_SCALE)
        // The scalar broadcast path truncates the reciprocal to ten
        // fraction bits. Preserve the packed FP32 word through MATH.
        uint32_t scale = 0;
        UNPACK(({
            const auto ptr = get_local_cb_interface(cb_rs).fifo_rd_ptr << 4;
            scale = *reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ptr);
            ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, scale);
        }));
        MATH(scale = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId));
#endif
#ifdef NEMO_GATE_FRACTION
        cb_reserve_back(cb_x, 3 * tiles);
        compute_kernel_hw_startup(cb_y, cb_rs, cb_x);
        for (uint32_t t = 0; t < tiles; ++t) {
            tile_regs_acquire();
            copy_init(cb_y);
            copy_tile(cb_y, t, 0);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, scale);
            MATH((_llk_math_eltwise_unary_sfpu_params_(split_gate_face, 0, VectorMode::RC)));
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_x);
            pack_tile<true>(0, cb_x, t);
            pack_tile<true>(1, cb_x, tiles + t);
            pack_tile<true>(2, cb_x, 2 * tiles + t);
            tile_regs_release();
        }
        cb_push_back(cb_x, 3 * tiles);
#else
#ifdef NEMO_GATE_CORRECTION
        constexpr uint32_t high = offset + 12, value = offset + 13;
        cb_reserve_back(high, tiles);
        cb_reserve_back(value, tiles);
        cb_reserve_back(cb_x, 2 * tiles);
#else
        cb_reserve_back(cb_x, tiles);
#endif
        {
            DeviceZoneScopedN("BND_C4_X");
            compute_kernel_hw_startup(cb_y, cb_rs, cb_x);
            tile_regs_acquire();
#ifdef NEMO_RMS_SCALE
            copy_init(cb_y);
            for (uint32_t t = 0; t < tiles; ++t) {
                copy_tile(cb_y, t, t);
            }
            binop_with_scalar_tile_init();
            for (uint32_t t = 0; t < tiles; ++t) {
                mul_unary_tile(t, scale);
            }
#elif defined(EXACT_MIX)
            // Broadcast through the source registers. The reciprocal
            // retains its exponent and ten leading fraction bits.
            unary_bcast_init<BroadcastType::SCALAR>(cb_rs);
            unary_bcast<BroadcastType::SCALAR>(cb_rs, 0, 3);
            copy_init(cb_y);
            for (uint32_t t = 0; t < tiles; ++t) {
                copy_tile(cb_y, t, t);
            }
            mul_binary_tile_init();
            for (uint32_t t = 0; t < tiles; ++t) {
                mul_binary_tile(t, 3, t);
            }
#else
            mul_bcast_scalar_init(cb_y, cb_rs);
            for (uint32_t t = 0; t < tiles; ++t) {
                mul_tiles_bcast_scalar(cb_y, cb_rs, t, 0, t);
            }
#endif
            tile_regs_commit();
            tile_regs_wait();
#ifdef NEMO_GATE_CORRECTION
            pack_reconfig_data_format(value);
            for (uint32_t t = 0; t < tiles; ++t) {
                pack_tile(t, value);
            }
            pack_reconfig_data_format(high);
            for (uint32_t t = 0; t < tiles; ++t) {
                pack_tile(t, high);
            }
#endif
            pack_reconfig_data_format(cb_x);
#if defined(NEMO_GDP_INPUT) && defined(TRISC_PACK)
            // The subsequent FP32 unpack feeds ten fraction bits to the FPU.
            // Round them here. The next pack reconfiguration restores full width.
            ckernel::cfg_reg_rmw_tensix<PCK_DEST_RD_CTRL_Round_10b_mant_RMW>(1);
#endif
            for (uint32_t t = 0; t < tiles; ++t) {
                pack_tile(t, cb_x);
            }
            tile_regs_release();
        }
#ifdef NEMO_GATE_CORRECTION
        cb_push_back(high, tiles);
        cb_push_back(value, tiles);
        cb_wait_front(high, tiles);
        cb_wait_front(value, tiles);
        // x_hi is already packed in the first three CB10 pages. Recover
        // x-x_hi with SFPU subtraction and append its rounded residual.
        compute_kernel_hw_startup(value, high, cb_x);
        for (uint32_t t = 0; t < tiles; ++t) {
            tile_regs_acquire();
            reconfig_data_format_srca(value);
            copy_init(value);
            copy_tile(value, t, 0);
            reconfig_data_format_srca(high);
            copy_init(high);
            copy_tile(high, t, 1);
            sub_binary_tile_init();
            sub_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_x);
            tile_regs_release();
        }
        cb_push_back(cb_x, 2 * tiles);
        cb_pop_front(high, tiles);
        cb_pop_front(value, tiles);
#else
        cb_push_back(cb_x, tiles);
#endif
#endif
        cb_pop_front(cb_y, tiles);
        cb_pop_front(cb_rs, 1);

#if NEMO_REGISTER_RMS != 2
        cb_pop_front(cb_res_out, tiles);
#endif
        if constexpr (!retain) {
            cb_pop_front(cb_res, 9);
        }
    }
    if constexpr (!reuse) {
        cb_pop_front(cb_gamma, tiles);
        if constexpr (!retain) {
            cb_pop_front(cb_scaler, 1);
        }
    }
}

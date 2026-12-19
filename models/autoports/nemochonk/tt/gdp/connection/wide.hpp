// SPDX-License-Identifier: Apache-2.0
// Row-parallel variant of tt/kernels/wide_compute.cpp.
#pragma once
#include "../prefill/common.hpp"
#ifdef NEMO_GDP_PROMPT_TP
#if !defined(NEMO_HELPER_DOWN) || !defined(NEMO_PACK_STRIPES)
#error "GDP rank encoding needs paired helper producers and consumers"
#endif
#include "../../kernels/ffn_tp.hpp"
#endif
#if defined(NEMO_DIRECT_UPDATE) || defined(NEMO_PROMPT_GAINS)
#include "../../kernels/four_sum.hpp"
#include "../../kernels/residual_gains.hpp"
#endif
#ifdef EXACT_MIX
#include "../../terminal/readout.hpp"
#endif

namespace {
constexpr uint32_t res = 3, received = 4, gamma_w = 5, scaler = 6, weighted = 7, squares = 8, inv = 9, x = 10,
                   scaled = 11, out = 12, update = 13;
#if defined(NEMO_SHORT_FOLD) && defined(TRISC_MATH)
// Same rounded products and left-associated sum as mix(). The BF16
// boundary after the weighted sum and both FPU multiplies stay in place.
inline void short_mix_face(uint32_t a, uint32_t b, uint32_t c) {
    using namespace sfpi;
    const auto x = vFloat(__builtin_bit_cast(float, a));
    const auto y = vFloat(__builtin_bit_cast(float, b));
    const auto z = vFloat(__builtin_bit_cast(float, c));
#pragma GCC unroll 2
    for (uint32_t i = 0; i < 8; ++i) {
        const auto l = vFloat(dst_reg[0]) * x;
        const auto m = vFloat(dst_reg[32]) * y;
        const auto r = vFloat(dst_reg[64]) * z;
        dst_reg[0] = (sfpi::copysgn(l, l) + sfpi::copysgn(m, m)) + sfpi::copysgn(r, r);
        dst_reg++;
    }
}
#endif

template <uint32_t base = 0>
ALWI void mix() {
#ifdef EXACT_MIX
    normalize_residual<1, false, base, true>();
#else
    compute_kernel_hw_startup(res, res, weighted);
    cb_wait_front(res, 9);
    cb_reserve_back(weighted, 3);
    copy_init(res);
    for (uint32_t t = 0; t < 3; ++t) {
        tile_regs_acquire();
        for (uint32_t j = 0; j < 3; ++j) {
            copy_tile(res, 3 * j + t, j);
        }
        binop_with_scalar_tile_init();
#ifdef NEMO_SHORT_FOLD
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            short_mix_face,
            0,
            VectorMode::RC,
            get_arg_val<uint32_t>(base),
            get_arg_val<uint32_t>(base + 1),
            get_arg_val<uint32_t>(base + 2))));
#else
        for (uint32_t j = 0; j < 3; ++j) {
            mul_unary_tile(j, get_arg_val<uint32_t>(base + j));
        }
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        add_binary_tile(0, 2, 0);
#endif
        emit(weighted, 1);
    }
    cb_push_back(weighted, 3);
    cb_pop_front(res, 9);
    cb_wait_front(weighted, 3);
    cb_reserve_back(scaled, 3);
    tile_regs_acquire();
    mul_init(weighted, gamma_w);
    for (uint32_t t = 0; t < 3; ++t) {
        mul_tiles(weighted, gamma_w, t, t, t);
    }
    emit(scaled, 3);
    cb_push_back(scaled, 3);

    cb_reserve_back(squares, 1);
    tile_regs_acquire();
    mul_init(weighted, weighted);
    for (uint32_t t = 0; t < 3; ++t) {
        mul_tiles(weighted, weighted, t, t, t);
    }
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    add_binary_tile(0, 2, 0);
    emit(squares, 1);
    cb_push_back(squares, 1);
    cb_pop_front(weighted, 3);

    cb_wait_front(squares, 1);
    cb_reserve_back(inv, 1);
    compute_kernel_hw_startup(squares, scaler, inv);
    tile_regs_acquire();
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_SCALAR>(squares, scaler, inv);
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_SCALAR>(squares, scaler, 0, 0, 0);
    reduce_uninit(squares);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, 0x39aaaaab);
    add_unary_tile(0, 0x3727c5ac);
    rsqrt_tile_init();
    rsqrt_tile(0);
    emit(inv, 1);
    cb_push_back(inv, 1);
    cb_pop_front(squares, 1);
    cb_wait_front(inv, 1);
    cb_wait_front(scaled, 3);
    cb_reserve_back(x, 3);
    compute_kernel_hw_startup(scaled, inv, x);
    tile_regs_acquire();
    mul_bcast_scalar_init(scaled, inv);
    for (uint32_t t = 0; t < 3; ++t) {
        mul_tiles_bcast_scalar(scaled, inv, t, 0, t);
    }
#ifdef NEMO_GDP_INPUT
    emit<false, true>(x, 3);
#else
    emit(x, 3);
#endif
    cb_push_back(x, 3);
    cb_pop_front(scaled, 3);
    cb_pop_front(inv, 1);
#endif
}

#ifdef NEMO_DIRECT_UPDATE
#if !defined(NEMO_FP32_IN) || !defined(NEMO_ACCUM_UPDATE)
#error "Direct updates require FP32 residuals and sums"
#endif
#endif
#if defined(NEMO_DIRECT_UPDATE) || defined(NEMO_GDP_FOLD_GAINS)
#include "direct_update.hpp"
#endif
#ifndef NEMO_DIRECT_UPDATE
template <bool routed = false>
ALWI void combine() {
    constexpr uint32_t stride = routed ? 4 : 3;
    cb_wait_front(received, 4 * stride);
    cb_reserve_back(update, 3);
#ifdef NEMO_ACCUM_UPDATE
    // Reuse the FP32 scratch from normalization for the full TP sum.
    constexpr uint32_t full = scaled;
    cb_reserve_back(full, 3);
    reconfig_data_format_srca(received);
#else
    constexpr uint32_t full = update;
#endif
    copy_init(received);
    for (uint32_t t = 0; t < 3; ++t) {
        tile_regs_acquire();
        for (uint32_t j = 0; j < 4; ++j) {
            copy_tile(received, stride * j + t, j);
        }
#ifdef NEMO_GDP_PROMPT_TP
        static_assert(!routed);
        ffn_tp::reduce();
#elif defined(NEMO_PROMPT_GAINS)
        four_sum();
#else
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        add_binary_tile(2, 3, 2);
        add_binary_tile(0, 2, 0);
#endif
        if constexpr (routed) {
            copy_init(14);
            copy_tile(14, t, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
#ifdef NEMO_ACCUM_UPDATE
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(update);
        pack_tile(0, update);
        pack_reconfig_data_format(full);
        pack_tile(0, full);
        tile_regs_release();
#else
        emit(update, 1);
#endif
    }
#ifdef NEMO_ACCUM_UPDATE
    cb_push_back(full, 3);
    cb_wait_front(full, 3);
#endif
    cb_push_back(update, 3);
    cb_pop_front(received, 4 * stride);

    cb_wait_front(update, 3);
    cb_wait_front(res, 9);
    cb_reserve_back(out, 9);
#ifdef NEMO_PROMPT_GAINS
#ifdef NEMO_ACCUM_UPDATE
    pack_reconfig_data_format(out);
#endif
    for (uint32_t t = 0; t < 3; ++t) {
        tile_regs_acquire();
#ifdef NEMO_ACCUM_UPDATE
        reconfig_data_format_srca(res);
#endif
        copy_init(res);
#ifdef NEMO_GDP_FOLD_GAINS
        // Keep the packed update (BF16 or full FP32) in slot zero.
        // Round both products separately, then add in the same order.
        constexpr uint32_t first = 1;
        for (uint32_t j = 0; j < 3; ++j) {
            copy_tile(res, j * 3 + t, first + j);
        }
#ifdef NEMO_ACCUM_UPDATE
        reconfig_data_format_srca(full);
#endif
        copy_init(full);
        copy_tile(full, t, 0);
        binop_with_scalar_tile_init();
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            direct_update_face,
            0,
            VectorMode::RC,
            get_arg_val<uint32_t>(3),
            get_arg_val<uint32_t>(4),
            get_arg_val<uint32_t>(5),
            get_arg_val<uint32_t>(6),
            get_arg_val<uint32_t>(7),
            get_arg_val<uint32_t>(8))));
#else
        constexpr uint32_t first = 0;
        for (uint32_t j = 0; j < 3; ++j) {
            copy_tile(res, j * 3 + t, j);
        }
        binop_with_scalar_tile_init();
        for (uint32_t j = 0; j < 3; ++j) {
            mul_unary_tile(j, get_arg_val<uint32_t>(j + 3));
        }
#ifdef NEMO_ACCUM_UPDATE
        reconfig_data_format_srca(full);
#endif
        copy_init(full);
        copy_tile(full, t, 3);
        add_residual_gains();
#endif
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < 3; ++j) {
            pack_tile<true>(first + j, out, j * 3 + t);
        }
        tile_regs_release();
    }
#else
    for (uint32_t j = 0; j < 3; ++j) {
        tile_regs_acquire();
#ifdef NEMO_ACCUM_UPDATE
        reconfig_data_format_srca(res);
#endif
        copy_init(res);
        for (uint32_t t = 0; t < 3; ++t) {
            copy_tile(res, j * 3 + t, t);
        }
        binop_with_scalar_tile_init();
        for (uint32_t t = 0; t < 3; ++t) {
            mul_unary_tile(t, get_arg_val<uint32_t>(j + 3));
        }
#ifdef NEMO_ACCUM_UPDATE
        reconfig_data_format_srca(full);
#endif
        for (uint32_t t = 0; t < 3; ++t) {
            copy_init(full);
            copy_tile(full, t, 3);
            binop_with_scalar_tile_init();
            mul_unary_tile(3, get_arg_val<uint32_t>(j + 6));
            add_binary_tile_init();
            add_binary_tile(t, 3, t);
        }
        emit(out, 3);
    }
#endif
    cb_push_back(out, 9);
    cb_pop_front(res, 9);
    cb_pop_front(update, 3);
#ifdef NEMO_ACCUM_UPDATE
    cb_pop_front(full, 3);
#endif
}
#endif
}  // namespace

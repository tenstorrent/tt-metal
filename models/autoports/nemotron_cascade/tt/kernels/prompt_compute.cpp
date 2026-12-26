// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "prompt_math.hpp"

#ifndef POST
#if PROMPT_NORM & 4
#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <int n, bool square>
inline void cascade_prompt_terms() {
#pragma GCC unroll 4
    for (int b = 0; b < 8; ++b) {
        sfpi::vFloat sum = sfpi::dst_reg[0];
#pragma GCC unroll 3
        for (int i = 1; i <= n; ++i) {
            const sfpi::vFloat x = sfpi::dst_reg[32 * i];
            if constexpr (square) {
                // Keep the separately rounded multiplication and sum.
                sum += sfpi::abs(x * x);
            } else {
                sum += x;
            }
        }
        sfpi::dst_reg[0] = sum;
        sfpi::dst_reg++;
    }
}
#ifdef PROMPT_FACES
// A four-row stripe uses two vectors, even and odd columns. Keep
// the original index order on every lane. The first 128 packed bytes
// then contain the 32 independent sums for this row group.
template <int groups>
inline void cascade_prompt_stripes() {
    sfpi::vFloat even = sfpi::dst_reg[0];
    sfpi::vFloat odd = sfpi::dst_reg[1];
#pragma GCC unroll 11
    for (int k = 1; k < groups; ++k) {
        even += sfpi::dst_reg[2 * k];
        odd += sfpi::dst_reg[2 * k + 1];
    }
    sfpi::dst_reg[0] = even;
    sfpi::dst_reg[1] = odd;
}
#endif
}  // namespace ckernel::sfpu
#endif

template <uint32_t cb, int n, bool square>
inline void norm_terms(uint32_t base) {
    for (int j = 0; j < n; ++j) {
        copy_tile(cb, base + j, 1 + j);
    }
    constexpr auto mode = square ? VectorMode::RC : VectorMode::C;
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, cascade_prompt_terms, (n, square), 0, mode));
}
#endif

inline void normalize(uint32_t core) {
    if (core < 48) {
        cb_wait_front(0, 7);
        tile_regs_acquire();
        reconfig_data_format_srca(0);
        copy_init(0);
#if PROMPT_NORM & 4
        copy_tile(0, 0, 0);
        mul_binary_tile_init();
        mul_binary_tile(0, 0, 0);
        norm_terms<0, 3, true>(1);
        norm_terms<0, 3, true>(4);
#else
        for (uint32_t i = 0; i < 7; ++i) {
            uint32_t d = i != 0;
            copy_tile(0, i, d);
            mul_binary_tile_init();
            mul_binary_tile(d, d, d);
            if (i) {
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
        }
#endif
        fixed_row_sum<32>();
        emit<33>();
        cb_pop_front(0, 7);
    }
    if (core < 4) {
#ifdef PROMPT_FACES
        constexpr uint32_t partials = 1;
#else
        constexpr uint32_t partials = 12;
#endif
        cb_wait_front(7, partials);
        tile_regs_acquire();
        reconfig_data_format_srca(7);
        copy_init(7);
        copy_tile(7, 0, 0);
#ifdef PROMPT_FACES
        MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, cascade_prompt_stripes, (12), 0, VectorMode::None));
#elif PROMPT_NORM & 4
        norm_terms<7, 3, false>(1);
        norm_terms<7, 3, false>(4);
        norm_terms<7, 3, false>(7);
        norm_terms<7, 2, false>(10);
#else
        add_binary_tile_init();
        for (uint32_t i = 1; i < 12; ++i) {
            copy_tile(7, i, 1);
            add_binary_tile(0, 1, 0);
        }
#endif
        binop_with_scalar_tile_init();
        mul_unary_tile(0, 0x39c30c31, VectorMode::C);
        add_unary_tile(0, 0x3727c5ac, VectorMode::C);
        rsqrt_tile_init();
        rsqrt_tile(0, VectorMode::C);
        emit<8>();
        cb_pop_front(7, partials);
    }
    cb_wait_front(9, 4);
    cb_wait_front(49, 4);
    cb_wait_front(1, 1);
    cb_reserve_back(50, 4);
    pack_reconfig_data_format(50);
    for (uint32_t i = 0; i < 4; ++i) {
        tile_regs_acquire();
        reconfig_data_format_srca(9);
        copy_init(9);
        copy_tile(9, i, 0);
        reconfig_data_format_srca(49);
        copy_init(49);
        copy_tile(49, i, 1);
#ifdef FP32_INPUT
        reconfig_data_format_srca(1);
        copy_init(1);
#endif
        copy_tile(1, 0, 2);
        sfpu_bcast_col_init();
        sfpu_mul_bcast_col(1, 0);
        mul_binary_tile_init();
        mul_binary_tile(1, 2, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, 50);
        tile_regs_release();
    }
    cb_push_back(50, 4);
    cb_pop_front(9, 4);
    cb_pop_front(49, 4);
}
#endif

void kernel_main() {
    const uint32_t core = get_arg_val<uint32_t>(0);
    if (core >= 84) {
        return;
    }
#ifndef POST
    compute_kernel_hw_startup(0, 1, 6);
    constexpr uint32_t ktiles = 84;
#else
    compute_kernel_hw_startup(2, 3, 6);
    constexpr uint32_t ktiles = 32;
#endif
    for (uint32_t group = 0; group < GROUPS; ++group) {
#ifndef POST
        normalize(core);
        if (core >= WIDTH) {
            continue;
        }
#endif
        project_columns<ktiles>(core);
#ifdef PIPE_POST
        // Project one group ahead. CB6 holds two groups of BF16
        // partials. The reduction writes FP32 results to a separate
        // queue, preserving both TP addition order and output order.
        if (group != 0) {
            for (uint32_t row = 0; row < 4; ++row) {
                collective_sum(core);
            }
        }
#endif
    }
#ifdef PIPE_POST
    for (uint32_t row = 0; row < 4; ++row) {
        collective_sum(core);
    }
#endif
#ifndef POST
    cb_pop_front(1, 1);
#endif
#ifndef PARTIAL_ONLY
    if (core < WIDTH) {
        cb_pop_front(3, ktiles);
    }
#endif
}

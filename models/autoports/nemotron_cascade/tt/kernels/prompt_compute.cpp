// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "prompt_math.hpp"

#ifndef POST
inline void normalize(uint32_t core) {
    if (core < 48) {
        cb_wait_front(0, 7);
        tile_regs_acquire();
        reconfig_data_format_srca(0);
        copy_init(0);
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
        fixed_row_sum<32>();
        emit<33>();
        cb_pop_front(0, 7);
    }
    if (core < 4) {
        cb_wait_front(7, 12);
        tile_regs_acquire();
        reconfig_data_format_srca(7);
        copy_init(7);
        copy_tile(7, 0, 0);
        add_binary_tile_init();
        for (uint32_t i = 1; i < 12; ++i) {
            copy_tile(7, i, 1);
            add_binary_tile(0, 1, 0);
        }
        binop_with_scalar_tile_init();
        mul_unary_tile(0, 0x39c30c31, VectorMode::C);
        add_unary_tile(0, 0x3727c5ac, VectorMode::C);
        rsqrt_tile_init();
        rsqrt_tile(0, VectorMode::C);
        emit<8>();
        cb_pop_front(7, 12);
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

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/tile_move_copy.h"
#ifdef POST
#include "collective_compute.hpp"
#else
#include "fixed_row_sum.hpp"
#endif

template <uint32_t cb, uint32_t n = 1>
inline void emit() {
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb, n);
    pack_reconfig_data_format(cb);
    for (uint32_t i = 0; i < n; ++i) {
        pack_tile(i, cb);
    }
    cb_push_back(cb, n);
    tile_regs_release();
}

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
#ifdef PARTIAL_ONLY
        cb_wait_front(2, 4);
        tile_regs_acquire();
        reconfig_data_format_srca(2);
        copy_init(2);
        for (uint32_t i = 0; i < 4; ++i) {
            copy_tile(2, i, i);
        }
        emit<6, 4>();
        cb_pop_front(2, 4);
#else
        cb_wait_front(3, ktiles);
        reconfig_data_format<SrcOrder::Reverse>(2, 3);
        matmul_init(2, 3);
        tile_regs_acquire();
#ifdef UNICAST_INPUT
        for (uint32_t r = 0; r < 4; ++r) {
            cb_wait_front(2, ktiles);
            for (uint32_t k = 0; k < ktiles; ++k) {
                matmul_tiles(2, 3, k, k, r);
            }
            cb_pop_front(2, ktiles);
        }
#else
        constexpr uint32_t depth = ktiles == 84 ? 21 : 32;
        // K-major activations. Four output tiles accumulate concurrently,
        // sharing the weights read from DRAM by this output-column worker.
        for (uint32_t k0 = 0; k0 < ktiles; k0 += depth) {
            cb_wait_front(2, depth * 4);
            for (uint32_t k = 0; k < depth; ++k) {
                for (uint32_t r = 0; r < 4; ++r) {
                    matmul_tiles(2, 3, k * 4 + r, k0 + k, r);
                }
            }
            cb_pop_front(2, depth * 4);
        }
#endif
        emit<6, 4>();
#endif
#ifdef POST
        for (uint32_t row = 0; row < 4; ++row) {
            collective_sum(core);
        }
#endif
    }
#ifndef POST
    cb_pop_front(1, 1);
#endif
#ifndef PARTIAL_ONLY
    if (core < WIDTH) {
        cb_pop_front(3, ktiles);
    }
#endif
}

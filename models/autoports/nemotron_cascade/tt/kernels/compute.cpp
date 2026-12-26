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

inline void normalize(uint32_t core) {
    if (core < 12) {
        cb_wait_front(0, 7);
        tile_regs_acquire();
        copy_init(0);
        for (uint32_t i = 0; i < 7; i++) {
            uint32_t dest = i != 0;
            copy_tile(0, i, dest);
            mul_binary_tile_init();
            mul_binary_tile(dest, dest, dest);
            if (i != 0) {
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
        }
        sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
        sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0);
        // A BF16 reciprocal amplified the QK error in attention layer 19.
        // Keep the partial sums and scale in FP32 until gamma is applied.
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(33, 1);
        pack_reconfig_data_format(33);
        pack_tile(0, 33);
        cb_push_back(33, 1);
        tile_regs_release();
        cb_wait_front(7, 12);
        cb_wait_front(1, 7);
        tile_regs_acquire();
        reconfig_data_format_srca(7);
        copy_init(7);
        copy_tile(7, 0, 0);
        add_binary_tile_init();
        for (uint32_t i = 1; i < 12; i++) {
            copy_tile(7, i, 1);
            add_binary_tile(0, 1, 0);
        }
        binop_with_scalar_tile_init();
        mul_unary_tile(0, 0x39c30c31, VectorMode::C);
        add_unary_tile(0, 0x3727c5ac, VectorMode::C);
        rsqrt_tile_init();
        rsqrt_tile(0, VectorMode::C);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(8, 1);
        pack_reconfig_data_format(8);
        pack_tile(0, 8);
        pack_reconfig_data_format(6);
        cb_push_back(8, 1);
        tile_regs_release();
        cb_wait_front(8, 1);
        for (uint32_t i = 0; i < 7; i++) {
            tile_regs_acquire();
            reconfig_data_format_srca(8);
            copy_init(8);
            copy_tile(8, 0, 1);
            reconfig_data_format_srca(0);
            copy_init(0);
            copy_tile(0, i, 0);
            copy_tile(1, i, 2);
            sfpu_bcast_col_init();
            sfpu_mul_bcast_col(0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 2, 0);
            emit();
        }
        cb_pop_front(8, 1);
        cb_pop_front(7, 12);
        cb_pop_front(0, 7);
        cb_pop_front(1, 7);
    }
}

inline void project(uint32_t input, uint32_t kt) {
    cb_wait_front(input, kt);
    reconfig_data_format<SrcOrder::Reverse>(input, 3);
    pack_reconfig_data_format(6);
    matmul_init(input, 3);
    tile_regs_acquire();
    for (uint32_t k = 0; k < kt; k += 4) {
        cb_wait_front(3, 4);
        for (uint32_t j = 0; j < 4; j++) {
            matmul_tiles(input, 3, k + j, j, 0);
        }
        cb_pop_front(3, 4);
    }
    emit();
#ifndef LM_HEAD
    cb_pop_front(input, kt);
#endif
}

#ifdef MOE
#include "moe_compute.hpp"
#endif

#ifdef TP_REDUCE
#include "collective_compute.hpp"
#endif
void kernel_main() {
    const uint32_t core = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(0, 1, 6);
#ifdef POST_ONLY
    if (core < 84) {
        project(5, 32);
    }
#else
    normalize(core);
#ifdef MOE
    expert_math(core);
#else
    for (uint32_t col = core; col < WIDTH; col += 100) {
        project(2, 84);
    }
#if !defined(PROJECTION_ONLY) && !defined(LM_HEAD)
    mixer(core);
    if (core < 84) {
        project(5, 32);
    }
#endif
#endif
#endif
#ifdef TP_REDUCE
    collective_sum(core);
#endif
}

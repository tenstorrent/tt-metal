// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/layernorm.h"
#include "api/compute/reduce.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    const uint32_t inverse_hidden = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb_in = 0;
    constexpr uint32_t cb_weight = 1;
    constexpr uint32_t cb_factors = 2;
    constexpr uint32_t cb_scaler_row = 3;
    constexpr uint32_t cb_scaler_col = 4;
    constexpr uint32_t cb_epsilon = 5;
    constexpr uint32_t cb_scaled = 6;
    constexpr uint32_t cb_mix = 7;
    constexpr uint32_t cb_x2 = 8;
    constexpr uint32_t cb_stats = 9;
    constexpr uint32_t cb_inv = 10;
    constexpr uint32_t cb_out = 16;

    compute_kernel_hw_startup(cb_in, cb_factors, cb_out);
    cb_wait_front(cb_factors, 1);
    cb_wait_front(cb_scaler_row, 1);
    cb_wait_front(cb_scaler_col, 1);
    cb_wait_front(cb_epsilon, 1);

    for (uint32_t tile = 0; tile < Wt; ++tile) {
        cb_wait_front(cb_in, 1);
        cb_reserve_back(cb_scaled, 1);
        tile_regs_acquire();
        mul_init(cb_in, cb_factors);
        mul_tiles(cb_in, cb_factors, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_scaled);
        tile_regs_release();
        cb_push_back(cb_scaled, 1);
        cb_pop_front(cb_in, 1);

        cb_wait_front(cb_scaled, 1);
        cb_reserve_back(cb_mix, 1);
        reconfig_data_format(cb_scaler_row, cb_scaled);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_COL>(cb_scaled, cb_scaler_row, cb_mix);
        tile_regs_acquire();
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL>(cb_scaled, cb_scaler_row, 0, 0, 0);
        reduce_uninit();
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_mix);
        tile_regs_release();
        cb_push_back(cb_mix, 1);
        cb_pop_front(cb_scaled, 1);
    }

    mul_init(cb_mix, cb_mix);
    for (uint32_t tile = 0; tile < Wt; ++tile) {
        cb_wait_front(cb_mix, tile + 1);
        cb_reserve_back(cb_x2, 1);
        tile_regs_acquire();
        mul_tiles(cb_mix, cb_mix, tile, tile, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_x2);
        tile_regs_release();
        cb_push_back(cb_x2, 1);
    }

    cb_wait_front(cb_stats, 1);
    cb_reserve_back(cb_inv, 1);
    tile_regs_acquire();
    add_init(cb_stats, cb_epsilon);
    add_tiles(cb_stats, cb_epsilon, 0, 0, 0);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_inv);
    tile_regs_release();
    cb_push_back(cb_inv, 1);
    cb_pop_front(cb_stats, 1);

    cb_wait_front(cb_inv, 1);
    cb_wait_front(cb_mix, Wt);
    // Weight arrives after the stream tiles; consume it incrementally so its two-entry CB can drain.
    for (uint32_t tile = 0; tile < Wt; ++tile) {
        cb_wait_front(cb_weight, 1);
        cb_reserve_back(cb_out, 1);
        tile_regs_acquire();
        mul_bcast_cols_init(cb_mix, cb_inv);
        mul_tiles_bcast_cols(cb_mix, cb_inv, tile, 0, 0);
        copy_init(cb_weight);
        copy_tile(cb_weight, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
        cb_pop_front(cb_weight, 1);
    }
}

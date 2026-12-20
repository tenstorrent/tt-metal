// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reduce.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr uint32_t cb_in = 0;
    constexpr uint32_t cb_factors = 2;
    constexpr uint32_t cb_scaler_row = 3;
    constexpr uint32_t cb_scaled = 6;
    constexpr uint32_t cb_mix = 7;
    constexpr uint32_t cb_out = 16;
    compute_kernel_hw_startup(cb_in, cb_factors, cb_out);
    cb_wait_front(cb_factors, 1);
    cb_wait_front(cb_scaler_row, 1);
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
    cb_wait_front(cb_mix, Wt);
    for (uint32_t tile = 0; tile < Wt; ++tile) {
        cb_reserve_back(cb_out, 1);
        tile_regs_acquire();
        copy_init(cb_mix);
        copy_tile(cb_mix, tile, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
    }
}

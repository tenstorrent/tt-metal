// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// hc_prefill norm, compute: per row tile of one branch (64 tiles): x^2 (fp32), row sum x 1/2048 (AVG scaler) -> + eps
// -> rsqrt -> r (fp32 column tile); unit = bf16(x * r) (FPU column broadcast), nws = bf16(unit * gamma) (FPU row
// broadcast), both in chunks of `chunk` tiles.  The same operations as the decode gr_read norm, on a whole row of the
// branch in one core.  Named compile-time args: cb_x, cb_g, cb_scaler, cb_eps, cb_x2, cb_var, cb_r, cb_u, cb_out,
// hidden_tiles, chunk.  Runtime args: 0 row-tile count.

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"

ALWI void acquire_and_wait_dst() {
    tile_regs_acquire();
    tile_regs_wait();
}
ALWI void commit_and_release_dst() {
    tile_regs_commit();
    tile_regs_release();
}

void kernel_main() {
    const uint32_t rt_count = get_arg_val<uint32_t>(0);
    constexpr uint32_t c_x = get_named_compile_time_arg_val("cb_x");
    constexpr uint32_t c_g = get_named_compile_time_arg_val("cb_g");
    constexpr uint32_t c_scaler = get_named_compile_time_arg_val("cb_scaler");
    constexpr uint32_t c_eps = get_named_compile_time_arg_val("cb_eps");
    constexpr uint32_t c_x2 = get_named_compile_time_arg_val("cb_x2");
    constexpr uint32_t c_var = get_named_compile_time_arg_val("cb_var");
    constexpr uint32_t c_r = get_named_compile_time_arg_val("cb_r");
    constexpr uint32_t c_u = get_named_compile_time_arg_val("cb_u");
    constexpr uint32_t c_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
    constexpr uint32_t chunk = get_named_compile_time_arg_val("chunk");
    constexpr uint32_t batch = 4;  // dest tiles per section (32-bit dest, half sync)

    compute_kernel_hw_startup(c_x, c_scaler, c_x2);
    DataflowBuffer x(c_x);
    DataflowBuffer g(c_g);
    DataflowBuffer scaler(c_scaler);
    DataflowBuffer eps(c_eps);
    DataflowBuffer x2(c_x2);
    DataflowBuffer var(c_var);
    DataflowBuffer r(c_r);
    DataflowBuffer u(c_u);
    DataflowBuffer out(c_out);

    g.wait_front(hidden_tiles);
    scaler.wait_front(1);
    eps.wait_front(1);
    for (uint32_t k = 0; k < rt_count; ++k) {
        x.wait_front(hidden_tiles);
        // sum of squares per row, x 1/2048
        reconfig_data_format(c_x, c_x);
        pack_reconfig_data_format(c_x2);
        mul_init(c_x, c_x);
        for (uint32_t wt = 0; wt < hidden_tiles; ++wt) {
            x2.reserve_back(1);
            tile_regs_acquire();
            mul_tiles(c_x, c_x, wt, wt, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, c_x2);
            tile_regs_release();
            x2.push_back(1);
        }
        compute_kernel_lib::reduce<
            PoolType::AVG,
            ReduceDim::REDUCE_ROW,
            c_x2,
            c_scaler,
            c_var,
            compute_kernel_lib::ReduceInputPolicy::BulkWaitBulkPop,
            compute_kernel_lib::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
            ReduceFp32Mode::Fast>(compute_kernel_lib::ReduceInputBlockShape::row(hidden_tiles));
        // r = rsqrt(mean + eps)
        var.wait_front(1);
        r.reserve_back(1);
        reconfig_data_format(c_var, c_eps);
        pack_reconfig_data_format(c_r);
        add_init(c_var, c_eps);
        acquire_and_wait_dst();
        add_tiles(c_var, c_eps, 0, 0, 0);
        rsqrt_tile_init();
        rsqrt_tile(0);
        pack_tile(0, c_r);
        commit_and_release_dst();
        r.push_back(1);
        var.pop_front(1);
        r.wait_front(1);

        for (uint32_t c = 0; c < hidden_tiles / chunk; ++c) {
            // unit = x * r
            u.reserve_back(chunk);
            reconfig_data_format(c_x, c_r);
            pack_reconfig_data_format(c_u);
            mul_bcast_cols_init(c_x, c_r);
            for (uint32_t j = 0; j < chunk; j += batch) {
                acquire_and_wait_dst();
                for (uint32_t i = 0; i < batch; ++i) {
                    mul_tiles_bcast_cols(c_x, c_r, c * chunk + j + i, 0, i);
                    pack_tile(i, c_u);
                }
                commit_and_release_dst();
            }
            u.push_back(chunk);
            // nws = unit * gamma
            u.wait_front(chunk);
            out.reserve_back(chunk);
            reconfig_data_format(c_u, c_g);
            pack_reconfig_data_format(c_out);
            mul_bcast_rows_init(c_u, c_g);
            for (uint32_t j = 0; j < chunk; j += batch) {
                acquire_and_wait_dst();
                for (uint32_t i = 0; i < batch; ++i) {
                    mul_tiles_bcast_rows(c_u, c_g, j + i, c * chunk + j + i, i);
                    pack_tile(i, c_out);
                }
                commit_and_release_dst();
            }
            out.push_back(chunk);
            u.pop_front(chunk);
        }
        r.pop_front(1);
        x.pop_front(hidden_tiles);
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gr_read (single program), stats core: (1) main stats_compute.cpp on the core's 8 tiles of one branch: the sum of
// squares per row as one bf16 stats tile; (2) on the branch's reducer core, main norm_compute.cpp's first part: the 8
// gathered stats tiles reduced against the AVG scaler (1/2048), + eps, rsqrt -> the fp32 tile r (column 0 = 1/rms per
// row). CBs (named compile-time args): cb_x (bf16, part_tiles), cb_scaler (fp32), cb_x2 (fp32, part_tiles), cb_stat
// (bf16, 1), cb_sp (bf16, part_tiles), cb_avg (bf16), cb_eps (bf16), cb_var (fp32), cb_r (fp32, 1).  Runtime args: 0
// is_reducer.

#include <cstdint>

#include "api/debug/kernel_profiler.hpp"

#include "api/compute/reduce.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/layernorm.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/dataflow/dataflow_buffer.h"
#ifdef HR_ABSORB
#include "hr_absorb_mul.h"
#endif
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
    const uint32_t is_reducer = get_arg_val<uint32_t>(0);
    constexpr uint32_t c_res = get_named_compile_time_arg_val("cb_x");
    constexpr uint32_t c_scaler = get_named_compile_time_arg_val("cb_scaler");
    constexpr uint32_t c_x2 = get_named_compile_time_arg_val("cb_x2");
    constexpr uint32_t c_out = get_named_compile_time_arg_val("cb_stat");
    constexpr uint32_t c_stats = get_named_compile_time_arg_val("cb_sp");
    constexpr uint32_t c_avg = get_named_compile_time_arg_val("cb_avg");
    constexpr uint32_t c_eps = get_named_compile_time_arg_val("cb_eps");
    constexpr uint32_t c_var = get_named_compile_time_arg_val("cb_var");
    constexpr uint32_t c_recip = get_named_compile_time_arg_val("cb_r");
    constexpr uint32_t width_tiles = get_named_compile_time_arg_val("part_tiles");

    compute_kernel_hw_startup(c_res, c_scaler, c_x2);
    DataflowBuffer res(c_res);
    DataflowBuffer x2(c_x2);
    DataflowBuffer scaler(c_scaler);
    DataflowBuffer avg(c_avg);
    DataflowBuffer eps(c_eps);
    DataflowBuffer var(c_var);
    DataflowBuffer recip(c_recip);

#ifdef HR_ABSORB
    {
        // R' = R + bf16(reduced * coef) per tile (the gr_write "bc" arithmetic: FPU column-broadcast multiply packed to
        // bf16, then FPU add of the residual, two passes), packed into the x buffer the sum of squares reads
        DeviceZoneScopedN("sc_abs");
        constexpr uint32_t c_xr = get_named_compile_time_arg_val("cb_xr");
        constexpr uint32_t c_red = get_named_compile_time_arg_val("cb_red");
        constexpr uint32_t c_coef = get_named_compile_time_arg_val("cb_coef");
        constexpr uint32_t c_upd = get_named_compile_time_arg_val("cb_upd");
        DataflowBuffer xr(c_xr);
        DataflowBuffer red(c_red);
        DataflowBuffer coef(c_coef);
        DataflowBuffer upd(c_upd);
        coef.wait_front(1);
        red.wait_front(width_tiles);
        upd.reserve_back(width_tiles);
        reconfig_data_format(c_red, c_coef);
        pack_reconfig_data_format(c_upd);
        absorb_mul_init(c_red, c_coef);
        for (uint32_t j = 0; j < width_tiles; ++j) {
            acquire_and_wait_dst();
            absorb_mul_tile(c_red, c_coef, j, 0, 0);
            pack_tile(0, c_upd);
            commit_and_release_dst();
        }
        upd.push_back(width_tiles);
        red.pop_front(width_tiles);
        coef.pop_front(1);
        xr.wait_front(width_tiles);
        upd.wait_front(width_tiles);
        res.reserve_back(width_tiles);
        reconfig_data_format(c_xr, c_upd);
        pack_reconfig_data_format(c_res);
        binary_tiles_init<true, ckernel::EltwiseBinaryType::ELWADD>(c_xr, c_upd);
        for (uint32_t j = 0; j < width_tiles; ++j) {
            acquire_and_wait_dst();
            add_tiles(c_xr, c_upd, j, j, 0);
            pack_tile(0, c_res);
            commit_and_release_dst();
        }
        res.push_back(width_tiles);
        xr.pop_front(width_tiles);
        upd.pop_front(width_tiles);
    }
#endif
    {
        DeviceZoneScopedN("sc_sum");
        reconfig_data_format(c_res, c_res);
        pack_reconfig_data_format(c_x2);
        mul_init(c_res, c_res);
        for (uint32_t wt = 0; wt < width_tiles; ++wt) {
            res.wait_front(wt + 1);
            x2.reserve_back(1);
            tile_regs_acquire();
            mul_tiles(c_res, c_res, wt, wt, 0);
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
            c_out,
            compute_kernel_lib::ReduceInputPolicy::BulkWaitBulkPop,
            compute_kernel_lib::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
            ReduceFp32Mode::Fast>(compute_kernel_lib::ReduceInputBlockShape::row(width_tiles));
        res.pop_front(width_tiles);
        scaler.pop_front(1);
    }

    if (is_reducer) {
        {
            DeviceZoneScopedN("sc_waitsp");
            avg.wait_front(1);
            eps.wait_front(1);
        }
        DeviceZoneScopedN("sc_red");
        compute_kernel_lib::reduce<PoolType::AVG, ReduceDim::REDUCE_ROW, c_stats, c_avg, c_var>(
            compute_kernel_lib::ReduceInputBlockShape::row(width_tiles));
        var.wait_front(1);
        recip.reserve_back(1);
        reconfig_data_format(c_var, c_eps);
        pack_reconfig_data_format(c_recip);
        add_init(c_var, c_eps);
        acquire_and_wait_dst();
        add_tiles(c_var, c_eps, 0, 0, 0);
        rsqrt_tile_init();
        rsqrt_tile(0);
        pack_tile(0, c_recip);
        commit_and_release_dst();
        recip.push_back(1);
        var.pop_front(1);
    }
}

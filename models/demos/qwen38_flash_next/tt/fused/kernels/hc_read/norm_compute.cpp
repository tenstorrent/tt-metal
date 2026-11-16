// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Hyper-connection read (tt/fused/hc_read.py), stream norm, compute (fp32 dest):
//   1. the partial sum of squares of the worker's tpc tiles, row by row (x^2 in fp32, then an accurate fp32 row sum)
//      -> cb_part, a column tile the writer sends to the stream's reducer;
//   2. on the reducer: the cps partials summed the same way, then 1 / sqrt(sum / H + eps) -> cb_r;
//   3. xn = x * (1 / rms) * scale, the scale broadcast along the rows, rounded to bf16 once -> cb_out (and cb_xn);
//   4. the worker's partial of di = xn @ W_di (its tpc rows of W_di), fp32 -> cb_dpart, ndi tiles.
// Named compile-time args: tpc, cps, ndi, cb_x, cb_w, cb_scaler, cb_sq, cb_part, cb_gather, cb_r, cb_rin, cb_t,
// cb_out, cb_xn, cb_wdi, cb_dpart, inv_h (fp32 bits of 1 / H), eps (fp32 bits). Runtime args: 0 is reducer.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "tools/profiler/kernel_profiler.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"

using namespace ckernel;
namespace ckl = compute_kernel_lib;

void kernel_main() {
    const bool is_reducer = get_arg_val<uint32_t>(0) != 0;
    constexpr uint32_t tpc = get_named_compile_time_arg_val("tpc");
    constexpr uint32_t cps = get_named_compile_time_arg_val("cps");
    constexpr uint32_t cb_x = get_named_compile_time_arg_val("cb_x");
    constexpr uint32_t cb_w = get_named_compile_time_arg_val("cb_w");
    constexpr uint32_t cb_scaler = get_named_compile_time_arg_val("cb_scaler");
    constexpr uint32_t cb_sq = get_named_compile_time_arg_val("cb_sq");
    constexpr uint32_t cb_part = get_named_compile_time_arg_val("cb_part");
    constexpr uint32_t cb_gather = get_named_compile_time_arg_val("cb_gather");
    constexpr uint32_t cb_r = get_named_compile_time_arg_val("cb_r");
    constexpr uint32_t cb_rin = get_named_compile_time_arg_val("cb_rin");
    constexpr uint32_t cb_t = get_named_compile_time_arg_val("cb_t");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t inv_h = get_named_compile_time_arg_val("inv_h");
    constexpr uint32_t eps = get_named_compile_time_arg_val("eps");
    constexpr uint32_t cb_xn = get_named_compile_time_arg_val("cb_xn");
    constexpr uint32_t cb_wdi = get_named_compile_time_arg_val("cb_wdi");
    constexpr uint32_t cb_dpart = get_named_compile_time_arg_val("cb_dpart");
    constexpr uint32_t ndi = get_named_compile_time_arg_val("ndi");
    constexpr uint32_t dst_tiles = 4;

    // 1. x^2 (fp32), then its row sum over the worker's tiles.
    {
        DeviceZoneScopedN("A-sq");
        binary_op_init_common(cb_x, cb_x, cb_sq);
        cb_wait_front(cb_x, tpc);
        cb_reserve_back(cb_sq, tpc);
        mul_tiles_init(cb_x, cb_x);
        for (uint32_t i = 0; i < tpc; ++i) {
            tile_regs_acquire();
            mul_tiles(cb_x, cb_x, i, i, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_sq);
            tile_regs_release();
        }
        cb_push_back(cb_sq, tpc);
        ckl::reduce<
            PoolType::SUM,
            ReduceDim::REDUCE_ROW,
            cb_sq,
            cb_scaler,
            cb_part,
            ckl::ReduceInputPolicy::BulkWaitBulkPop,
            ckl::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
            ReduceFp32Mode::Fast>(ckl::ReduceInputBlockShape::row(tpc));
    }

    // 2. The stream's sum of squares and its 1 / rms (column 0 of each partial; the other columns are zero).
    {
        DeviceZoneScopedN("A-rms");
        if (is_reducer) {
            ckl::reduce<
                PoolType::SUM,
                ReduceDim::REDUCE_ROW,
                cb_gather,
                cb_scaler,
                cb_r,
                ckl::ReduceInputPolicy::BulkWaitBulkPop,
                ckl::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
                ReduceFp32Mode::Fast>(
                ckl::ReduceInputBlockShape::row(cps),
                ckl::ReduceInputMemoryLayout::contiguous(),
                ckl::NoAccumulation{},
                [](uint32_t dst) {
                    binop_with_scalar_tile_init();
                    mul_unary_tile(dst, inv_h);
                    add_unary_tile(dst, eps);
                    rsqrt_tile_init();
                    rsqrt_tile<true>(dst);
                });
        }
    }

    // 3. xn = (x * 1/rms) * scale: fp32 in between, bf16 once at the end.
    {
        DeviceZoneScopedN("A-xn");
        cb_wait_front(cb_rin, 1);
        reconfig_data_format(cb_x, cb_rin);
        pack_reconfig_data_format(cb_t);
        mul_bcast_cols_init_short(cb_x, cb_rin);
        cb_reserve_back(cb_t, tpc);
        for (uint32_t i = 0; i < tpc; ++i) {
            tile_regs_acquire();
            mul_tiles_bcast_cols(cb_x, cb_rin, i, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_t);
            tile_regs_release();
        }
        cb_push_back(cb_t, tpc);
        cb_pop_front(cb_x, tpc);
        cb_pop_front(cb_rin, 1);

        cb_wait_front(cb_t, tpc);
        cb_wait_front(cb_w, tpc);
        reconfig_data_format(cb_t, cb_w);
        pack_reconfig_data_format(cb_out);
        mul_bcast_rows_init_short(cb_t, cb_w);
        cb_reserve_back(cb_out, tpc);
        cb_reserve_back(cb_xn, tpc);
        for (uint32_t i = 0; i < tpc; ++i) {
            tile_regs_acquire();
            mul_tiles_bcast_rows(cb_t, cb_w, i, i, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);  // to DRAM (the writer)
            pack_tile(0, cb_xn);   // kept for the W_di product below
            tile_regs_release();
        }
        cb_push_back(cb_out, tpc);
        cb_push_back(cb_xn, tpc);
        cb_pop_front(cb_t, tpc);
        cb_pop_front(cb_w, tpc);
    }

    // 4. This worker's share of di = xn @ W_di: its tpc xn tiles times its tpc rows of W_di (ndi tiles each), fp32,
    //    up to dst_tiles output tiles per pass (the fp32 dest holds 4). The reducers sum the workers' partials.
    {
        DeviceZoneScopedN("A-di");
        cb_wait_front(cb_xn, tpc);
        cb_wait_front(cb_wdi, tpc * ndi);
        reconfig_data_format(cb_wdi, cb_xn);
        pack_reconfig_data_format(cb_dpart);
        matmul_init(cb_xn, cb_wdi);
        cb_reserve_back(cb_dpart, ndi);
        for (uint32_t j0 = 0; j0 < ndi; j0 += dst_tiles) {
            const uint32_t m = (ndi - j0) < dst_tiles ? (ndi - j0) : dst_tiles;
            tile_regs_acquire();
            for (uint32_t i = 0; i < tpc; ++i) {
                for (uint32_t j = 0; j < m; ++j) {
                    matmul_tiles(cb_xn, cb_wdi, i, i * ndi + j0 + j, j);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < m; ++j) {
                pack_tile(j, cb_dpart);
            }
            tile_regs_release();
        }
        cb_push_back(cb_dpart, ndi);
        cb_pop_front(cb_xn, tpc);
        cb_pop_front(cb_wdi, tpc * ndi);
    }
}

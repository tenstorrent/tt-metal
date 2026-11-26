// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Hyper-connection stream norm (tt/fused/hc_stream_norm.py), compute (fp32 dest), per unit (one tile row of one stream,
// hidden_tiles tiles held in cb_x): the steps of hc_read's stream norm (kernels/hc_read/norm_compute.cpp 1-3) on one
// core:
//   1. x^2 in fp32, chunk tiles at a time, row-summed into a running fp32 column tile (cb_acc);
//   2. after the last chunk: 1 / sqrt(sum / H + eps) -> cb_r;
//   3. xn = (x * 1/rms) * scale, the scale (fp32, row 0) broadcast along the rows, bf16 once -> cb_out.
// Named compile-time args: cb_x, cb_w, cb_scaler, cb_sq, cb_acc, cb_r, cb_t, cb_out, hidden_tiles, chunk, grid_y,
// inv_h (fp32 bits of 1 / H), eps (fp32 bits).
// Common runtime args: 0 units per core, 1 cores with one more (this core's count as in the reader).

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"

using namespace ckernel;
namespace ckl = compute_kernel_lib;

void kernel_main() {
    constexpr uint32_t cb_x = get_named_compile_time_arg_val("cb_x");
    constexpr uint32_t cb_w = get_named_compile_time_arg_val("cb_w");
    constexpr uint32_t cb_scaler = get_named_compile_time_arg_val("cb_scaler");
    constexpr uint32_t cb_sq = get_named_compile_time_arg_val("cb_sq");
    constexpr uint32_t cb_acc = get_named_compile_time_arg_val("cb_acc");
    constexpr uint32_t cb_r = get_named_compile_time_arg_val("cb_r");
    constexpr uint32_t cb_t = get_named_compile_time_arg_val("cb_t");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
    constexpr uint32_t chunk = get_named_compile_time_arg_val("chunk");
    constexpr uint32_t grid_y = get_named_compile_time_arg_val("grid_y");
    constexpr uint32_t inv_h = get_named_compile_time_arg_val("inv_h");
    constexpr uint32_t eps = get_named_compile_time_arg_val("eps");
    constexpr uint32_t chunks = hidden_tiles / chunk;  // hc_stream_norm.py picks chunk | hidden_tiles
    const uint32_t units_base = get_common_arg_val<uint32_t>(0);
    const uint32_t units_extra = get_common_arg_val<uint32_t>(1);
    const uint32_t core_index = get_absolute_logical_x() * grid_y + get_absolute_logical_y();
    const uint32_t units = units_base + (core_index < units_extra ? 1 : 0);

    binary_op_init_common(cb_x, cb_x, cb_sq);
    for (uint32_t u = 0; u < units; ++u) {
        // 1-2. Sum of squares, chunk by chunk into cb_acc, then 1 / rms on the last chunk -> cb_r.
        for (uint32_t k = 0; k < chunks; ++k) {
            cb_wait_front(cb_x, (k + 1) * chunk);
            reconfig_data_format(cb_x, cb_x);
            pack_reconfig_data_format(cb_sq);
            mul_tiles_init(cb_x, cb_x);
            cb_reserve_back(cb_sq, chunk);
            for (uint32_t i = 0; i < chunk; ++i) {
                const uint32_t t = k * chunk + i;
                tile_regs_acquire();
                mul_tiles(cb_x, cb_x, t, t, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_sq);
                tile_regs_release();
            }
            cb_push_back(cb_sq, chunk);
            if (k + 1 < chunks) {
                ckl::reduce<
                    PoolType::SUM,
                    ReduceDim::REDUCE_ROW,
                    cb_sq,
                    cb_scaler,
                    cb_acc,
                    ckl::ReduceInputPolicy::BulkWaitBulkPop,
                    ckl::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
                    ReduceFp32Mode::Fast>(
                    ckl::ReduceInputBlockShape::row(chunk),
                    ckl::ReduceInputMemoryLayout::contiguous(),
                    ckl::Accumulate::at(cb_acc, k));
            } else {
                ckl::reduce<
                    PoolType::SUM,
                    ReduceDim::REDUCE_ROW,
                    cb_sq,
                    cb_scaler,
                    cb_r,
                    ckl::ReduceInputPolicy::BulkWaitBulkPop,
                    ckl::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
                    ReduceFp32Mode::Fast>(
                    ckl::ReduceInputBlockShape::row(chunk),
                    ckl::ReduceInputMemoryLayout::contiguous(),
                    ckl::Accumulate::at(cb_acc, k),
                    [](uint32_t dst) {
                        binop_with_scalar_tile_init();
                        mul_unary_tile(dst, inv_h);
                        add_unary_tile(dst, eps);
                        rsqrt_tile_init();
                        rsqrt_tile<true>(dst);
                    });
            }
        }

        // 3. xn = (x * 1/rms) * scale: fp32 in between, bf16 once.
        cb_wait_front(cb_r, 1);
        for (uint32_t k = 0; k < chunks; ++k) {
            reconfig_data_format(cb_x, cb_r);
            pack_reconfig_data_format(cb_t);
            mul_bcast_cols_init_short(cb_x, cb_r);
            cb_reserve_back(cb_t, chunk);
            for (uint32_t i = 0; i < chunk; ++i) {
                tile_regs_acquire();
                mul_tiles_bcast_cols(cb_x, cb_r, k * chunk + i, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_t);
                tile_regs_release();
            }
            cb_push_back(cb_t, chunk);

            cb_wait_front(cb_t, chunk);
            cb_wait_front(cb_w, chunk);
            reconfig_data_format(cb_t, cb_w);
            pack_reconfig_data_format(cb_out);
            mul_bcast_rows_init_short(cb_t, cb_w);
            cb_reserve_back(cb_out, chunk);
            for (uint32_t i = 0; i < chunk; ++i) {
                tile_regs_acquire();
                mul_tiles_bcast_rows(cb_t, cb_w, i, i, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_out);
                tile_regs_release();
            }
            cb_push_back(cb_out, chunk);
            cb_pop_front(cb_t, chunk);
            cb_pop_front(cb_w, chunk);
        }
        cb_pop_front(cb_x, hidden_tiles);
        cb_pop_front(cb_r, 1);
    }
}

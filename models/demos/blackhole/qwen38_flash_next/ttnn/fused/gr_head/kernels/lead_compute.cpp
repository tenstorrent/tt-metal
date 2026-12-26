// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// A lead of the GR head (lead c: residual branch c, partial column tiles c x columns ..), 32-bit dest:
//   1. stats of branch c: x*x packed fp32, the row reduce against the 1.0 scaler, packed bf16 (the chain's stats tile),
//      the residual kept (gr_recip_last/kernels/stats_u_recip_compute.cpp phase 1);
//   2. u = x * gamma/4, packed bf16 twice (the down helpers' multicast row, and kept for 4);
//   3. after the gather: recip_b = rsqrt(mean_b + eps) for every branch b from its four rank stats tiles (the AVG
//      reduce of norm_compute.cpp), packed fp32;
//   4. the low-rank row for the core's columns: S_b = sum over ranks of P_b (rank order), Q_b = S_b x recip_b (column
//      broadcast), P = sum over branches of Q_b (branch order), RNE to bf16, then silu (the low rank) and, for the tile
//      holding the injection columns, 2 x sigmoid (lowrank_compute.cpp's tail);
//   5. normalized = u x recip_c, packed bf16 for the gate helpers.
// The rsqrt comes after the cross-chip sum: P = sum_b recip_b sum_rank P_b is the re-associated form of the chain's
// sum_rank sum_b recip_b P_b (tier 2).
// Compile-time args: 0 width tiles, 1 devices, 2 branches, 3 columns, 4 injection column (local index; >= columns:
//   none), then the CBs: 5 residual, 6 gamma, 7 stats scaler, 8 x^2, 9 stats out, 10 u (multicast), 11 u kept, 12 stats
//   gathered, 13 avg scaler, 14 eps, 15 var, 16 recip, 17 partials, 18 zero, 19 S, 20 Q, 21 staged, 22 low rank,
//   23 injection, 24 normalized.  Runtime arg 0: the lead index c.

#include <cstdint>

#define BCAST_LLKOP EltwiseBinaryType::ELWMUL
#define BCAST_DIM BroadcastType::COL

#include "api/compute/reduce.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/layernorm.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"

constexpr uint32_t width_tiles = get_compile_time_arg_val(0);
constexpr uint32_t devices = get_compile_time_arg_val(1);
constexpr uint32_t branches = get_compile_time_arg_val(2);
constexpr uint32_t columns = get_compile_time_arg_val(3);
constexpr uint32_t inject = get_compile_time_arg_val(4);
constexpr uint32_t c_res = get_compile_time_arg_val(5);
constexpr uint32_t c_gamma = get_compile_time_arg_val(6);
constexpr uint32_t c_sscaler = get_compile_time_arg_val(7);
constexpr uint32_t c_x2 = get_compile_time_arg_val(8);
constexpr uint32_t c_sout = get_compile_time_arg_val(9);
constexpr uint32_t c_u = get_compile_time_arg_val(10);
constexpr uint32_t c_ukeep = get_compile_time_arg_val(11);
constexpr uint32_t c_stats = get_compile_time_arg_val(12);
constexpr uint32_t c_avg = get_compile_time_arg_val(13);
constexpr uint32_t c_eps = get_compile_time_arg_val(14);
constexpr uint32_t c_var = get_compile_time_arg_val(15);
constexpr uint32_t c_recip = get_compile_time_arg_val(16);
constexpr uint32_t c_partials = get_compile_time_arg_val(17);
constexpr uint32_t c_zero = get_compile_time_arg_val(18);
constexpr uint32_t c_s = get_compile_time_arg_val(19);
constexpr uint32_t c_q = get_compile_time_arg_val(20);
constexpr uint32_t c_staged = get_compile_time_arg_val(21);
constexpr uint32_t c_lr = get_compile_time_arg_val(22);
constexpr uint32_t c_inj = get_compile_time_arg_val(23);
constexpr uint32_t c_nout = get_compile_time_arg_val(24);
constexpr uint32_t block_tiles = 4;
constexpr uint32_t fp32 = static_cast<uint32_t>(DataFormat::Float32);
constexpr uint32_t bf16 = static_cast<uint32_t>(DataFormat::Float16_b);
static_assert(width_tiles % block_tiles == 0 && branches <= 4, "u and normalized go in blocks of four dest tiles");

void kernel_main() {
    const uint32_t lead = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(c_res, c_sscaler, c_x2);

    // ---- 1. stats of branch c (the residual kept for 2) ----
    {
        DataflowBuffer res(c_res);
        DataflowBuffer x2(c_x2);
        DataflowBuffer scaler(c_sscaler);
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
            c_sscaler,
            c_sout,
            compute_kernel_lib::ReduceInputPolicy::BulkWaitBulkPop,
            compute_kernel_lib::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
            ReduceFp32Mode::Fast>(compute_kernel_lib::ReduceInputBlockShape::row(width_tiles));
        scaler.pop_front(1);
    }
    // ---- 2. u = x * gamma/4, packed bf16 twice ----
    {
        DataflowBuffer res(c_res);
        DataflowBuffer gamma(c_gamma);
        DataflowBuffer u_row(c_u);
        DataflowBuffer ukeep(c_ukeep);
        reconfig_data_format(c_res, c_gamma);
        pack_reconfig_data_format(c_u);
        mul_init(c_res, c_gamma);
        for (uint32_t wt = 0; wt < width_tiles; wt += block_tiles) {
            gamma.wait_front(wt + block_tiles);
            u_row.reserve_back(block_tiles);
            ukeep.reserve_back(block_tiles);
            tile_regs_acquire();
            for (uint32_t i = 0; i < block_tiles; ++i) {
                mul_tiles(c_res, c_gamma, wt + i, wt + i, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < block_tiles; ++i) {
                pack_tile(i, c_u);
            }
            for (uint32_t i = 0; i < block_tiles; ++i) {
                pack_tile(i, c_ukeep);
            }
            tile_regs_release();
            u_row.push_back(block_tiles);
            ukeep.push_back(block_tiles);
        }
        res.pop_front(width_tiles);
        gamma.pop_front(width_tiles);
    }
    // ---- 3. recip_b for every branch from its four rank stats tiles ----
    {
        DataflowBuffer avg(c_avg);
        DataflowBuffer eps(c_eps);
        DataflowBuffer var(c_var);
        DataflowBuffer recip(c_recip);
        avg.wait_front(1);
        eps.wait_front(1);
        recip.reserve_back(branches);
        for (uint32_t b = 0; b < branches; ++b) {
            reconfig_data_format(c_stats, c_avg);
            pack_reconfig_data_format(c_var);
            compute_kernel_lib::reduce<PoolType::AVG, ReduceDim::REDUCE_ROW, c_stats, c_avg, c_var>(
                compute_kernel_lib::ReduceInputBlockShape::row(devices));
            var.wait_front(1);
            reconfig_data_format(c_var, c_eps);
            pack_reconfig_data_format(c_recip);
            add_init(c_var, c_eps);
            tile_regs_acquire();
            add_tiles(c_var, c_eps, 0, 0, 0);
            rsqrt_tile_init();
            rsqrt_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, c_recip);
            tile_regs_release();
            var.pop_front(1);
        }
        recip.push_back(branches);
        avg.pop_front(1);
        eps.pop_front(1);
    }
    // ---- 4. the low-rank row for this core's columns ----
    {
        DataflowBuffer partials(c_partials);
        DataflowBuffer zero(c_zero);
        DataflowBuffer recip(c_recip);
        DataflowBuffer s(c_s);
        DataflowBuffer q(c_q);
        DataflowBuffer staged(c_staged);
        constexpr uint32_t per_column = branches * devices;
        partials.wait_front(columns * per_column);
        zero.wait_front(1);
        recip.wait_front(branches);
        for (uint32_t t = 0; t < columns; ++t) {
            reconfig_data_format(c_partials, c_zero);
            pack_reconfig_data_format(c_s);
            add_init(c_partials, c_zero, true);
            tile_regs_acquire();
            for (uint32_t b = 0; b < branches; ++b) {
                for (uint32_t r = 0; r < devices; ++r) {
                    add_tiles(c_partials, c_zero, t * per_column + b * devices + r, 0, b);
                }
            }
            tile_regs_commit();
            s.reserve_back(branches);
            tile_regs_wait();
            for (uint32_t b = 0; b < branches; ++b) {
                pack_tile(b, c_s);
            }
            tile_regs_release();
            s.push_back(branches);

            s.wait_front(branches);
            reconfig_data_format(c_s, c_recip);
            pack_reconfig_data_format(c_q);
            mul_bcast_cols_init(c_s, c_recip);
            tile_regs_acquire();
            for (uint32_t b = 0; b < branches; ++b) {
                mul_tiles_bcast_cols(c_s, c_recip, b, b, b);
            }
            tile_regs_commit();
            q.reserve_back(branches);
            tile_regs_wait();
            for (uint32_t b = 0; b < branches; ++b) {
                pack_tile(b, c_q);
            }
            tile_regs_release();
            q.push_back(branches);
            s.pop_front(branches);

            q.wait_front(branches);
            reconfig_data_format(c_q, c_zero);
            pack_reconfig_data_format(c_staged);
            add_init(c_q, c_zero, true);
            tile_regs_acquire();
            for (uint32_t b = 0; b < branches; ++b) {
                add_tiles(c_q, c_zero, b, 0, 0);
            }
            typecast_tile_init<fp32, bf16>();
            typecast_tile<fp32, bf16>(0);
            tile_regs_commit();
            staged.reserve_back(1);
            tile_regs_wait();
            pack_tile(0, c_staged);
            tile_regs_release();
            staged.push_back(1);
            q.pop_front(branches);
        }
        partials.pop_front(columns * per_column);
        zero.pop_front(1);
    }
    {
        DataflowBuffer staged(c_staged);
        DataflowBuffer lr(c_lr);
        DataflowBuffer inj(c_inj);
        staged.wait_front(columns);
        reconfig_data_format_srca(c_q, c_staged);
        copy_init(c_staged);
        silu_tile_init();
        for (uint32_t t = 0; t < columns; ++t) {
            tile_regs_acquire();
            copy_tile(c_staged, t, 0);
            silu_tile<false>(0);
            tile_regs_commit();
            lr.reserve_back(1);
            tile_regs_wait();
            pack_reconfig_data_format(c_lr);
            pack_tile(0, c_lr);
            tile_regs_release();
            lr.push_back(1);
        }
        if constexpr (inject < columns) {
            tile_regs_acquire();
            copy_tile(c_staged, inject, 0);
            sigmoid_tile_init<false>();
            sigmoid_tile<VectorMode::RC, false, false>(0);
            binop_with_scalar_tile_init();
            mul_unary_tile<true>(0, 0x40000000u);
            tile_regs_commit();
            inj.reserve_back(1);
            tile_regs_wait();
            pack_reconfig_data_format(c_inj);
            pack_tile(0, c_inj);
            tile_regs_release();
            inj.push_back(1);
        }
        staged.pop_front(columns);
    }
    // ---- 5. normalized = u x recip_c ----
    {
        DataflowBuffer ukeep(c_ukeep);
        DataflowBuffer recip(c_recip);
        DataflowBuffer nout(c_nout);
        reconfig_data_format(c_ukeep, c_recip);
        pack_reconfig_data_format(c_nout);
        mul_bcast_cols_init(c_ukeep, c_recip);
        for (uint32_t wt = 0; wt < width_tiles; wt += block_tiles) {
            ukeep.wait_front(block_tiles);
            nout.reserve_back(block_tiles);
            tile_regs_acquire();
            for (uint32_t i = 0; i < block_tiles; ++i) {
                mul_tiles_bcast_cols(c_ukeep, c_recip, i, lead, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < block_tiles; ++i) {
                pack_tile(i, c_nout);
            }
            tile_regs_release();
            nout.push_back(block_tiles);
            ukeep.pop_front(block_tiles);
        }
        recip.pop_front(branches);
    }
}

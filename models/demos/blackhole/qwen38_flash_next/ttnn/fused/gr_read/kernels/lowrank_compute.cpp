// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// GR read stage 3a, low_rank_tiles low-rank column tiles per core: the gathered fp32 partials of the `devices` devices
// summed with the zero tile in device order (reduce_nc.cpp), RNE typecast to bf16 in the dest, staged bf16, then the
// bf16-dest silu of each tile (unary silu on a bf16 tensor) and, for the injection tile, the bf16-dest sigmoid times 2.
// CBs: 0 partials (fp32, low_rank_tiles x devices, device-minor), 1 zero (fp32, 1), 2 staged bf16 (low_rank_tiles),
// 16 low rank (bf16, low_rank_tiles), 17 injection (bf16, 1).  Compile-time args: 0 low_rank_tiles, 1 devices, 2 the
// local index of the injection tile (>= low_rank_tiles: none), 3 the low-rank cb, 4 the injection cb.

#include <cstdint>

#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/dataflow/dataflow_buffer.h"

#ifdef GR_ROW0_SFPU
// QWEN38_GR_ROW0: only row 0 of each tile carries data (gr_rows.h), so the SFPU ops run on faces 0 and 1 only
#define GR_SFPU_VM VectorMode::R
#else
#define GR_SFPU_VM VectorMode::RC
#endif
#ifndef GR_SFPU_ITER
// SFPU iterations per face (each covers 4 rows x 8 columns): 2 = rows 0-3, enough when only row 0 carries data
#define GR_SFPU_ITER 8
#endif

void kernel_main() {
    constexpr uint32_t low_rank_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t devices = get_compile_time_arg_val(1);
    constexpr uint32_t inject = get_compile_time_arg_val(2);
    constexpr uint32_t c_pg = 0;
    constexpr uint32_t c_zero = 1;
    constexpr uint32_t c_q = 2;
    constexpr uint32_t c_lr = get_compile_time_arg_val(3);
    constexpr uint32_t c_inj = get_compile_time_arg_val(4);
    constexpr uint32_t fp32 = static_cast<uint32_t>(DataFormat::Float32);
    constexpr uint32_t bf16 = static_cast<uint32_t>(DataFormat::Float16_b);

    compute_kernel_hw_startup(c_pg, c_zero, c_q);
    DataflowBuffer pg(c_pg);
    DataflowBuffer zero(c_zero);
    DataflowBuffer staged(c_q);
    DataflowBuffer lr(c_lr);
    DataflowBuffer inj(c_inj);

    {
        zero.wait_front(1);
        pg.wait_front(low_rank_tiles * devices);
        for (uint32_t t = 0; t < low_rank_tiles; ++t) {
            add_init(c_pg, c_zero, true);
            reconfig_data_format(c_pg, c_zero);
            tile_regs_acquire();
            for (uint32_t d = 0; d < devices; ++d) {
                add_tiles(c_pg, c_zero, t * devices + d, 0, 0);
            }
            typecast_tile_init<fp32, bf16>();
            typecast_tile<fp32, bf16>(0);
            tile_regs_commit();
            staged.reserve_back(1);
            tile_regs_wait();
            pack_reconfig_data_format(c_q);
            pack_tile(0, c_q);
            tile_regs_release();
            staged.push_back(1);
        }
        pg.pop_front(low_rank_tiles * devices);
        zero.pop_front(1);
    }

    {
        staged.wait_front(low_rank_tiles);
        reconfig_data_format_srca(c_pg, c_q);
        copy_init(c_q);
        silu_tile_init();
        for (uint32_t t = 0; t < low_rank_tiles; ++t) {
            tile_regs_acquire();
            copy_tile(c_q, t, 0);
#ifdef GR_ROW0_SFPU
            MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, false, calculate_silu, (false, GR_SFPU_ITER), 0, VectorMode::R));
#else
            silu_tile<false>(0);
#endif
            tile_regs_commit();
            lr.reserve_back(1);
            tile_regs_wait();
            pack_reconfig_data_format(c_lr);
            pack_tile(0, c_lr);
            tile_regs_release();
            lr.push_back(1);
        }
        if constexpr (inject < low_rank_tiles) {
            tile_regs_acquire();
            copy_tile(c_q, inject, 0);
            sigmoid_tile_init<false>();
            sigmoid_tile<GR_SFPU_VM, false, false, GR_SFPU_ITER>(0);
            binop_with_scalar_tile_init();
#ifdef GR_ROW0_SFPU
            MATH(SFPU_UNARY_CALL(
                DST_SYNC_MODE,
                true,
                calculate_binop_with_scalar,
                (APPROX, MUL_UNARY, GR_SFPU_ITER, true),
                0,
                VectorMode::R,
                0x40000000u));
#else
            mul_unary_tile<true>(0, 0x40000000u, GR_SFPU_VM);
#endif
            tile_regs_commit();
            inj.reserve_back(1);
            tile_regs_wait();
            pack_reconfig_data_format(c_inj);
            pack_tile(0, c_inj);
            tile_regs_release();
            inj.push_back(1);
        }
        staged.pop_front(low_rank_tiles);
    }
}

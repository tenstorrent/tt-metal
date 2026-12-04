// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// a36 "rtw" (a36_kernels.route_weights): MultiHeadMoE.route()'s tail after top-k, per row-tile unit:
//   probs = scores * mask                         (fp32 SFPU multiply, as ttnn.multiply)
//   denom = clamp(sum_e probs, min = 1e-12)       (fp32 SFPU adds over the ET tiles, lanes folded as
//                                                  compute_sumsq.cpp; ttnn.sum's reduce rounds otherwise)
//   out   = probs / denom * route_scale           (fp32 SFPU divide with the column broadcast, scalar multiply)
// Operands enter dest by fp32 unpack-to-dest copies (exact). Dest: full sync (8 fp32 tiles).

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/clamp.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/transpose_dest.h"
#include "api/compute/copy_dest_rows.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

namespace {
constexpr uint32_t CB_S = get_compile_time_arg_val(0);
constexpr uint32_t CB_M = get_compile_time_arg_val(1);
constexpr uint32_t CB_D = get_compile_time_arg_val(2);
constexpr uint32_t CB_OUT = get_compile_time_arg_val(3);
constexpr uint32_t ET = get_compile_time_arg_val(4);
constexpr uint32_t MIN_BITS = get_compile_time_arg_val(5);
constexpr uint32_t MAX_BITS = get_compile_time_arg_val(6);
constexpr uint32_t SCALE_BITS = get_compile_time_arg_val(7);
constexpr uint32_t D_ACC = 0, D_A = 1, D_T = 2;

FORCE_INLINE void copy_c(uint32_t cb, uint32_t i, uint32_t d) {
    copy_init(cb);
    copy_tile(cb, i, d);
}

FORCE_INLINE void add_scratch() {
    add_binary_tile_init();
    add_binary_tile(D_ACC, D_T, D_ACC);
}

// compute_sumsq.cpp's fold: column 0 of D_ACC = the sum over its 32 columns
FORCE_INLINE void fold_lanes() {
    transpose_dest_init<true, true>();
    transpose_dest<true, true>(D_ACC);
    copy_dest_values_init();
    for (uint32_t band = 0; band < 4; ++band) {
        copy_dest_rows(D_T, band, D_ACC, band + 4);
    }
    add_scratch();
    copy_dest_values_init();
    copy_dest_rows(D_T, 0, D_ACC, 2);
    copy_dest_rows(D_T, 1, D_ACC, 3);
    add_scratch();
    copy_dest_values_init();
    copy_dest_rows(D_T, 0, D_ACC, 1);
    add_scratch();
    copy_dest_values_init();
    copy_dest_row(D_T, 0, D_ACC, 2);
    copy_dest_row(D_T, 1, D_ACC, 3);
    add_scratch();
    copy_dest_values_init();
    copy_dest_row(D_T, 0, D_ACC, 1);
    add_scratch();
    transpose_dest_init<true, true>();
    transpose_dest<true, true>(D_ACC);
}
}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(CB_S, CB_OUT);
    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    constexpr uint32_t BASE = MHC_TOTAL / MHC_NCORES, REM = MHC_TOTAL % MHC_NCORES;
    const uint32_t count = BASE + (core_i < REM ? 1 : 0);
    CircularBuffer cbs(CB_S), cbm(CB_M), cbd(CB_D), cbo(CB_OUT);
#if RT_MODE == 1 || RT_MODE == 2
    // mode 1 (probs): out = scores * mask; mode 2 (weights): out = probs / bcast_col(denom) * scale (denom: CB_M,
    // ttnn.sum + clamp of mode 1's output). Each the ttnn op's fp32 SFPU arithmetic: bit-identical.
    for (uint32_t u = 0; u < count; ++u) {
        cbs.wait_front(ET);
        cbm.wait_front(RT_MODE == 1 ? ET : 1);
        for (uint32_t c = 0; c < ET; ++c) {
            tile_regs_acquire();
            copy_c(CB_S, c, D_ACC);
            if constexpr (RT_MODE == 1) {
                copy_c(CB_M, c, D_A);
                mul_binary_tile_init();
                mul_binary_tile(D_ACC, D_A, D_ACC);
            } else {
                unary_bcast_init<BroadcastType::COL>(CB_M);
                unary_bcast<BroadcastType::COL>(CB_M, 0, D_A);
                unary_bcast_uninit<BroadcastType::COL>(CB_M);
                div_binary_tile_init();
                div_binary_tile(D_ACC, D_A, D_ACC);
                binop_with_scalar_tile_init();
                mul_unary_tile(D_ACC, SCALE_BITS);
            }
            tile_regs_commit();
            tile_regs_wait();
            cbo.reserve_back(1);
            pack_tile(D_ACC, CB_OUT);
            cbo.push_back(1);
            tile_regs_release();
        }
        cbs.pop_front(ET);
        cbm.pop_front(RT_MODE == 1 ? ET : 1);
    }
    return;
#endif
    for (uint32_t u = 0; u < count; ++u) {
        cbs.wait_front(ET);
        cbm.wait_front(ET);
        // denominator
        tile_regs_acquire();
        for (uint32_t c = 0; c < ET; ++c) {
            copy_c(CB_S, c, D_A);
            copy_c(CB_M, c, D_T);
            mul_binary_tile_init();
            if (c == 0) {
                mul_binary_tile(D_A, D_T, D_ACC);
            } else {
                mul_binary_tile(D_A, D_T, D_A);
                add_binary_tile_init();
                add_binary_tile(D_ACC, D_A, D_ACC);
            }
        }
#if RT_MODE == 3
        // a68: ttnn.sum(dim=-1)'s own fp32 path (reduce_multi_core_w, use_sfpu_fp32_sum): the running sum above
        // (tile 0, then + tile c, c = 1 .. ET - 1, the same add_binary_tile order), then sfpu_reduce ROW SUM
        // (column 0 = the row sums). Bit-identical to route_probs + ttnn.sum + ttnn.clamp + route_divide.
        sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
        sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(D_ACC, 1, 1);
#else
        fold_lanes();
#endif
        clamp_tile_init();
        clamp_tile(D_ACC, MIN_BITS, MAX_BITS);
        tile_regs_commit();
        tile_regs_wait();
        cbd.reserve_back(1);
        pack_tile(D_ACC, CB_D);
        cbd.push_back(1);
        tile_regs_release();
        cbd.wait_front(1);
        // weights
        for (uint32_t c = 0; c < ET; ++c) {
            tile_regs_acquire();
            copy_c(CB_S, c, D_ACC);
            copy_c(CB_M, c, D_A);
            mul_binary_tile_init();
            mul_binary_tile(D_ACC, D_A, D_ACC);
            unary_bcast_init<BroadcastType::COL>(CB_D);
            unary_bcast<BroadcastType::COL>(CB_D, 0, D_A);
            unary_bcast_uninit<BroadcastType::COL>(CB_D);
            div_binary_tile_init();
            div_binary_tile(D_ACC, D_A, D_ACC);
            binop_with_scalar_tile_init();
            mul_unary_tile(D_ACC, SCALE_BITS);
            tile_regs_commit();
            tile_regs_wait();
            cbo.reserve_back(1);
            pack_tile(D_ACC, CB_OUT);
            cbo.push_back(1);
            tile_regs_release();
        }
        cbd.pop_front(1);
        cbs.pop_front(ET);
        cbm.pop_front(ET);
    }
}

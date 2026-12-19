// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// mhc_stats.mhc_fincoef: compute_mhc_stats_fin.cpp then compute_mhc_coef.cpp per row tile, the finished ss / p
// tiles passed through L1 (CB_IN, fp32, exact) instead of DRAM: the same tile ops, bit-identical.
// U = 2 (one projection tile). Dest: full sync (8 fp32 tiles).
// MHC_SK: then the row tile's Sinkhorn normalisation (compute_mhc_sinkhorn.cpp's steps, its two half token-tiles as
// one batch) from the logits the writer hands back (CB_IN_MM / CB_IN_CP), the bf16 h_res packed to CB_OUT.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/transpose_dest.h"
#include "api/compute/copy_dest_rows.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"
#ifdef MHC_SK
#include "api/compute/matmul.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/exp.h"
#endif

namespace {
constexpr uint32_t CB_P = get_compile_time_arg_val(0);
constexpr uint32_t CB_C = get_compile_time_arg_val(1);
constexpr uint32_t CB_IN = get_compile_time_arg_val(2);
constexpr uint32_t CB_RS = get_compile_time_arg_val(3);
constexpr uint32_t CB_H = get_compile_time_arg_val(4);
constexpr uint32_t CB_HP = get_compile_time_arg_val(5);
constexpr uint32_t NQ = get_compile_time_arg_val(6);
constexpr uint32_t NC = get_compile_time_arg_val(7);
constexpr uint32_t U = 2;
constexpr uint32_t C_INV = 0, C_EPS = 1, C_SCALE = 2, C_BIAS = 3, C_FACTOR = 4;
constexpr uint32_t C_SRES = 5, C_BRES = 6;
constexpr uint32_t CB_HR = get_compile_time_arg_val(8);
constexpr uint32_t D_ACC = 0, D_T = U;
#ifdef MHC_SK
constexpr uint32_t F32 = static_cast<uint32_t>(DataFormat::Float32);
constexpr uint32_t BF16 = static_cast<uint32_t>(DataFormat::Float16_b);
constexpr uint32_t CB_IN_MM = get_compile_time_arg_val(9);
constexpr uint32_t CB_IN_CP = get_compile_time_arg_val(10);
constexpr uint32_t CB_K = get_compile_time_arg_val(11);
constexpr uint32_t CB_A_MM = get_compile_time_arg_val(12);
constexpr uint32_t CB_A_CP = get_compile_time_arg_val(13);
constexpr uint32_t CB_OUT = get_compile_time_arg_val(14);
constexpr uint32_t STEPS = get_compile_time_arg_val(15);  // 2 * iterations
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(16);
constexpr uint32_t BATCH = 2;  // the row tile's two half token-tiles
#include "sinkhorn_steps.inc"
#endif

FORCE_INLINE void copy_c(uint32_t cb, uint32_t i, uint32_t d) {
    copy_init(cb);
    copy_tile(cb, i, d);
}

FORCE_INLINE void add_scratch() {
    add_binary_tile_init();
    add_binary_tile(D_ACC, D_T, D_ACC);
}
}  // namespace
constexpr uint32_t TC_FP32 = static_cast<uint32_t>(DataFormat::Float32);
constexpr uint32_t TC_BF16 = static_cast<uint32_t>(DataFormat::Float16_b);

void kernel_main() {
    compute_kernel_hw_startup(CB_P, CB_H);
    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    const uint32_t count = MHC_TOTAL / MHC_NCORES + (core_i < MHC_TOTAL % MHC_NCORES ? 1 : 0);
    CircularBuffer cbp(CB_P), cbc(CB_C), cbin(CB_IN), cbrs(CB_RS), cbh(CB_H), cbhp(CB_HP);
    cbc.wait_front(NC);
#ifdef MHC_SK
    CircularBuffer cbk(CB_K);
    cbk.wait_front(2);  // tile 0: column sums, tile 1: row sums
#endif
    for (uint32_t t = 0; t < count; ++t) {
        // ---- compute_mhc_stats_fin.cpp
#ifdef MHC_SK
        reconfig_data_format(CB_P, CB_P);  // the startup's source formats (the Sinkhorn's matmul changed them)
#endif
        tile_regs_acquire();
        for (uint32_t q = 0; q < NQ; ++q) {
            cbp.wait_front(U);
            for (uint32_t i = 0; i < U; ++i) {
                copy_init(CB_P);
                copy_tile(CB_P, i, q == 0 ? i : D_T);
                if (q != 0) {
                    add_binary_tile_init();
                    add_binary_tile(i, D_T, i);
                }
            }
            cbp.pop_front(U);
        }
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
        tile_regs_commit();
        tile_regs_wait();
        cbin.reserve_back(U);
        pack_reconfig_data_format(CB_IN);
        for (uint32_t i = 0; i < U; ++i) {
            pack_tile<true>(i, CB_IN, i);
        }
        cbin.push_back(U);
        tile_regs_release();
        // ---- compute_mhc_coef.cpp
        cbin.wait_front(2);
        tile_regs_acquire();
        copy_c(CB_IN, 0, 0);
        copy_c(CB_C, C_INV, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        copy_c(CB_C, C_EPS, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        rsqrt_tile_init();
        rsqrt_tile<RsqrtMode::Default>(0);
        tile_regs_commit();
        tile_regs_wait();
        cbrs.reserve_back(1);
        pack_reconfig_data_format(CB_RS);
        pack_tile(0, CB_RS);
        cbrs.push_back(1);
        tile_regs_release();
        cbrs.wait_front(1);
        tile_regs_acquire();
        copy_c(CB_IN, 1, 0);
        unary_bcast_init<BroadcastType::COL>(CB_RS);
        unary_bcast<BroadcastType::COL>(CB_RS, 0, 1);
        unary_bcast_uninit<BroadcastType::COL>(CB_RS);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        copy_c(CB_C, C_SRES, 2);
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 3);
        copy_c(CB_C, C_BRES, 2);
        add_binary_tile_init();
        add_binary_tile(3, 2, 3);
        copy_c(CB_C, C_SCALE, 2);
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 1);
        copy_c(CB_C, C_BIAS, 2);
        add_binary_tile_init();
        add_binary_tile(1, 2, 1);
        sigmoid_tile_init<false>();
        sigmoid_tile<VectorMode::RC, false>(1);
        copy_c(CB_C, C_FACTOR, 2);
        mul_binary_tile_init();
        mul_binary_tile(1, 2, 1);
        typecast_tile_init<TC_FP32, TC_BF16>();
        typecast_tile<TC_FP32, TC_BF16>(1);
        tile_regs_commit();
        tile_regs_wait();
        cbh.reserve_back(1);
        pack_reconfig_data_format(CB_H);
        pack_tile(0, CB_H);
        cbh.push_back(1);
        cbhp.reserve_back(1);
        pack_reconfig_data_format(CB_HP);
        pack_tile(1, CB_HP);
        cbhp.push_back(1);
        CircularBuffer cbhr(CB_HR);
        cbhr.reserve_back(1);
        pack_reconfig_data_format(CB_HR);
        pack_tile(3, CB_HR);
        cbhr.push_back(1);
        tile_regs_release();
        cbrs.pop_front(1);
        cbin.pop_front(2);
#ifdef MHC_SK
        // ---- compute_mhc_sinkhorn.cpp, the two halves of this row tile
        reconfig_data_format_srcb(CB_K);
        for (uint32_t b = 0; b < BATCH; ++b) {
            logits_to_m();
        }
        for (uint32_t k = 0; k < STEPS; ++k) {
            step(BATCH, k & 1, k + 1 == STEPS);
        }
#endif
    }
#ifdef MHC_SK
    cbk.pop_front(2);
#endif
    cbc.pop_front(NC);
}

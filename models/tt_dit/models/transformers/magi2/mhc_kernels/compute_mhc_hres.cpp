// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 mHC h_res (mhc_stats.mhc_hres): ops_magi2.MHCSinkhorn(fused=True) + the bf16 rounding, per row tile, with
// the same LLK calls as the ttnn ops it replaces:
//   x = x * scale + bias                       (SFPU fp32, as ttnn.multiply / ttnn.add)
//   m = exp(x - bcast_col(max_row(x)))         (FPU GMPOOL row max as ttnn.max's fp32 fast path; SFPU sub, exp)
//   STEPS x (m = m / (m @ K_k + eps))          (compute_mhc_sinkhorn.cpp)
//   out = bf16(m)                              (typecast)
// Checked bitwise against the ttnn ops by the caller (PreviewLayer._h_res) before use.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/bcast.h"
#include "api/compute/matmul.h"
#include "api/compute/reduce.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"

namespace {
constexpr uint32_t CB_X = get_compile_time_arg_val(0);
constexpr uint32_t CB_C = get_compile_time_arg_val(1);
constexpr uint32_t CB_ONE = get_compile_time_arg_val(2);
constexpr uint32_t CB_K = get_compile_time_arg_val(3);
constexpr uint32_t CB_M0R = get_compile_time_arg_val(4);
constexpr uint32_t CB_M0C = get_compile_time_arg_val(5);
constexpr uint32_t CB_MX = get_compile_time_arg_val(6);
constexpr uint32_t CB_A_MM = get_compile_time_arg_val(7);
constexpr uint32_t CB_A_CP = get_compile_time_arg_val(8);
constexpr uint32_t CB_OUT = get_compile_time_arg_val(9);
constexpr uint32_t STEPS = get_compile_time_arg_val(10);
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(11);
constexpr uint32_t TC_FP32 = static_cast<uint32_t>(DataFormat::Float32);
constexpr uint32_t TC_BF16 = static_cast<uint32_t>(DataFormat::Float16_b);
constexpr uint32_t D_M = 0, D_S = 1;

FORCE_INLINE void push2(uint32_t d, uint32_t cb_a, uint32_t cb_b) {
    CircularBuffer a(cb_a), b(cb_b);
    a.reserve_back(1);
    pack_tile(d, cb_a);
    a.push_back(1);
    b.reserve_back(1);
    pack_tile(d, cb_b);
    b.push_back(1);
}
}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(CB_A_MM, CB_K, CB_A_MM);
    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    const uint32_t count = MHC_TOTAL / MHC_NCORES + (core_i < MHC_TOTAL % MHC_NCORES ? 1 : 0);
    CircularBuffer cbx(CB_X), cbc(CB_C), cbone(CB_ONE), cbk(CB_K), cbm0r(CB_M0R), cbm0c(CB_M0C), cbmx(CB_MX),
        cbamm(CB_A_MM), cbacp(CB_A_CP), cbo(CB_OUT);
    cbc.wait_front(2);
    cbone.wait_front(1);
    cbk.wait_front(2);
    for (uint32_t t = 0; t < count; ++t) {
        // x * scale + bias
        cbx.wait_front(1);
        tile_regs_acquire();
        copy_init(CB_X);
        copy_tile(CB_X, 0, D_M);
        copy_init(CB_C);
        copy_tile(CB_C, 0, D_S);
        mul_binary_tile_init();
        mul_binary_tile(D_M, D_S, D_M);
        copy_init(CB_C);
        copy_tile(CB_C, 1, D_S);
        add_binary_tile_init();
        add_binary_tile(D_M, D_S, D_M);
        tile_regs_commit();
        tile_regs_wait();
        push2(D_M, CB_M0R, CB_M0C);
        tile_regs_release();
        cbx.pop_front(1);
        // row max
        cbm0r.wait_front(1);
        tile_regs_acquire();
        reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_M0R, CB_ONE, CB_MX);
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_M0R, CB_ONE, 0, 0, D_M);
        tile_regs_commit();
        tile_regs_wait();
        cbmx.reserve_back(1);
        pack_tile(D_M, CB_MX);
        cbmx.push_back(1);
        tile_regs_release();
        reduce_uninit();
        cbm0r.pop_front(1);
        // exp(x - max)
        cbm0c.wait_front(1);
        cbmx.wait_front(1);
        tile_regs_acquire();
        copy_init(CB_M0C);
        copy_tile(CB_M0C, 0, D_M);
        unary_bcast_init<BroadcastType::COL>(CB_MX);
        unary_bcast<BroadcastType::COL>(CB_MX, 0, D_S);
        unary_bcast_uninit<BroadcastType::COL>(CB_MX);
        sub_binary_tile_init();
        sub_binary_tile(D_M, D_S, D_M);
        exp_tile_init<false>();
        exp_tile<false>(D_M);
        tile_regs_commit();
        tile_regs_wait();
        push2(D_M, CB_A_MM, CB_A_CP);
        tile_regs_release();
        cbm0c.pop_front(1);
        cbmx.pop_front(1);
        // Sinkhorn steps (compute_mhc_sinkhorn.cpp); the last rounds to bf16
        for (uint32_t k = 0; k < STEPS; ++k) {
            cbamm.wait_front(1);
            cbacp.wait_front(1);
            tile_regs_acquire();
            matmul_init(CB_A_MM, CB_K);
            matmul_tiles(CB_A_MM, CB_K, 0, k & 1, D_S);
            copy_init(CB_A_CP);
            copy_tile(CB_A_CP, 0, D_M);
            binop_with_scalar_tile_init();
            add_unary_tile(D_S, EPS_BITS);
            div_binary_tile_init();
            div_binary_tile(D_M, D_S, D_M);
            if (k + 1 == STEPS) {
                typecast_tile_init<TC_FP32, TC_BF16>();
                typecast_tile<TC_FP32, TC_BF16>(D_M);
            }
            tile_regs_commit();
            cbamm.pop_front(1);
            cbacp.pop_front(1);
            tile_regs_wait();
            if (k + 1 == STEPS) {
                pack_reconfig_data_format(CB_OUT);
                cbo.reserve_back(1);
                pack_tile(D_M, CB_OUT);
                cbo.push_back(1);
                pack_reconfig_data_format(CB_A_MM);
            } else {
                push2(D_M, CB_A_MM, CB_A_CP);
            }
            tile_regs_release();
        }
    }
    cbc.pop_front(2);
    cbone.pop_front(1);
    cbk.pop_front(2);
}

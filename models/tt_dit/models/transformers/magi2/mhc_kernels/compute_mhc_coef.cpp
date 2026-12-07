// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 mHC coefficients (mhc_stats.mhc_coef), per row tile, the same SFPU ops as PreviewLayer._h's tail and _hp
// (ttnn binary_ng fp32 SFPU multiply / add, unary rsqrt / sigmoid in their precise modes, typecast):
//   rs = rsqrt(ss * (1 / dim) + eps)      (column 0)
//   h  = p * bcast_col(rs)                 -> fp32
//   hp = bf16(sigmoid(h * scale + bias) * factor)
// Operands enter dest by fp32 unpack-to-dest copies / column broadcast (exact). Dest: full sync, 8 fp32 tiles.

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
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"

namespace {
constexpr uint32_t CB_IN = get_compile_time_arg_val(0);
constexpr uint32_t CB_C = get_compile_time_arg_val(1);
constexpr uint32_t CB_RS = get_compile_time_arg_val(2);
constexpr uint32_t CB_H = get_compile_time_arg_val(3);
constexpr uint32_t CB_HP = get_compile_time_arg_val(4);
constexpr uint32_t NC = get_compile_time_arg_val(5);
constexpr uint32_t C_INV = 0, C_EPS = 1, C_SCALE = 2, C_BIAS = 3, C_FACTOR = 4;
#if COEF_RES
constexpr uint32_t C_SRES = 5, C_BRES = 6;
constexpr uint32_t CB_HR = get_compile_time_arg_val(6);
#endif
constexpr uint32_t TC_FP32 = static_cast<uint32_t>(DataFormat::Float32);
constexpr uint32_t TC_BF16 = static_cast<uint32_t>(DataFormat::Float16_b);

FORCE_INLINE void copy_c(uint32_t cb, uint32_t i, uint32_t d) {
    copy_init(cb);
    copy_tile(cb, i, d);
}
}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(CB_IN, CB_H);
    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    const uint32_t count = MHC_TOTAL / MHC_NCORES + (core_i < MHC_TOTAL % MHC_NCORES ? 1 : 0);
    CircularBuffer cbin(CB_IN), cbc(CB_C), cbrs(CB_RS), cbh(CB_H), cbhp(CB_HP);
    cbc.wait_front(NC);
#if COEF_SEL
    constexpr uint32_t M = COEF_SEL, NIN = 1 + 2 * M;
#else
    constexpr uint32_t NIN = 2;
#endif
    for (uint32_t t = 0; t < count; ++t) {
        cbin.wait_front(NIN);
        // rs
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
        // h and hp
        cbrs.wait_front(1);
        tile_regs_acquire();
#if COEF_SEL
        // a36 "coef3": select_rows: p = (p_0 * mask_0 + p_1 * mask_1) + p_2 * mask_2 (fp32 SFPU, the masks column-
        // broadcast exactly), as layers_magi2.select_rows' multiplies and adds
        for (uint32_t m = 0; m < M; ++m) {
            const uint32_t d = m == 0 ? 0 : 2;
            copy_c(CB_IN, 1 + m, d);
            unary_bcast_init<BroadcastType::COL>(CB_IN);
            unary_bcast<BroadcastType::COL>(CB_IN, 1 + M + m, 1);
            unary_bcast_uninit<BroadcastType::COL>(CB_IN);
            mul_binary_tile_init();
            mul_binary_tile(d, 1, d);
            if (m != 0) {
                add_binary_tile_init();
                add_binary_tile(0, 2, 0);
            }
        }
#else
        copy_c(CB_IN, 1, 0);
#endif
        unary_bcast_init<BroadcastType::COL>(CB_RS);
        unary_bcast<BroadcastType::COL>(CB_RS, 0, 1);
        unary_bcast_uninit<BroadcastType::COL>(CB_RS);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);  // h = p * rs
#if COEF_RES
        // a36: the Sinkhorn logits h[:, 8:24] * scale + bias (MHCSinkhorn's multiply / add), in columns 8-23 of
        // slot 3 (the writer moves them to 0-15 and zeros 16-31)
        copy_c(CB_C, C_SRES, 2);
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 3);
        copy_c(CB_C, C_BRES, 2);
        add_binary_tile_init();
        add_binary_tile(3, 2, 3);
#endif
        copy_c(CB_C, C_SCALE, 2);
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 1);  // h * scale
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
#if COEF_RES
        CircularBuffer cbhr(CB_HR);
        cbhr.reserve_back(1);
        pack_reconfig_data_format(CB_HR);
        pack_tile(3, CB_HR);
        cbhr.push_back(1);
#endif
        tile_regs_release();
        cbrs.pop_front(1);
        cbin.pop_front(NIN);
    }
    cbc.pop_front(NC);
}

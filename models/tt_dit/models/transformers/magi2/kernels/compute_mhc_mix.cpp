// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 mHC stream mix, fp32 math on bf16 io. Per token-tile r the reader supplies the coefficient column tiles
// (bf16, coefficient in column 0); phase A broadcasts each across the 32 columns (column-broadcast datacopy) into a
// resident bf16 CB (exact: the coefficients are bf16 values). Per position (r, c) and output o:
//     acc = sum_i bcast(comb[o*n + i]) * x[r, i, c]  (+ bcast(post[o]) * y[r, c])
// with fp32 SFPU multiplies and adds in the fp32 dest (bf16 operands widen exactly), then rounded to bf16
// (round-to-nearest-even, as ttnn.typecast) and packed.
// Dest slots (fp32 mode, 4 per acquire): 0 = acc, 1 = coefficient / product, 2 = operand.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/eltwise_unary/addcmul.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"
#include "work_split.hpp"

#if MHC_MODE == 4
// MHC_MODE 4: the pre mix of one column tile in one SFPI pass:
//   out = ((c_0 x_0 + c_1 x_1) + c_2 x_2) + c_3 x_3      (per token = per tile row, fp32; mode 0's order)
// Products of bf16 values are exact in fp32, so each acc + c x rounds once as in mode 0. The coefficients come from
// one compact tile (column c holds coefficient 2 (c / 16) + c % 2 of each row).
// DST (fp32, full sync): 0..3 = x_0..3 (out -> slot 0), 4 = the compact tile.
#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {

inline void mhc_pre_mix_sfpu() {
    // the dest pointer walks the 4-row groups (base entries 0, 2, 4, 6 of faces 0 / 2), every operand at a constant
    // offset from it (immediate SFPLOAD / SFPSTORE addresses)
    constexpr int PT = 32;
    constexpr int X0 = 0, X1 = PT, X2 = 2 * PT, X3 = 3 * PT, C = 4 * PT;
#pragma GCC unroll 1
    for (int h = 0; h < 2; h++) {
#pragma GCC unroll 1
        for (int g = 0; g < 4; g++) {
#pragma GCC unroll 4
            for (int s = 0; s < 4; s++) {
                const int p = 8 * (s >> 1) + (s & 1);
                sfpi::vFloat acc = sfpi::dst_reg[X0 + p] * sfpi::dst_reg[C];
                acc = acc + sfpi::dst_reg[X1 + p] * sfpi::dst_reg[C + 1];
                acc = acc + sfpi::dst_reg[X2 + p] * sfpi::dst_reg[C + 8];
                acc = acc + sfpi::dst_reg[X3 + p] * sfpi::dst_reg[C + 9];
                sfpi::dst_reg[X0 + p] = acc;
            }
            sfpi::dst_reg += 2;
        }
        sfpi::dst_reg += 3;  // + 8 in all (one increment moves at most 3)
        sfpi::dst_reg += 3;
        sfpi::dst_reg += 2;
    }
}

}  // namespace ckernel::sfpu
#endif  // TRISC_MATH
#endif

namespace {

constexpr uint32_t CB_X = get_compile_time_arg_val(0);
constexpr uint32_t CB_Y = get_compile_time_arg_val(1);
constexpr uint32_t CB_COL = get_compile_time_arg_val(2);
constexpr uint32_t CB_BCAST = get_compile_time_arg_val(3);
constexpr uint32_t CB_OUT = get_compile_time_arg_val(4);
constexpr uint32_t N = get_compile_time_arg_val(5);
constexpr uint32_t N_OUT = get_compile_time_arg_val(6);
constexpr bool HAS_Y = get_compile_time_arg_val(7) != 0;
constexpr uint32_t CT = get_compile_time_arg_val(8);
constexpr uint32_t N_COMB = N_OUT * N;
constexpr uint32_t N_COEF = N_COMB + (HAS_Y ? N_OUT : 0);
// coefficient tiles per row tile in CB_COL: one compact tile in mode 4, else one column tile each
constexpr uint32_t N_COL = (MHC_MODE == 4) ? 1 : N_COEF;
constexpr uint32_t F32 = static_cast<uint32_t>(DataFormat::Float32);
constexpr uint32_t BF16 = static_cast<uint32_t>(DataFormat::Float16_b);

constexpr uint32_t D_ACC = 0, D_COEF = 1, D_OPND = 2;

#if MHC_MODE == 0
FORCE_INLINE void output_o(uint32_t o) {
    for (uint32_t i = 0; i < N; ++i) {
        copy_tile(CB_BCAST, o * N + i, D_COEF);
        copy_tile(CB_X, i, D_OPND);
        mul_binary_tile_init();
        if (i == 0) {
            mul_binary_tile(D_COEF, D_OPND, D_ACC);
        } else {
            mul_binary_tile(D_COEF, D_OPND, D_COEF);
            add_binary_tile_init();
            add_binary_tile(D_ACC, D_COEF, D_ACC);
        }
    }
    if constexpr (HAS_Y) {
        copy_tile(CB_BCAST, N_COMB + o, D_COEF);
        copy_tile(CB_Y, 0, D_OPND);
        mul_binary_tile_init();
        mul_binary_tile(D_COEF, D_OPND, D_COEF);
        add_binary_tile_init();
        add_binary_tile(D_ACC, D_COEF, D_ACC);
    }
    typecast_tile_init<F32, BF16>();
    typecast_tile<F32, BF16>(D_ACC);
}
#elif MHC_MODE == 4
// The 4-stream pre mix (one output, no y): the 4 stream tiles and the row-tile's compact coefficient tile in dest
// (full sync, 8 slots), one SFPI pass (mhc_pre_mix_sfpu, mode 0's order), mode 0's typecast
static_assert(N == 4 && N_OUT == 1 && !HAS_Y, "MHC_MODE 4: the 4-stream pre mix only");
FORCE_INLINE void output_o(uint32_t) {
    copy_init(CB_X);
    for (uint32_t i = 0; i < N; ++i) {
        copy_tile(CB_X, i, i);
    }
    copy_tile(CB_COL, 0, N);
    MATH((SFPU_UNARY_INIT(unused)));
    MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, mhc_pre_mix_sfpu, 0, VectorMode::RC_custom)));
    typecast_tile_init<F32, BF16>();
    typecast_tile<F32, BF16>(D_ACC);
}
#endif

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(CB_X, CB_OUT);
    const auto [start_pos, num_pos] = core_work();

    CircularBuffer cbx(CB_X), cby(CB_Y), cbcol(CB_COL), cbb(CB_BCAST), cbo(CB_OUT);

    uint32_t cur_r = 0xFFFFFFFFu;
    for (uint32_t p = start_pos; p < start_pos + num_pos; ++p) {
        const uint32_t r = p / CT;
        if (r != cur_r) {
#if MHC_MODE == 4
            if (cur_r != 0xFFFFFFFFu) {
                cbcol.pop_front(N_COL);
            }
            cbcol.wait_front(N_COL);
            cur_r = r;
#else
            if (cur_r != 0xFFFFFFFFu) {
                cbb.pop_front(N_COEF);
            }
            cbcol.wait_front(N_COEF);
            unary_bcast_init<BroadcastType::COL>(CB_COL);
            for (uint32_t k = 0; k < N_COEF; ++k) {
                tile_regs_acquire();
                unary_bcast<BroadcastType::COL>(CB_COL, k, D_ACC);
                tile_regs_commit();
                tile_regs_wait();
                cbb.reserve_back(1);
                pack_tile(D_ACC, CB_BCAST);
                cbb.push_back(1);
                tile_regs_release();
            }
            unary_bcast_uninit<BroadcastType::COL>(CB_COL);
            cbcol.pop_front(N_COEF);
            cbb.wait_front(N_COEF);
            copy_init(CB_X);
            cur_r = r;
#endif
        }

        cbx.wait_front(N);
        if constexpr (HAS_Y) {
            cby.wait_front(1);
        }
        for (uint32_t o = 0; o < N_OUT; ++o) {
            tile_regs_acquire();
            output_o(o);
            tile_regs_commit();
            tile_regs_wait();
            cbo.reserve_back(1);
            pack_tile(D_ACC, CB_OUT);
            cbo.push_back(1);
            tile_regs_release();
        }
        cbx.pop_front(N);
        if constexpr (HAS_Y) {
            cby.pop_front(1);
        }
    }
    if (cur_r != 0xFFFFFFFFu) {
#if MHC_MODE == 4
        cbcol.pop_front(N_COL);
#else
        cbb.pop_front(N_COEF);
#endif
    }
}

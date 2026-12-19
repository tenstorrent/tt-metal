// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 mHC post mix + the new streams' statistics (mhc_stats.mhc_post_stats), per unit (row tile r, column chunk q):
//   1. per column c of the chunk: out_o = (((h_res[o, 0] x_0 + h_res[o, 1] x_1) + h_res[o, 2] x_2) + h_res[o, 3] x_3)
//      + h_post[o] y, in fp32, rounded to bf16 (compute_mhc_mix.cpp mode 0's order: the products of bf16 values are
//      exact in fp32, so each add rounds once as there; bit-identical to mhc_mix). Two SFPI passes per column (outputs
//      0, 1 then 2, 3: dest holds the 4 stream tiles, y and 3 compact coefficient tiles); packed to CB_OUT (the
//      writer) and to CB_SN (index o * CC + cl, kept for step 2).
//   2. the unit's N * CC new tiles: partial sum of squares per lane (SFPI passes over up to 7 tiles in dest, in tile
//      order k: compute_mhc_stats.cpp's sequence) and partial projection @ phi, packed fp32 to CB_PART (summed over the
//      chunks by the finish kernel).
// The reader's 5 compact coefficient tiles per row tile (CB_COL, bf16): tile o < N holds h_res[o, 0..3], tile N
// h_post[0..3]; element (t, c) = coefficient 2 (c / 16) + c % 2 of row t (as compute_mhc_mix.cpp mode 4), so dest
// rows base, base + 1, base + 8, base + 9 of a 4-row group hold coefficients 0..3 of those rows.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"
#include "work_split.hpp"
#include "api/debug/kernel_profiler.hpp"

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {

// outputs OA and OA + 1 of one column position: dest 0..3 = x_0..3, 4 = y, 5 / 6 = the coefficient tiles of outputs
// OA / OA + 1, 7 = the h_post tile; out_OA -> slot OA, out_OA+1 -> slot OA + 1 (after both read the 4 x)
template <int OA>
inline void mhc_post_mix_sfpu() {
    // The dest pointer walks the 4-row groups (rows 4g .. 4g + 3: base entries 0, 2, 4, 6 of faces 0 / 2); every
    // operand is at a constant offset from it (immediate SFPLOAD / SFPSTORE addresses): the group's entries
    // {0, 1, 8, 9} (column parity x column face) of the stream tiles, and the same entries of a compact coefficient
    // tile hold coefficients 0 .. 3 of those rows.
    constexpr int PT = 32;
    constexpr int Y = 4 * PT, CA = 5 * PT, CB = 6 * PT, P = 7 * PT;
    constexpr int PA = (OA & 1) + 8 * (OA >> 1), PB = ((OA + 1) & 1) + 8 * ((OA + 1) >> 1);
#pragma GCC unroll 1
    for (int h = 0; h < 2; h++) {
#pragma GCC unroll 1
        for (int g = 0; g < 4; g++) {
#pragma GCC unroll 4
            for (int s = 0; s < 4; s++) {
                const int p = 8 * (s >> 1) + (s & 1);
                sfpi::vFloat a = sfpi::dst_reg[p] * sfpi::dst_reg[CA];
                a = a + sfpi::dst_reg[PT + p] * sfpi::dst_reg[CA + 1];
                a = a + sfpi::dst_reg[2 * PT + p] * sfpi::dst_reg[CA + 8];
                a = a + sfpi::dst_reg[3 * PT + p] * sfpi::dst_reg[CA + 9];
                a = a + sfpi::dst_reg[Y + p] * sfpi::dst_reg[P + PA];
                sfpi::vFloat b = sfpi::dst_reg[p] * sfpi::dst_reg[CB];
                b = b + sfpi::dst_reg[PT + p] * sfpi::dst_reg[CB + 1];
                b = b + sfpi::dst_reg[2 * PT + p] * sfpi::dst_reg[CB + 8];
                b = b + sfpi::dst_reg[3 * PT + p] * sfpi::dst_reg[CB + 9];
                b = b + sfpi::dst_reg[Y + p] * sfpi::dst_reg[P + PB];
                sfpi::dst_reg[OA * PT + p] = a;
                sfpi::dst_reg[(OA + 1) * PT + p] = b;
            }
            sfpi::dst_reg += 2;
        }
        sfpi::dst_reg += 3;  // + 8 in all (one increment moves at most 3)
        sfpi::dst_reg += 3;
        sfpi::dst_reg += 2;
    }
}

// the per-lane sum of squares over dest tiles 1 .. NT into tile 0, in tile order; FIRST (CODE odd): tile 0 starts as
// x_1^2, else tile 0 holds the sum so far; NT = CODE / 2 (one template argument: the call macro splits on commas)
template <int CODE>
inline void mhc_sumsq_sfpu() {
    constexpr int PT = 32;
    constexpr int NT = CODE / 2;
    constexpr bool FIRST = (CODE & 1) != 0;
#pragma GCC unroll 1
    for (int e = 0; e < PT; e++) {
        sfpi::vFloat x = sfpi::dst_reg[PT];
        sfpi::vFloat acc;
        if constexpr (FIRST) {
            acc = x * x;
        } else {
            acc = sfpi::dst_reg[0] + x * x;
        }
#pragma GCC unroll 7
        for (int k = 2; k <= NT; k++) {
            sfpi::vFloat v = sfpi::dst_reg[k * PT];
            acc = acc + v * v;
        }
        sfpi::dst_reg[0] = acc;
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
#endif  // TRISC_MATH

namespace {

constexpr uint32_t CB_X = get_compile_time_arg_val(0);
constexpr uint32_t CB_Y = get_compile_time_arg_val(1);
constexpr uint32_t CB_COL = get_compile_time_arg_val(2);
constexpr uint32_t CB_PHI = get_compile_time_arg_val(3);
constexpr uint32_t CB_SN = get_compile_time_arg_val(4);
constexpr uint32_t CB_OUT = get_compile_time_arg_val(5);
constexpr uint32_t CB_PART = get_compile_time_arg_val(6);
constexpr uint32_t N = get_compile_time_arg_val(7);
constexpr uint32_t CC = get_compile_time_arg_val(8);
constexpr uint32_t WT = get_compile_time_arg_val(9);
constexpr uint32_t RT = get_compile_time_arg_val(10);
constexpr uint32_t J = get_compile_time_arg_val(11);
constexpr uint32_t N_COL = N + 1;  // compact coefficient tiles per row tile
constexpr uint32_t KC = N * CC;
constexpr uint32_t BATCH = 7;  // tiles per sum-of-squares pass (dest 1..7)
static_assert(N == 4, "the 4-stream post mix");
}  // namespace
constexpr uint32_t TC_F32 = static_cast<uint32_t>(DataFormat::Float32);
constexpr uint32_t TC_BF16 = static_cast<uint32_t>(DataFormat::Float16_b);
namespace {

// outputs OA, OA + 1 of the current column position (CB_X / CB_Y fronts) into dest OA, OA + 1, rounded to bf16
template <int OA>
FORCE_INLINE void outputs_pair() {
    copy_init(CB_X);
    for (uint32_t i = 0; i < N; ++i) {
        copy_tile(CB_X, i, i);
    }
    copy_tile(CB_Y, 0, 4);
    copy_tile(CB_COL, OA, 5);
    copy_tile(CB_COL, OA + 1, 6);
    copy_tile(CB_COL, N, 7);
    MATH((SFPU_UNARY_INIT(unused)));
    MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, mhc_post_mix_sfpu<OA>, 0,
                                           VectorMode::RC_custom)));
    typecast_tile_init<TC_F32, TC_BF16>();
    typecast_tile<TC_F32, TC_BF16>(OA);
    typecast_tile<TC_F32, TC_BF16>(OA + 1);
}

template <uint32_t K0>
FORCE_INLINE void sumsq_batches() {
    if constexpr (K0 < KC) {
        constexpr uint32_t NT = (KC - K0 < BATCH) ? KC - K0 : BATCH;
        copy_init(CB_SN);
        for (uint32_t t = 0; t < NT; ++t) {
            copy_tile(CB_SN, K0 + t, 1 + t);
        }
        MATH((SFPU_UNARY_INIT(unused)));
        constexpr int CODE = 2 * NT + (K0 == 0 ? 1 : 0);
        MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, mhc_sumsq_sfpu<CODE>, 0,
                                               VectorMode::RC_custom)));
        sumsq_batches<K0 + NT>();
    }
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(CB_X, CB_COL, CB_OUT);
    const uint32_t core_i = core_index();
    const uint32_t j = core_i - (core_i / J) * J;

    CircularBuffer cbx(CB_X), cby(CB_Y), cbcol(CB_COL), cbphi(CB_PHI), cbsn(CB_SN), cbo(CB_OUT), cbp(CB_PART);
    cbphi.wait_front(KC * WT);
    for (uint32_t r = j; r < RT; r += J) {
        cbcol.wait_front(N_COL);
        cbsn.reserve_back(KC);
        {
            DeviceZoneScopedN("PSC-MIX");  // device-profiler zones (no-ops without the profiler)
            for (uint32_t cl = 0; cl < CC; ++cl) {
                cbx.wait_front(N);
                cby.wait_front(1);
                cbo.reserve_back(N);
                tile_regs_acquire();
                outputs_pair<0>();
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t o = 0; o < 2; ++o) {
                    pack_tile(o, CB_OUT);
                    pack_tile<true>(o, CB_SN, o * CC + cl);
                }
                tile_regs_release();
                tile_regs_acquire();
                outputs_pair<2>();
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t o = 2; o < N; ++o) {
                    pack_tile(o, CB_OUT);
                    pack_tile<true>(o, CB_SN, o * CC + cl);
                }
                tile_regs_release();
                cbo.push_back(N);
                cbx.pop_front(N);
                cby.pop_front(1);
            }
        }
        cbsn.push_back(KC);
        cbcol.pop_front(N_COL);
        DeviceZoneScopedN("PSC-STATS");

        // statistics of the unit's new tiles (compute_mhc_stats.cpp's sums)
        cbsn.wait_front(KC);
        cbp.reserve_back(1 + WT);
        pack_reconfig_data_format(CB_OUT, CB_PART);
        tile_regs_acquire();
        sumsq_batches<0>();
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0, CB_PART, 0);
        tile_regs_release();
        reconfig_data_format_srca(CB_SN, CB_PHI);
        tile_regs_acquire();
        matmul_init(CB_SN, CB_PHI);
        for (uint32_t k = 0; k < KC; ++k) {
            for (uint32_t w = 0; w < WT; ++w) {
                matmul_tiles(CB_SN, CB_PHI, k, k * WT + w, w);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t w = 0; w < WT; ++w) {
            pack_tile<true>(w, CB_PART, 1 + w);
        }
        tile_regs_release();
        reconfig_data_format_srca(CB_PHI, CB_X);
        pack_reconfig_data_format(CB_PART, CB_OUT);
        cbp.push_back(1 + WT);
        cbsn.pop_front(KC);
    }
    cbphi.pop_front(KC * WT);
}

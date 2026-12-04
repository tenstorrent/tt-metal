// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// a60 router logits on the matrix unit (router_fpu.router_logits_fk; the method in router_fpu.py's docstring).
// Per unit (head, expert group, row tile):
//   1. split: per k tile c, x (bf16 -> fp32 dest slot 0) and the row's K_0 = 1.5 * 2^23 * G_0 (fp32, COLUMN broadcast,
//      slot 1); SFPU: piece_i = (r + K_i) - K_i, r -= piece_i, K_{i+1} = K_i * 2^-WX (slots 2 + i), packed as bf16
//      (exact: <= WX significant bits) to CB_XP page i * DT + c.
//   2. LoFi matmul (fp32 dest) over the piece pairs (RF_PAIRS, smallest first) and k tiles: dest slots 0..EG-1 +=
//      x piece i (k tile c) @ gate piece j (k tile c, the group's EG expert tiles). Every lane of 8 products is exact
//      (block fixed point), only the fp32 dest adds round.
//   3. RF_EPI: sigmoid (ttnn.sigmoid's precise mode) -> CB_OUT, + expert bias (ROW broadcast, fp32 SFPU add) ->
//      CB_OUT2; else the logits -> CB_OUT.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reduce.h"
#include "api/dataflow/circular_buffer.h"
#include "dest_zero.hpp"
#ifndef RF_KIN
#define RF_KIN 0
#endif

#ifdef TRISC_MATH
#include "sfpi.h"
namespace ckernel::sfpu {
// dest slot 0 = x (fp32), slot 1 = K_0 per row (every column), slots 2.. = the pieces; 32 planes per tile
template <int NX, int WX>
inline void rfpu_split_t() {
    const sfpi::vFloat step = 1.0f / float(1 << WX);
#pragma GCC unroll 32
    for (int p = 0; p < 32; ++p) {
        sfpi::vFloat r = sfpi::dst_reg[p];
        sfpi::vFloat k = sfpi::dst_reg[32 + p];
#pragma GCC unroll 8
        for (int i = 0; i < NX; ++i) {
            const sfpi::vFloat t = r + k;
            const sfpi::vFloat q = t - k;
            sfpi::dst_reg[(2 + i) * 32 + p] = q;
            if (i + 1 < NX) {
                r = r - q;
                k = k * step;
            }
        }
    }
}
inline void rfpu_split() { rfpu_split_t<RF_NX, RF_WX>(); }

// RF_KIN: slots 0..7 = the row tile's 8 x tiles; slot 0 <- max over them of |x| (per element)
inline void rfpu_absmax() {
#pragma GCC unroll 1
    for (int p = 0; p < 32; ++p) {  // (dst_reg++: one plane)
        sfpi::vFloat m = sfpi::abs(sfpi::vFloat(sfpi::dst_reg[0]));
#pragma GCC unroll 8
        for (int s = 1; s < RF_DT; ++s) {
            const sfpi::vFloat a = sfpi::abs(sfpi::vFloat(sfpi::dst_reg[s * 32]));
            v_if(a > m) { m = a; }
            v_endif;
        }
        sfpi::dst_reg[0] = m;
        sfpi::dst_reg++;
    }
}

// RF_KIN: slot 0 column 0 = the row max of |x| -> K_0 = 2^floor(log2 max) * 1.5 * 2^(25 - WX) (rows of zeros: 0)
inline void rfpu_k() {
    const sfpi::vFloat kmul = 1.5f * float(1u << (25 - RF_WX));
#pragma GCC unroll 1
    for (int p = 0; p < 32; ++p) {
        const sfpi::vInt bits = sfpi::as<sfpi::vInt>(sfpi::vFloat(sfpi::dst_reg[0])) & 0x7F800000;
        sfpi::dst_reg[0] = sfpi::as<sfpi::vFloat>(bits) * kmul;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

namespace {
constexpr uint32_t CB_X = 0, CB_K = 1, CB_G = 2, CB_XP = 3, CB_BIAS = 4, CB_M = 5, CB_S = 6, CB_OUT = 16, CB_OUT2 = 17;
constexpr uint32_t DT = RF_DT, EG = RF_EG, NG = RF_NG, NX = RF_NX, RT = RF_RT;
constexpr uint32_t NGT = NG * DT * EG;
constexpr uint32_t GR = RF_GR, RTG = RT / GR;  // row tiles per unit (RF_EPI: GR * EG <= 4)
constexpr uint32_t PAIRS[] = {RF_PAIRS};  // (i << 8) | j, in accumulation order
constexpr uint32_t NP = sizeof(PAIRS) / sizeof(PAIRS[0]);
}  // namespace

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_XP, CB_G, CB_OUT);
    dest_zero_all();
    const uint32_t core_i = get_absolute_logical_x() * RF_GRID_Y + get_absolute_logical_y();
    constexpr uint32_t BASE = RF_TOTAL / RF_NCORES, REM = RF_TOTAL % RF_NCORES;
    const uint32_t count = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start = core_i * BASE + (core_i < REM ? core_i : REM);

    CircularBuffer cbx(CB_X), cbk(CB_K), cbg(CB_G), cbxp(CB_XP), cbo(CB_OUT);
#if RF_KIN
    CircularBuffer cbm(CB_M), cbs(CB_S);
    cbs.wait_front(1);  // the reduce scaler (1.0), written once by the reader
#endif
#if RF_EPI
    CircularBuffer cbb(CB_BIAS), cbo2(CB_OUT2);
#endif
    uint32_t gcur = 0xFFFFFFFFu;
    for (uint32_t u = start; u < start + count; ++u) {
        const uint32_t key = u / RTG;
        if (key != gcur) {
            if (gcur != 0xFFFFFFFFu) {
                cbg.pop_front(NGT);
#if RF_EPI
                cbb.pop_front(EG);
#endif
            }
            cbg.wait_front(NGT);
#if RF_EPI
            cbb.wait_front(EG);
#endif
            gcur = key;
        }
        // 1. split (piece i of row tile ri, k tile c -> CB_XP page (ri * NX + i) * DT + c)
        cbx.wait_front(GR * DT);
#if RF_KIN
        // 0. K_0 per row in the kernel: max over the k tiles of |x| (SFPU) -> CB_M (bf16, exact), its row max (FPU
        //    reduce, scaler 1.0) -> the exponent bits times 1.5 * 2^(25 - WX) (SFPU) -> CB_K (fp32)
        for (uint32_t ri = 0; ri < GR; ++ri) {
            tile_regs_acquire();
            reconfig_data_format_srca(CB_X);
            copy_init(CB_X);
            for (uint32_t c = 0; c < DT; ++c) {
                copy_tile(CB_X, ri * DT + c, c);
            }
            MATH((SFPU_UNARY_INIT(unused)));
            MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, rfpu_absmax, 0, VectorMode::RC_custom)));
            tile_regs_commit();
            tile_regs_wait();
            cbm.reserve_back(1);
            pack_reconfig_data_format(CB_M);
            pack_tile(0, CB_M);
            cbm.push_back(1);
            tile_regs_release();
            cbm.wait_front(1);
            tile_regs_acquire();
            reconfig_data_format(CB_M, CB_S);
            reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_M, CB_S, CB_K);
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(CB_M, CB_S, 0, 0, 0);
            reduce_uninit();
            MATH((SFPU_UNARY_INIT(unused)));
            MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, rfpu_k, 0, VectorMode::RC_custom)));
            tile_regs_commit();
            tile_regs_wait();
            cbk.reserve_back(1);
            pack_reconfig_data_format(CB_K);
            pack_tile(0, CB_K);
            cbk.push_back(1);
            tile_regs_release();
            cbm.pop_front(1);
        }
#endif
        cbk.wait_front(GR);
        cbxp.reserve_back(GR * NX * DT);
        pack_reconfig_data_format(CB_XP);
        for (uint32_t ri = 0; ri < GR; ++ri) {
            for (uint32_t c = 0; c < DT; ++c) {
                tile_regs_acquire();
                reconfig_data_format_srca(CB_X);
                copy_init(CB_X);
                copy_tile(CB_X, ri * DT + c, 0);
                reconfig_data_format_srca(CB_K);
                unary_bcast_init<BroadcastType::COL>(CB_K);
                unary_bcast<BroadcastType::COL>(CB_K, ri, 1);
                unary_bcast_uninit<BroadcastType::COL>(CB_K);
                MATH((SFPU_UNARY_INIT(unused)));
                MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, rfpu_split, 0, VectorMode::RC_custom)));
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < NX; ++i) {
                    pack_tile<true>(2 + i, CB_XP, (ri * NX + i) * DT + c);
                }
                tile_regs_release();
            }
        }
        cbxp.push_back(GR * NX * DT);
        cbx.pop_front(GR * DT);
        cbk.pop_front(GR);
        // 2. matmul over the pairs: dest tile ri * EG + e (in0 row tiles at stride NX * DT)
        cbxp.wait_front(GR * NX * DT);
        reconfig_data_format(CB_G, CB_XP);
        matmul_block_init(CB_XP, CB_G, 0, EG, GR, NX * DT);
        tile_regs_acquire();
        for (uint32_t p = 0; p < NP; ++p) {
            const uint32_t i = PAIRS[p] >> 8, j = PAIRS[p] & 0xFF;
            for (uint32_t c = 0; c < DT; ++c) {
                matmul_block(CB_XP, CB_G, i * DT + c, (j * DT + c) * EG, 0, 0, EG, GR, NX * DT);
            }
        }
#if RF_EPI
        constexpr uint32_t NT = GR * EG;
        sigmoid_tile_init<false>();
        for (uint32_t t = 0; t < NT; ++t) {
            sigmoid_tile<VectorMode::RC, false>(t);
        }
        reconfig_data_format_srca(CB_BIAS);
        unary_bcast_init<BroadcastType::ROW>(CB_BIAS);
        for (uint32_t t = 0; t < NT; ++t) {
            unary_bcast<BroadcastType::ROW>(CB_BIAS, t % EG, NT + t);
        }
        unary_bcast_uninit<BroadcastType::ROW>(CB_BIAS);
        add_binary_tile_init();
        for (uint32_t t = 0; t < NT; ++t) {
            add_binary_tile(t, NT + t, NT + t);
        }
#endif
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CB_OUT);
        cbo.reserve_back(GR * EG);
        for (uint32_t e = 0; e < GR * EG; ++e) {
            pack_tile(e, CB_OUT);
        }
        cbo.push_back(GR * EG);
#if RF_EPI
        cbo2.reserve_back(GR * EG);
        for (uint32_t t = 0; t < GR * EG; ++t) {
            pack_tile(GR * EG + t, CB_OUT2);
        }
        cbo2.push_back(GR * EG);
#endif
        tile_regs_release();
        cbxp.pop_front(GR * NX * DT);
    }
    if (gcur != 0xFFFFFFFFu) {
        cbg.pop_front(NGT);
#if RF_EPI
        cbb.pop_front(EG);
#endif
    }
}

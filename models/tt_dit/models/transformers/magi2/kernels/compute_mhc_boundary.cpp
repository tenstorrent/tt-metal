// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 mHC sublayer boundary in one op (mhc_boundary.mhc_boundary), compute. Core (q, j) owns column chunk q (CC
// column tiles of each stream) of the row tiles of group j (r = j + i J, iteration i); per row the group's leader is
// core i % NQ. Iteration i runs, in this order (the stages of rows i, i - 1, ... so that every cross-core wait is on
// work of an earlier iteration):
//   P(i)      post mix + partial statistics of the chunk: compute_mhc_post_stats.cpp's arithmetic, the mix as two
//             SFPI passes per column from 5 compact coefficient tiles (h_res rows 0..3, h_post: element (t, c) =
//             coefficient 2 (c / 16) + c % 2 of row t; bit-identical to mode 0; the bf16 rounding in the pass, as
//             typecast_tile's integer steps), the sums of squares as SFPI passes over 7 tiles: the new stream tiles to
//             CB_OUT2 (DRAM), CB_SN (the statistics) and CB_SKEEP (kept for M); the partials to CB_PART (the writer
//             sends them to the row's leader). WT > 1 (an M-modality mHC norm, phi one block per modality): the
//             chunk's WT projection tiles reduced to the rows' blocks with the masks (CB_SEL) as mhc_coef(masks=...).
//   C(i - 1)  leader only: the NQ chunks' partials (gathered in CB_GP) summed in chunk order, the lanes folded, the
//             coefficients (compute_mhc_fincoef.cpp, verbatim): h_pre | h_post (CB_HP) and the Sinkhorn logits
//             (CB_HR); the writer sends h_pre to the group.
//   M(i - 2)  pre mix of the chunk from the kept new streams (compute_mhc_mix.cpp mode 4, h_pre as a compact tile
//             from the leader): CB_XKEEP (kept for A) and CB_XSEND (the writer sends it to the leader).
//   S(i - 3)  leader only: the row's sum of squares over the CT gathered tiles (CB_GX) in tile order and the lane fold
//             (eltwise_kernel.row_sumsq's sequence) -> CB_SS; the writer broadcasts it (CB_RB); rs = rsqrt(ss INV + EPS)
//             (compute_norm_apply.cpp) -> CB_RSOUT, sent to the group by the writer.
//   A(i - 4)  the norm apply of the kept chunk: (x * rs) * w (mhc_mix_norm's fp32 multiplies), rounded -> CB_OUTN.
//   K         MHC_B_SK, after the stages: the Sinkhorn normalisation of the logits of the row m this core led last
//             (compute_mhc_sinkhorn.cpp's steps on its two half token-tiles, handed back by the writer), spread over
//             the iterations m + 1 ... m + A, A = min(NQ, rows + 3 - m): done before the core leads again and by the
//             group's last iteration; the writer writes h_res and its compact tiles in iteration m + A + 1.
// Every stage keeps the arithmetic and order of the separate ops: bit-identical to mhc_post_stats(defer) ->
// mhc_fincoef -> mhc_mix_norm (-> mhc_sinkhorn). Dest: fp32, full sync (8 tiles).

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/bcast.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/eltwise_unary/addcmul.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/transpose_dest.h"
#include "api/compute/copy_dest_rows.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"
#include "api/debug/kernel_profiler.hpp"
#include "fold_lanes.hpp"
#include "work_split.hpp"

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {

// fp32 -> bf16 round to nearest even, kept in fp32 (typecast_tile<Float32, Float16_b>'s integer steps)
sfpi_inline sfpi::vFloat mhc_b_rne(sfpi::vFloat in) {
    sfpi::vUInt bits = sfpi::as<sfpi::vUInt>(in);
    sfpi::vUInt lsb = (bits >> 16) & 1;
    bits = bits + 0x7fffU + lsb;
    bits = bits & 0xFFFF0000U;
    return sfpi::as<sfpi::vFloat>(bits);
}

// P: outputs OA and OA + 1 of one column position of the post mix (compute_mhc_post_stats.cpp at 8334d10d5f,
// bit-identical to mode 0): dest 0..3 = x_0..3, 4 = y, 5 / 6 = the compact coefficient tiles of h_res rows OA / OA + 1,
// 7 = the compact h_post tile; out_OA -> slot OA, out_OA+1 -> slot OA + 1. The dest pointer walks the 4-row groups
// (base entries 0, 2, 4, 6 of faces 0 / 2); entries {0, 1, 8, 9} of a compact tile hold coefficients 0 .. 3 of the
// group's rows.
template <int OA>
inline void mhc_b_post_mix_sfpu() {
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
                sfpi::dst_reg[OA * PT + p] = mhc_b_rne(a);
                sfpi::dst_reg[(OA + 1) * PT + p] = mhc_b_rne(b);
            }
            sfpi::dst_reg += 2;
        }
        sfpi::dst_reg += 3;  // + 8 in all (one increment moves at most 3)
        sfpi::dst_reg += 3;
        sfpi::dst_reg += 2;
    }
}

// M: the pre mix of one column tile (compute_mhc_mix.cpp mode 4): dest 0..3 = s_0..3, 4 = the compact h_pre tile;
// out -> dest 0
inline void mhc_b_pre_mix_sfpu() {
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
                sfpi::dst_reg[X0 + p] = mhc_b_rne(acc);
            }
            sfpi::dst_reg += 2;
        }
        sfpi::dst_reg += 3;
        sfpi::dst_reg += 3;
        sfpi::dst_reg += 2;
    }
}

// P / S: the per-lane sum of squares over dest tiles 1 .. NT into tile 0, in tile order; FIRST (CODE odd): tile 0
// starts as x_1^2, else tile 0 holds the sum so far; NT = CODE / 2 (addcmul's acc + x * x, compute_sumsq.cpp's order)
template <int CODE>
inline void mhc_b_sumsq_sfpu() {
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

// A: the norm apply of NB column tiles: dest 0 = rs, 1 .. NB = x, NB + 1 .. 2 NB = the weights; x = (x * rs) * w
template <int NB>
inline void mhc_b_apply_sfpu() {
    constexpr int PT = 32;
#pragma GCC unroll 1
    for (int e = 0; e < PT; e++) {
        sfpi::vFloat r = sfpi::dst_reg[0];
#pragma GCC unroll 3
        for (int j = 1; j <= NB; j++) {
            sfpi::vFloat v = sfpi::dst_reg[j * PT] * r;
            sfpi::dst_reg[j * PT] = mhc_b_rne(v * sfpi::dst_reg[(NB + j) * PT]);
        }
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
constexpr uint32_t CB_OUT2 = get_compile_time_arg_val(5);
constexpr uint32_t CB_PART = get_compile_time_arg_val(6);
constexpr uint32_t N = get_compile_time_arg_val(7);
constexpr uint32_t CC = get_compile_time_arg_val(8);
constexpr uint32_t WT = get_compile_time_arg_val(9);
constexpr uint32_t J = get_compile_time_arg_val(10);
constexpr uint32_t CB_SEL = get_compile_time_arg_val(11);  // WT > 1: the rows' modality masks (column 0)
constexpr uint32_t CB_SKEEP = get_compile_time_arg_val(12);
constexpr uint32_t NQ = get_compile_time_arg_val(13);
constexpr uint32_t CB_GP = get_compile_time_arg_val(14);
constexpr uint32_t CB_CC = get_compile_time_arg_val(15);
constexpr uint32_t CB_FIN = get_compile_time_arg_val(16);
constexpr uint32_t CB_CRS = get_compile_time_arg_val(17);
constexpr uint32_t CB_HP = get_compile_time_arg_val(18);
constexpr uint32_t CB_HR = get_compile_time_arg_val(19);
constexpr uint32_t NC = get_compile_time_arg_val(20);
constexpr uint32_t CB_PCOL = get_compile_time_arg_val(21);
constexpr uint32_t CB_PBCAST = get_compile_time_arg_val(22);
constexpr uint32_t CB_XKEEP = get_compile_time_arg_val(23);
constexpr uint32_t CB_XSEND = get_compile_time_arg_val(24);
constexpr uint32_t CB_GX = get_compile_time_arg_val(25);
constexpr uint32_t CT = get_compile_time_arg_val(26);
constexpr uint32_t CB_SS = get_compile_time_arg_val(27);
constexpr uint32_t CB_RB = get_compile_time_arg_val(28);
constexpr uint32_t CB_RSOUT = get_compile_time_arg_val(29);
constexpr uint32_t INV_BITS = get_compile_time_arg_val(30);
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(31);
constexpr uint32_t CB_RS = get_compile_time_arg_val(32);
constexpr uint32_t CB_W = get_compile_time_arg_val(33);
constexpr uint32_t CB_FLAG = get_compile_time_arg_val(34);
constexpr uint32_t CB_OUTN = get_compile_time_arg_val(35);
constexpr uint32_t RT = get_compile_time_arg_val(36);

constexpr uint32_t N_COMB = N * N;
constexpr uint32_t N_COEF = N_COMB + N;
constexpr uint32_t KC = N * CC;
constexpr uint32_t U = 2;  // partial tiles per chunk: squares, the (selected) projection
constexpr uint32_t F32 = static_cast<uint32_t>(DataFormat::Float32);
constexpr uint32_t BF16 = static_cast<uint32_t>(DataFormat::Float16_b);
constexpr uint32_t ONE = 0x3F800000u;
constexpr uint32_t D_ACC = 0, D_X = 1;
constexpr uint32_t D_T = U;  // C: the partial sums' scratch tile
constexpr uint32_t C_INV = 0, C_EPS = 1, C_SCALE = 2, C_BIAS = 3, C_FACTOR = 4, C_SRES = 5, C_BRES = 6;
constexpr uint32_t AB = (CC % 3 == 0) ? 3 : (CC % 2 == 0 ? 2 : 1);  // A: column tiles per pass (dest 1 + 2 AB)
}  // namespace

#ifdef MHC_B_SK
namespace sk {
// sinkhorn_steps.inc's names (its own EPS_BITS: the Sinkhorn's epsilon)
constexpr uint32_t F32 = static_cast<uint32_t>(DataFormat::Float32);
constexpr uint32_t BF16 = static_cast<uint32_t>(DataFormat::Float16_b);
constexpr uint32_t CB_IN_MM = get_compile_time_arg_val(37);
constexpr uint32_t CB_IN_CP = get_compile_time_arg_val(38);
constexpr uint32_t CB_K = get_compile_time_arg_val(39);
constexpr uint32_t CB_A_MM = get_compile_time_arg_val(40);
constexpr uint32_t CB_A_CP = get_compile_time_arg_val(41);
constexpr uint32_t CB_OUT = get_compile_time_arg_val(42);
constexpr uint32_t STEPS = get_compile_time_arg_val(43);  // 2 * iterations
constexpr uint32_t EPS_BITS = get_compile_time_arg_val(44);
constexpr uint32_t BATCH = 2;  // the row tile's two half token-tiles
#include "sinkhorn_steps.inc"
}  // namespace sk
#endif
// (file scope: inside kernel_main the anonymous-namespace F32 / BF16 names do not parse as template arguments)
constexpr uint32_t TC_F32 = static_cast<uint32_t>(DataFormat::Float32);
constexpr uint32_t TC_BF16 = static_cast<uint32_t>(DataFormat::Float16_b);
namespace {

FORCE_INLINE void copy_c(uint32_t cb, uint32_t i, uint32_t d) {
    copy_init(cb);
    copy_tile(cb, i, d);
}

FORCE_INLINE void add_scratch() {
    add_binary_tile_init();
    add_binary_tile(D_ACC, D_T, D_ACC);
}

// the reader's flag word at CB_FLAG's front, read by the unpack thread and passed to math / pack
FORCE_INLINE uint32_t read_flag() {
    uint32_t value = 0;
    UNPACK({
        uint32_t operand_id = get_operand_id(CB_FLAG);
        uint32_t byte_address = get_local_cb_interface(operand_id).fifo_rd_ptr << 4;
        value = reinterpret_cast<volatile uint32_t*>(byte_address)[0];
        mailbox_write(ckernel::ThreadId::MathThreadId, value);
        mailbox_write(ckernel::ThreadId::PackThreadId, value);
    })
    MATH(value = mailbox_read(ckernel::ThreadId::UnpackThreadId);)
    PACK(value = mailbox_read(ckernel::ThreadId::UnpackThreadId);)
    return value;
}

// ---- P: the post mix as SFPI passes from the compact coefficient tiles + the partial statistics
// outputs OA, OA + 1 of the current column position (CB_X / CB_Y fronts) into dest OA, OA + 1, rounded to bf16
template <int OA>
FORCE_INLINE void post_pair() {
    copy_init(CB_X);
    for (uint32_t i = 0; i < N; ++i) {
        copy_tile(CB_X, i, i);
    }
    copy_tile(CB_Y, 0, 4);
    copy_tile(CB_COL, OA, 5);
    copy_tile(CB_COL, OA + 1, 6);
    copy_tile(CB_COL, N, 7);
    MATH((SFPU_UNARY_INIT(unused)));
    MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, mhc_b_post_mix_sfpu<OA>, 0,
                                           VectorMode::RC_custom)));
}

template <uint32_t CB, uint32_t TOTAL, uint32_t BATCH, uint32_t K0>
FORCE_INLINE void sumsq_batches() {
    if constexpr (K0 < TOTAL) {
        constexpr uint32_t NT = (TOTAL - K0 < BATCH) ? TOTAL - K0 : BATCH;
        copy_init(CB);
        for (uint32_t t = 0; t < NT; ++t) {
            copy_tile(CB, K0 + t, 1 + t);
        }
        constexpr int CODE = 2 * NT + (K0 == 0 ? 1 : 0);
        MATH((SFPU_UNARY_INIT(unused)));
        MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, mhc_b_sumsq_sfpu<CODE>, 0,
                                               VectorMode::RC_custom)));
        sumsq_batches<CB, TOTAL, BATCH, K0 + NT>();
    }
}

FORCE_INLINE void stage_post() {
    DeviceZoneScopedN("MB-P");
    // (the statistics read their own copy CB_SN: a unit behind the kept ones in the CB_SKEEP ring may wrap)
    CircularBuffer cbx(CB_X), cby(CB_Y), cbcol(CB_COL), cbsn(CB_SN), cbo(CB_OUT2), cbp(CB_PART), cbk(CB_SKEEP);
    reconfig_data_format(CB_X, CB_X);
    pack_reconfig_data_format(CB_OUT2);
    cbcol.wait_front(N + 1);
    cbsn.reserve_back(KC);
    cbk.reserve_back(KC);
    for (uint32_t cl = 0; cl < CC; ++cl) {
        cbx.wait_front(N);
        cby.wait_front(1);
        cbo.reserve_back(N);
        tile_regs_acquire();
        post_pair<0>();
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t o = 0; o < 2; ++o) {
            pack_tile(o, CB_OUT2);
            pack_tile<true>(o, CB_SN, o * CC + cl);
            pack_tile<true>(o, CB_SKEEP, o * CC + cl);
        }
        tile_regs_release();
        tile_regs_acquire();
        post_pair<2>();
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t o = 2; o < N; ++o) {
            pack_tile(o, CB_OUT2);
            pack_tile<true>(o, CB_SN, o * CC + cl);
            pack_tile<true>(o, CB_SKEEP, o * CC + cl);
        }
        tile_regs_release();
        cbo.push_back(N);
        cbx.pop_front(N);
        cby.pop_front(1);
    }
    cbsn.push_back(KC);
    cbk.push_back(KC);
    cbcol.pop_front(N + 1);

    cbsn.wait_front(KC);
    cbp.reserve_back(U);
    pack_reconfig_data_format(CB_OUT2, CB_PART);
    tile_regs_acquire();
    sumsq_batches<CB_SN, KC, 7, 0>();
    tile_regs_commit();
    tile_regs_wait();
    pack_tile<true>(D_ACC, CB_PART, 0);
    tile_regs_release();
    reconfig_data_format_srca(CB_SN, CB_PHI);
    tile_regs_acquire();
    matmul_init(CB_SN, CB_PHI);
    for (uint32_t k = 0; k < KC; ++k) {
        for (uint32_t w = 0; w < WT; ++w) {
            matmul_tiles(CB_SN, CB_PHI, k, k * WT + w, w);
        }
    }
    if constexpr (WT > 1) {
        // the row's modality block: select_rows' p = (p_0 * mask_0 + p_1 * mask_1) + p_2 * mask_2 (compute_mhc_coef.cpp
        // COEF_SEL's fp32 SFPU ops) per chunk; one-hot masks: the chunk sum of the selected partials is the
        // selection of the summed ones
        CircularBuffer cbs(CB_SEL);
        cbs.wait_front(WT);
        reconfig_data_format(CB_SEL, CB_SEL);
        for (uint32_t m = 0; m < WT; ++m) {
            unary_bcast_init<BroadcastType::COL>(CB_SEL);
            unary_bcast<BroadcastType::COL>(CB_SEL, m, WT + m);
            unary_bcast_uninit<BroadcastType::COL>(CB_SEL);
            mul_binary_tile_init();
            mul_binary_tile(m, WT + m, m);
            if (m != 0) {
                add_binary_tile_init();
                add_binary_tile(0, m, 0);
            }
        }
        cbs.pop_front(WT);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile<true>(0, CB_PART, 1);
    tile_regs_release();
    reconfig_data_format_srca(CB_PHI, CB_X);
    cbp.push_back(U);
    cbsn.pop_front(KC);
}

// ---- C: compute_mhc_fincoef.cpp's row tile, verbatim (the NQ partials from one gathered block)
FORCE_INLINE void stage_coef() {
    DeviceZoneScopedN("MB-C");
    CircularBuffer cbgp(CB_GP), cbc(CB_CC), cbin(CB_FIN), cbrs(CB_CRS), cbhp(CB_HP), cbhr(CB_HR);
    reconfig_data_format(CB_GP, CB_GP);
    cbgp.wait_front(NQ * U);
    tile_regs_acquire();
    for (uint32_t q = 0; q < NQ; ++q) {
        for (uint32_t i = 0; i < U; ++i) {
            copy_init(CB_GP);
            copy_tile(CB_GP, q * U + i, q == 0 ? i : D_T);
            if (q != 0) {
                add_binary_tile_init();
                add_binary_tile(i, D_T, i);
            }
        }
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
    pack_reconfig_data_format(CB_FIN);
    for (uint32_t i = 0; i < U; ++i) {
        pack_tile<true>(i, CB_FIN, i);
    }
    cbin.push_back(U);
    tile_regs_release();
    cbgp.pop_front(NQ * U);

    cbin.wait_front(2);
    tile_regs_acquire();
    copy_c(CB_FIN, 0, 0);
    copy_c(CB_CC, C_INV, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    copy_c(CB_CC, C_EPS, 1);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    rsqrt_tile_init();
    rsqrt_tile<RsqrtMode::Default>(0);
    tile_regs_commit();
    tile_regs_wait();
    cbrs.reserve_back(1);
    pack_reconfig_data_format(CB_CRS);
    pack_tile(0, CB_CRS);
    cbrs.push_back(1);
    tile_regs_release();
    cbrs.wait_front(1);
    tile_regs_acquire();
    copy_c(CB_FIN, 1, 0);
    unary_bcast_init<BroadcastType::COL>(CB_CRS);
    unary_bcast<BroadcastType::COL>(CB_CRS, 0, 1);
    unary_bcast_uninit<BroadcastType::COL>(CB_CRS);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    copy_c(CB_CC, C_SRES, 2);
    mul_binary_tile_init();
    mul_binary_tile(0, 2, 3);
    copy_c(CB_CC, C_BRES, 2);
    add_binary_tile_init();
    add_binary_tile(3, 2, 3);
    copy_c(CB_CC, C_SCALE, 2);
    mul_binary_tile_init();
    mul_binary_tile(0, 2, 1);
    copy_c(CB_CC, C_BIAS, 2);
    add_binary_tile_init();
    add_binary_tile(1, 2, 1);
    sigmoid_tile_init<false>();
    sigmoid_tile<VectorMode::RC, false>(1);
    copy_c(CB_CC, C_FACTOR, 2);
    mul_binary_tile_init();
    mul_binary_tile(1, 2, 1);
    typecast_tile_init<TC_F32, TC_BF16>();
    typecast_tile<TC_F32, TC_BF16>(1);
    tile_regs_commit();
    tile_regs_wait();
    cbhp.reserve_back(1);
    pack_reconfig_data_format(CB_HP);
    pack_tile(1, CB_HP);
    cbhp.push_back(1);
    cbhr.reserve_back(1);
    pack_reconfig_data_format(CB_HR);
    pack_tile(3, CB_HR);
    cbhr.push_back(1);
    tile_regs_release();
    cbrs.pop_front(1);
    cbin.pop_front(2);
}

// ---- M: the pre mix (compute_mhc_mix.cpp mode 4) over the chunk's kept new tiles, h_pre as a compact tile
FORCE_INLINE void stage_pre() {
    DeviceZoneScopedN("MB-M");
    CircularBuffer cbpc(CB_PCOL), cbk(CB_SKEEP), cbxk(CB_XKEEP), cbxs(CB_XSEND);
    reconfig_data_format(CB_SKEEP, CB_SKEEP);
    pack_reconfig_data_format(CB_XKEEP);
    cbpc.wait_front(1);
    cbk.wait_front(KC);
    for (uint32_t cl = 0; cl < CC; ++cl) {
        tile_regs_acquire();
        copy_init(CB_SKEEP);
        for (uint32_t i = 0; i < N; ++i) {
            copy_tile(CB_SKEEP, i * CC + cl, i);
        }
        copy_tile(CB_PCOL, 0, N);
        MATH((SFPU_UNARY_INIT(unused)));
        MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, mhc_b_pre_mix_sfpu, 0,
                                               VectorMode::RC_custom)));
        tile_regs_commit();
        tile_regs_wait();
        cbxk.reserve_back(1);
        pack_tile(D_ACC, CB_XKEEP);
        cbxk.push_back(1);
        cbxs.reserve_back(1);
        pack_tile(D_ACC, CB_XSEND);
        cbxs.push_back(1);
        tile_regs_release();
    }
    cbk.pop_front(KC);
    cbpc.pop_front(1);
}

// ---- S: eltwise_kernel.row_sumsq over the gathered row, then rs (compute_norm_apply.cpp)
FORCE_INLINE void stage_sumsq() {
    DeviceZoneScopedN("MB-S");
    CircularBuffer cbgx(CB_GX), cbss(CB_SS), cbrb(CB_RB), cbro(CB_RSOUT);
    reconfig_data_format(CB_GX, CB_GX);
    cbgx.wait_front(CT);
    tile_regs_acquire();
    sumsq_batches<CB_GX, CT, 7, 0>();
    fold_lanes<D_ACC, 1>();
    tile_regs_commit();
    tile_regs_wait();
    cbss.reserve_back(1);
    pack_reconfig_data_format(CB_SS);
    pack_tile(D_ACC, CB_SS);
    cbss.push_back(1);
    tile_regs_release();
    cbgx.pop_front(CT);

    cbrb.wait_front(1);
    tile_regs_acquire();
    reconfig_data_format_srca(CB_RB);
    copy_init(CB_RB);
    copy_tile(CB_RB, 0, D_ACC);
    binop_with_scalar_tile_init();
    mul_unary_tile(D_ACC, INV_BITS);
    add_unary_tile(D_ACC, EPS_BITS);
    rsqrt_tile_init();
    rsqrt_tile<RsqrtMode::Default>(D_ACC);
    tile_regs_commit();
    cbrb.pop_front(1);
    tile_regs_wait();
    cbro.reserve_back(1);
    pack_reconfig_data_format(CB_RSOUT);
    pack_tile(D_ACC, CB_RSOUT);
    cbro.push_back(1);
    tile_regs_release();
}

// ---- A: the norm apply of the kept chunk (mhc_mix_norm's arithmetic), AB column tiles per pass
FORCE_INLINE void stage_apply() {
    DeviceZoneScopedN("MB-A");
    CircularBuffer cbrs(CB_RS), cbf(CB_FLAG), cbw(CB_W), cbxk(CB_XKEEP), cbo(CB_OUTN);
    reconfig_data_format(CB_RS, CB_W);
    pack_reconfig_data_format(CB_OUTN);
    cbrs.wait_front(1);
    cbf.wait_front(1);
    const uint32_t mixed = read_flag();
    cbxk.wait_front(CC);
    for (uint32_t c0 = 0; c0 < CC; c0 += AB) {
        cbw.wait_front(AB);
        tile_regs_acquire();
        reconfig_data_format_srca(CB_RS);
        copy_init(CB_RS);
        copy_tile(CB_RS, 0, 0);
        if (mixed) {
            copy_init(CB_W);
            for (uint32_t b = 0; b < AB; ++b) {
                copy_tile(CB_W, b, 1 + AB + b);
            }
        } else {
            unary_bcast_init<BroadcastType::ROW>(CB_W);
            for (uint32_t b = 0; b < AB; ++b) {
                unary_bcast<BroadcastType::ROW>(CB_W, b, 1 + AB + b);
            }
            unary_bcast_uninit<BroadcastType::ROW>(CB_W);
        }
        reconfig_data_format_srca(CB_XKEEP);
        copy_init(CB_XKEEP);
        for (uint32_t b = 0; b < AB; ++b) {
            copy_tile(CB_XKEEP, c0 + b, 1 + b);
        }
        MATH((SFPU_UNARY_INIT(unused)));
        MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, mhc_b_apply_sfpu<AB>, 0,
                                               VectorMode::RC_custom)));
        tile_regs_commit();
        cbw.pop_front(AB);
        tile_regs_wait();
        cbo.reserve_back(AB);
        for (uint32_t b = 0; b < AB; ++b) {
            pack_tile(1 + b, CB_OUTN);
        }
        cbo.push_back(AB);
        tile_regs_release();
    }
    cbxk.pop_front(CC);
    cbrs.pop_front(1);
    cbf.pop_front(1);
}

#ifdef MHC_B_SK
// ---- K: this iteration's share of the Sinkhorn of the row m last led by this core (see the top)
FORCE_INLINE void stage_sinkhorn(uint32_t i, uint32_t q, uint32_t rows) {
    if (i < q + 1) {
        return;
    }
    const uint32_t m = q + (i - 1 - q) / NQ * NQ;
    if (m >= rows) {
        return;
    }
    const uint32_t a = rows + 3 - m < NQ ? rows + 3 - m : NQ, s = i - 1 - m;
    if (s >= a) {
        return;
    }
    DeviceZoneScopedN("MB-K");
    reconfig_data_format(sk::CB_A_MM, sk::CB_K);  // the steps' matmul operands (logits_to_m sets its own source A)
    if (s == 0) {
        for (uint32_t b = 0; b < sk::BATCH; ++b) {
            sk::logits_to_m();
        }
    }
    const uint32_t k1 = sk::STEPS * (s + 1) / a;
    for (uint32_t k = sk::STEPS * s / a; k < k1; ++k) {
        sk::step(sk::BATCH, k & 1, k + 1 == sk::STEPS);
    }
}
#endif

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(CB_X, CB_X, CB_OUT2);
    const uint32_t core_i = core_index();
    const uint32_t q = core_i / J, j = core_i - (core_i / J) * J;
    const uint32_t rows = RT > j ? (RT - j + J - 1) / J : 0;  // the group's row tiles

    CircularBuffer cbphi(CB_PHI), cbc(CB_CC);
    cbphi.wait_front(KC * WT);
    cbc.wait_front(NC);
#ifdef MHC_B_SK
    CircularBuffer cbskk(sk::CB_K);
    cbskk.wait_front(2);  // tile 0: column sums, tile 1: row sums
#endif
    for (uint32_t i = 0; i < rows + 4; ++i) {
        if (i < rows) {
            stage_post();
        }
        if (i >= 1 && i - 1 < rows && (i - 1) % NQ == q) {
            stage_coef();
        }
        if (i >= 2 && i - 2 < rows) {
            stage_pre();
        }
        if (i >= 3 && i - 3 < rows && (i - 3) % NQ == q) {
            stage_sumsq();
        }
        if (i >= 4 && i - 4 < rows) {
            stage_apply();
        }
#ifdef MHC_B_SK
        stage_sinkhorn(i, q, rows);
#endif
    }
#ifdef MHC_B_SK
    cbskk.pop_front(2);
#endif
    cbc.pop_front(NC);
    cbphi.pop_front(KC * WT);
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 mHC sublayer boundary in one op (mhc_boundary.mhc_boundary), compute. Core (q, j) owns column chunk q (CC
// column tiles of each stream) of the row tiles of group j (r = j + i J, iteration i); per row the group's leader is
// core i % NQ. Iteration i runs, in this order (the stages of rows i, i - 1, ... so that every cross-core wait is on
// work of an earlier iteration):
//   P(i)      post mix + partial statistics of the chunk (compute_mhc_post_stats.cpp, verbatim): the new stream tiles
//             to CB_OUT2 (DRAM), CB_SN (statistics) and CB_SKEEP (kept for M); the partials to CB_PART (the writer
//             sends them to the row's leader).
//   C(i - 1)  leader only: the NQ chunks' partials (gathered in CB_GP) summed in chunk order, the lanes folded, the
//             coefficients (compute_mhc_fincoef.cpp, verbatim): h_pre | h_post (CB_HP) and the Sinkhorn logits
//             (CB_HR); the writer sends h_pre to the group.
//   M(i - 2)  pre mix of the chunk from the kept new streams (compute_mhc_mix.cpp mode 0, n_out 1; the reader turns
//             h_pre into column tiles): CB_XKEEP (kept for A) and CB_XSEND (the writer sends it to the leader).
//   S(i - 3)  leader only: the row's sum of squares over the CT gathered tiles (CB_GX) in tile order and the lane fold
//             (eltwise_kernel.row_sumsq's sequence) -> CB_SS; the writer broadcasts it (CB_RB); rs = rsqrt(ss INV + EPS)
//             (compute_norm_apply.cpp) -> CB_RSOUT, sent to the group by the writer.
//   A(i - 4)  the norm apply of the kept chunk: (x * rs) * w (mhc_mix_norm's fp32 multiplies), rounded -> CB_OUTN.
// Every stage keeps the arithmetic and order of the separate ops: bit-identical to mhc_post_stats(defer) ->
// mhc_fincoef -> mhc_mix_norm. Dest: fp32, half sync (4 tiles).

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

// the per-lane sum of squares over dest tiles 1 .. NT into tile 0, in tile order; FIRST (CODE odd): tile 0 starts as
// x_1^2, else tile 0 holds the sum so far; NT = CODE / 2 (compute_mhc_mix_norm.cpp)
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
#pragma GCC unroll 3
        for (int k = 2; k <= NT; k++) {
            sfpi::vFloat v = sfpi::dst_reg[k * PT];
            acc = acc + v * v;
        }
        sfpi::dst_reg[0] = acc;
        sfpi::dst_reg++;
    }
}

// the norm apply of one column tile: dest 0 = rs, 1 = x, 2 = the weight; x = (x * rs) * w
inline void mhc_b_apply_sfpu() {
    constexpr int PT = 32;
#pragma GCC unroll 1
    for (int e = 0; e < PT; e++) {
        sfpi::vFloat v = sfpi::dst_reg[PT] * sfpi::dst_reg[0];
        sfpi::dst_reg[PT] = v * sfpi::dst_reg[2 * PT];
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
constexpr uint32_t CB_BCAST = get_compile_time_arg_val(11);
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
constexpr uint32_t U = 1 + WT;
constexpr uint32_t F32 = static_cast<uint32_t>(DataFormat::Float32);
constexpr uint32_t BF16 = static_cast<uint32_t>(DataFormat::Float16_b);
constexpr uint32_t ONE = 0x3F800000u;
constexpr uint32_t D_ACC = 0, D_X = 1;
constexpr uint32_t D_COEF = 1, D_OPND = 2;
constexpr uint32_t D_T = U;  // C: the partial sums' scratch tile
constexpr uint32_t C_INV = 0, C_EPS = 1, C_SCALE = 2, C_BIAS = 3, C_FACTOR = 4, C_SRES = 5, C_BRES = 6;
constexpr uint32_t SQ_BATCH = 3;  // S: tiles per sum-of-squares pass (dest 1 .. 3)
static_assert(WT == 1, "one projection tile (mhc_fincoef)");
}  // namespace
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

FORCE_INLINE void round_to_bf16(uint32_t d) {
    typecast_tile_init<TC_F32, TC_BF16>();
    typecast_tile<TC_F32, TC_BF16>(d);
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

// column tiles (coefficient in column 0) broadcast over the columns into `dst` (exact: bf16 values)
FORCE_INLINE void bcast_columns(uint32_t src, uint32_t dst, uint32_t count) {
    CircularBuffer cs(src), cd(dst);
    cs.wait_front(count);
    unary_bcast_init<BroadcastType::COL>(src);
    for (uint32_t k = 0; k < count; ++k) {
        tile_regs_acquire();
        unary_bcast<BroadcastType::COL>(src, k, D_ACC);
        tile_regs_commit();
        tile_regs_wait();
        cd.reserve_back(1);
        pack_tile(D_ACC, dst);
        cd.push_back(1);
        tile_regs_release();
    }
    unary_bcast_uninit<BroadcastType::COL>(src);
    cs.pop_front(count);
}

// ---- P: compute_mhc_post_stats.cpp's unit, verbatim, + the kept copy of the new tiles
FORCE_INLINE void post_output_o(uint32_t o) {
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
    copy_tile(CB_BCAST, N_COMB + o, D_COEF);
    copy_tile(CB_Y, 0, D_OPND);
    mul_binary_tile_init();
    mul_binary_tile(D_COEF, D_OPND, D_COEF);
    add_binary_tile_init();
    add_binary_tile(D_ACC, D_COEF, D_ACC);
    typecast_tile_init<TC_F32, TC_BF16>();
    typecast_tile<TC_F32, TC_BF16>(D_ACC);
}

FORCE_INLINE void stage_post() {
    DeviceZoneScopedN("MB-P");
    CircularBuffer cbx(CB_X), cby(CB_Y), cbsn(CB_SN), cbo(CB_OUT2), cbp(CB_PART), cbb(CB_BCAST), cbk(CB_SKEEP);
    reconfig_data_format(CB_X, CB_COL);
    pack_reconfig_data_format(CB_BCAST);
    bcast_columns(CB_COL, CB_BCAST, N_COEF);
    cbb.wait_front(N_COEF);
    copy_init(CB_X);
    cbsn.reserve_back(KC);
    cbk.reserve_back(KC);
    for (uint32_t cl = 0; cl < CC; ++cl) {
        cbx.wait_front(N);
        cby.wait_front(1);
        for (uint32_t o = 0; o < N; ++o) {
            tile_regs_acquire();
            post_output_o(o);
            tile_regs_commit();
            tile_regs_wait();
            cbo.reserve_back(1);
            pack_tile(D_ACC, CB_OUT2);
            cbo.push_back(1);
            pack_tile<true>(D_ACC, CB_SN, o * CC + cl);
            pack_tile<true>(D_ACC, CB_SKEEP, o * CC + cl);
            tile_regs_release();
        }
        cbx.pop_front(N);
        cby.pop_front(1);
    }
    cbsn.push_back(KC);
    cbk.push_back(KC);
    cbb.pop_front(N_COEF);

    cbsn.wait_front(KC);
    cbp.reserve_back(U);
    pack_reconfig_data_format(CB_OUT2, CB_PART);
    tile_regs_acquire();
    for (uint32_t k = 0; k < KC; ++k) {
        copy_init(CB_SN);
        copy_tile(CB_SN, k, D_X);
        if (k == 0) {
            mul_binary_tile_init();
            mul_binary_tile(D_X, D_X, D_ACC);
        } else {
            addcmul_tile_init();
            addcmul_tile<DataFormat::Float32>(D_ACC, D_X, D_X, D_ACC, ONE);
        }
    }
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
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t w = 0; w < WT; ++w) {
        pack_tile<true>(w, CB_PART, 1 + w);
    }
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

// ---- M: compute_mhc_mix.cpp mode 0 with one output (the pre mix) over the chunk's kept new tiles
FORCE_INLINE void stage_pre() {
    DeviceZoneScopedN("MB-M");
    CircularBuffer cbpb(CB_PBCAST), cbk(CB_SKEEP), cbxk(CB_XKEEP), cbxs(CB_XSEND);
    reconfig_data_format(CB_PCOL, CB_PCOL);
    pack_reconfig_data_format(CB_PBCAST);
    bcast_columns(CB_PCOL, CB_PBCAST, N);
    cbpb.wait_front(N);
    cbk.wait_front(KC);
    copy_init(CB_SKEEP);
    for (uint32_t cl = 0; cl < CC; ++cl) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < N; ++i) {
            copy_tile(CB_PBCAST, i, D_COEF);
            copy_tile(CB_SKEEP, i * CC + cl, D_OPND);
            mul_binary_tile_init();
            if (i == 0) {
                mul_binary_tile(D_COEF, D_OPND, D_ACC);
            } else {
                mul_binary_tile(D_COEF, D_OPND, D_COEF);
                add_binary_tile_init();
                add_binary_tile(D_ACC, D_COEF, D_ACC);
            }
        }
        typecast_tile_init<TC_F32, TC_BF16>();
        typecast_tile<TC_F32, TC_BF16>(D_ACC);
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
    cbpb.pop_front(N);
}

// ---- S: eltwise_kernel.row_sumsq over the gathered row, then rs (compute_norm_apply.cpp)
template <uint32_t K0>
FORCE_INLINE void sumsq_batches() {
    if constexpr (K0 < CT) {
        constexpr uint32_t NT = (CT - K0 < SQ_BATCH) ? CT - K0 : SQ_BATCH;
        copy_init(CB_GX);
        for (uint32_t t = 0; t < NT; ++t) {
            copy_tile(CB_GX, K0 + t, 1 + t);
        }
        constexpr int CODE = 2 * NT + (K0 == 0 ? 1 : 0);
        MATH((SFPU_UNARY_INIT(unused)));
        MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, mhc_b_sumsq_sfpu<CODE>, 0,
                                               VectorMode::RC_custom)));
        sumsq_batches<K0 + NT>();
    }
}

FORCE_INLINE void stage_sumsq() {
    DeviceZoneScopedN("MB-S");
    CircularBuffer cbgx(CB_GX), cbss(CB_SS), cbrb(CB_RB), cbro(CB_RSOUT);
    reconfig_data_format(CB_GX, CB_GX);
    cbgx.wait_front(CT);
    tile_regs_acquire();
    sumsq_batches<0>();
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

// ---- A: the norm apply of the kept chunk (mhc_mix_norm's arithmetic)
FORCE_INLINE void stage_apply() {
    DeviceZoneScopedN("MB-A");
    CircularBuffer cbrs(CB_RS), cbf(CB_FLAG), cbw(CB_W), cbxk(CB_XKEEP), cbo(CB_OUTN);
    reconfig_data_format(CB_RS, CB_W);
    pack_reconfig_data_format(CB_OUTN);
    cbrs.wait_front(1);
    cbf.wait_front(1);
    const uint32_t mixed = read_flag();
    cbxk.wait_front(CC);
    for (uint32_t cl = 0; cl < CC; ++cl) {
        cbw.wait_front(1);
        tile_regs_acquire();
        reconfig_data_format_srca(CB_RS);
        copy_init(CB_RS);
        copy_tile(CB_RS, 0, 0);
        if (mixed) {
            copy_init(CB_W);
            copy_tile(CB_W, 0, 2);
        } else {
            unary_bcast_init<BroadcastType::ROW>(CB_W);
            unary_bcast<BroadcastType::ROW>(CB_W, 0, 2);
            unary_bcast_uninit<BroadcastType::ROW>(CB_W);
        }
        reconfig_data_format_srca(CB_XKEEP);
        copy_init(CB_XKEEP);
        copy_tile(CB_XKEEP, cl, 1);
        MATH((SFPU_UNARY_INIT(unused)));
        MATH((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, mhc_b_apply_sfpu, 0,
                                               VectorMode::RC_custom)));
        round_to_bf16(1);
        tile_regs_commit();
        cbw.pop_front(1);
        tile_regs_wait();
        cbo.reserve_back(1);
        pack_tile(1, CB_OUTN);
        cbo.push_back(1);
        tile_regs_release();
    }
    cbxk.pop_front(CC);
    cbrs.pop_front(1);
    cbf.pop_front(1);
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(CB_X, CB_COL, CB_OUT2);
    const uint32_t core_i = core_index();
    const uint32_t q = core_i / J, j = core_i - (core_i / J) * J;
    const uint32_t rows = RT > j ? (RT - j + J - 1) / J : 0;  // the group's row tiles

    CircularBuffer cbphi(CB_PHI), cbc(CB_CC);
    cbphi.wait_front(KC * WT);
    cbc.wait_front(NC);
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
    }
    cbc.pop_front(NC);
    cbphi.pop_front(KC * WT);
}

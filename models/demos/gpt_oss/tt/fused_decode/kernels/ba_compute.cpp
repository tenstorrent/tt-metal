// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Block attention, compute (TRISC) (dflash/block_attention.py): one of kv head g's packed Q tiles (tile t = block rows
// 4 t .. 4 t + 3 x query heads 8 g .. 8 g + 7, every row real; one tile per core, the other tile group's core shares
// the K / V reads) over this slice's chunks. Online softmax over groups of G chunks, with the running state (m, l, O)
// in cb_m, cb_l, cb_o (FP32; O unnormalised; the merge / output loops over the core's Tt = 1 Q tiles index them
// cb_m + t ..; the pipelined group loop is written for Tt = 1):
//   S_j = Qs . K_j^T (+ causal mask of the block's chunks); on slice 0's first group also the sink "chunk" (column
//   0 = each head's sink logit: in the max and the sum, no V);
//   m' = max(m, rowmax S); a = exp(m - m'); P_j = exp(S_j - m') (BF16-accurate exp, P in BF16);
//   l' = a l + rowsum P; O' = a O + sum_j P_j . V_j.
// The children's partials (cb_recv: [m, l, O_0, O_1], tree rounds) merge with
//   m' = max(m, m_c); a = exp(m - m'), b = exp(m_c - m'); l' = a l + b l_c; O' = a O + b O_c.
// The root writes out = O / l (BF16); other slices send their state (cb_send).

#include <cstdint>

// BA_EXP_APPROX (diagnosis/speed): 1 = approximate exp for P, 2 = fast approximate exp
#if defined(BA_EXP_APPROX) && BA_EXP_APPROX == 2
#define BA_PX_A true
#define BA_PX_F true
#elif defined(BA_EXP_APPROX) && BA_EXP_APPROX == 1
#define BA_PX_A true
#define BA_PX_F false
#else
#define BA_PX_A false
#define BA_PX_F false
#endif

#include "api/compute/bcast.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#if defined(BA_FIXM) && defined(BA3_NORM)
#include "api/compute/compute_kernel_api.h"  // (log_tile: BA3_NORM)
#endif
#if defined(TRISC_PACK) && defined(BA_FIXM) && defined(BA3_MARGIN)  // (the reference margin: an SFPU scalar add by PACK)
#include "ckernel_sfpu_binop_with_unary.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif

#ifdef BA_PHASES  // (diagnosis: phase timestamps for the device profiler)
#include "api/debug/kernel_profiler.hpp"
#define BA_PH(n) DeviceTimestampedData(n, 0u)
#else
#define BA_PH(n)
#endif
#ifdef TRISC_PACK  // the running-state SFPU ops run on the pack thread
#include "ckernel_sfpu_binary.h"
#include "ckernel_sfpu_binary_max_min.h"
#include "llk_math_eltwise_binary_sfpu_macros.h"
#endif

#ifdef BA_TIMING  // (diagnosis: wait cycles per thread, reported with the device profiler)
#include "api/debug/kernel_profiler.hpp"
#define BA_TW(acc, call)                                             \
    {                                                                \
        const uint64_t t_ = ckernel::read_wall_clock();              \
        call;                                                        \
        acc += static_cast<uint32_t>(ckernel::read_wall_clock() - t_); \
    }
#else
#define BA_TW(acc, call) call;
#endif
namespace {
uint32_t ba_wk = 0, ba_wv = 0, ba_ws = 0, ba_wp = 0, ba_rs = 0, ba_rp = 0, ba_ma = 0, ba_pw = 0;
bool ba_in_loop = false;
}  // namespace
#if defined(BA_TIMING) && BA_TIMING >= 2  // (also the DST hand-off waits: math acquire, pack wait, in the loop)
#define tile_regs_acquire()                                                   \
    {                                                                         \
        const uint64_t ta_ = ckernel::read_wall_clock();                      \
        tile_regs_acquire();                                                  \
        if (ba_in_loop) ba_ma += static_cast<uint32_t>(ckernel::read_wall_clock() - ta_); \
    }
#define tile_regs_wait()                                                      \
    {                                                                         \
        const uint64_t tw_ = ckernel::read_wall_clock();                      \
        tile_regs_wait();                                                     \
        if (ba_in_loop) ba_pw += static_cast<uint32_t>(ckernel::read_wall_clock() - tw_); \
    }
#endif
namespace {
constexpr uint32_t cb_q = get_compile_time_arg_val(0);
constexpr uint32_t cb_k = get_compile_time_arg_val(1);
constexpr uint32_t cb_v = get_compile_time_arg_val(2);
constexpr uint32_t cb_aux = get_compile_time_arg_val(3);
constexpr uint32_t cb_qs = get_compile_time_arg_val(4);
constexpr uint32_t cb_s = get_compile_time_arg_val(5);
constexpr uint32_t cb_p = get_compile_time_arg_val(6);
constexpr uint32_t cb_m = get_compile_time_arg_val(7);     // cb_m + t: Q tile t's running max (FP32)
constexpr uint32_t cb_l = get_compile_time_arg_val(8);     // cb_l + t: running sum
constexpr uint32_t cb_o = get_compile_time_arg_val(9);     // cb_o + t: running output (2 tiles)
constexpr uint32_t cb_ab = get_compile_time_arg_val(10);   // merge factors a, b / 1 / l (FP32)
constexpr uint32_t cb_out = get_compile_time_arg_val(11);  // BF16 output tiles (root)
constexpr uint32_t cb_send = get_compile_time_arg_val(12);
constexpr uint32_t cb_recv = get_compile_time_arg_val(13);
constexpr uint32_t cb_lacc = get_compile_time_arg_val(14);  // the group's P tiles summed (FP32)
constexpr uint32_t scale_bits = get_compile_time_arg_val(15);
constexpr uint32_t M = get_compile_time_arg_val(16);
constexpr uint32_t G = get_compile_time_arg_val(17);
constexpr uint32_t cb_smax = get_compile_time_arg_val(18);
constexpr uint32_t cb_maskm = get_compile_time_arg_val(19);  // (BA_FIXM) aux mask tiles minus the reference m (BF16)
constexpr uint32_t cb_mr = get_compile_time_arg_val(20);     // (BA_FIXM) m rounded to BF16  // (BA_SMAX) per 4-chunk block: the elementwise max of its S tiles
constexpr uint32_t Tt = 1;  // this core's packed Q tiles (of M / 4): one
static_assert(
    M == 16 || M == 8 || M <= 4,
    "one packed Q tile per core: 4 (M = 16), 2 (M = 8) per kv head or 1 (M <= 4, its first M row groups)");
#ifdef BA_SWIN
constexpr uint32_t NM = 4;  // causal masks (tiles 1, 2), the window's first 2 chunks' masks (tiles 3, 4)
#else
constexpr uint32_t NM = 2;
#endif
constexpr uint32_t mask_sink = NM * Tt + 1, tile_sink = NM * Tt + 2, tile_zero = NM * Tt + 3;  // cb_aux tiles
#ifdef BA_LMM
constexpr uint32_t tile_ones = NM * Tt + 4, n_aux_c = NM * Tt + 5;  // (BA_LMM: a BF16 ones tile)
#else
constexpr uint32_t n_aux_c = NM * Tt + 4;
#endif
#if defined(BA_FIXM) && !defined(BA_LMM)
#error "BA_FIXM needs BA_LMM (the row sum from the P . V pass)"
#endif
#if defined(BA_PIPE) && !defined(BA_FIXM)
#error "BA_PIPE pipelines the BA_FIXM loop (cb_p sized for 2 groups by the host)"
#endif

// formats for the next op: SrcA, SrcB operands and the pack output (compute_kernel_hw_startup runs once, at the start)
inline void cfg(uint32_t a, uint32_t b, uint32_t out) {
    reconfig_data_format(a, b);
    pack_reconfig_data_format(out);
}

// FP32-accurate exp of DST tiles (the merge factors: they compound over the groups)
inline void exp_accurate_init() { exp_tile_init<false, 0x3F800000, InputClamping::ClampToNegative, true>(); }
// (the state tiles hold their values in column 0: faces 0 and 2 only, VectorMode::C)
inline void exp_accurate(uint32_t i) {
    exp_tile<false, false, InputClamping::ClampToNegative, 8, true>(i, VectorMode::C);
}

// the running state's SFPU ops on the pack thread (the same calls as binary_max_tile / sub_binary_tile /
// add_binary_tile / exp_accurate, issued by PACK)
inline void pk_max_c(uint32_t a, uint32_t b, uint32_t o) {
    PACK((SFPU_BINARY_INIT_FN(max, sfpu::binary_max_min_init, (true))));
    PACK((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_binary_max_min, (true), a, b, o, VectorMode::C)));
}
inline void pk_max_rc(uint32_t a, uint32_t b, uint32_t o) {
    PACK((SFPU_BINARY_INIT_FN(max, sfpu::binary_max_min_init, (true))));
    PACK((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_binary_max_min, (true), a, b, o, VectorMode::RC)));
}
inline void pk_sub(uint32_t a, uint32_t b, uint32_t o) {
    PACK((SFPU_BINARY_INIT_FN(unused, sfpu::sfpu_binary_init, (false, ckernel::BinaryOp::SUB))));
    PACK((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_sfpu_binary,
        (false, ckernel::BinaryOp::SUB, 8, DST_ACCUM_MODE, ckernel::DstRoundingMode::Default),
        a,
        b,
        o,
        VectorMode::RC)));
}
inline void pk_add(uint32_t a, uint32_t b, uint32_t o) {
    PACK((SFPU_BINARY_INIT_FN(unused, sfpu::sfpu_binary_init, (false, ckernel::BinaryOp::ADD))));
    PACK((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_sfpu_binary,
        (false, ckernel::BinaryOp::ADD, 8, DST_ACCUM_MODE, ckernel::DstRoundingMode::Default),
        a,
        b,
        o,
        VectorMode::RC)));
}
inline void pk_exp_accurate(uint32_t i) {
    exp_packthread_tile_init<false, 0x3F800000, InputClamping::ClampToNegative, true>();
    exp_packthread_tile<false, false, InputClamping::ClampToNegative, 8, true>(i, VectorMode::C);
}

// sub / add of the state tiles on the math thread over faces 0 and 2 only (their values sit in column 0)
inline void mt_sub_c(uint32_t a, uint32_t b, uint32_t o) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_sfpu_binary,
        (false, ckernel::BinaryOp::SUB, 8, DST_ACCUM_MODE, ckernel::DstRoundingMode::Default),
        a,
        b,
        o,
        VectorMode::C)));
}
inline void mt_add_c(uint32_t a, uint32_t b, uint32_t o) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_sfpu_binary,
        (false, ckernel::BinaryOp::ADD, 8, DST_ACCUM_MODE, ckernel::DstRoundingMode::Default),
        a,
        b,
        o,
        VectorMode::C)));
}

// Q tile t's state merged with a partial [m, l, O_0, O_1] at tiles i .. i + 3 of cb (the children's partials)
void merge(uint32_t t, uint32_t cb, uint32_t i) {
    const uint32_t cm = cb_m + t, cl = cb_l + t, co = cb_o + t;
    cb_wait_front(cm, 1);
    cb_wait_front(cl, 1);
    cb_wait_front(co, 2);
    cfg(cm, cb, cm);
    tile_regs_acquire();
    copy_init(cm);
    copy_tile(cm, 0, 0);
    copy_tile(cb, i, 1);
    binary_max_tile_init();
    binary_max_tile(0, 1, 2, VectorMode::C);
    sub_binary_tile_init();
    mt_sub_c(0, 2, 0);
    mt_sub_c(1, 2, 1);
    exp_accurate_init();
    exp_accurate(0);
    exp_accurate(1);
    tile_regs_commit();
    cb_pop_front(cm, 1);
    cb_reserve_back(cm, 1);
    cb_reserve_back(cb_ab, 2);
    tile_regs_wait();
    pack_tile(2, cm);
    pack_tile(0, cb_ab);
    pack_tile(1, cb_ab);
    tile_regs_release();
    cb_push_back(cm, 1);
    cb_push_back(cb_ab, 2);

    cb_wait_front(cb_ab, 2);
    cfg(cl, cb_ab, cl);
    tile_regs_acquire();
    mul_init(cl, cb_ab);
    mul_tiles(cl, cb_ab, 0, 0, 0);
    mul_tiles(cb, cb_ab, i + 1, 1, 1);
    add_binary_tile_init();
    mt_add_c(0, 1, 0);
    tile_regs_commit();
    cb_pop_front(cl, 1);
    cb_reserve_back(cl, 1);
    tile_regs_wait();
    pack_tile(0, cl);
    tile_regs_release();
    cb_push_back(cl, 1);

    tile_regs_acquire();
    mul_bcast_cols_init(co, cb_ab);
    mul_tiles_bcast_cols(co, cb_ab, 0, 0, 0);
    mul_tiles_bcast_cols(co, cb_ab, 1, 0, 1);
    mul_tiles_bcast_cols(cb, cb_ab, i + 2, 1, 2);
    mul_tiles_bcast_cols(cb, cb_ab, i + 3, 1, 3);
    add_binary_tile_init();
    add_binary_tile(0, 2, 0);
    add_binary_tile(1, 3, 1);
    tile_regs_commit();
    cb_pop_front(co, 2);
    cb_reserve_back(co, 2);
    tile_regs_wait();
    pack_tile(0, co);
    pack_tile(1, co);
    tile_regs_release();
    cb_push_back(co, 2);
    cb_pop_front(cb_ab, 2);
}
}  // namespace

void kernel_main() {
    BA_PH("C_START");
    uint32_t info = 0;
    UNPACK(info = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    MATH(info = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    PACK(info = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    const uint32_t nc = info & 0x1FFF;
    if (nc == 0) {
        return;
    }
#ifdef BA_UNIFORM
    const bool sink = false, win_first = (info >> 13) & 1;  // chunk 0 takes mask e = 1 (a window's cut start)
#else
    const bool sink = (info >> 13) & 1, win_first = false;
#endif
    const bool root = (info >> 14) & 1;
    const uint32_t rounds = (info >> 15) & 7;
#ifdef BA_SWIN
    const int32_t off =
        static_cast<int32_t>((info >> 18) & 0x7F) - 1;          // chunk j: causal mask e = j - off (0 <= e <= 1)
    const int32_t woff = static_cast<int32_t>(info >> 25) - 1;  // chunk j: window mask e = j - woff
#else
    const int32_t off = static_cast<int32_t>(info >> 18) - 1;  // chunk j takes causal mask e = j - off (0 <= e <= 1)
    constexpr int32_t woff = -1000;
#endif
    const uint32_t n_groups = (nc + G - 1) / G;
#ifdef BA_TIMING
    const uint64_t ba_t0 = ckernel::read_wall_clock();
#endif
    ba_in_loop = true;

    compute_kernel_hw_startup(cb_q, cb_q, cb_qs);
    cb_wait_front(cb_q, 2 * Tt);
    // Qs = Q * scale
    cb_reserve_back(cb_qs, 2 * Tt);
    for (uint32_t t = 0; t < 2 * Tt; t += 2) {
        tile_regs_acquire();
        copy_init(cb_q);
        copy_tile(cb_q, t, 0);
        copy_tile(cb_q, t + 1, 1);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, scale_bits);
        mul_unary_tile(1, scale_bits);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_qs);
        pack_tile(1, cb_qs);
        tile_regs_release();
    }
    cb_push_back(cb_qs, 2 * Tt);
    cb_pop_front(cb_q, 2 * Tt);
    cb_wait_front(cb_qs, 2 * Tt);
    cb_wait_front(cb_aux, n_aux_c);
    BA_PH("C_AUX");

    // Pipelined groups: every SFPU op of the loop runs on the pack thread (P's exp, the running-state updates) and
    // the math thread issues only FPU ops, so it fills the other DST half while the pack thread runs the SFPU (one
    // SFPU, two instruction streams: the exp no longer serialises the FPU work). Order per group g: P(g)'s first DST
    // block, the scores of g + 1 (cb_s holds 2 groups), P(g)'s other blocks, the row max of g + 1, then l(g) and
    // O(g). The same ops compute every value as in a group-by-group loop (same results). The math thread may issue
    // SFPU ops only before the loop (Qs, the sink tile) and after it (merge, 1 / l).
    static_assert(Tt == 1, "the pipelined loop holds one Q tile's state (cb_s sized for one tile's 2 groups)");
    constexpr uint32_t t = 0;
    const uint32_t cm = cb_m, cl = cb_l, co = cb_o;
    auto qk_block = [&](uint32_t gi, uint32_t jb, uint32_t n) {
        const uint32_t j0 = gi * G;
        const bool extra = sink && gi == 0;  // the sink tile: group 0 only, computed before the loop (prelude)
        if (jb == 0) {
            BA_TW(ba_wk, cb_wait_front(cb_k, 2 * G));
            BA_TW(ba_rs, cb_reserve_back(cb_s, G + 1));
#ifdef BA_SMAX
            cb_reserve_back(cb_smax, (G + 3) / 4);
#endif
        }
        cfg(cb_k, cb_qs, cb_s);
        const uint32_t nb = jb + 4 < n ? 4 : n - jb;
        tile_regs_acquire();
#ifdef BA_MMBLOCK
        // S block = Qs [1 x 2 tiles] . K^T: one matmul_block per inner tile d over the block's nb chunks (K group
        // layout [d][j]): Qs unpacked once per d instead of once per chunk
        matmul_block_init(cb_qs, cb_k, 1, nb, 1, 2);
        for (uint32_t d = 0; d < 2; ++d) {
            matmul_block(cb_qs, cb_k, 2 * t + d, d * G + jb, 0, 1, nb, 1, 2);
        }
        for (uint32_t b = 0; b < 0; ++b) {
#else
        matmul_init(cb_qs, cb_k, 1);
        for (uint32_t b = 0; b < nb; ++b) {
#endif
#if defined(BA_ABL) && (BA_ABL & 1)
            if (b == 0)
#endif
            {
            matmul_tiles(cb_qs, cb_k, 2 * t, 2 * (jb + b), b);
            matmul_tiles(cb_qs, cb_k, 2 * t + 1, 2 * (jb + b) + 1, b);
            }
        }
#ifndef BA_MASK_SKIP
        add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_aux);
#else
        bool mask_init = false;  // (BA_MASK_SKIP: only the chunks with a mask tile get the add; the zero tile's is a no-op)
#endif
        for (uint32_t b = 0; b < nb; ++b) {
            const int32_t e = static_cast<int32_t>(j0 + jb + b) - off;
            const uint32_t jg = j0 + jb + b;
            const int32_t ew = static_cast<int32_t>(jg) - woff;
            const uint32_t mk = (e == 0 || e == 1)       ? 1 + NM * t + e
                                : (ew == 0 || ew == 1)   ? 3 + NM * t + ew
                                : (win_first && jg == 0) ? 1 + NM * t + 1
                                                         : tile_zero;
#ifdef BA_MASK_SKIP
            if (mk == tile_zero) {
                continue;
            }
            if (!mask_init) {
                add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_aux);
                mask_init = true;
            }
#endif
            add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_aux, mk, b);
        }
        tile_regs_commit();
        tile_regs_wait();
#if defined(BA_ABL) && (BA_ABL & 64)
        for (uint32_t b = 0; b < 1; ++b) {
#else
        for (uint32_t b = 0; b < nb; ++b) {
#endif
            pack_tile(b, cb_s);
        }
#ifdef BA_SMAX
        // the block's elementwise max into DST tile 0 (pack-thread SFPU, once the packer has read the S tiles), packed
        // to cb_smax: mx reduces one tile per 4 chunks instead of one per chunk
        if (nb > 1) {
            PACK(TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::PACK));
            for (uint32_t b = 1; b < nb; ++b) {
                pk_max_rc(0, b, 0);
            }
            PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
        }
        pack_tile(0, cb_smax);
#endif
        tile_regs_release();
        if (jb + 4 >= n) {
#ifdef BA_SMAX
            cb_push_back(cb_smax, (G + 3) / 4);
#endif
            if (extra) {
                cfg(cb_aux, cb_aux, cb_s);
                tile_regs_acquire();
                copy_init(cb_aux);
                copy_tile(cb_aux, tile_sink, 0);
                binop_with_scalar_tile_init();
                mul_unary_tile(0, scale_bits);
                add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_aux);
                add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_aux, mask_sink, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_s);
                tile_regs_release();
            }
            cb_push_back(cb_s, G + 1);
            cb_pop_front(cb_k, 2 * G);
        }
    };
    auto qk_all = [&](uint32_t gi, uint32_t n) {
        for (uint32_t jb = 0; jb < n; jb += 4) {
            qk_block(gi, jb, n);
        }
    };
    // m' = max(m, rowmax S) (math: the reduce + m's copy; pack: max, a = exp(m - m'))
    auto mx = [&](uint32_t ns, bool first) {
        BA_TW(ba_ws, cb_wait_front(cb_s, G + 1));
        cfg(cb_s, cb_aux, cm);
        tile_regs_acquire();
#ifdef BA_SMAX
        const uint32_t nch = (first && sink) ? ns - 1 : ns, nbt = (nch + 3) / 4;
        cb_wait_front(cb_smax, (G + 3) / 4);
        reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_smax, cb_aux, cm);
        for (uint32_t j = 0; j < nbt; ++j) {
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_smax, cb_aux, j, 0, 0);
        }
        if (nch < ns) {  // (the sink tile: cb_s tile nch)
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_s, cb_aux, nch, 0, 0);
        }
        reduce_uninit(cb_smax);
        cb_pop_front(cb_smax, (G + 3) / 4);
#else
        reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_s, cb_aux, cm);
#if defined(BA_ABL) && (BA_ABL & 2)
        for (uint32_t j = 0; j < 1; ++j) {
#else
        for (uint32_t j = 0; j < ns; ++j) {
#endif
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_s, cb_aux, j, 0, 0);
        }
        reduce_uninit(cb_s);
#endif
        if (!first) {
            cb_wait_front(cm, 1);
            reconfig_data_format_srca(cm);
            copy_init(cm);
            copy_tile(cm, 0, 1);
        }
        tile_regs_commit();
        if (!first) {
            cb_pop_front(cm, 1);
            cb_reserve_back(cb_ab, 1);
        }
        cb_reserve_back(cm, 1);
        tile_regs_wait();
        if (!first) {
            pk_max_c(0, 1, 0);
            pk_sub(1, 0, 1);
            pk_exp_accurate(1);
            PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
        }
        pack_tile(0, cm);
        if (!first) {
            pack_tile(1, cb_ab);
        }
        tile_regs_release();
        cb_push_back(cm, 1);
        if (!first) {
            cb_push_back(cb_ab, 1);
        }
    };
    // P = exp(S - m') block jb (math: the subtraction; pack: the exp, P and the L1-accumulated sum)
    auto p_block = [&](uint32_t jb, uint32_t ns) {
        if (jb == 0) {
            cb_wait_front(cm, 1);
            BA_TW(ba_rp, cb_reserve_back(cb_p, G + 1));
#ifndef BA_LMM
            cb_reserve_back(cb_lacc, 1);
#endif
        }
        cfg(cb_s, cm, cb_p);
        sub_bcast_cols_init(cb_s, cm);
#ifndef BA_SMAX
        if (jb == 0)
#endif
        {  // (BA_SMAX: qk_block's max runs SFPU inits between the P blocks: init every block)
            exp_packthread_tile_init<BA_PX_A, 0x3F800000, InputClamping::ClampToNegative, false>();
        }
        const uint32_t nb = jb + 4 < ns ? 4 : ns - jb;
        tile_regs_acquire();
#if defined(BA_ABL) && (BA_ABL & 32)
        for (uint32_t b = 0; b < 1; ++b) {
#else
        for (uint32_t b = 0; b < nb; ++b) {
#endif
            sub_tiles_bcast_cols(cb_s, cm, jb + b, 0, b);
        }
        tile_regs_commit();
        tile_regs_wait();
#if defined(BA_ABL) && (BA_ABL & 8)
        for (uint32_t b = 0; b < 1; ++b) {
#else
        for (uint32_t b = 0; b < nb; ++b) {
#endif
            exp_packthread_tile<BA_PX_A, BA_PX_F, InputClamping::ClampToNegative, 8, false>(b);
        }
        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
        // (L1 accumulation is off at each block's start and end and switched at most once in between: every switch
        // waits for the packer to drain)
        pack_reconfig_data_format(cb_p);
#if defined(BA_ABL) && (BA_ABL & 32)
        for (uint32_t b = 0; b < 1; ++b) {
#else
        for (uint32_t b = 0; b < nb; ++b) {
#endif
            pack_tile(b, cb_p);
        }
#ifndef BA_LMM
        pack_reconfig_data_format(cb_lacc);
        uint32_t b0 = 0;
        if (jb == 0) {
            pack_tile<true>(0, cb_lacc, 0);  // the group's first tile overwrites, the others accumulate
            b0 = 1;
        }
#if defined(BA_ABL) && (BA_ABL & 16)
        if (false) {
#else
        if (b0 < nb) {
#endif
            pack_reconfig_l1_acc(1);
            for (uint32_t b = b0; b < nb; ++b) {
                pack_tile<true>(b, cb_lacc, 0);
            }
            pack_reconfig_l1_acc(0);
        }
#endif
        tile_regs_release();
        if (jb + 4 >= ns) {
            cb_push_back(cb_p, G + 1);
#ifndef BA_LMM
            cb_push_back(cb_lacc, 1);
#endif
            cb_pop_front(cb_s, G + 1);
        }
    };
    // l' = a l + rowsum P (math: the reduce, a l; pack: the add)
    auto l_upd = [&](bool first) {
        cb_wait_front(cb_lacc, 1);
        cfg(cb_aux, cb_lacc, cl);
        tile_regs_acquire();
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_lacc, cb_aux, cl);
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_lacc, cb_aux, 0, 0, 0);
        reduce_uninit(cb_lacc);
        if (!first) {
            cb_wait_front(cl, 1);
            cb_wait_front(cb_ab, 1);
            reconfig_data_format(cl, cb_ab);
            mul_init(cl, cb_ab);
            mul_tiles(cl, cb_ab, 0, 0, 1);
        }
        tile_regs_commit();
        if (!first) {
            cb_pop_front(cl, 1);
        }
        cb_reserve_back(cl, 1);
        tile_regs_wait();
        if (!first) {
            pk_add(0, 1, 0);
            PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
        }
        pack_tile(0, cl);
        tile_regs_release();
        cb_push_back(cl, 1);
        cb_pop_front(cb_lacc, 1);
    };
    // O' = a O + sum_j P_j . V_j (FPU only)
    auto pv = [&](uint32_t n, uint32_t ns, bool first) {
        BA_TW(ba_wp, cb_wait_front(cb_p, G + 1));
        BA_TW(ba_wv, cb_wait_front(cb_v, 2 * G));
        tile_regs_acquire();
#ifdef BA_FIXM
        if (!first) {  // (fixed reference: a = 1) O, l copied into DST, the matmuls accumulate onto them
            cb_wait_front(co, 2);
            cb_wait_front(cl, 1);
            cfg(co, co, co);
            copy_init(co);
            copy_tile(co, 0, 0);
            copy_tile(co, 1, 1);
            copy_tile(cl, 0, 2);
        }
        if (false) {
#else
        if (!first) {
#endif
            cb_wait_front(co, 2);
            cfg(co, cb_ab, co);
            mul_bcast_cols_init(co, cb_ab);
            mul_tiles_bcast_cols(co, cb_ab, 0, 0, 0);
            mul_tiles_bcast_cols(co, cb_ab, 1, 0, 1);
#ifdef BA_LMM
            cb_wait_front(cl, 1);
            cfg(cl, cb_ab, cl);
            mul_init(cl, cb_ab);
            mul_tiles(cl, cb_ab, 0, 0, 2);  // a l
#endif
        }
        cfg(cb_v, cb_p, co);
#ifdef BA_MMBLOCK
        // O += P_j . V_j: one matmul_block per chunk (V_j's 2 tiles as the output columns): P_j unpacked once
        matmul_block_init(cb_p, cb_v, 0, 2, 1, n);
        for (uint32_t j = 0; j < n; ++j) {
            matmul_block(cb_p, cb_v, j, 2 * j, 0, 0, 2, 1, n);
        }
        if (false)
#else
        matmul_init(cb_p, cb_v, 0);
#endif
#if defined(BA_ABL) && (BA_ABL & 4)
        for (uint32_t j = 0; j < 1; ++j) {
#else
        for (uint32_t j = 0; j < n; ++j) {
#endif
            matmul_tiles(cb_p, cb_v, j, 2 * j, 0);
            matmul_tiles(cb_p, cb_v, j, 2 * j + 1, 1);
        }
#ifdef BA_LMM
        // new l = a l + P . ones (the sink tile included: in the sum, not in O)
        cfg(cb_aux, cb_p, cl);
        matmul_init(cb_p, cb_aux, 0);
        for (uint32_t j = 0; j < ns; ++j) {
            matmul_tiles(cb_p, cb_aux, j, tile_ones, 2);
        }
#endif
        tile_regs_commit();
        if (!first) {
            cb_pop_front(co, 2);
#ifndef BA_FIXM
            cb_pop_front(cb_ab, 1);
#endif
#ifdef BA_LMM
            cb_pop_front(cl, 1);
#endif
        }
        cb_reserve_back(co, 2);
#ifdef BA_LMM
        cb_reserve_back(cl, 1);
#endif
        tile_regs_wait();
        pack_tile(0, co);
        pack_tile(1, co);
#ifdef BA_LMM
        pack_tile(2, cl);
#endif
        tile_regs_release();
        cb_push_back(co, 2);
#ifdef BA_LMM
        cb_push_back(cl, 1);
#endif
        cb_pop_front(cb_p, G + 1);
        cb_pop_front(cb_v, 2 * G);
    };
    auto group_n = [&](uint32_t gi) { return gi * G + G < nc ? G : nc - gi * G; };
#ifdef BA_FIXM
    // m -> BF16 (cb_mr) -> back into cm: the fixed reference of every group; maskm[k] = aux[k] - m
    auto fixm_setup = [&]() {
        cb_wait_front(cm, 1);
        cfg(cm, cm, cb_mr);
        tile_regs_acquire();
        copy_init(cm);
        copy_tile(cm, 0, 0);
        tile_regs_commit();
        cb_pop_front(cm, 1);
        cb_reserve_back(cb_mr, 1);
        tile_regs_wait();
#ifdef BA3_MARGIN
        // (img_ba3, as ba_compute_ba3.cpp) overflow guard: the fixed reference = group 0's max + BA3_MARGIN (FP32 bits)
        PACK(SFPU_UNARY_INIT(unused));
        PACK(SFPU_UNARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, calculate_binop_with_scalar, (false, 0 /*ADD*/, 8, DST_ACCUM_MODE), 0,
            VectorMode::RC, BA3_MARGIN));
        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
#endif
        pack_tile(0, cb_mr);
        tile_regs_release();
        cb_push_back(cb_mr, 1);
        cb_wait_front(cb_mr, 1);
        cfg(cb_mr, cb_mr, cm);
        tile_regs_acquire();
        copy_init(cb_mr);
        copy_tile(cb_mr, 0, 0);
        tile_regs_commit();
        cb_reserve_back(cm, 1);
        tile_regs_wait();
        pack_tile(0, cm);
        tile_regs_release();
        cb_push_back(cm, 1);
        cb_reserve_back(cb_maskm, tile_zero + 1);
        cfg(cb_aux, cb_mr, cb_maskm);
        sub_bcast_cols_init(cb_aux, cb_mr);
        for (uint32_t k = 1; k <= tile_zero; ++k) {
            if (k > NM * Tt && k != tile_zero) {
                continue;
            }
            tile_regs_acquire();
            sub_tiles_bcast_cols(cb_aux, cb_mr, k, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, cb_maskm, k);
            tile_regs_release();
        }
        cb_push_back(cb_maskm, tile_zero + 1);
        cb_wait_front(cb_maskm, tile_zero + 1);
    };
    // P = exp(S + mask - m) straight from DST (math: QK and the shifted mask add; pack: exp, P)
    auto qkp_block = [&](uint32_t gi, uint32_t jb, uint32_t n) {
        const uint32_t j0 = gi * G;
        if (jb == 0) {
            BA_TW(ba_wk, cb_wait_front(cb_k, 2 * G));
            BA_TW(ba_rp, cb_reserve_back(cb_p, G + 1));
            exp_packthread_tile_init<BA_PX_A, 0x3F800000, InputClamping::ClampToNegative, false>();
        }
        cfg(cb_k, cb_qs, cb_p);
        const uint32_t nb = jb + 4 < n ? 4 : n - jb;
        tile_regs_acquire();
        matmul_init(cb_qs, cb_k, 1);
        for (uint32_t b = 0; b < nb; ++b) {
            matmul_tiles(cb_qs, cb_k, 2 * t, 2 * (jb + b), b);
            matmul_tiles(cb_qs, cb_k, 2 * t + 1, 2 * (jb + b) + 1, b);
        }
        add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_maskm);
        for (uint32_t b = 0; b < nb; ++b) {
            const int32_t e = static_cast<int32_t>(j0 + jb + b) - off;
            const uint32_t jg = j0 + jb + b;
            const int32_t ew = static_cast<int32_t>(jg) - woff;
            const uint32_t mk = (e == 0 || e == 1)       ? 1 + NM * t + e
                                : (ew == 0 || ew == 1)   ? 3 + NM * t + ew
                                : (win_first && jg == 0) ? 1 + NM * t + 1
                                                         : tile_zero;
            add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_maskm, mk, b);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t b = 0; b < nb; ++b) {
            exp_packthread_tile<BA_PX_A, BA_PX_F, InputClamping::ClampToNegative, 8, false>(b);
        }
        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
        for (uint32_t b = 0; b < nb; ++b) {
            pack_tile(b, cb_p);
        }
        tile_regs_release();
        if (jb + 4 >= n) {
            cb_push_back(cb_p, G + 1);
            cb_pop_front(cb_k, 2 * G);
        }
    };
    {
        const uint32_t n0 = group_n(0);
        qk_all(0, n0);
        mx(n0 + (sink ? 1 : 0), true);
        fixm_setup();
    }
#ifdef BA_PIPE
    // BA_PIPE: group g + 1's scores and P before group g's P . V (cb_p holds 2 groups): the math / unpack threads run
    // the next group's QK while the pack thread's SFPU runs this group's last exps, and P . V (FPU only) while the
    // SFPU runs the next group's exps (in the order above, P . V waits for the group's last exp block and the SFPU
    // idles during P . V). The same ops on the same values: bitwise the same results.
    {
        const uint32_t ns0 = group_n(0) + (sink ? 1 : 0);
        for (uint32_t jb = 0; jb < ns0; jb += 4) {
            p_block(jb, ns0);
        }
    }
    for (uint32_t gi = 0; gi < n_groups; ++gi) {
        if (gi + 1 < n_groups) {
            const uint32_t n1 = group_n(gi + 1);
            for (uint32_t jb = 0; jb < n1; jb += 4) {
                qkp_block(gi + 1, jb, n1);
            }
        }
        const uint32_t n = group_n(gi);
        pv(n, n + ((sink && gi == 0) ? 1 : 0), gi == 0);
    }
    if (false)
#endif
    for (uint32_t gi = 0; gi < n_groups; ++gi) {
        const uint32_t n = group_n(gi);
        const uint32_t ns = n + ((sink && gi == 0) ? 1 : 0);
        if (gi == 0) {
            for (uint32_t jb = 0; jb < ns; jb += 4) {
                p_block(jb, ns);
            }
        } else {
            for (uint32_t jb = 0; jb < n; jb += 4) {
                qkp_block(gi, jb, n);
            }
        }
        pv(n, ns, gi == 0);
    }
    cb_pop_front(cb_maskm, tile_zero + 1);
    cb_pop_front(cb_mr, 1);
    if (false)
#endif
    {
        const uint32_t n0 = group_n(0);
        qk_all(0, n0);
        mx(n0 + (sink ? 1 : 0), true);
    }
#ifndef BA_FIXM
    for (uint32_t gi = 0; gi < n_groups; ++gi) {
        const uint32_t n = group_n(gi);
        const uint32_t ns = n + ((sink && gi == 0) ? 1 : 0);
        const bool nxt = gi + 1 < n_groups;
        p_block(0, ns);
        if (nxt) {
            qk_all(gi + 1, group_n(gi + 1));
        }
        for (uint32_t jb = 4; jb < ns; jb += 4) {
            p_block(jb, ns);
        }
        if (nxt) {
            mx(group_n(gi + 1), false);
        }
#ifndef BA_LMM
        l_upd(gi == 0);
#endif
        pv(n, ns, gi == 0);
    }
#endif

    ba_in_loop = false;
#ifdef BA_TIMING
    {
        const uint32_t loop_ = static_cast<uint32_t>(ckernel::read_wall_clock() - ba_t0);
#ifdef TRISC_UNPACK
        DeviceTimestampedData("BA_U_LOOP", loop_);
        DeviceTimestampedData("BA_U_WK", ba_wk);
        DeviceTimestampedData("BA_U_WV", ba_wv);
        DeviceTimestampedData("BA_U_WS", ba_ws);
        DeviceTimestampedData("BA_U_WP", ba_wp);
        DeviceTimestampedData("BA_U_NC", nc);
#endif
#ifdef TRISC_PACK
        DeviceTimestampedData("BA_P_LOOP", loop_);
        DeviceTimestampedData("BA_P_RS", ba_rs);
        DeviceTimestampedData("BA_P_RP", ba_rp);
        DeviceTimestampedData("BA_P_TW", ba_pw);
#endif
#ifdef TRISC_MATH
        DeviceTimestampedData("BA_M_LOOP", loop_);
        DeviceTimestampedData("BA_M_ACQ", ba_ma);
#endif
    }
#endif
    // the children's partials: [m, l, O_0, O_1] per Q tile (merge's and the root's SFPU ops run on the math thread:
    // the pack thread issues no SFPU op after the loop, and its last one precedes the release of the DST half that
    // merge's first acquire takes)
#if defined(BA_FIXM) && defined(BA3_NORM)
    // (img_ba3, as ba_compute_ba3.cpp) the partial re-referenced to m_hat = bf16(m + ln l) before the merge tree:
    // f = exp(m - m_hat), l *= f, O *= f (scratch cb_mr: popped after the loop)
    if (rounds > 0 || !root) {
        const uint32_t cm = cb_m, cl = cb_l, co = cb_o;
        cb_wait_front(cm, 1);
        cb_wait_front(cl, 1);
        cb_wait_front(co, 2);
        cfg(cl, cm, cb_mr);
        tile_regs_acquire();
        copy_init(cl);
        copy_tile(cl, 0, 0);
        copy_tile(cm, 0, 1);
        log_tile_init();
        log_tile(0);
        add_binary_tile_init();
        mt_add_c(0, 1, 0);
        tile_regs_commit();
        cb_reserve_back(cb_mr, 1);
        tile_regs_wait();
        pack_tile(0, cb_mr);
        tile_regs_release();
        cb_push_back(cb_mr, 1);
        cb_wait_front(cb_mr, 1);
        cfg(cm, cb_mr, cb_ab);
        tile_regs_acquire();
        copy_init(cm);
        copy_tile(cm, 0, 0);
        reconfig_data_format_srca(cm, cb_mr);
        copy_init(cb_mr);
        copy_tile(cb_mr, 0, 1);
        sub_binary_tile_init();
        mt_sub_c(0, 1, 0);
        exp_accurate_init();
        exp_accurate(0);
        tile_regs_commit();
        cb_pop_front(cm, 1);
        cb_reserve_back(cm, 1);
        cb_reserve_back(cb_ab, 1);
        tile_regs_wait();
        pack_tile(0, cb_ab);
        pack_tile(1, cm);
        tile_regs_release();
        cb_push_back(cb_ab, 1);
        cb_push_back(cm, 1);
        cb_pop_front(cb_mr, 1);
        cb_wait_front(cb_ab, 1);
        cfg(co, cb_ab, co);
        tile_regs_acquire();
        mul_bcast_cols_init(co, cb_ab);
        mul_tiles_bcast_cols(co, cb_ab, 0, 0, 0);
        mul_tiles_bcast_cols(co, cb_ab, 1, 0, 1);
        mul_tiles_bcast_cols(cl, cb_ab, 0, 0, 2);
        tile_regs_commit();
        cb_pop_front(co, 2);
        cb_pop_front(cl, 1);
        cb_reserve_back(co, 2);
        cb_reserve_back(cl, 1);
        tile_regs_wait();
        pack_tile(0, co);
        pack_tile(1, co);
        pack_tile(2, cl);
        tile_regs_release();
        cb_push_back(co, 2);
        cb_push_back(cl, 1);
        cb_pop_front(cb_ab, 1);
    }
#endif
    BA_PH("C_PREMERGE");
    for (uint32_t r = 0; r < rounds; ++r) {
        cb_wait_front(cb_recv, 4 * Tt);
        for (uint32_t t = 0; t < Tt; ++t) {
            merge(t, cb_recv, 4 * t);
        }
        cb_pop_front(cb_recv, 4 * Tt);
    }

    BA_PH("C_MERGED");
    if (root) {
        // out = O / l
        cb_reserve_back(cb_out, 2 * Tt);
        for (uint32_t t = 0; t < Tt; ++t) {
            const uint32_t cm = cb_m + t, cl = cb_l + t, co = cb_o + t;
            cb_wait_front(cl, 1);
            cfg(cl, cl, cb_ab);
            tile_regs_acquire();
            copy_init(cl);
            copy_tile(cl, 0, 0);
            recip_tile_init();
            recip_tile(0);
            tile_regs_commit();
            cb_reserve_back(cb_ab, 1);
            tile_regs_wait();
            pack_tile(0, cb_ab);
            tile_regs_release();
            cb_push_back(cb_ab, 1);
            cb_wait_front(cb_ab, 1);
            cb_wait_front(co, 2);
            cfg(co, cb_ab, cb_out);
            tile_regs_acquire();
            mul_bcast_cols_init(co, cb_ab);
            mul_tiles_bcast_cols(co, cb_ab, 0, 0, 0);
            mul_tiles_bcast_cols(co, cb_ab, 1, 0, 1);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            pack_tile(1, cb_out);
            tile_regs_release();
            cb_pop_front(cb_ab, 1);
            cb_pop_front(co, 2);
            cb_pop_front(cl, 1);
            cb_wait_front(cm, 1);
            cb_pop_front(cm, 1);
        }
        cb_push_back(cb_out, 2 * Tt);
    } else {
        // send the state: [m, l, O_0, O_1] per Q tile
        cb_reserve_back(cb_send, 4 * Tt);
        for (uint32_t t = 0; t < Tt; ++t) {
            const uint32_t cm = cb_m + t, cl = cb_l + t, co = cb_o + t;
            cb_wait_front(cm, 1);
            cb_wait_front(cl, 1);
            cb_wait_front(co, 2);
            cfg(cm, cm, cb_send);
            tile_regs_acquire();
            copy_init(cm);
            copy_tile(cm, 0, 0);
            copy_tile(cl, 0, 1);
            copy_tile(co, 0, 2);
            copy_tile(co, 1, 3);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_send);
            pack_tile(1, cb_send);
            pack_tile(2, cb_send);
            pack_tile(3, cb_send);
            tile_regs_release();
            cb_pop_front(cm, 1);
            cb_pop_front(cl, 1);
            cb_pop_front(co, 2);
        }
        cb_push_back(cb_send, 4 * Tt);
    }
    BA_PH("C_END");
}

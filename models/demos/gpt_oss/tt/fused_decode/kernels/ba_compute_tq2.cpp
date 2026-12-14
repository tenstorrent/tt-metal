// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Block attention, compute (TRISC), BA_TQ2 (dflash/block_attention.py, tq2=True): both packed Q tiles of kv head g
// (tile t = block rows 4 t .. 4 t + 3 x query heads 8 g .. 8 g + 7, t = 0, 1) on one core over this slice's chunks:
// each K / V tile is read from DRAM, and unpacked for QK, once for both tiles (ba_compute.cpp runs one tile per core,
// the other tile's core copying the leader's K / V over the NOC), and the freed cores take more history slices.
// The math is BA_FIXM + BA_LMM's, per tile bitwise the same as ba_compute.cpp with those flags:
//   group 0 (per tile t): S = Qs_t . K^T (+ causal masks, + the sink "chunk" on slice 0), m_t = rowmax S rounded to
//   BF16 (the fixed reference of every later group), P = exp(S - m_t), O_t = P . V, l_t = P . ones;
//   group g > 0: S + (mask - m_t) in DST (QK for both tiles: one matmul_block per inner tile d, K unpacked once for
//   both rows of Q tiles), P = exp(.) on the pack thread, O_t += P . V, l_t += P . ones.
// Pipelined as BA_PIPE: group g + 1's QK / P blocks (math, unpack; the pack thread's SFPU runs the exps) are issued
// before group g's P . V (FPU only), so the SFPU exps overlap the P . V matmuls: cb_p holds 2 groups' P of both tiles.
// The math thread issues SFPU ops only before group 0's first exp (Qs, the sink tile) and after the loop (merge,
// 1 / l): the SFPU is shared with the pack thread's exps.
// The children's partials (cb_recv: [m, l, O_0, O_1] per tile, tree rounds) merge as in ba_compute.cpp; the root writes
// out = O / l (BF16, 2 tiles per Q tile); other slices send their state (cb_send, 4 tiles per Q tile).
// cb_p pages per group: 2 (G + 1): group 0 tile t's P (and the sink's) at t (G + 1) + j, group g > 0 chunk j tile t at
// 2 j + t. cb_maskm: per tile t 3 pages at 3 t: [causal mask e = 0, e = 1, zero] minus m_t (BF16).

#include <cstdint>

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

#ifdef BA_PHASES  // (diagnosis: phase timestamps for the device profiler)
#include "api/debug/kernel_profiler.hpp"
#define BA_PH(n) DeviceTimestampedData(n, 0u)
#else
#define BA_PH(n)
#endif

#ifdef BA_TIMING  // (diagnosis: wait cycles per thread, reported with the device profiler)
#include "api/debug/kernel_profiler.hpp"
#define BA_TW(acc, call)                                               \
    {                                                                  \
        const uint64_t t_ = ckernel::read_wall_clock();                \
        call;                                                          \
        acc += static_cast<uint32_t>(ckernel::read_wall_clock() - t_); \
    }
#else
#define BA_TW(acc, call) call;
#endif

namespace {
uint32_t ba_wk = 0, ba_wv = 0, ba_wp = 0, ba_rp = 0;

constexpr uint32_t cb_q = get_compile_time_arg_val(0);
constexpr uint32_t cb_k = get_compile_time_arg_val(1);
constexpr uint32_t cb_v = get_compile_time_arg_val(2);
constexpr uint32_t cb_aux = get_compile_time_arg_val(3);
constexpr uint32_t cb_qs = get_compile_time_arg_val(4);
constexpr uint32_t cb_s = get_compile_time_arg_val(5);
constexpr uint32_t cb_p = get_compile_time_arg_val(6);
constexpr uint32_t cb_m = get_compile_time_arg_val(7);  // cb_m + t: Q tile t's max (FP32, the fixed reference)
constexpr uint32_t cb_l = get_compile_time_arg_val(8);  // cb_l + t: sum
constexpr uint32_t cb_o = get_compile_time_arg_val(9);  // cb_o + t: output (2 tiles, unnormalised)
constexpr uint32_t cb_ab = get_compile_time_arg_val(10);
constexpr uint32_t cb_out = get_compile_time_arg_val(11);
constexpr uint32_t cb_send = get_compile_time_arg_val(12);
constexpr uint32_t cb_recv = get_compile_time_arg_val(13);
constexpr uint32_t scale_bits = get_compile_time_arg_val(15);
constexpr uint32_t M = get_compile_time_arg_val(16);
constexpr uint32_t G = get_compile_time_arg_val(17);
constexpr uint32_t cb_maskm = get_compile_time_arg_val(19);
constexpr uint32_t cb_mr = get_compile_time_arg_val(20);
constexpr uint32_t Tt = 2;  // Q tiles on this core
static_assert(M == 8, "BA_TQ2: the 8-row block's 2 packed Q tiles");
#if !defined(BA_LMM) || defined(BA_SWIN) || defined(BA_UNIFORM)
#error "BA_TQ2: the verify's full-attention layers (BA_LMM; no window, not the drafter)"
#endif
constexpr uint32_t NM = 2;                                 // causal masks per tile (aux tiles 1 + NM t + e)
constexpr uint32_t mask_sink = NM * Tt + 1, tile_sink = NM * Tt + 2, tile_zero = NM * Tt + 3, tile_ones = NM * Tt + 4;
constexpr uint32_t n_aux_c = NM * Tt + 5;
constexpr uint32_t PG = 2 * (G + 1);  // cb_p pages per group (both tiles)

inline void cfg(uint32_t a, uint32_t b, uint32_t out) {
    reconfig_data_format(a, b);
    pack_reconfig_data_format(out);
}

inline void exp_accurate_init() { exp_tile_init<false, 0x3F800000, InputClamping::ClampToNegative, true>(); }
inline void exp_accurate(uint32_t i) {
    exp_tile<false, false, InputClamping::ClampToNegative, 8, true>(i, VectorMode::C);
}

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

// Q tile t's state merged with a partial [m, l, O_0, O_1] at tiles i .. i + 3 of cb (ba_compute.cpp merge)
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
    const bool sink = (info >> 13) & 1;
    const bool root = (info >> 14) & 1;
    const uint32_t rounds = (info >> 15) & 7;
    const int32_t off = static_cast<int32_t>(info >> 18) - 1;  // chunk j takes causal mask e = j - off (0 <= e <= 1)
    const uint32_t n_groups = (nc + G - 1) / G;
    auto group_n = [&](uint32_t gi) { return gi * G + G < nc ? G : nc - gi * G; };
#ifdef BA_TIMING
    const uint64_t ba_t0 = ckernel::read_wall_clock();
#endif

    compute_kernel_hw_startup(cb_q, cb_q, cb_qs);
    // Qs = Q * scale (both tiles: cb_q pages 2 t + d)
    cb_wait_front(cb_q, 2 * Tt);
    cb_reserve_back(cb_qs, 2 * Tt);
    for (uint32_t t = 0; t < Tt; ++t) {
        tile_regs_acquire();
        copy_init(cb_q);
        copy_tile(cb_q, 2 * t, 0);
        copy_tile(cb_q, 2 * t + 1, 1);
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
    // the sink "chunk" (slice 0): column 0 = the heads' sink logits (aux sink tile * scale), the other columns masked,
    // into cb_ab (FP32, free until the merges) once: its SFPU op (math thread) precedes every pack-thread exp (the
    // SFPU is one unit for both threads); each tile's group 0 copies it into cb_s
    if (sink) {
        cfg(cb_aux, cb_aux, cb_ab);
        tile_regs_acquire();
        copy_init(cb_aux);
        copy_tile(cb_aux, tile_sink, 0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, scale_bits);
        add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_aux);
        add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_aux, mask_sink, 0);
        tile_regs_commit();
        cb_reserve_back(cb_ab, 1);
        tile_regs_wait();
        pack_tile(0, cb_ab);
        tile_regs_release();
        cb_push_back(cb_ab, 1);
        cb_wait_front(cb_ab, 1);
    }

    // ---- group 0, tile by tile (the reference m_t): S packed FP32 to cb_s (G + 1 pages: one tile at a time) ----
    // the mask of chunk jg (group-relative chunk index from the slice start): causal e = jg - off
    auto mask_e = [&](uint32_t jg) -> int32_t { return static_cast<int32_t>(jg) - off; };
    auto qk0 = [&](uint32_t t, uint32_t n) {
        cb_reserve_back(cb_s, G + 1);
        for (uint32_t jb = 0; jb < n; jb += 4) {
            const uint32_t nb = jb + 4 < n ? 4 : n - jb;
            cfg(cb_k, cb_qs, cb_s);
            tile_regs_acquire();
            matmul_init(cb_qs, cb_k, 1);
            for (uint32_t b = 0; b < nb; ++b) {
                matmul_tiles(cb_qs, cb_k, 2 * t, 2 * (jb + b), b);
                matmul_tiles(cb_qs, cb_k, 2 * t + 1, 2 * (jb + b) + 1, b);
            }
            add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_aux);
            for (uint32_t b = 0; b < nb; ++b) {
                const int32_t e = mask_e(jb + b);
                const uint32_t mk = (e == 0 || e == 1) ? 1 + NM * t + e : tile_zero;
                add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_aux, mk, b);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t b = 0; b < nb; ++b) {
                pack_tile(b, cb_s);
            }
            tile_regs_release();
        }
        if (sink) {  // the sink tile (from cb_ab: FPU copy only; its later uses unpack it to TF32 as before)
            cfg(cb_ab, cb_ab, cb_s);
            tile_regs_acquire();
            copy_init(cb_ab);
            copy_tile(cb_ab, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_s);
            tile_regs_release();
        }
        cb_push_back(cb_s, G + 1);
    };
    // m_t = rowmax over the ns S tiles -> cb_m + t
    auto mx0 = [&](uint32_t t, uint32_t ns) {
        cb_wait_front(cb_s, G + 1);
        cfg(cb_s, cb_aux, cb_m + t);
        tile_regs_acquire();
        reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_s, cb_aux, cb_m + t);
        for (uint32_t j = 0; j < ns; ++j) {
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_s, cb_aux, j, 0, 0);
        }
        reduce_uninit(cb_s);
        tile_regs_commit();
        cb_reserve_back(cb_m + t, 1);
        tile_regs_wait();
        pack_tile(0, cb_m + t);
        tile_regs_release();
        cb_push_back(cb_m + t, 1);
    };
    // m_t -> BF16 (cb_mr page t) -> back into cb_m + t; cb_maskm pages 3 t ..: [causal e = 0, e = 1, zero] - m_t
    auto fixm_setup = [&](uint32_t t) {
        const uint32_t cm = cb_m + t;
        cb_wait_front(cm, 1);
        cfg(cm, cm, cb_mr);
        tile_regs_acquire();
        copy_init(cm);
        copy_tile(cm, 0, 0);
        tile_regs_commit();
        cb_pop_front(cm, 1);
        cb_reserve_back(cb_mr, 1);
        tile_regs_wait();
        pack_tile(0, cb_mr);
        tile_regs_release();
        cb_push_back(cb_mr, 1);
        cb_wait_front(cb_mr, t + 1);
        cfg(cb_mr, cb_mr, cm);
        tile_regs_acquire();
        copy_init(cb_mr);
        copy_tile(cb_mr, t, 0);
        tile_regs_commit();
        cb_reserve_back(cm, 1);
        tile_regs_wait();
        pack_tile(0, cm);
        tile_regs_release();
        cb_push_back(cm, 1);
        cb_reserve_back(cb_maskm, 3);
        cfg(cb_aux, cb_mr, cb_maskm);
        sub_bcast_cols_init(cb_aux, cb_mr);
        for (uint32_t k = 0; k < 3; ++k) {
            const uint32_t a = k < 2 ? 1 + NM * t + k : tile_zero;
            tile_regs_acquire();
            sub_tiles_bcast_cols(cb_aux, cb_mr, a, t, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_maskm);
            tile_regs_release();
        }
        cb_push_back(cb_maskm, 3);
    };
    // group 0's P of tile t (= exp(S - m_t), the S tiles in cb_s) -> cb_p pages t (G + 1) + j
    auto p0 = [&](uint32_t t, uint32_t ns) {
        const uint32_t cm = cb_m + t;
        cb_wait_front(cm, 1);
        for (uint32_t jb = 0; jb < ns; jb += 4) {
            const uint32_t nb = jb + 4 < ns ? 4 : ns - jb;
            cfg(cb_s, cm, cb_p);
            sub_bcast_cols_init(cb_s, cm);
            if (jb == 0) {
                exp_packthread_tile_init<false, 0x3F800000, InputClamping::ClampToNegative, false>();
            }
            tile_regs_acquire();
            for (uint32_t b = 0; b < nb; ++b) {
                sub_tiles_bcast_cols(cb_s, cm, jb + b, 0, b);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t b = 0; b < nb; ++b) {
                exp_packthread_tile<false, false, InputClamping::ClampToNegative, 8, false>(b);
            }
            PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
            for (uint32_t b = 0; b < nb; ++b) {
                pack_tile<true>(b, cb_p, t * (G + 1) + jb + b);
            }
            tile_regs_release();
        }
        cb_pop_front(cb_s, G + 1);
    };
    // group gi > 0, chunks [jb, jb + 2): S of both tiles (DST 2 b + t: one matmul_block per inner tile d, rows = the 2
    // Q tiles, K unpacked once for both), + (mask - m_t), P = exp on the pack thread -> cb_p pages 2 j + t
    auto qkp = [&](uint32_t gi, uint32_t jb, uint32_t n) {
        const uint32_t j0 = gi * G;
        if (jb == 0) {
            BA_TW(ba_wk, cb_wait_front(cb_k, 2 * G));
            BA_TW(ba_rp, cb_reserve_back(cb_p, PG));
            exp_packthread_tile_init<false, 0x3F800000, InputClamping::ClampToNegative, false>();
        }
        const uint32_t nb = jb + 2 < n ? 2 : n - jb;
        cfg(cb_k, cb_qs, cb_p);
        tile_regs_acquire();
#ifdef BA_TQ2_QKT  // (fallback: one matmul_tiles per (tile, d): K unpacked per tile)
        matmul_init(cb_qs, cb_k, 1);
        for (uint32_t b = 0; b < nb; ++b) {
            for (uint32_t t = 0; t < Tt; ++t) {
                matmul_tiles(cb_qs, cb_k, 2 * t, 2 * (jb + b), 2 * b + t);
                matmul_tiles(cb_qs, cb_k, 2 * t + 1, 2 * (jb + b) + 1, 2 * b + t);
            }
        }
#else
        // in0 = cb_qs [Q_0 d0, Q_0 d1, Q_1 d0, Q_1 d1] (rt = 2 rows at stride kt = 2), in1 = K tile (chunk, d) (ct = 1,
        // transposed): DST 2 b + t += Qs_t[:, d] . K_(chunk, d)^T
        matmul_block_init(cb_qs, cb_k, 1, 1, Tt, 2);
        for (uint32_t b = 0; b < nb; ++b) {
            for (uint32_t d = 0; d < 2; ++d) {
                matmul_block(cb_qs, cb_k, d, 2 * (jb + b) + d, 2 * b, 1, 1, Tt, 2);
            }
        }
#endif
        add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_maskm);
        for (uint32_t b = 0; b < nb; ++b) {
            const int32_t e = mask_e(j0 + jb + b);
            const uint32_t k = (e == 0 || e == 1) ? static_cast<uint32_t>(e) : 2;
            for (uint32_t t = 0; t < Tt; ++t) {
                add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_maskm, 3 * t + k, 2 * b + t);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < 2 * nb; ++i) {
            exp_packthread_tile<false, false, InputClamping::ClampToNegative, 8, false>(i);
        }
        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
        for (uint32_t i = 0; i < 2 * nb; ++i) {
            pack_tile<true>(i, cb_p, 2 * jb + i);
        }
        tile_regs_release();
        if (jb + 2 >= n) {
            cb_push_back(cb_p, PG);
            cb_pop_front(cb_k, 2 * G);
        }
    };
    // O_t' = O_t + sum_j P_tj . V_j, l_t' = l_t + sum_j P_tj . ones (FPU only); P_tj at cb_p page p0 + ps j (group 0:
    // ns tiles with the sink's, which joins the sum, not O)
    auto pv = [&](uint32_t t, uint32_t n, uint32_t ns, bool first, uint32_t pb, uint32_t ps) {
        const uint32_t cl = cb_l + t, co = cb_o + t;
        if (t == 0) {
            BA_TW(ba_wp, cb_wait_front(cb_p, PG));
            BA_TW(ba_wv, cb_wait_front(cb_v, 2 * G));
        }
        tile_regs_acquire();
        if (!first) {
            cb_wait_front(co, 2);
            cb_wait_front(cl, 1);
            cfg(co, co, co);
            copy_init(co);
            copy_tile(co, 0, 0);
            copy_tile(co, 1, 1);
            copy_tile(cl, 0, 2);
        }
        cfg(cb_v, cb_p, co);
        matmul_init(cb_p, cb_v, 0);
        for (uint32_t j = 0; j < n; ++j) {
            matmul_tiles(cb_p, cb_v, pb + ps * j, 2 * j, 0);
            matmul_tiles(cb_p, cb_v, pb + ps * j, 2 * j + 1, 1);
        }
        cfg(cb_aux, cb_p, cl);
        matmul_init(cb_p, cb_aux, 0);
        for (uint32_t j = 0; j < ns; ++j) {
            matmul_tiles(cb_p, cb_aux, pb + ps * j, tile_ones, 2);
        }
        tile_regs_commit();
        if (!first) {
            cb_pop_front(co, 2);
            cb_pop_front(cl, 1);
        }
        cb_reserve_back(co, 2);
        cb_reserve_back(cl, 1);
        tile_regs_wait();
        pack_tile(0, co);
        pack_tile(1, co);
        pack_tile(2, cl);
        tile_regs_release();
        cb_push_back(co, 2);
        cb_push_back(cl, 1);
        if (t == Tt - 1) {
            cb_pop_front(cb_p, PG);
            cb_pop_front(cb_v, 2 * G);
        }
    };

    {
        const uint32_t n0 = group_n(0), ns0 = n0 + (sink ? 1 : 0);
        BA_TW(ba_wk, cb_wait_front(cb_k, 2 * G));
        cb_reserve_back(cb_p, PG);
        for (uint32_t t = 0; t < Tt; ++t) {
            qk0(t, n0);
            mx0(t, ns0);
            fixm_setup(t);
            p0(t, ns0);
        }
        cb_push_back(cb_p, PG);
        cb_pop_front(cb_k, 2 * G);
        if (sink) {
            cb_pop_front(cb_ab, 1);
        }
        cb_wait_front(cb_maskm, 3 * Tt);
    }
    for (uint32_t gi = 0; gi < n_groups; ++gi) {
        if (gi + 1 < n_groups) {
            const uint32_t n1 = group_n(gi + 1);
            for (uint32_t jb = 0; jb < n1; jb += 2) {
                qkp(gi + 1, jb, n1);
            }
        }
        const uint32_t n = group_n(gi);
        for (uint32_t t = 0; t < Tt; ++t) {
            if (gi == 0) {
                pv(t, n, n + (sink ? 1 : 0), true, t * (G + 1), 1);
            } else {
                pv(t, n, n, false, t, 2);
            }
        }
    }
    cb_pop_front(cb_maskm, 3 * Tt);
    cb_pop_front(cb_mr, Tt);

#ifdef BA_TIMING
    {
        const uint32_t loop_ = static_cast<uint32_t>(ckernel::read_wall_clock() - ba_t0);
#ifdef TRISC_UNPACK
        DeviceTimestampedData("BA_U_LOOP", loop_);
        DeviceTimestampedData("BA_U_WK", ba_wk);
        DeviceTimestampedData("BA_U_WV", ba_wv);
        DeviceTimestampedData("BA_U_WP", ba_wp);
        DeviceTimestampedData("BA_U_NC", nc);
#endif
#ifdef TRISC_PACK
        DeviceTimestampedData("BA_P_LOOP", loop_);
        DeviceTimestampedData("BA_P_RP", ba_rp);
#endif
    }
#endif
    // the children's partials (merge's and the root's SFPU ops on the math thread: the pack thread's last SFPU op, the
    // last group's exps, precedes the release of the DST halves the final P . V passes take)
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
        // out = O / l, per tile: cb_out pages 2 t + d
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

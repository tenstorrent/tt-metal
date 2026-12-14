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

// BA3 (img_ba3, DFLASH_BA3=1): ba_compute_tq2.cpp's math (2 Q tiles per K / V tile, FIXM reference, S and the exact
// exp in DST, P packed once) with the loop's per-block overheads removed:
//   - one format setup per thread for the loop: QK and P . V unpack the same formats (BFP8 K / V on SrcA, BF16 Qs /
//     P / masks on SrcB), so no reconfig per block; only the row sum's ones tile switches SrcA (once per group), and
//     the packer switches BF16 P <-> FP32 O / l once per group;
//   - O and l accumulate in L1 with the packer's FP32 L1 accumulation (FIXM: the reference is fixed, a = 1), instead
//     of being copied back into DST each group (2 unpack reconfigs + 6 FP32 unpacks per group gone; O no longer passes
//     SrcA's TF32 on the way back: at least as precise);
//   - P . V and the row sum as matmul_block over both Q tiles (rt 2): each V tile unpacked once for both tiles;
//   - G = BA3_G chunks per group (default 8).
// DST is FP32 (4 tiles per half): a QK block is 2 chunks x 2 Q tiles (4 tile-chunks, as tq2).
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
#include "api/compute/compute_kernel_api.h"  // (log_tile: BA3_NORM)
#if defined(TRISC_PACK) && defined(BA3_MARGIN)  // (the reference margin: an SFPU scalar add issued by PACK)
#include "ckernel_sfpu_binop_with_unary.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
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
#ifdef BA3_MARGIN
        // overflow guard: the fixed reference is group 0's max (with the sink on slice 0) + BA3_MARGIN (FP32 bits; 32:
        // exp(S - ref) overflows only for S > max0 + 120; terms below max0 - 55 flush to 0, weight < e^-55 of the max
        // term). On the pack thread (the SFPU's owner from here on: no math-thread SFPU op until the merge); cm, the
        // masks and every exp use the same raised reference, so O / l are unchanged up to rounding.
        PACK(SFPU_UNARY_INIT(unused));
        PACK(SFPU_UNARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, calculate_binop_with_scalar, (false, 0 /*ADD*/, 8, DST_ACCUM_MODE), 0,
            VectorMode::RC, BA3_MARGIN));
        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
#endif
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
        tile_regs_acquire();  // (BA3: formats set once for the loop, restored by pv3)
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
    [[maybe_unused]] auto pv = [&](uint32_t t, uint32_t n, uint32_t ns, bool first, uint32_t pb, uint32_t ps) {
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

    // BA3: group gi's P . V and row sums for both Q tiles; O / l accumulate in L1 (the packer's FP32 L1 accumulation
    // from group 1 on). Group 0's P is per tile (tile t at t (G + 1) + j, the sink's after its chunks), later groups'
    // interleaved (2 j + t). Leaves the loop's formats (SrcA K / V, packer BF16 P, no L1 accumulation) as it found them.
    auto pv3 = [&](uint32_t gi) {
        const uint32_t n = group_n(gi);
        const bool first = gi == 0;
        const uint32_t ns = n + ((first && sink) ? 1 : 0);
        const uint32_t kt = first ? G + 1 : 1;  // in0 row stride (rows = the 2 Q tiles)
        BA_TW(ba_wp, cb_wait_front(cb_p, PG));
        BA_TW(ba_wv, cb_wait_front(cb_v, 2 * G));
        tile_regs_acquire();
        matmul_block_init(cb_p, cb_v, 0, 2, Tt, kt);
        for (uint32_t j = 0; j < n; ++j) {
            matmul_block(cb_p, cb_v, first ? j : 2 * j, 2 * j, 0, 0, 2, Tt, kt);  // DST 2 t + d
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_p, cb_o);
        if (!first) {
            pack_reconfig_l1_acc(1);
        }
        for (uint32_t t = 0; t < Tt; ++t) {
            pack_tile<true>(2 * t, cb_o + t, 0);
            pack_tile<true>(2 * t + 1, cb_o + t, 1);
        }
        tile_regs_release();
        reconfig_data_format_srca(cb_v, cb_aux);
        tile_regs_acquire();
        matmul_block_init(cb_p, cb_aux, 0, 1, Tt, kt);
        for (uint32_t j = 0; j < ns; ++j) {
            matmul_block(cb_p, cb_aux, first ? j : 2 * j, tile_ones, 0, 0, 1, Tt, kt);  // DST t
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < Tt; ++t) {
            pack_tile<true>(t, cb_l + t, 0);
        }
        tile_regs_release();
        reconfig_data_format_srca(cb_aux, cb_k);
        pack_reconfig_l1_acc(0);
        pack_reconfig_data_format(cb_o, cb_p);
        cb_pop_front(cb_p, PG);
        cb_pop_front(cb_v, 2 * G);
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
    BA_PH("C_G0");
    // BA3 loop: formats once (QK and P . V share them), O / l slots reserved once and pushed after the last group
    cfg(cb_k, cb_qs, cb_p);
    for (uint32_t t = 0; t < Tt; ++t) {
        cb_reserve_back(cb_o + t, 2);
        cb_reserve_back(cb_l + t, 1);
    }
    for (uint32_t gi = 0; gi < n_groups; ++gi) {
        if (gi + 1 < n_groups) {
            const uint32_t n1 = group_n(gi + 1);
            for (uint32_t jb = 0; jb < n1; jb += 2) {
                qkp(gi + 1, jb, n1);
            }
        }
        pv3(gi);
    }
    for (uint32_t t = 0; t < Tt; ++t) {
        cb_push_back(cb_o + t, 2);
        cb_push_back(cb_l + t, 1);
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
    BA_PH("C_LOOPEND");
#ifdef BA3_NORM
    // BA3_NORM: each slice's partial re-referenced to (about) its log-sum-exp before the merge tree: m_hat = bf16(m +
    // ln l), f = exp(m - m_hat), l *= f, O *= f (l becomes ~1). The fixed reference m (group 0's max + margin) can sit
    // far below the slice's true max; merging raw partials then computes exp(m_child - m') < e^-87 = 0 for a child
    // whose l is huge and drops it (a late key > 87 above another slice's reference). (scratch: cb_mr, free after the loop; not cb_out, which the data-movement kernels drain) m_hat is BF16 so the merge's
    // copies of m (through SrcA) stay exact.
    if (rounds > 0 || !root) {
#ifdef BA3_NORM2
        // (BA3_NORM2: steps 1 and 2 for both tiles in one DST pass each; same ops, same order per tile)
        static_assert(Tt == 2, "BA3_NORM2: both Q tiles");
        for (uint32_t t = 0; t < Tt; ++t) {
            cb_wait_front(cb_m + t, 1);
            cb_wait_front(cb_l + t, 1);
            cb_wait_front(cb_o + t, 2);
        }
        cfg(cb_l, cb_m, cb_mr);
        tile_regs_acquire();
        copy_init(cb_l);
        copy_tile(cb_l, 0, 0);
        copy_tile(cb_m, 0, 1);
        copy_tile(cb_l + 1, 0, 2);
        copy_tile(cb_m + 1, 0, 3);
        log_tile_init();
        // (column faces only, as in the merge: m / l live in column 0)
        MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_log, (APPROX, false, false, DST_ACCUM_MODE), 0, VectorMode::C, 0));
        MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_log, (APPROX, false, false, DST_ACCUM_MODE), 2, VectorMode::C, 0));
        add_binary_tile_init();
        mt_add_c(0, 1, 0);
        mt_add_c(2, 3, 2);
        tile_regs_commit();
        cb_reserve_back(cb_mr, 2);
        tile_regs_wait();
        pack_tile(0, cb_mr);
        pack_tile(2, cb_mr);
        tile_regs_release();
        cb_push_back(cb_mr, 2);
        cb_wait_front(cb_mr, 2);
        cfg(cb_m, cb_mr, cb_ab);
        tile_regs_acquire();
        copy_init(cb_m);
        copy_tile(cb_m, 0, 0);
        copy_tile(cb_m + 1, 0, 2);
        reconfig_data_format_srca(cb_m, cb_mr);
        copy_init(cb_mr);
        copy_tile(cb_mr, 0, 1);
        copy_tile(cb_mr, 1, 3);
        sub_binary_tile_init();
        mt_sub_c(0, 1, 0);
        mt_sub_c(2, 3, 2);
        exp_accurate_init();
        exp_accurate(0);
        exp_accurate(2);
        tile_regs_commit();
        cb_pop_front(cb_m, 1);
        cb_pop_front(cb_m + 1, 1);
        cb_reserve_back(cb_m, 1);
        cb_reserve_back(cb_m + 1, 1);
        cb_reserve_back(cb_ab, 2);
        tile_regs_wait();
        pack_tile(0, cb_ab);
        pack_tile(2, cb_ab);
        pack_tile(1, cb_m);
        pack_tile(3, cb_m + 1);
        tile_regs_release();
        cb_push_back(cb_ab, 2);
        cb_push_back(cb_m, 1);
        cb_push_back(cb_m + 1, 1);
        cb_pop_front(cb_mr, 2);
        cb_wait_front(cb_ab, 2);
        cfg(cb_o, cb_ab, cb_o);
        mul_bcast_cols_init(cb_o, cb_ab);
        for (uint32_t t = 0; t < Tt; ++t) {
            const uint32_t cl = cb_l + t, co = cb_o + t;
            tile_regs_acquire();
            mul_tiles_bcast_cols(co, cb_ab, 0, t, 0);
            mul_tiles_bcast_cols(co, cb_ab, 1, t, 1);
            mul_tiles_bcast_cols(cl, cb_ab, 0, t, 2);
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
        }
        cb_pop_front(cb_ab, 2);
#else
        for (uint32_t t = 0; t < Tt; ++t) {
            const uint32_t cm = cb_m + t, cl = cb_l + t, co = cb_o + t;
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
    }
#endif
    // (BA_TREE_TILE) tile t's state to the parent: cb_send pages 4 t .. (the writer sends them as one transfer)
    auto send_tile = [&](uint32_t t) {
        cb_reserve_back(cb_send, 4);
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
        cb_push_back(cb_send, 4);
    };
    BA_PH("C_PREMERGE");
#ifdef BA_TREE_TILE
    // cb_recv slot (r, t) = pages 8 r + 4 t (the reader pushes them in that order as each child's tile lands)
    static_assert(Tt == 2, "BA_TREE_TILE: both Q tiles");
    constexpr bool tree_tile = true;
    // round by round as before; in the last round tile 0 goes to the parent before tile 1 merges
    for (uint32_t r = 0; r < rounds; ++r) {
        for (uint32_t t = 0; t < Tt; ++t) {
            cb_wait_front(cb_recv, 8 * r + 4 * t + 4);
            merge(t, cb_recv, 8 * r + 4 * t);
            if (!root && r + 1 == rounds) {
                send_tile(t);
            }
        }
    }
    if (!root && rounds == 0) {
        for (uint32_t t = 0; t < Tt; ++t) {
            send_tile(t);
        }
    }
    if (rounds) {
        cb_pop_front(cb_recv, 8 * rounds);
    }
#else
    constexpr bool tree_tile = false;
    for (uint32_t r = 0; r < rounds; ++r) {
        cb_wait_front(cb_recv, 4 * Tt);
        for (uint32_t t = 0; t < Tt; ++t) {
            merge(t, cb_recv, 4 * t);
        }
        cb_pop_front(cb_recv, 4 * Tt);
    }
#endif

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
    } else if (!tree_tile) {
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

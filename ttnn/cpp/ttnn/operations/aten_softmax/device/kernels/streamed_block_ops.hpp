// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// streamed_block_ops.hpp — Perf 2 (streamed_block_ops_v2): last_streaming's two compute passes as
// resident-style block operations, built ON the op's graduated pair2 exp core (shifted_exp_sfpu.hpp, Blackhole
// hand-scheduled two-chain TTI) and row scope (row_scope_sfpu.hpp: an H-row tile runs only its valid rows' vectors).
// Round 1's streamed_block_ops carried its own SFPI exp and full-tile scope; this version reuses both graduated levers
// and replaces only the per-tile structure around them.
//
// Stats pass, one chunk in ONE DEST window (slots: x 0..2, S 2, L 3), the state round-tripped through cb_lane_max /
// cb_lane_sum per chunk exactly as the baseline (aten_softmax::online_stats_chunk):
//   1. lane max   L = max(L_old | x_0, x_1, ...)  up to 3 x tiles per SFPU pass (max_tiles: the library's
//                 calculate_binary_max_min swap — SFPSWAP(VC = x, VD = acc, mod 9) — in the same tile order), the
//                 SFPU init once per pass instead of per tile;
//   2. clamp + rescale — the baseline's own calls (once per chunk);
//   3. running sum  S = ((S + exp(x_0 - L)) + exp(x_1 - L)) ...  2 x tiles per SFPU pass (exp_acc_tiles: two pair2
//                 chains = the two tiles at one SFPU vector, sharing the L load, then the two adds in tile order), one
//                 exp init per chunk instead of 2 SFPU inits per tile.
//   Same float32 operations in the same order as the baseline: bitwise equal.
// Emit pass, per DEST window up to 3 x tiles + ONE packed stats tile (slot 3: M in faces 0 / 2, the normalizer — or
// log S — in faces 1 / 3; a col-broadcast stat is constant along a tile row and faces 0 / 1 (2 / 3) cover the same
// rows), built once per segment into cb_exp_tiles (idle in last_streaming after the finalize):
//   softmax / safe_softmax: x = exp(x - M) * norm   pair2 chains = SFPU vectors d, d + 1 of one tile (the same
//                                                   rows, even / odd columns: ONE M load and ONE norm load serve
//                                                   both), the product the same SFPMAD as MulBinary;
//   log_softmax:            x = (x - M) - log S     (SubBinary's two subtractions, now row-scoped too).
//   Per tile: 1 + 1/3 unpacks instead of 3 (x + two col-broadcast unpacks), 1/3 SFPU call instead of 2, the SFPU
//   init once per chunk instead of 2 per tile, no per-element unpack reconfig per tile.
//
// Raw-LLK justification (helper-first policy), per kernel-lib helper bypassed:
//  - compute_kernel_lib::eltwise_chain (the baseline emit): each lane carries its own broadcast stats, so a 3-slot
//    (x, M, norm) chain fits ONE lane in fp32 half-sync DEST — 3 unpacks, 2 SFPU inits + calls per output tile. It
//    cannot share one stats tile across a window's lanes, address a stat in a neighbouring face (the packed tile), or
//    run a multi-tile SFPU pass.                                                                   [capability]
//  - binary_max_tile / add_binary_tile (the baseline fold, via fold_tiles_elementwise): one tile per SFPU call with
//    its init, and the shifted-exp pre-op reprograms the SFPU every tile; there is no multi-tile fold or fused
//    exp-accumulate SFPU call.                                                                    [capability]
// Blackhole only (the pair2 TTI encodings); other architectures would take an SFPI body (round 1's sbo_block_ops).
//
// Measured (whole op, Blackhole p150b, chip 2, device kernel ns, bitwise equal to the op on every cell):
//   (1,16,1,32768) safe bf16 186.6-191.0 -> 163.6-165.7 us; compute floor (no reads / writes) 160.2 -> 77.0 us
//   (1,16,1,32768) safe f32  346.7-350.0 -> 295.8-297.3 us; compute floor 194.0 -> 103.0 us
//   (1,16,32,32768) safe f32 574.3-578.3 -> 522.9-531.8 us; compute floor 399.7 -> 281.5 us
// After this the streamed cells are data-movement-bound (decode: the writes; aligned: reads + writes; G = 1: reads).

#pragma once

#include <cstdint>

#include "api/compute/common_globals.h"
#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif
#include "api/compute/bcast.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/clamp.h"
#include "ttnn/cpp/ttnn/operations/aten_softmax/device/kernels/stats_tile.hpp"
#include "ttnn/cpp/ttnn/operations/aten_softmax/device/kernels/row_scope_sfpu.hpp"
#include "ttnn/cpp/ttnn/operations/aten_softmax/device/kernels/shifted_exp_sfpu.hpp"
#include "ttnn/cpp/ttnn/operations/aten_softmax/device/kernels/fold_tiles_elementwise.hpp"

// Everything below needs the pair2 core (Blackhole). Without it (another architecture) the compute kernel compiles
// last_streaming's previous passes (online_stats_chunk + the emit eltwise_chain) instead — inexpressible there.
#if defined(ATEN_SOFTMAX_EXP_PAIR)

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu::aten_softmax_streamed {
using namespace ckernel::sfpu::aten_softmax_exp_pair;

constexpr std::uint32_t TILE = 64;        // TTI dest address units per tile (one unit = one 16-datum DEST row)
constexpr std::uint32_t FACE = 16;        // ... per face
constexpr std::uint32_t VEC = 2;          // ... per SFPU vector (dst_reg++)
constexpr std::uint32_t SWAP_VD_MAX = 9;  // SFPSWAP mod1: VD = max, VC = min (binary_max_min's macro template)

// pair2's chain (TWO_PART) up to y = exp(x - s) in L2 (chain A) / L5 (chain B), no stores. Register plan as pair2:
// A = L0 / L1 / L2, B = L3 / L4 / L5, L6 the shared constant; L7 unused (free for the callers' epilogues).
template <std::uint32_t XA, std::uint32_t SA, std::uint32_t XB, std::uint32_t SB>
inline __attribute__((always_inline)) void chain_core() {
    constexpr std::uint32_t SHB = (SA == SB) ? L6 : L4;
    TTI_SFPLOAD(L6, 0, AM, SA);
    TTI_SFPLOAD(L0, 0, AM, XA);
    TTI_SFPLOAD(L3, 0, AM, XB);
    if constexpr (SA != SB) {
        TTI_SFPLOAD(L4, 0, AM, SB);
    }
    TTI_SFPADD(LC1, L6, L0, L0, 1);   // a_A = x_A - s_A
    TTI_SFPADD(LC1, SHB, L3, L3, 1);  // a_B
    TTI_SFPSWAP(0, LMIN, L0, 9);      // a = max(a, -88)
    TTI_SFPSWAP(0, LMIN, L3, 9);
    TTI_SFPLOADI(L6, LOADI_FP16, FP16_LOG2E);
    TTI_SFPMAD(L0, L6, LRB, L1, 0);  // t = a * log2e + RB
    TTI_SFPMAD(L3, L6, LRB, L4, 0);
    TTI_SFPADD(LC1, LRB, L1, L2, 1);  // j = t - RB
    TTI_SFPADD(LC1, LRB, L4, L5, 1);
    TTI_SFPSHFT(23, L1, L1, 7);  // 2^j
    TTI_SFPSHFT(23, L4, L4, 7);
    TTI_SFPLOADI(L6, LOADI_BF16, BF16_NEG_LN2_HI);
    TTI_SFPMAD(L2, L6, L0, L0, 0);  // f = j * -ln2_hi + a
    TTI_SFPMAD(L5, L6, L3, L3, 0);
    TTI_SFPLOADI(L6, LOADI_LOWER, aten_softmax_exp_pair::lo16(aten_softmax_exp::NEG_LN2_LO));
    TTI_SFPLOADI(L6, LOADI_UPPER, aten_softmax_exp_pair::hi16(aten_softmax_exp::NEG_LN2_LO));
    TTI_SFPMAD(L2, L6, L0, L0, 0);  // f += j * -ln2_lo
    TTI_SFPMAD(L5, L6, L3, L3, 0);
    TTI_SFPLOADI(L6, LOADI_FP16, FP16_C5);
    TTI_SFPLOADI(L2, LOADI_LOWER, aten_softmax_exp_pair::lo16(aten_softmax_exp::C4));
    TTI_SFPLOADI(L2, LOADI_UPPER, aten_softmax_exp_pair::hi16(aten_softmax_exp::C4));
    TTI_SFPMAD(L3, L6, L2, L5, 0);   // r_B = f_B * C5 + C4
    TTI_SFPMAD(L0, L6, L2, L2, 0);   // r_A
    TTI_SFPMAD(L5, L3, LC3, L5, 0);  // + C3
    TTI_SFPMAD(L2, L0, LC3, L2, 0);
    TTI_SFPMAD(L5, L3, LC2, L5, 0);  // + C2
    TTI_SFPMAD(L2, L0, LC2, L2, 0);
    TTI_SFPMAD(L5, L3, LC1, L5, 0);  // + 1
    TTI_SFPMAD(L2, L0, LC1, L2, 0);
    TTI_SFPMAD(L5, L3, LC1, L5, 0);  // + 1
    TTI_SFPMAD(L2, L0, LC1, L2, 0);
    TTI_SFPMAD(L5, L4, LC0, L5, 0);  // y_B = r_B * 2^j_B
    TTI_SFPMAD(L2, L1, LC0, L2, 0);  // y_A
}

// ---- stats: lane max over K x tiles (slots 0..K-1) into the accumulator slot LS ----
// Chains = SFPU vectors d (L0 acc / L1 x) and d + 1 (L2 acc / L3 x); tile order 0..K-1 = the baseline's fold order.
template <std::uint32_t T>
inline __attribute__((always_inline)) void max_fold_tile() {
    TTI_SFPLOAD(L1, 0, AM, T * TILE);
    TTI_SFPLOAD(L3, 0, AM, T * TILE + VEC);
    TTI_SFPSWAP(0, L1, L0, SWAP_VD_MAX);  // acc_A = max(acc_A, x_A)  (VC = x, VD = acc: binary_max_min's roles)
    TTI_SFPSWAP(0, L3, L2, SWAP_VD_MAX);
}

template <std::uint32_t K, std::uint32_t LS>
inline __attribute__((always_inline)) void max_step() {
    TTI_SFPLOAD(L0, 0, AM, LS * TILE);
    TTI_SFPLOAD(L2, 0, AM, LS * TILE + VEC);
    max_fold_tile<0>();
    if constexpr (K >= 2) {
        max_fold_tile<1>();
    }
    if constexpr (K >= 3) {
        max_fold_tile<2>();
    }
    TTI_SFPNOP;
    TTI_SFPSTORE(L0, 0, AM, LS * TILE);
    TTI_SFPSTORE(L2, 0, AM, LS * TILE + VEC);
    TTI_INCRWC(0, 4, 0, 0);
}

template <std::uint32_t K, std::uint32_t LS, int IT>
__attribute__((noinline)) void max_face() {
#pragma GCC unroll 1
    for (int d = 0; d < IT; d += 2) {
        max_step<K, LS>();
    }
}

// ---- stats: S (slot SS) += exp(x_t - L) (L lane-wise at slot LS), t = 0..K-1 in order; SEED: S = the first exp ----
// K = 2: chains = tiles 0 / 1 at vector v (sharing the L load), two vectors per step. K = 1: chains = vectors d, d+1.
template <std::uint32_t SS, std::uint32_t LS, bool SEED, std::uint32_t V>
inline __attribute__((always_inline)) void exp_acc_pair_vec() {
    chain_core<V, LS * TILE + V, TILE + V, LS * TILE + V>();
    if constexpr (SEED) {
        TTI_SFPADD(LC1, L5, L2, L0, 0);  // e0 + e1 (= the baseline's S = e0; S = S + e1)
    } else {
        TTI_SFPLOAD(L0, 0, AM, SS * TILE + V);
        TTI_SFPADD(LC1, L2, L0, L0, 0);  // S + e0
        TTI_SFPADD(LC1, L5, L0, L0, 0);  // + e1
    }
    TTI_SFPNOP;
    TTI_SFPSTORE(L0, 0, AM, SS * TILE + V);
}

template <std::uint32_t K, std::uint32_t SS, std::uint32_t LS, bool SEED>
inline __attribute__((always_inline)) void exp_acc_step() {
    if constexpr (K == 2) {
        exp_acc_pair_vec<SS, LS, SEED, 0>();
        exp_acc_pair_vec<SS, LS, SEED, VEC>();
    } else {
        static_assert(K == 1, "exp_acc: 1 or 2 tiles per pass");
        chain_core<0, LS * TILE, VEC, LS * TILE + VEC>();
        if constexpr (SEED) {
            TTI_SFPSTORE(L5, 0, AM, SS * TILE + VEC);
            TTI_SFPSTORE(L2, 0, AM, SS * TILE);
        } else {
            TTI_SFPLOAD(L0, 0, AM, SS * TILE);
            TTI_SFPLOAD(L3, 0, AM, SS * TILE + VEC);
            TTI_SFPADD(LC1, L2, L0, L0, 0);
            TTI_SFPADD(LC1, L5, L3, L3, 0);
            TTI_SFPNOP;
            TTI_SFPSTORE(L0, 0, AM, SS * TILE);
            TTI_SFPSTORE(L3, 0, AM, SS * TILE + VEC);
        }
    }
    TTI_INCRWC(0, 4, 0, 0);
}

template <std::uint32_t K, std::uint32_t SS, std::uint32_t LS, bool SEED, int IT>
__attribute__((noinline)) void exp_acc_face() {
#pragma GCC unroll 1
    for (int d = 0; d < IT; d += 2) {
        exp_acc_step<K, SS, LS, SEED>();
    }
}

// ---- emit (softmax / safe_softmax): x_t = exp(x_t - M) * norm, packed stats tile at slot P ----
// ODD: the face being processed is 1 or 3 (M one face back, norm in place); even: M in place, norm one face ahead.
template <std::uint32_t X, std::uint32_t MO, std::uint32_t NO>
inline __attribute__((always_inline)) void emit_chain() {
    chain_core<X, MO, X + VEC, MO>();  // vectors d, d + 1: the same rows, so ONE M vector serves both
    TTI_SFPLOAD(L6, 0, AM, NO);        // norm (one load for both)
    TTI_SFPMAD(L5, L6, LC0, L5, 0);    // y_B * norm (MulBinary: in0 * in1 = SFPMAD(.., .., 0))
    TTI_SFPMAD(L2, L6, LC0, L2, 0);
    TTI_SFPNOP;
    TTI_SFPSTORE(L5, 0, AM, X + VEC);
    TTI_SFPSTORE(L2, 0, AM, X);
}

template <std::uint32_t K, std::uint32_t P, bool ODD>
inline __attribute__((always_inline)) void emit_step() {
    constexpr std::uint32_t MO = ODD ? P * TILE - FACE : P * TILE;
    constexpr std::uint32_t NO = ODD ? P * TILE : P * TILE + FACE;
    emit_chain<0, MO, NO>();
    if constexpr (K >= 2) {
        emit_chain<TILE, MO, NO>();
    }
    if constexpr (K >= 3) {
        emit_chain<2 * TILE, MO, NO>();
    }
    TTI_INCRWC(0, 4, 0, 0);
}

template <std::uint32_t K, std::uint32_t P, bool ODD, int IT>
__attribute__((noinline)) void emit_face() {
#pragma GCC unroll 1
    for (int d = 0; d < IT; d += 2) {
        emit_step<K, P, ODD>();
    }
}

// ---- emit (log_softmax): x_t = (x_t - M) - log S (sfpi dst_reg units: tile 32, face 8) ----
template <std::uint32_t K, std::uint32_t P, bool ODD, int IT>
__attribute__((noinline)) void log_face() {
    constexpr int MO = ODD ? int(P) * 32 - 8 : int(P) * 32;
    constexpr int NO = ODD ? int(P) * 32 : int(P) * 32 + 8;
    for (int d = 0; d < IT; d++) {
        const sfpi::vFloat m = sfpi::dst_reg[MO];
        const sfpi::vFloat ls = sfpi::dst_reg[NO];
#pragma GCC unroll 3
        for (std::uint32_t t = 0; t < K; ++t) {
            const sfpi::vFloat x = sfpi::dst_reg[t * 32];
            sfpi::dst_reg[t * 32] = (x - m) - ls;
        }
        sfpi::dst_reg++;
    }
}

// ---- packed stats build: DEST[2] face f = (f odd ? DEST[1] : DEST[0]) face f ----
template <bool ODD>
inline void pack_stats_face() {
    for (int d = 0; d < 8; d++) {
        const sfpi::vFloat v = sfpi::dst_reg[ODD ? 32 : 0];
        sfpi::dst_reg[64] = v;
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu::aten_softmax_streamed
#endif  // TRISC_MATH

namespace aten_softmax::streamed {

using aten_softmax::load_tiles_from;
namespace rs = aten_softmax::row_scope;

// The four faces with the row scope (H <= 16: faces 0 / 1 at top_iters; else faces 2 / 3 too). F<ODD, IT>().
#define ATEN_SOFTMAX_STREAMED_FACES(H, CALL_EVEN_TOP, CALL_ODD_TOP, CALL_EVEN_BOT, CALL_ODD_BOT) \
    {                                                                                            \
        _llk_math_eltwise_sfpu_start_(0);                                                        \
        CALL_EVEN_TOP;                                                                           \
        _llk_math_eltwise_sfpu_inc_dst_face_addr_();                                             \
        CALL_ODD_TOP;                                                                            \
        _llk_math_eltwise_sfpu_inc_dst_face_addr_();                                             \
        if constexpr (rs::bottom_iters(H) > 0) {                                                 \
            CALL_EVEN_BOT;                                                                       \
            _llk_math_eltwise_sfpu_inc_dst_face_addr_();                                         \
            CALL_ODD_BOT;                                                                        \
            _llk_math_eltwise_sfpu_inc_dst_face_addr_();                                         \
        }                                                                                        \
        _llk_math_eltwise_sfpu_done_();                                                          \
    }

template <uint32_t K, uint32_t LS, uint32_t H>
ALWI void max_tiles() {
#ifdef TRISC_MATH
    constexpr int TOP = rs::top_iters(H), BOT = rs::bottom_iters(H) > 0 ? rs::bottom_iters(H) : 2;
    using namespace ckernel::sfpu::aten_softmax_streamed;
    ATEN_SOFTMAX_STREAMED_FACES(
        H, (max_face<K, LS, TOP>()), (max_face<K, LS, TOP>()), (max_face<K, LS, BOT>()), (max_face<K, LS, BOT>()))
#endif
}

template <uint32_t K, uint32_t SS, uint32_t LS, bool SEED, uint32_t H>
ALWI void exp_acc_tiles() {
#ifdef TRISC_MATH
    constexpr int TOP = rs::top_iters(H), BOT = rs::bottom_iters(H) > 0 ? rs::bottom_iters(H) : 2;
    using namespace ckernel::sfpu::aten_softmax_streamed;
    pair_set_round_bias();
    ATEN_SOFTMAX_STREAMED_FACES(
        H,
        (exp_acc_face<K, SS, LS, SEED, TOP>()),
        (exp_acc_face<K, SS, LS, SEED, TOP>()),
        (exp_acc_face<K, SS, LS, SEED, BOT>()),
        (exp_acc_face<K, SS, LS, SEED, BOT>()))
    restore_lconst_neg1();
#endif
}

template <uint32_t K, uint32_t P, bool IS_LOG, uint32_t H>
ALWI void emit_tiles() {
#ifdef TRISC_MATH
    constexpr int TOP = rs::top_iters(H), BOT = rs::bottom_iters(H) > 0 ? rs::bottom_iters(H) : 2;
    using namespace ckernel::sfpu::aten_softmax_streamed;
    if constexpr (IS_LOG) {
        ATEN_SOFTMAX_STREAMED_FACES(
            H,
            (log_face<K, P, false, TOP>()),
            (log_face<K, P, true, TOP>()),
            (log_face<K, P, false, BOT>()),
            (log_face<K, P, true, BOT>()))
    } else {
        pair_set_round_bias();
        ATEN_SOFTMAX_STREAMED_FACES(
            H,
            (emit_face<K, P, false, TOP>()),
            (emit_face<K, P, true, TOP>()),
            (emit_face<K, P, false, BOT>()),
            (emit_face<K, P, true, BOT>()))
        restore_lconst_neg1();
    }
#endif
}

// Runtime window size n in [1, lanes] -> compile-time K.
template <uint32_t lanes, class F>
ALWI void dispatch_n(uint32_t n, F&& f) {
    static_assert(lanes >= 1 && lanes <= 3);
    if (n == lanes) {
        f.template operator()<lanes>();
    } else if constexpr (lanes >= 2) {
        if (n == 1) {
            f.template operator()<1>();
        } else if constexpr (lanes >= 3) {
            f.template operator()<2>();
        }
    }
}

// One streamed chunk's online statistics (same contract as aten_softmax::online_stats_chunk, first = 0, stride = 1):
// n valid x tiles at the front of cb_x (waited by the caller); the running (L, S) popped from cb_lane_max /
// cb_lane_sum (not on the first chunk) and re-pushed.
template <uint32_t cb_x, uint32_t cb_lane_max, uint32_t cb_lane_sum, uint32_t H, class DFB>
ALWI void stats_chunk(uint32_t n, bool first_chunk, DFB& dfb_lane_max, DFB& dfb_lane_sum) {
    constexpr uint32_t S = 2, L = 3, RESCALE = 0;
    tile_regs_acquire();
    // 1. Lane max (seeded by x_0 on the first chunk, by L_old after).
    uint32_t i = 0;
    if (first_chunk) {
        load_tiles_from<cb_x>();
        copy_tile(cb_x, 0, L);
        i = 1;
    } else {
        dfb_lane_max.wait_front(1);
        dfb_lane_sum.wait_front(1);
        load_tiles_from<cb_lane_max>();
        copy_tile(cb_lane_max, 0, L);
        load_tiles_from<cb_x>();
    }
    aten_softmax_shifted_exp_tile_init();  // ADDR_MOD_7 + the pair2 constants (survives copy_tile / copy_init)
    for (; i < n; i += 3) {
        const uint32_t k = (n - i) < 3 ? (n - i) : 3;
        for (uint32_t j = 0; j < k; ++j) {
            copy_tile(cb_x, i + j, j);
        }
        dispatch_n<3>(k, []<uint32_t K>() { max_tiles<K, L, H>(); });
    }
    clamp_tile_init();
    rs::clamp_tile<H>(L, aten_softmax::NEG_FLT_MAX_BITS, aten_softmax::FLT_MAX_BITS);

    // 2. Rescale the running sum to the new lane max (the baseline's calls).
    if (!first_chunk) {
        load_tiles_from<cb_lane_max>();
        copy_tile(cb_lane_max, 0, RESCALE);
        load_tiles_from<cb_lane_sum>();
        copy_tile(cb_lane_sum, 0, S);
        aten_softmax_shifted_exp_tile_init();
        aten_softmax_shifted_exp_tile<RESCALE, L, RESCALE, H>();
        mul_binary_tile_init();
        rs::mul_binary_tile<H>(S, RESCALE, S);
        dfb_lane_max.pop_front(1);
        dfb_lane_sum.pop_front(1);
    }

    // 3. S += exp(x - L), 2 tiles per pass.
    load_tiles_from<cb_x>();
    aten_softmax_shifted_exp_tile_init();
    i = 0;
    if (first_chunk) {
        const uint32_t k = n < 2 ? n : 2;
        for (uint32_t j = 0; j < k; ++j) {
            copy_tile(cb_x, j, j);
        }
        dispatch_n<2>(k, []<uint32_t K>() { exp_acc_tiles<K, S, L, true, H>(); });
        i = k;
    }
    for (; i < n; i += 2) {
        const uint32_t k = (n - i) < 2 ? (n - i) : 2;
        for (uint32_t j = 0; j < k; ++j) {
            copy_tile(cb_x, i + j, j);
        }
        dispatch_n<2>(k, []<uint32_t K>() { exp_acc_tiles<K, S, L, false, H>(); });
    }
    tile_regs_commit();

    dfb_lane_max.reserve_back(1);
    dfb_lane_sum.reserve_back(1);
    tile_regs_wait();
    pack_reconfig_data_format(cb_lane_max);
    pack_tile(L, cb_lane_max);
    pack_tile(S, cb_lane_sum);
    tile_regs_release();
    dfb_lane_max.push_back(1);
    dfb_lane_sum.push_back(1);
}

// The packed stats tile (M in faces 0 / 2, the normalizer in faces 1 / 3) from the two col-0-valid stats tiles
// (waited, not popped) -> one tile of cb_packed (reserved + pushed).
template <uint32_t cb_m, uint32_t cb_n, uint32_t cb_packed, class DFB>
ALWI void build_packed_stats(DFB& dfb_m, DFB& dfb_n, DFB& dfb_packed) {
    dfb_m.wait_front(1);
    dfb_n.wait_front(1);
    tile_regs_acquire();
    aten_softmax::load_stats_tile<BroadcastType::COL, cb_m>(0, 0);
    aten_softmax::load_stats_tile<BroadcastType::COL, cb_n>(0, 1);
    aten_softmax_shifted_exp_tile_init();
#ifdef TRISC_MATH
    {
        using namespace ckernel::sfpu::aten_softmax_streamed;
        _llk_math_eltwise_sfpu_start_(0);
        pack_stats_face<false>();
        _llk_math_eltwise_sfpu_inc_dst_face_addr_();
        pack_stats_face<true>();
        _llk_math_eltwise_sfpu_inc_dst_face_addr_();
        pack_stats_face<false>();
        _llk_math_eltwise_sfpu_inc_dst_face_addr_();
        pack_stats_face<true>();
        _llk_math_eltwise_sfpu_inc_dst_face_addr_();
        _llk_math_eltwise_sfpu_done_();
    }
#endif
    tile_regs_commit();
    dfb_packed.reserve_back(1);
    tile_regs_wait();
    pack_reconfig_data_format(cb_packed);
    pack_tile(2, cb_packed);
    tile_regs_release();
    dfb_packed.push_back(1);
}

// One streamed chunk's emit: per DEST window up to 3 x tiles (slots 0..2) + the packed stats tile (slot 3); one
// reserve / pack / push per output tile. cb_x's n valid tiles and cb_packed's tile are waited by the caller; the
// caller set the pack format to cb_out.
template <uint32_t cb_x, uint32_t cb_packed, uint32_t cb_out, bool is_log, uint32_t H, class DFB>
ALWI void emit_chunk(uint32_t n, DFB& dfb_out) {
    constexpr uint32_t P = 3;
    aten_softmax_shifted_exp_tile_init();
    for (uint32_t t0 = 0; t0 < n; t0 += 3) {
        const uint32_t k = (n - t0) < 3 ? (n - t0) : 3;
        tile_regs_acquire();
        reconfig_data_format_srca(cb_packed, cb_x);
        copy_init(cb_x);
        for (uint32_t i = 0; i < k; ++i) {
            copy_tile(cb_x, t0 + i, i);
        }
        reconfig_data_format_srca(cb_x, cb_packed);
        copy_init(cb_packed);
        copy_tile(cb_packed, 0, P);
        dispatch_n<3>(k, []<uint32_t K>() { emit_tiles<K, P, is_log, H>(); });
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < k; ++i) {
            dfb_out.reserve_back(1);
            pack_tile(i, cb_out);
            dfb_out.push_back(1);
        }
        tile_regs_release();
    }
}

}  // namespace aten_softmax::streamed

#endif  // ATEN_SOFTMAX_EXP_PAIR

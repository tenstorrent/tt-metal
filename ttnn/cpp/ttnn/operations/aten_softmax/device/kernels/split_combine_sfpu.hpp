// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// split_combine_sfpu.hpp — Perf 2 (perf_experiments/split_combine): the row split's root combine as ONE DEST window,
// scoped to the gather's valid vectors; the one-row split's combine folds each gather tile as it arrives (online).
//
// One-row split (combine_group_stats_fused). Member j's (m_j, s_j) are row j % 32 of gather tile j // 32 (cb_gather_max
// / cb_gather_sum); column c = the tile row's row c. Wanted, per column c: M = max_j m_j, S = sum_j s_j exp(m_j - M),
// normalizer = 1/S (safe: 1/clamp(S, 1, FLT_MAX)) or log S; the root multicasts the two tiles whole and members read
// row 0. An SFPU vector is [4 rows x 8 same-parity columns] of one face; the 32 columns split into four "slices"
// k = (face column half fp = k >> 1, parity p = k & 1), each covering all 32 rows in 8 vectors (4 row groups in the
// upper face fp, 4 in the lower face fp + 2). Per slice the gather folds lane-wise into one vector P_k (4 rows x 8
// columns of partials), and the four slices' P_k finish TOGETHER with one SFPTRANSP: after it LREG j holds sub-row j
// of every P_k, so a lane-wise max (sum) of LREG0..3 is the 32 columns' result in ONE vector; a second SFPTRANSP of
// four copies of it broadcasts each slice's 8 results down its 4 rows — the shift vector of the exp pass and the row
// group 0 store of the output tiles (row 0 = the stats).
//   DEST (fp32 half-sync: 4 slots): 0 = M tile (P_k, then M, at each slice's row group 0), 1 = normalizer tile (the
//   slices' running sum vectors, then the normalizer), 2 / 3 = gather tiles being folded.
//   phase 1  max tiles two at a time into slots 2, 3; P_k = max over their valid vectors        (ceil(T / 2) passes)
//   finalize M = colmax (transpose + lane max), broadcast, -> slot 0 row group 0
//   phase 2  per gather tile t: max_t -> slot 2, sum_t -> slot 3; A_k += s * exp(m - M_k) over the valid vectors
//            (the op's own float32 shifted exp core, the SFPI one: bit-identical to the pair core)  (T passes)
//   finalize S = colsum (transpose + lane adds), post-op on that ONE vector, broadcast -> slot 1 row group 0
// Scope: only gather rows < G (the last tile's row groups up to ceil((G - 32 (T - 1)) / 4)) and only the slices that
// hold a valid column (HC = the tile row's valid rows: HC = 1, the decode / vocab tile rows, is 1 slice of 4) are
// visited. Rows >= G inside a visited row group are the reader's -FLT_MAX / 0 pads; unvisited columns stay
// don't-care (the emit is row-scoped; the writer zeroes the output's padding rows).
//
// Blackhole (ATEN_SOFTMAX_EXP_PAIR): phase 2 on the op's hand-scheduled two-chain exp core (pair_terms, from
// shifted_exp_sfpu's pair_chain): acc (L7) += s * exp(m - M) for two vectors per step, s loaded into the chains' dead f
// registers.
//
// Incremental one-row combine (combine_group_stats_online, the recommended form): the writer bumps its gather tile's
// 6-bit count field of the root's ONE gather semaphore (1 << 6 * (j // 32)); the root's reader pushes each gather tile
// as soon as its field is complete and writes the arrival order into the landing buffer's first words (idle on the root
// until the multicast); the compute folds the tiles in a FIXED order, highest tile first, each as soon as it has landed
// — online: M_new = max(M_old, the tile's column max), A *= exp(M_old - M_new), A += s exp(m - M_new) over all 8 row
// groups — so after the LAST member's stats land only one tile's fold and the finalize remain (members land along a
// grid-row gradient, the highest tiles first: on (32,32000) the gather tiles complete ~1.5-6 us apart). The fixed
// order keeps the result deterministic (folding in arrival order changed S by 1 ULP between sessions). T <= 5 (5 fields
// of 6 bits; G <= 160).
//
// Ragged split (combine_piece_stats_scoped): R6's elementwise combine across the gather tiles,
// row-scoped to the K = split_rows_per_group valid gather rows, with a row-scoped post-op.
//
// Raw-LLK justification (bypassed helpers: compute_kernel_lib::reduce<MAX|SUM, REDUCE_COL, Accurate> and two
// eltwise_chain calls): the helpers run each of max / terms / copy-M / sum as its own DEST window with a CB round trip
// (cb_combine_max, cb_combine_terms) and whole-tile SFPU passes (recip_tile / log_tile on a tile whose only valid
// values are row 0; the exp and mul on all 32 rows x 32 columns of every gather tile) — no helper keeps M and the
// running sum in DEST across the two folds (or across tile arrivals, online), finishes a column reduction of four
// slices with one transpose, or scopes to the valid gather rows / columns. The pair term loop bypasses the SFPI core
// for the reason the op's pair core does (the register allocator cannot hold two exp chains + shift + accumulator).

#pragma once

#include <cstdint>
#include <utility>

#include "api/compute/common_globals.h"
#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "ckernel_sfpu_recip.h"
#include "ckernel_sfpu_log.h"
#include "sfpi.h"
#endif
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "ttnn/cpp/ttnn/operations/aten_softmax/device/kernels/shifted_exp_sfpu.hpp"
#include "ttnn/cpp/ttnn/operations/aten_softmax/device/kernels/fold_tiles_elementwise.hpp"
#include "ttnn/cpp/ttnn/operations/aten_softmax/device/kernels/row_scope_sfpu.hpp"

namespace aten_softmax::split_combine {

enum Mode : int { SOFTMAX = 0, SAFE = 1, LOG = 2 };

constexpr uint32_t SLOT_M = 0, SLOT_N = 1, SLOT_W0 = 2, SLOT_W1 = 3;
constexpr uint32_t TILE_V = 32;  // SFPU vectors per DEST tile (dst_reg index units)

// Slice k, row group g (rows 4g..4g+3): face (k >> 1) + 2 (g >> 2), vector 2 (g & 3) + (k & 1) of the face.
constexpr uint32_t vec(uint32_t k, uint32_t g) { return 8 * ((k >> 1) + 2 * (g >> 2)) + 2 * (g & 3) + (k & 1); }
constexpr uint32_t home(uint32_t k) { return vec(k, 0); }  // the slice's row group 0: rows 0-3
// Slices holding columns 0..hc-1: col 0 even (k 0), col 1 odd (k 1), col 16 (k 2), col 17 (k 3).
constexpr uint32_t num_slices(uint32_t hc) { return hc <= 1 ? 1 : hc <= 16 ? 2 : hc == 17 ? 3 : 4; }
// Row groups of gather tile t (of T) holding a member of a G-member group.
constexpr uint32_t tile_groups(uint32_t t, uint32_t T, uint32_t G) {
    return t + 1 < T ? 8 : (G - 32 * (T - 1) + 3) / 4;
}

template <uint32_t N, class F>
inline __attribute__((always_inline)) void unroll(F&& f) {
    [&]<uint32_t... I>(std::integer_sequence<uint32_t, I...>) {
        (f.template operator()<I>(), ...);
    }(std::make_integer_sequence<uint32_t, N>{});
}

#ifdef TRISC_MATH
namespace impl {
using sfpi::vFloat;

template <uint32_t I>
sfpi_inline vFloat ld() {
    return sfpi::dst_reg[I];
}
template <uint32_t I>
sfpi_inline void st(vFloat v) {
    sfpi::dst_reg[I] = v;
}
template <bool C, uint32_t I>
sfpi_inline vFloat ld_or(vFloat fallback) {
    if constexpr (C) {
        return ld<I>();
    } else {
        return fallback;
    }
}

inline void noop_init() {}

// P = max(P, every valid vector of slice k in slot SLOT, row groups g..G-1).
template <uint32_t SLOT, uint32_t k, uint32_t g, uint32_t G>
sfpi_inline vFloat fold_max(vFloat p) {
    if constexpr (g >= G) {
        return p;
    } else {
        return fold_max<SLOT, k, g + 1, G>(sfpi::max(p, ld<SLOT * TILE_V + vec(k, g)>()));
    }
}

// The four slices' partial vectors at slot SLOT's homes (inactive slices: slice 0's) after one SFPTRANSP: LREG j =
// sub-row j of every slice, so a lane-wise fold of the four is the 32 columns' result in one vector.
template <uint32_t SLOT, uint32_t NS, uint32_t RG = 0>
sfpi_inline void load_transposed(vFloat& a, vFloat& b, vFloat& c, vFloat& d) {
    a = ld<SLOT * TILE_V + vec(0, RG)>();
    b = ld_or<(NS > 1), SLOT * TILE_V + vec(1, RG)>(a);
    c = ld_or<(NS > 2), SLOT * TILE_V + vec(2, RG)>(a);
    d = ld_or<(NS > 3), SLOT * TILE_V + vec(3, RG)>(a);
    vFloat e = 0.0f, f = 0.0f, g = 0.0f, h = 0.0f;
    sfpi::subvec_transp(a, b, c, d, e, f, g, h);
}

// r (slice k's 8 results in sub-vector k) -> each slice's 8 results in all 4 rows, stored at slot SLOT's homes.
template <uint32_t SLOT, uint32_t NS>
sfpi_inline void broadcast_store(vFloat r) {
    vFloat a = r, b = r, c = r, d = r;
    vFloat e = 0.0f, f = 0.0f, g = 0.0f, h = 0.0f;
    sfpi::subvec_transp(a, b, c, d, e, f, g, h);
    st<SLOT * TILE_V + home(0)>(a);
    if constexpr (NS > 1) {
        st<SLOT * TILE_V + home(1)>(b);
    }
    if constexpr (NS > 2) {
        st<SLOT * TILE_V + home(2)>(c);
    }
    if constexpr (NS > 3) {
        st<SLOT * TILE_V + home(3)>(d);
    }
}

// acc += s * exp(m - shift) over slice k's row groups g..G-1 of (slot W0 = m, slot W1 = s).
template <uint32_t k, uint32_t g, uint32_t G>
sfpi_inline vFloat sum_terms(vFloat acc, vFloat shift, vFloat round_bias, vFloat neg_ln2_lo) {
    namespace x = ckernel::sfpu::aten_softmax_exp;
    if constexpr (g >= G) {
        return acc;
    } else {
        const vFloat m = ld<SLOT_W0 * TILE_V + vec(k, g)>();
        const vFloat e =
            ckernel::sfpu::aten_softmax_exp_core(m, shift, x::LOG2E, round_bias, x::NEG_LN2_HI, neg_ln2_lo);
        const vFloat s = ld<SLOT_W1 * TILE_V + vec(k, g)>();
        return sum_terms<k, g + 1, G>(s * e + acc, shift, round_bias, neg_ln2_lo);
    }
}

// Phase 2 pass for one gather tile (GT valid row groups): the slices' running sums A_k (slot N, row group 0).
template <uint32_t NS, uint32_t GT, bool FIRST>
inline void sum_tile() {
    namespace x = ckernel::sfpu::aten_softmax_exp;
    if constexpr (FIRST) {
        // The SFPI exp core's polynomial constants (the pair core's init programs other registers).
        sfpi::vConstFloatPrgm0 = x::C2;
        sfpi::vConstFloatPrgm1 = x::C3;
        sfpi::vConstFloatPrgm2 = x::C4;
    }
    unroll<NS>([]<uint32_t k>() {
        const vFloat round_bias = x::ROUND_BIAS;
        const vFloat neg_ln2_lo = x::NEG_LN2_LO;
        const vFloat shift = ld<SLOT_M * TILE_V + home(k)>();
        if constexpr (FIRST) {
            st<SLOT_N * TILE_V + home(k)>(sum_terms<k, 0, GT>(vFloat(0.0f), shift, round_bias, neg_ln2_lo));
        } else {
            st<SLOT_N * TILE_V + home(k)>(
                sum_terms<k, 0, GT>(ld<SLOT_N * TILE_V + home(k)>(), shift, round_bias, neg_ln2_lo));
        }
    });
}

#if defined(ATEN_SOFTMAX_EXP_PAIR)
// Phase 2 on the op's hand-scheduled two-chain exp core (shifted_exp_sfpu.hpp pair_chain, Blackhole): two vectors of
// one slice per step, chains A / B in lockstep against the slice's shift vector (L6, loaded once per step), and in
// place of the core's stores / lane-sum adds, acc (L7) += s_A * y_A + s_B * y_B (s loaded into the dead f registers
// L0 / L3). Addresses in DEST row units (one SFPU vector = 2, one tile = 64), relative to slot 0. B_LIVE = false:
// an odd row-group count's last vector runs alone (chain B recomputes chain A's vector and is dropped).
namespace pairx = ckernel::sfpu::aten_softmax_exp_pair;

template <uint32_t XA, uint32_t XB, uint32_t SH, uint32_t SVA, uint32_t SVB, bool B_LIVE>
inline __attribute__((always_inline)) void pair_terms() {
    using namespace pairx;
    TTI_SFPLOAD(L6, 0, AM, SH);  // the slice's shift (M broadcast down its rows)
    TTI_SFPLOAD(L0, 0, AM, XA);
    TTI_SFPLOAD(L3, 0, AM, XB);
    TTI_SFPADD(LC1, L6, L0, L0, 1);  // a_A = m_A - M
    TTI_SFPADD(LC1, L6, L3, L3, 1);  // a_B
    TTI_SFPSWAP(0, LMIN, L0, 9);     // a_A = max(a_A, -88)
    TTI_SFPSWAP(0, LMIN, L3, 9);
    TTI_SFPLOADI(L6, LOADI_FP16, FP16_LOG2E);
    TTI_SFPMAD(L0, L6, LRB, L1, 0);   // t_A = a_A * log2e + RB
    TTI_SFPMAD(L3, L6, LRB, L4, 0);   // t_B
    TTI_SFPADD(LC1, LRB, L1, L2, 1);  // j_A = t_A - RB
    TTI_SFPADD(LC1, LRB, L4, L5, 1);  // j_B
    TTI_SFPSHFT(23, L1, L1, 7);       // 2^j_A
    TTI_SFPSHFT(23, L4, L4, 7);       // 2^j_B
    TTI_SFPLOADI(L6, LOADI_BF16, BF16_NEG_LN2_HI);
    TTI_SFPMAD(L2, L6, L0, L0, 0);  // f_A = j_A * -ln2_hi + a_A
    TTI_SFPMAD(L5, L6, L3, L3, 0);  // f_B
    TTI_SFPLOADI(L6, LOADI_LOWER, lo16(ckernel::sfpu::aten_softmax_exp::NEG_LN2_LO));
    TTI_SFPLOADI(L6, LOADI_UPPER, hi16(ckernel::sfpu::aten_softmax_exp::NEG_LN2_LO));
    TTI_SFPMAD(L2, L6, L0, L0, 0);  // f_A += j_A * -ln2_lo
    TTI_SFPMAD(L5, L6, L3, L3, 0);  // f_B
    TTI_SFPLOADI(L6, LOADI_FP16, FP16_C5);
    TTI_SFPLOADI(L2, LOADI_LOWER, lo16(ckernel::sfpu::aten_softmax_exp::C4));
    TTI_SFPLOADI(L2, LOADI_UPPER, hi16(ckernel::sfpu::aten_softmax_exp::C4));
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
    TTI_SFPLOAD(L0, 0, AM, SVA);     // s_A (f_A dead)
    if constexpr (B_LIVE) {
        TTI_SFPLOAD(L3, 0, AM, SVB);  // s_B
    }
    TTI_SFPMAD(L2, L0, L7, L7, 0);  // acc += y_A * s_A
    if constexpr (B_LIVE) {
        TTI_SFPMAD(L5, L3, L7, L7, 0);  // acc += y_B * s_B
    }
}

constexpr uint32_t addr(uint32_t slot, uint32_t v) { return slot * 64 + 2 * v; }

template <uint32_t k, uint32_t GT>
inline __attribute__((always_inline)) void pair_slice() {
    unroll<(GT + 1) / 2>([]<uint32_t q>() {
        constexpr uint32_t ga = 2 * q;
        constexpr bool b_live = ga + 1 < GT;
        constexpr uint32_t gb = b_live ? ga + 1 : ga;
        pair_terms<
            addr(SLOT_W0, vec(k, ga)),
            addr(SLOT_W0, vec(k, gb)),
            addr(SLOT_M, home(k)),
            addr(SLOT_W1, vec(k, ga)),
            addr(SLOT_W1, vec(k, gb)),
            b_live>();
    });
}

template <uint32_t NS, uint32_t GT, bool FIRST>
__attribute__((noinline)) void sum_tile_pair() {
    using namespace pairx;
    pair_init();            // L12 = C2, L13 = C3, L14 = A_MIN (other passes may reprogram them)
    pair_set_round_bias();  // L11 = ROUND_BIAS for the call
    unroll<NS>([]<uint32_t k>() {
        if constexpr (FIRST) {
            TTI_SFPMOV(0, LC0, L7, 0);  // acc = 0
        } else {
            TTI_SFPLOAD(L7, 0, AM, addr(SLOT_N, home(k)));
        }
        pair_slice<k, GT>();
        TTI_SFPSTORE(L7, 0, AM, addr(SLOT_N, home(k)));
    });
    restore_lconst_neg1();  // L11 back to -1 (SFPI code reads it as a constant)
}
#endif

template <int MODE>
sfpi_inline vFloat post_op(vFloat v) {
    if constexpr (MODE == LOG) {
        return ckernel::sfpu::calculate_log_body<false /*FAST_APPROX*/, false /*HAS_BASE_SCALING*/, true /*fp32*/>(
            v, 0);
    } else {
        if constexpr (MODE == SAFE) {
            v = sfpi::max(v, 1.0f);
            v = sfpi::min(v, __builtin_bit_cast(float, aten_softmax::FLT_MAX_BITS));
        }
        return ckernel::sfpu::sfpu_reciprocal<false>(v);
    }
}

template <int MODE>
inline void post_op_init() {
    if constexpr (MODE == LOG) {
        ckernel::sfpu::log_init<false, false, true>();
    } else {
        ckernel::sfpu::sfpu_reciprocal_init<false>();
    }
}

// S = column sum of the A_k, the normalizer on that one vector, broadcast down each slice's row group 0 of slot N.
template <uint32_t NS, int MODE>
inline void sum_finalize() {
    post_op_init<MODE>();
    vFloat a, b, c, d;
    load_transposed<SLOT_N, NS>(a, b, c, d);
    broadcast_store<SLOT_N, NS>(post_op<MODE>((a + b) + (c + d)));
}

// ---- Incremental (online) one-row combine: one gather tile per call, in arrival order ----
// Scratch: slot N row group 1 = the tile's per-slice column partials P_k; slot M row group 1 = the previous shift.
constexpr uint32_t RG_SCRATCH = 1;

// Pass A: the arriving tile's (slot W0) per-slice partial max over all 8 row groups -> slot N rg 1.
template <uint32_t NS>
inline void online_tile_max() {
    unroll<NS>([]<uint32_t k>() {
        st<SLOT_N * TILE_V + vec(k, RG_SCRATCH)>(fold_max<SLOT_W0, k, 1, 8>(ld<SLOT_W0 * TILE_V + vec(k, 0)>()));
    });
}

// Pass B: M_new = max(M_old, column max of the tile), broadcast, -> slot M homes; M_old -> slot M rg 1.
template <uint32_t NS, bool FIRST>
inline void online_shift() {
    vFloat a, b, c, d;
    load_transposed<SLOT_N, NS, RG_SCRATCH>(a, b, c, d);
    vFloat r = sfpi::max(sfpi::max(a, b), sfpi::max(c, d));
    a = r;
    b = r;
    c = r;
    d = r;
    {
        vFloat e = 0.0f, f = 0.0f, g = 0.0f, h = 0.0f;
        sfpi::subvec_transp(a, b, c, d, e, f, g, h);
    }
    if constexpr (FIRST) {
        st<SLOT_M * TILE_V + home(0)>(a);
        if constexpr (NS > 1) {
            st<SLOT_M * TILE_V + home(1)>(b);
        }
        if constexpr (NS > 2) {
            st<SLOT_M * TILE_V + home(2)>(c);
        }
        if constexpr (NS > 3) {
            st<SLOT_M * TILE_V + home(3)>(d);
        }
    } else {
        vFloat o = ld<SLOT_M * TILE_V + home(0)>();
        st<SLOT_M * TILE_V + vec(0, RG_SCRATCH)>(o);
        st<SLOT_M * TILE_V + home(0)>(sfpi::max(o, a));
        if constexpr (NS > 1) {
            o = ld<SLOT_M * TILE_V + home(1)>();
            st<SLOT_M * TILE_V + vec(1, RG_SCRATCH)>(o);
            st<SLOT_M * TILE_V + home(1)>(sfpi::max(o, b));
        }
        if constexpr (NS > 2) {
            o = ld<SLOT_M * TILE_V + home(2)>();
            st<SLOT_M * TILE_V + vec(2, RG_SCRATCH)>(o);
            st<SLOT_M * TILE_V + home(2)>(sfpi::max(o, c));
        }
        if constexpr (NS > 3) {
            o = ld<SLOT_M * TILE_V + home(3)>();
            st<SLOT_M * TILE_V + vec(3, RG_SCRATCH)>(o);
            st<SLOT_M * TILE_V + home(3)>(sfpi::max(o, d));
        }
    }
}

// Pass C: the running sums to the new shift, A_k *= exp(M_old - M_new) (the op's float32 exp core, SFPI form).
template <uint32_t NS>
inline void online_rescale() {
    namespace x = ckernel::sfpu::aten_softmax_exp;
    sfpi::vConstFloatPrgm0 = x::C2;
    sfpi::vConstFloatPrgm1 = x::C3;
    sfpi::vConstFloatPrgm2 = x::C4;
    unroll<NS>([]<uint32_t k>() {
        const vFloat f = ckernel::sfpu::aten_softmax_exp_core(
            ld<SLOT_M * TILE_V + vec(k, RG_SCRATCH)>(),
            ld<SLOT_M * TILE_V + home(k)>(),
            x::LOG2E,
            x::ROUND_BIAS,
            x::NEG_LN2_HI,
            x::NEG_LN2_LO);
        st<SLOT_N * TILE_V + home(k)>(ld<SLOT_N * TILE_V + home(k)>() * f);
    });
}

// One SFPU pass on DEST slots relative to slot 0 (no face stepping: every address is absolute in the body).
template <class Body>
inline __attribute__((always_inline)) void run(Body&& body) {
    _llk_math_eltwise_sfpu_start_(0);
    body();
    _llk_math_eltwise_sfpu_done_();
}

// Row-scoped (rows 0..H-1) normalizer post-op over IT vectors of a face (the ragged combine's (M, S) tile).
template <int MODE, int IT>
inline void rows_post_op() {
#pragma GCC unroll 0
    for (int d = 0; d < IT; d++) {
        sfpi::dst_reg[0] = post_op<MODE>(sfpi::dst_reg[0]);
        sfpi::dst_reg++;
    }
}
}  // namespace impl
#endif  // TRISC_MATH

#ifdef TRISC_MATH
namespace impl {
// Phase 2 pass of one gather tile: the pair (two-chain TTI) core where it exists (Blackhole), else the
// SFPI core (bit-identical exps; the host's ATEN_SOFTMAX_EXP_SFPI carve-out and other architectures).
template <uint32_t NS, uint32_t GT, bool FIRST>
inline void sum_pass() {
#if defined(ATEN_SOFTMAX_EXP_PAIR)
    sum_tile_pair<NS, GT, FIRST>();
#else
    if constexpr (!FIRST) {  // the SFPI exp core's constants (another pass may have reprogrammed them)
        sfpi::vConstFloatPrgm0 = ckernel::sfpu::aten_softmax_exp::C2;
        sfpi::vConstFloatPrgm1 = ckernel::sfpu::aten_softmax_exp::C3;
        sfpi::vConstFloatPrgm2 = ckernel::sfpu::aten_softmax_exp::C4;
    }
    sum_tile<NS, GT, FIRST>();
#endif
}
}  // namespace impl
#endif

// The one-row split's root combine, INCREMENTAL: the reader pushes each gather tile as its members complete (per-tile
// counts in 6-bit fields of the gather semaphore) and records the arrival order in cb_order's first words; each tile
// folds in, in a fixed tile order (highest first), each as soon as it has landed (online: M_new = max(M_old, tile
// max), A *= exp(M_old - M_new), A += s exp(m - M_new) over all 8 row groups — a partial tile's rows >= G are the
// reader's -FLT_MAX / 0 pads), so with the usual arrival gradient only the last-arriving tile's fold and the finalize
// remain after the last member's stats land. The fixed order keeps the result independent of the arrival order.
template <
    uint32_t cb_gather_max,
    uint32_t cb_gather_sum,
    uint32_t cb_out,
    uint32_t cb_order,
    uint32_t T,
    uint32_t G,
    uint32_t HC,
    int MODE,
    class DataflowBufferT>
ALWI void combine_group_stats_online(
    DataflowBufferT& dfb_gather_max, DataflowBufferT& dfb_gather_sum, DataflowBufferT& dfb_out) {
    if constexpr (T >= 1 && T <= 5 && G > 32 * (T - 1) && G <= 32 * T) {
        constexpr uint32_t NS = num_slices(HC);
        tile_regs_acquire();
        load_tiles_from<cb_gather_max>();
        MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused>(impl::noop_init)));
        // Fixed fold order, so the result never depends on the arrival order (deterministic: folding in arrival order
        // changed S by 1 ULP between sessions): the highest gather tile first — members land along a grid-row
        // gradient, the highest tiles first — each as soon as it has landed. Gather tile t sits at CB position t
        // (members write it in place); cb_order lists the tiles in arrival order and `landed` counts the arrivals
        // waited for so far. read_tile_value hands each word to the math and pack threads too, so all three run the
        // same search.
        uint32_t landed = 0;
        for (uint32_t k = 0; k < T; ++k) {
            const uint32_t t = T - 1 - k;
            for (bool found = false; !found;) {
                for (uint32_t a = 0; a < landed && !found; ++a) {
                    found = ckernel::read_tile_value(cb_order, 0, a) == t;
                }
                if (!found) {
                    ++landed;
                    dfb_gather_max.wait_front(landed);
                    dfb_gather_sum.wait_front(landed);
#if defined(ARCH_BLACKHOLE)
                    UNPACK(asm volatile("fence"));  // the order word was written by the reader after this thread's read
#endif
                }
            }
            copy_tile(cb_gather_max, t, SLOT_W0);
            copy_tile(cb_gather_sum, t, SLOT_W1);
            if (k == 0) {
                MATH((impl::run([] { impl::online_tile_max<NS>(); })));
                MATH((impl::run([] { impl::online_shift<NS, true>(); })));
                MATH((impl::run([] { impl::sum_pass<NS, 8, true>(); })));
            } else {
                MATH((impl::run([] { impl::online_tile_max<NS>(); })));
                MATH((impl::run([] { impl::online_shift<NS, false>(); })));
                MATH((impl::run([] { impl::online_rescale<NS>(); })));
                MATH((impl::run([] { impl::sum_pass<NS, 8, false>(); })));
            }
        }
        MATH((impl::run([] { impl::sum_finalize<NS, MODE>(); })));
        tile_regs_commit();
        dfb_out.reserve_back(2);
        tile_regs_wait();
        pack_reconfig_data_format(cb_out);
        pack_tile(SLOT_M, cb_out);
        pack_tile(SLOT_N, cb_out);
        tile_regs_release();
        dfb_out.push_back(2);
        dfb_gather_max.pop_front(T);
        dfb_gather_sum.pop_front(T);
    }
}

// Row-scoped normalizer post-op on DEST tile idst (rows 0..H-1).
template <uint32_t H, int MODE>
ALWI void rows_post_op_tile(uint32_t idst) {
#ifdef TRISC_MATH
    ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused>(impl::post_op_init<MODE>);
    aten_softmax::row_scope::unary<H>(idst, []<int IT>() { impl::rows_post_op<MODE, IT>(); });
#endif
}

// The ragged split's root combine (R6's elementwise combine, which this replaces), row-scoped to the K valid gather
// rows: every SFPU pass (max fold, shifted exp, mul, add, post-op) visits rows 0..K-1 only.
template <uint32_t cb_gather_max, uint32_t cb_gather_sum, uint32_t cb_out, uint32_t K, int MODE, class DataflowBufferT>
ALWI void combine_piece_stats_scoped(
    uint32_t n, DataflowBufferT& dfb_gather_max, DataflowBufferT& dfb_gather_sum, DataflowBufferT& dfb_out) {
    constexpr uint32_t M = 0, S = 1, E = 2, Tm = 3;
    dfb_gather_max.wait_front(n);
    dfb_gather_sum.wait_front(n);
    tile_regs_acquire();
    load_tiles_from<cb_gather_max>();
    fold_tiles_elementwise<FoldOp::Max, cb_gather_max, NoPreOp, K>(0, n, M, E, /*seed=*/true);
    for (uint32_t p = 0; p < n; ++p) {
        copy_tile(cb_gather_max, p, E);
        aten_softmax_shifted_exp_tile_init();
        aten_softmax_shifted_exp_tile<E, M, E, K>();
        const uint32_t term = p == 0 ? S : Tm;
        copy_tile(cb_gather_sum, p, term);
        mul_binary_tile_init();
        row_scope::mul_binary_tile<K>(term, E, term);
        if (p > 0) {
            add_binary_tile_init();
            row_scope::add_binary_tile<K>(S, Tm, S);
        }
    }
    rows_post_op_tile<K, MODE>(S);
    tile_regs_commit();

    dfb_out.reserve_back(2);
    tile_regs_wait();
    pack_reconfig_data_format(cb_out);
    pack_tile(M, cb_out);
    pack_tile(S, cb_out);
    tile_regs_release();
    dfb_out.push_back(2);
    dfb_gather_max.pop_front(n);
    dfb_gather_sum.pop_front(n);
}

}  // namespace aten_softmax::split_combine

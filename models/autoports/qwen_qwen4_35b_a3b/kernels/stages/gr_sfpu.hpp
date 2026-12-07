// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// GR glue SFPU functions on the FLAT layout (exact fp32 in DST; no FPU). doc/MK_DESIGN.md "Gated-residual stages".
//
// Flat layout of a glue core's data (RB = batch rows rounded up to a power of 2): chunk j (a [32]-column tile of
// the core, j = b T + t) = 32 RB values: [face 0: rows 0 .. RB-1 x 16 columns][face 1: rows 0 .. RB-1 x 16 columns]
// (= a tiny [RB, 32] tile), chunks back to back from DST tile 0 on. A 16-value row m (= m-th run of 16 values) sits
// in plane pair q = m / 4 (planes 2q: even columns, 2q + 1: odd), lane group g = m % 4 (lanes 8g .. 8g + 7, lane
// 8g + c / 2 holds column c). Branch b = planes [TP b, TP (b + 1)), TP = T RB; within a branch, plane pair q' holds
// batch rows beta = (4 q' + g) % RB. Per (branch, batch row) "S vectors" (norm scales, c): vector v = b KC + k
// (KC = max(1, RB / 4)), lane group g <-> beta = 4 k + g (RB >= 4); RB = 2: groups (beta 0, 1, 0, 1); RB = 1: all.
#pragma once

#if defined(COMPILE_FOR_TRISC)
#include "api/compute/eltwise_unary/rsqrt.h"
#endif
#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {

sfpi_inline sfpi::vFloat gr_ror(sfpi::vFloat v) { return sfpi::vFloat(sfpi::subvec_shflror1(v)); }

// sum over the 8 lanes of each lane group, broadcast to all 8
sfpi_inline sfpi::vFloat gr_rowsum8(sfpi::vFloat v) {
    v = v + gr_ror(v);
    v = v + gr_ror(gr_ror(v));
    const sfpi::vFloat t = gr_ror(gr_ror(v));
    v = v + gr_ror(gr_ror(t));
    return v;
}

// 4 x 4 transpose of (vector, lane group): out_i group j = in_j group i
sfpi_inline void gr_transp(sfpi::vFloat& a, sfpi::vFloat& b, sfpi::vFloat& c, sfpi::vFloat& d) {
    sfpi::vFloat e = 0.0f, f = 0.0f, g = 0.0f, h = 0.0f;
    sfpi::subvec_transp(a, b, c, d, e, f, g, h);
}

// per-lane-group values of a 4-group vector -> the S-vector pattern of RB: RB = 1: group 0 everywhere; RB = 2:
// (g0, g1, g0, g1); RB >= 4: unchanged
template <int RB>
sfpi_inline sfpi::vFloat gr_bcast_groups(sfpi::vFloat v) {
    if constexpr (RB >= 4) {
        return v;
    } else {
        sfpi::vFloat a = v, b = 0.0f, c = 0.0f, d = 0.0f;
        gr_transp(a, b, c, d);  // a = (g0, 0, 0, 0), b = (g1, 0, 0, 0)
        if constexpr (RB == 2) {
            sfpi::vFloat a2 = a, b2 = b;
            gr_transp(a, b, a2, b2);
        } else {
            sfpi::vFloat a1 = a, a2 = a, a3 = a;
            gr_transp(a, a1, a2, a3);
        }
        return a;
    }
}

// lane-group sums of the batch rows of RB < 4 (RB = 1: all 4 groups; RB = 2: g0 + g2, g1 + g3), in the S pattern
template <int RB>
sfpi_inline sfpi::vFloat gr_fold(sfpi::vFloat v) {
    if constexpr (RB >= 4) {
        return v;
    } else {
        sfpi::vFloat a = v, b = 0.0f, c = 0.0f, d = 0.0f;
        gr_transp(a, b, c, d);  // a .. d = (g0 | g1 | g2 | g3, 0, 0, 0)
        if constexpr (RB == 2) {
            sfpi::vFloat e = a + c, f = b + d;
            sfpi::vFloat e2 = e, f2 = f;
            gr_transp(e, f, e2, f2);
            return e;
        } else {
            sfpi::vFloat s = (a + b) + (c + d);
            sfpi::vFloat s1 = s, s2 = s, s3 = s;
            gr_transp(s, s1, s2, s3);
            return s;
        }
    }
}

template <int RB>
constexpr int gr_kc() {
    return RB >= 4 ? RB / 4 : 1;
}

// norm partials: slots [0, NQ) = r (flat), slot M = lane masks (plane k: 1 on lane-in-group k). Out: slot PS planes
// [0, NP) = the packed per-(branch, batch row) sums of r^2 (vector v = b KC + k -> lane-in-group v % 8 of plane v / 8)
// NBR: branches on this core (4; the branch-sharded GR: 1)
template <int RB, int T, int M, int PS, int NBR = 4>
inline void gr2_partials() {
    constexpr int TP = T * RB, KC = gr_kc<RB>(), V = NBR * KC, NP = (V + 7) / 8;
#pragma GCC unroll 2
    for (int j = 0; j < NP; j++) {
        sfpi::dst_reg[PS * 32 + j] = 0.0f;
    }
#pragma GCC unroll 4
    for (int b = 0; b < NBR; b++) {
#pragma GCC unroll 4
        for (int k = 0; k < KC; k++) {
            sfpi::vFloat acc = 0.0f;
#pragma GCC unroll 16
            for (int q = k; q < TP / 2; q += KC) {
                const sfpi::vFloat x0 = sfpi::dst_reg[TP * b + 2 * q];
                const sfpi::vFloat x1 = sfpi::dst_reg[TP * b + 2 * q + 1];
                acc = acc + (x0 * x0 + x1 * x1);
            }
            // rowsum8 leaves the group sum on every lane but in a lane-dependent add order: broadcast lane 0's (exact:
            // the other lanes are masked to 0) so every batch row gets bit-identical sums (batch invariance)
            acc = gr_rowsum8(gr_rowsum8(acc) * sfpi::dst_reg[M * 32]);
            const int v = b * KC + k;
            const sfpi::vFloat m = sfpi::dst_reg[M * 32 + v % 8];
            const sfpi::vFloat cur = sfpi::dst_reg[PS * 32 + v / 8];
            sfpi::dst_reg[PS * 32 + v / 8] = cur + acc * m;
        }
    }
}

// norm total: slots from 0 = the inbox (core s: planes 2 s, 2 s + 1 = its packed partials), slot M = masks. Out: slot
// PS planes [0, V) = S vectors of (sum over the NG cores, fixed order) * INV_H + EPS (the rsqrt follows)
template <int RB, int NG, int M, int PS, uint32_t INV_H_BITS, uint32_t EPS_BITS, int NBR = 4>
inline void gr2_total() {
    constexpr int KC = gr_kc<RB>(), V = NBR * KC, NP = (V + 7) / 8;
    const float inv_h = __builtin_bit_cast(float, INV_H_BITS);
    const float eps = __builtin_bit_cast(float, EPS_BITS);
#pragma GCC unroll 2
    for (int j = 0; j < NP; j++) {
        sfpi::vFloat t = sfpi::dst_reg[j];
#pragma GCC unroll 32
        for (int s = 1; s < NG; s++) {
            const sfpi::vFloat u = sfpi::dst_reg[2 * s + j];
            t = t + u;
        }
        sfpi::dst_reg[PS * 32 + 16 + j] = t;
    }
#pragma GCC unroll 16
    for (int v = 0; v < V; v++) {
        const sfpi::vFloat t = sfpi::dst_reg[PS * 32 + 16 + v / 8];
        const sfpi::vFloat m = sfpi::dst_reg[M * 32 + v % 8];
        sfpi::vFloat sv = gr_fold<RB>(gr_rowsum8(t * m));
        sfpi::dst_reg[PS * 32 + v] = sv * inv_h + eps;
    }
}

// n = r * w * S: slot 0 = r tile Q, slot 1 = the w page of tile Q, slot 2 = S vectors (planes v). Out: slot 0. w is in
// the flat layout of RBW = min(RB, 4) rows (batch-independent: every row of a chunk carries the same 32 values): RB <=
// 4: the same planes as r; RB > 4: chunk c's face h rows sit in w plane pair 2 c + h (w page Q 4 / RB, plane offset
// of tile Q's first chunk)
// SC false (QMK_GR_NOFF: the n feed before the norm reduction): n = r * w, no S (slot 2 unused)
template <int RB, int T, int Q, int NBR = 4, bool SC = true>
inline void gr2_apply() {
    constexpr int TP = T * RB, KC = gr_kc<RB>();
#pragma GCC unroll 32
    for (int p = 0; p < 32; p++) {
        const int g = 32 * Q + p;
        if (g < NBR * TP) {
            const int b = g / TP, q = (g - TP * b) / 2, v = b * KC + q % KC;
            const sfpi::vFloat r = sfpi::dst_reg[p];
            constexpr int WP0 = RB <= 4 ? 0 : (128 * Q / RB) % 32;  // tile Q's first w plane in its page
            const int i = g % RB;
            const int wp = RB <= 4 ? p : WP0 + (p / RB) * 4 + ((i / 2) < RB / 4 ? 0 : 2) + i % 2;
            const sfpi::vFloat w = sfpi::dst_reg[32 + wp];
            if constexpr (SC) {
                const sfpi::vFloat s = sfpi::dst_reg[64 + v];
                sfpi::dst_reg[p] = r * w * s;
            } else {
                sfpi::dst_reg[p] = r * w;
            }
        }
    }
}

// c = 2 sigmoid(inj / 4) from d chunk 8 (flat, planes from 8 RB on; inj column b at lane-in-group b / 2, plane
// parity b % 2), as S vectors (one per branch and batch-row class) in slot PS planes [0, V). Slot M = masks.
// Needs sigmoid_tile_init (the reciprocal's constant).
template <int RB, int M, int PS>
inline void gr2_c() {
    constexpr int KC = gr_kc<RB>();
    constexpr int Q0 = 4 * RB;  // plane pair of chunk 8's first row: m = 16 RB
#pragma GCC unroll 4
    for (int b = 0; b < 4; b++) {
#pragma GCC unroll 4
        for (int k = 0; k < KC; k++) {
            const sfpi::vFloat x = sfpi::dst_reg[2 * (Q0 + k) + b % 2];
            const sfpi::vFloat m = sfpi::dst_reg[M * 32 + b / 2];
            sfpi::vFloat v = gr_rowsum8(x * m) * 0.25f;
            v = _sfpu_sigmoid_<true>(v);
            v = v + v;
            sfpi::dst_reg[PS * 32 + b * KC + k] = gr_bcast_groups<RB>(v);
        }
    }
}

// RB = 1 (B = 1): a chunk is half a plane pair (chunk j: pair j / 2, lane groups 2 (j % 2), 2 (j % 2) + 1 = its face-0
// / face-1 row), so the K-group chunks c = 0..3 sit in planes {0, 1} (c 0, 1) and {2, 3} (c 2, 3) (base + those for
// the inj chunks 8..11, base 8). Out: chunk base = sum_c s_c chunk c (s_c = S plane SS 32 + c with SC, else 1): per
// plane parity e, T = A sA + B sB (A, B: planes base + e, base + 2 + e; sA = (s0 s0 s1 s1), sB = (s2 s2 s3 s3) per lane
// group), then lane groups 2, 3 folded onto 0, 1 by two 4 x 4 (vector, lane group) transposes.
template <int BASE, bool SC, int SS>
sfpi_inline void gr_gsum_rb1() {
    // with SC: the lane-group scales sA, sB go to spare planes SS 32 + 8, 9 of the S tile (the transposes take all 8
    // lregs, so nothing may stay live across them)
    if constexpr (SC) {
        sfpi::vFloat a0 = sfpi::dst_reg[SS * 32 + 0], a1 = sfpi::dst_reg[SS * 32 + 0];
        sfpi::vFloat a2 = sfpi::dst_reg[SS * 32 + 1], a3 = sfpi::dst_reg[SS * 32 + 1];
        gr_transp(a0, a1, a2, a3);  // a0 group j = in_j group 0: (s0, s0, s1, s1) (S is uniform over lanes at RB 1)
        sfpi::dst_reg[SS * 32 + 8] = a0;
        sfpi::vFloat b0 = sfpi::dst_reg[SS * 32 + 2], b1 = sfpi::dst_reg[SS * 32 + 2];
        sfpi::vFloat b2 = sfpi::dst_reg[SS * 32 + 3], b3 = sfpi::dst_reg[SS * 32 + 3];
        gr_transp(b0, b1, b2, b3);
        sfpi::dst_reg[SS * 32 + 9] = b0;
    }
#pragma GCC unroll 2
    for (int e = 0; e < 2; e++) {
        sfpi::vFloat t = sfpi::dst_reg[BASE + e];
        sfpi::vFloat u = sfpi::dst_reg[BASE + 2 + e];
        if constexpr (SC) {
            t = t * sfpi::dst_reg[SS * 32 + 8] + u * sfpi::dst_reg[SS * 32 + 9];
        } else {
            t = t + u;
        }
        sfpi::vFloat t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        gr_transp(t, t1, t2, t3);  // t .. t3 = (group 0 | 1 | 2 | 3 of t, 0, 0, 0)
        sfpi::vFloat x = t + t2, y = t1 + t3, z0 = 0.0f, z1 = 0.0f;
        gr_transp(x, y, z0, z1);  // x = (g0 + g2, g1 + g3, 0, 0)
        sfpi::dst_reg[BASE + e] = x;
    }
}

// K-group partials (W_down x_local): chunk 0 += chunks 1 .. G-1, chunk 8 += chunks 9 .. 7 + G (INJ). A chunk is RB
// planes (RB >= 2: plane-aligned).
template <int RB, int G, int INJ>
inline void gr2_gsum() {
    if constexpr (RB == 1) {
        static_assert(G == 4, "gr2_gsum RB 1: 4 K groups");
        gr_gsum_rb1<0, false, 0>();
        if constexpr (INJ != 0) {
            gr_gsum_rb1<8, false, 0>();
        }
        return;
    } else {
        static_assert(RB >= 2, "gr2_gsum: chunks are plane-aligned for RB >= 2");
#pragma GCC unroll 1
    for (int p = 0; p < RB; p++) {
        sfpi::vFloat a = sfpi::dst_reg[p];
#pragma GCC unroll 3
        for (int g = 1; g < G; g++) {
            a = a + sfpi::dst_reg[g * RB + p];
        }
        sfpi::dst_reg[p] = a;
        if constexpr (INJ != 0) {
            sfpi::vFloat c = sfpi::dst_reg[8 * RB + p];
#pragma GCC unroll 3
            for (int g = 1; g < G; g++) {
                c = c + sfpi::dst_reg[(8 + g) * RB + p];
            }
            sfpi::dst_reg[8 * RB + p] = c;
        }
    }
    }
}

// QMK_GR_NOFF: the K-group partials of W_down applied to the UNSCALED n (r (1 + w)): group g = branch g, so chunk 0
// = sum_g S_g * chunk g and chunk 8 = sum_g S_g * chunk 8 + g (INJ), S_g per batch row = S vector g KC + k at slot SS
// planes (gr2_total's layout; plane p of a chunk holds the rows of S class k = (p / 2) % KC, lane group <-> row)
template <int RB, int G, int INJ, int SS>
inline void gr2_gsum_s() {
    if constexpr (RB == 1) {
        static_assert(G == 4, "gr2_gsum_s RB 1: 4 K groups");
        gr_gsum_rb1<0, true, SS>();
        if constexpr (INJ != 0) {
            gr_gsum_rb1<8, true, SS>();
        }
        return;
    } else {
        static_assert(RB >= 2, "gr2_gsum_s: chunks are plane-aligned for RB >= 2");
        constexpr int KC = gr_kc<RB>();
#pragma GCC unroll 1
    for (int p = 0; p < RB; p++) {
        const int k = (p / 2) % KC;
        sfpi::vFloat a = sfpi::dst_reg[p] * sfpi::dst_reg[SS * 32 + k];
#pragma GCC unroll 3
        for (int g = 1; g < G; g++) {
            a = a + sfpi::dst_reg[g * RB + p] * sfpi::dst_reg[SS * 32 + g * KC + k];
        }
        sfpi::dst_reg[p] = a;
        if constexpr (INJ != 0) {
            sfpi::vFloat c = sfpi::dst_reg[8 * RB + p] * sfpi::dst_reg[SS * 32 + k];
#pragma GCC unroll 3
            for (int g = 1; g < G; g++) {
                c = c + sfpi::dst_reg[(8 + g) * RB + p] * sfpi::dst_reg[SS * 32 + g * KC + k];
            }
            sfpi::dst_reg[8 * RB + p] = c;
        }
    }
    }
}

// h = silu(d / 4) on planes [0, NPL) in place. Needs sigmoid_tile_init.
template <int NPL>
inline void gr2_h() {
#pragma GCC unroll 1
    for (int p = 0; p < NPL; p++) {
        const sfpi::vFloat x = sfpi::dst_reg[0] * 0.25f;
        sfpi::dst_reg[0] = x * _sfpu_sigmoid_<true>(x);
        sfpi::dst_reg++;
    }
}

// x = 1/4 sum_b sigmoid(u_b) n_b: slots [0, NQ) = u (flat), [NQ, 2 NQ) = n (flat). Out: planes [0, TP) (in place).
// Needs sigmoid_tile_init.
// NBR 1 (branch-sharded): x_c = 1/4 sigmoid(u_c) n_c (the all-reduce sums the chips' x_c)
template <int RB, int T, int NQ, int NBR = 4>
inline void gr2_x() {
    constexpr int TP = T * RB, NO = NQ * 32;
#pragma GCC unroll 1
    for (int p = 0; p < TP; p++) {
        const sfpi::vFloat u0 = sfpi::dst_reg[0];
        const sfpi::vFloat n0 = sfpi::dst_reg[NO];
        sfpi::vFloat acc = _sfpu_sigmoid_<true>(u0) * n0;
#pragma GCC unroll 3
        for (int b = 1; b < NBR; b++) {
            const sfpi::vFloat u = sfpi::dst_reg[TP * b];
            const sfpi::vFloat n = sfpi::dst_reg[NO + TP * b];
            acc = acc + _sfpu_sigmoid_<true>(u) * n;
        }
        sfpi::dst_reg[0] = acc * 0.25f;
        sfpi::dst_reg++;
    }
}

// r_b += c_b * y: slots [0, NQ) = r (flat), slot NQ = y (planes [0, TP), flat), slot NQ + 1 = c S vectors
template <int RB, int T, int NQ>
inline void gr2_write() {
    constexpr int TP = T * RB, KC = gr_kc<RB>();
#pragma GCC unroll 4
    for (int b = 0; b < 4; b++) {
#pragma GCC unroll 32
        for (int p = 0; p < TP; p++) {
            const int v = b * KC + (p / 2) % KC;
            const sfpi::vFloat r = sfpi::dst_reg[TP * b + p];
            const sfpi::vFloat c = sfpi::dst_reg[(NQ + 1) * 32 + v];
            const sfpi::vFloat y = sfpi::dst_reg[NQ * 32 + p];
            sfpi::dst_reg[TP * b + p] = r + c * y;
        }
    }
}

// branch-sharded write: r += c_sel * y with c_sel = sum_b c_b sel_b (sel: this chip's one-hot branch selector, mask
// page planes 8 .. 11; exact). Slots [0, NQ) = r (flat, one branch), slot NQ = y, slot NQ + 1 = c S vectors (all 4
// branches), slot NQ + 2 = the mask page
template <int RB, int T, int NQ>
inline void gr2_write_sel() {
    constexpr int TP = T * RB, KC = gr_kc<RB>();
#pragma GCC unroll 4
    for (int k = 0; k < KC; k++) {
        sfpi::vFloat c = sfpi::dst_reg[(NQ + 1) * 32 + k] * sfpi::dst_reg[(NQ + 2) * 32 + 8];
#pragma GCC unroll 3
        for (int b = 1; b < 4; b++) {
            c = c + sfpi::dst_reg[(NQ + 1) * 32 + b * KC + k] * sfpi::dst_reg[(NQ + 2) * 32 + 8 + b];
        }
        sfpi::dst_reg[(NQ + 2) * 32 + 16 + k] = c;
    }
#pragma GCC unroll 32
    for (int p = 0; p < TP; p++) {
        const sfpi::vFloat r = sfpi::dst_reg[p];
        const sfpi::vFloat c = sfpi::dst_reg[(NQ + 2) * 32 + 16 + (p / 2) % KC];
        const sfpi::vFloat y = sfpi::dst_reg[NQ * 32 + p];
        sfpi::dst_reg[p] = r + c * y;
    }
}

}  // namespace ckernel::sfpu
#endif  // TRISC_MATH

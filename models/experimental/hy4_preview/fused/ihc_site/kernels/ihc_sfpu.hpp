// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// SFPU sweeps of the fused iHC site (ihc_site.cpp), math thread only. Everything the site computes on values that
// must stay fp32 runs here: the streams never pass through SrcA / SrcB (19-bit), only through DEST and the SFPU's
// fp32 registers.
//
// DEST is used as 8 fp32 page slots (full sync, never cleared by the packer):
//   0..3  the 4 streams pages of a batch (a batch is 4 chunks of 32 hidden columns), or the exchange pages
//   4     the rows page of the batch: the sublayer output F going in, the collapsed input y coming out
//   5     scratch: the projection result, the partial sums, the parametrisation
//   6     the coefficient page: unit 2 o + g = coefficient o (pre 0..3, post 4..7) of token rows 4 g .. 4 g + 3,
//         each row's value on all 8 lanes
//   7     the site's constants (layout.py const_page)
// Addresses are sfpi::dst_reg indices ("units", 2 DEST rows each): a slot is 32 units, a face 8. One unit is one
// SFPU register: 4 DEST rows x 8 lanes (layout.py). A face of a streams / rows page holds token rows 0..7 for the
// first 16 columns in DEST rows 0..7 and for the last 16 in rows 8..15, so unit 2 (2 h + g) + p of a face is token
// rows 4 g .. 4 g + 3, column half h, lane set p.

#pragma once

#ifdef TRISC_MATH

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_recip.h"
#include "ckernel_sfpu_sigmoid.h"
#include "ckernel_sfpu_sqrt.h"
#include "sfpi.h"

namespace ihc {

constexpr int SLOT = 32;
constexpr int FACE = 8;

constexpr int U_ROWS = 4 * SLOT;
constexpr int U_SCR = 5 * SLOT;
constexpr int U_COEF = 6 * SLOT;
constexpr int U_CONST = 7 * SLOT;

// scratch slot
constexpr int U_D = U_SCR;                    // face 0: the projection, [16, 16]
constexpr int U_PART = U_SCR + FACE;          // face 1 rows 0..7: mixes g0, ss g0, mixes g1, ss g1 (sent to every core)
constexpr int U_ACCS = U_SCR + 2 * FACE;      // + g: lane sums of the streams' squares
constexpr int U_ACCY = U_SCR + 2 * FACE + 2;  // + g: lane sums of y^2 (face 2 rows 4..7, sent to the root core)
// With the root exchange (ihc_site.cpp) the root core receives up to 6 exchange pages into slots 0..5, so what it
// derives from them lives outside the scratch slot: in the free half of the coefficient slot.
constexpr bool ROOT_EXCHANGE = get_named_compile_time_arg_val("root_exchange") == 1;
constexpr int U_MIX = ROOT_EXCHANGE ? U_COEF + 2 * FACE : U_SCR + 3 * FACE;  // + g: the normalised mixes
constexpr int U_G = U_MIX + 2;                                               // + g: pre | post, lane o = output o

// constant page (layout.py CONST_*)
constexpr int U_SCALE = U_CONST + 0;
constexpr int U_BASE = U_CONST + 1;
constexpr int U_GAIN = U_CONST + 2;
constexpr int U_EPS = U_CONST + 3;
constexpr int U_NORM_EPS = U_CONST + 4;
constexpr int U_INV_N = U_CONST + 5;
constexpr int U_INV_C = U_CONST + 6;
constexpr int U_LANE = U_CONST + 8;

// statistic page while the root core builds it (slot 1; slot 4 with the root exchange, whose sums of y^2 can fill
// slots 0..2): 1 / RMS(y) of token rows 4 g .. at unit 2 g, all lanes
constexpr int STAT_SLOT = ROOT_EXCHANGE ? 4 : 1;
constexpr int U_STAT = STAT_SLOT * SLOT;

// unit of token-row group g, column half h, lane set p inside a face
constexpr int cell(int g, int h, int p) { return 2 * (2 * h + g) + p; }

// Sum of the 8 lanes of every row, left on all 8 lanes (three rotate-and-add stages). A register with one non-zero
// lane per row comes out as that lane's value on every lane, exactly.
sfpi_inline sfpi::vFloat hsum8(sfpi::vFloat v) {
    sfpi::vFloat r = sfpi::subvec_shflror1(v);
    v = v + r;
    r = sfpi::subvec_shflror1(v);
    r = sfpi::subvec_shflror1(r);
    v = v + r;
    r = sfpi::subvec_shflror1(v);
    r = sfpi::subvec_shflror1(r);
    r = sfpi::subvec_shflror1(r);
    r = sfpi::subvec_shflror1(r);
    v = v + r;
    return v;
}

// A whole page from DEST slot FROM to slot TO (the low_unpack fallback of ihc_site.cpp: pages are unpacked into
// slots 0..3 only and moved up by the SFPU).
template <int FROM, int TO>
inline void copy_page() {
#pragma GCC unroll 32
    for (int u = 0; u < SLOT; u++) {
        sfpi::vFloat v = sfpi::dst_reg[FROM * SLOT + u];
        sfpi::dst_reg[TO * SLOT + u] = v;
    }
}

// The running sums start at zero; the projection accumulates into face 0 of the scratch slot.
inline void zero_state() {
    sfpi::vFloat z = 0.0f;
#pragma GCC unroll 8
    for (int u = 0; u < FACE; u++) {
        sfpi::dst_reg[U_D + u] = z;
    }
    sfpi::dst_reg[U_ACCS + 0] = z;
    sfpi::dst_reg[U_ACCS + 1] = z;
    sfpi::dst_reg[U_ACCY + 0] = z;
    sfpi::dst_reg[U_ACCY + 1] = z;
}

// The running sums of y^2 alone (root exchange: an exchange page may have passed through the scratch slot).
inline void zero_y2() {
    sfpi::vFloat z = 0.0f;
    sfpi::dst_reg[U_ACCY + 0] = z;
    sfpi::dst_reg[U_ACCY + 1] = z;
}

// Post-mix of one batch for token rows 4 G ..: stream j of slot k += post_j * F (slot 4, face k), in place; with
// WITH_SS the squares of the updated streams are summed per lane for the next pre-mix.
template <int G, bool WITH_SS>
inline void post_rows() {
    sfpi::vFloat p0 = sfpi::dst_reg[U_COEF + 2 * 4 + G];
    sfpi::vFloat p1 = sfpi::dst_reg[U_COEF + 2 * 5 + G];
    sfpi::vFloat p2 = sfpi::dst_reg[U_COEF + 2 * 6 + G];
    sfpi::vFloat p3 = sfpi::dst_reg[U_COEF + 2 * 7 + G];
    sfpi::vFloat acc = sfpi::dst_reg[U_ACCS + G];
#pragma GCC unroll 4
    for (int k = 0; k < 4; k++) {
#pragma GCC unroll 4
        for (int hp = 0; hp < 4; hp++) {
            const int c = cell(G, hp >> 1, hp & 1);
            sfpi::vFloat f = sfpi::dst_reg[U_ROWS + FACE * k + c];
            {
                sfpi::vFloat x = sfpi::dst_reg[SLOT * k + 0 * FACE + c];
                x = f * p0 + x;
                sfpi::dst_reg[SLOT * k + 0 * FACE + c] = x;
                if constexpr (WITH_SS) {
                    acc = x * x + acc;
                }
            }
            {
                sfpi::vFloat x = sfpi::dst_reg[SLOT * k + 1 * FACE + c];
                x = f * p1 + x;
                sfpi::dst_reg[SLOT * k + 1 * FACE + c] = x;
                if constexpr (WITH_SS) {
                    acc = x * x + acc;
                }
            }
            {
                sfpi::vFloat x = sfpi::dst_reg[SLOT * k + 2 * FACE + c];
                x = f * p2 + x;
                sfpi::dst_reg[SLOT * k + 2 * FACE + c] = x;
                if constexpr (WITH_SS) {
                    acc = x * x + acc;
                }
            }
            {
                sfpi::vFloat x = sfpi::dst_reg[SLOT * k + 3 * FACE + c];
                x = f * p3 + x;
                sfpi::dst_reg[SLOT * k + 3 * FACE + c] = x;
                if constexpr (WITH_SS) {
                    acc = x * x + acc;
                }
            }
        }
    }
    if constexpr (WITH_SS) {
        sfpi::dst_reg[U_ACCS + G] = acc;
    }
}

// Lane sums of the squares of the 4 streams of one batch (a pre-mix that no post-mix precedes).
template <int G>
inline void ss_rows() {
    sfpi::vFloat acc = sfpi::dst_reg[U_ACCS + G];
#pragma GCC unroll 4
    for (int k = 0; k < 4; k++) {
#pragma GCC unroll 4
        for (int hp = 0; hp < 4; hp++) {
            const int c = cell(G, hp >> 1, hp & 1);
#pragma GCC unroll 4
            for (int j = 0; j < 4; j++) {
                sfpi::vFloat x = sfpi::dst_reg[SLOT * k + j * FACE + c];
                acc = x * x + acc;
            }
        }
    }
    sfpi::dst_reg[U_ACCS + G] = acc;
}

// Pre-mix of one batch for token rows 4 G ..: y (slot 4, face k) = sum_j pre_j * stream j of slot k; y^2 summed per
// lane for the RMSNorm statistic.
template <int G>
inline void mix_rows() {
    sfpi::vFloat c0 = sfpi::dst_reg[U_COEF + 2 * 0 + G];
    sfpi::vFloat c1 = sfpi::dst_reg[U_COEF + 2 * 1 + G];
    sfpi::vFloat c2 = sfpi::dst_reg[U_COEF + 2 * 2 + G];
    sfpi::vFloat c3 = sfpi::dst_reg[U_COEF + 2 * 3 + G];
    sfpi::vFloat acc = sfpi::dst_reg[U_ACCY + G];
#pragma GCC unroll 4
    for (int k = 0; k < 4; k++) {
#pragma GCC unroll 4
        for (int hp = 0; hp < 4; hp++) {
            const int c = cell(G, hp >> 1, hp & 1);
            sfpi::vFloat x = sfpi::dst_reg[SLOT * k + 0 * FACE + c];
            sfpi::vFloat y = x * c0;
            x = sfpi::dst_reg[SLOT * k + 1 * FACE + c];
            y = x * c1 + y;
            x = sfpi::dst_reg[SLOT * k + 2 * FACE + c];
            y = x * c2 + y;
            x = sfpi::dst_reg[SLOT * k + 3 * FACE + c];
            y = x * c3 + y;
            sfpi::dst_reg[U_ROWS + FACE * k + c] = y;
            acc = y * y + acc;
        }
    }
    sfpi::dst_reg[U_ACCY + G] = acc;
}

// The RMSNorm of the collapsed sublayer input for token rows 4 G .. (norm_out in ihc_site.cpp): y (slot 4, face k) *=
// 1 / RMS(y) of its token row (the statistic page in the scratch slot: unit 2 G, every lane) * gamma (slot 0, a rows
// page of the norm's weight, the same on every token row). fp32 throughout: reference.attention.rms_norm's
// (x * rsqrt(mean(x^2) + eps)) * weight.
template <int G>
inline void norm_rows() {
    sfpi::vFloat s = sfpi::dst_reg[U_SCR + 2 * G];
#pragma GCC unroll 4
    for (int k = 0; k < 4; k++) {
#pragma GCC unroll 4
        for (int hp = 0; hp < 4; hp++) {
            const int c = cell(G, hp >> 1, hp & 1);
            sfpi::vFloat y = sfpi::dst_reg[U_ROWS + FACE * k + c];
            sfpi::vFloat w = sfpi::dst_reg[FACE * k + c];
            y = y * s;
            sfpi::dst_reg[U_ROWS + FACE * k + c] = y * w;
        }
    }
}

// This core's partial sums for the exchange. The projection of token row r onto output o is DEST [r][.] (first
// column half of every chunk) + DEST [8 + r][.] (second half) of the projection face, and fn^T is laid out
// (layout.py fn_to_pages) so that output o of half h is lane o of lane set h: the two blocks are lane aligned.
inline void partial_cells() {
#pragma GCC unroll 2
    for (int g = 0; g < 2; g++) {
        sfpi::vFloat a = sfpi::dst_reg[U_D + cell(g, 0, 0)];
        sfpi::vFloat b = sfpi::dst_reg[U_D + cell(g, 1, 1)];
        sfpi::dst_reg[U_PART + 2 * g] = a + b;
        sfpi::vFloat s = sfpi::dst_reg[U_ACCS + g];
        sfpi::dst_reg[U_PART + 2 * g + 1] = s;
    }
}

// mm32 (fallback projection): one full [32, 32] x [32, 32] matmul per page accumulated in slot 0, whose faces 0
// (streams 0, 1) and 3 (streams 2, 3) hold the blocks partial_cells reads from the projection face.
inline void zero_slot0() {
    sfpi::vFloat z = 0.0f;
#pragma GCC unroll 32
    for (int u = 0; u < SLOT; u++) {
        sfpi::dst_reg[u] = z;
    }
}

inline void partial_cells_mm32() {
#pragma GCC unroll 2
    for (int g = 0; g < 2; g++) {
        sfpi::vFloat a = sfpi::dst_reg[cell(g, 0, 0)];
        sfpi::vFloat b = sfpi::dst_reg[cell(g, 1, 1)];
        a = a + b;
        sfpi::vFloat c = sfpi::dst_reg[3 * FACE + cell(g, 0, 0)];
        sfpi::vFloat d = sfpi::dst_reg[3 * FACE + cell(g, 1, 1)];
        c = c + d;
        sfpi::dst_reg[U_PART + 2 * g] = a + c;
        sfpi::vFloat s = sfpi::dst_reg[U_ACCS + g];
        sfpi::dst_reg[U_PART + 2 * g + 1] = s;
    }
}

// SFPU projection (sfpu_proj in ihc_site.cpp): no value of the streams passes through the FPU's 19-bit operands.
// One streams page sits in slot 4, its four fn pages (layout.py fn_to_row_pages, one per stream) in slots 0..3.
// The running sums, per output o and token-row group g, are 16 cells of the constant page's free half (zero when
// the page is unpacked): lane sums over the columns, fp32.
constexpr int U_PACC = U_CONST + 2 * FACE;  // + 2 o + g

// Outputs 2 OP and 2 OP + 1 of one streams page: sum += streams cell * fn cell, both token-row groups.
template <int OP>
inline void proj_page() {
    constexpr int o0 = 2 * OP;
    constexpr int o1 = 2 * OP + 1;
    sfpi::vFloat a00 = sfpi::dst_reg[U_PACC + 2 * o0 + 0];
    sfpi::vFloat a01 = sfpi::dst_reg[U_PACC + 2 * o0 + 1];
    sfpi::vFloat a10 = sfpi::dst_reg[U_PACC + 2 * o1 + 0];
    sfpi::vFloat a11 = sfpi::dst_reg[U_PACC + 2 * o1 + 1];
#pragma GCC unroll 4
    for (int j = 0; j < 4; j++) {
#pragma GCC unroll 4
        for (int hp = 0; hp < 4; hp++) {
            sfpi::vFloat xa = sfpi::dst_reg[U_ROWS + j * FACE + cell(0, hp >> 1, hp & 1)];
            sfpi::vFloat xb = sfpi::dst_reg[U_ROWS + j * FACE + cell(1, hp >> 1, hp & 1)];
            sfpi::vFloat w = sfpi::dst_reg[j * SLOT + FACE * hp + o0];
            a00 = xa * w + a00;
            a01 = xb * w + a01;
            w = sfpi::dst_reg[j * SLOT + FACE * hp + o1];
            a10 = xa * w + a10;
            a11 = xb * w + a11;
        }
    }
    sfpi::dst_reg[U_PACC + 2 * o0 + 0] = a00;
    sfpi::dst_reg[U_PACC + 2 * o0 + 1] = a01;
    sfpi::dst_reg[U_PACC + 2 * o1 + 0] = a10;
    sfpi::dst_reg[U_PACC + 2 * o1 + 1] = a11;
}

// This core's partial for the exchange from the SFPU projection: each output's lane sums added up and placed on
// lane o of the mixes cell.
inline void partial_cells_sfpu() {
#pragma GCC unroll 2
    for (int g = 0; g < 2; g++) {
        sfpi::vFloat out = 0.0f;
#pragma GCC unroll 8
        for (int o = 0; o < 8; o++) {
            sfpi::vFloat v = sfpi::dst_reg[U_PACC + 2 * o + g];
            v = hsum8(v);
            sfpi::vFloat e = sfpi::dst_reg[U_LANE + o];
            out = v * e + out;
        }
        sfpi::dst_reg[U_PART + 2 * g] = out;
        sfpi::vFloat s = sfpi::dst_reg[U_ACCS + g];
        sfpi::dst_reg[U_PART + 2 * g + 1] = s;
    }
}

// Sum the K cores' partials (exchange pages in slots 0.., 4 units per core: mixes g0, ss g0, mixes g1, ss g1) and
// normalise the mixes: mixes * rsqrt(sum of squares / (n C) + eps). Needs sqrt_init<false>().
template <int K>
inline void param_norm() {
#pragma GCC unroll 2
    for (int g = 0; g < 2; g++) {
        sfpi::vFloat m = sfpi::dst_reg[2 * g];
        sfpi::vFloat s = sfpi::dst_reg[2 * g + 1];
#pragma GCC unroll 64
        for (int k = 1; k < K; k++) {
            sfpi::vFloat a = sfpi::dst_reg[4 * k + 2 * g];
            m = m + a;
            sfpi::vFloat b = sfpi::dst_reg[4 * k + 2 * g + 1];
            s = s + b;
        }
        s = hsum8(s);
        sfpi::vFloat inv_n = sfpi::dst_reg[U_INV_N];
        sfpi::vFloat eps = sfpi::dst_reg[U_NORM_EPS];
        s = s * inv_n + eps;
        sfpi::vFloat rs = ckernel::sfpu::_calculate_sqrt_body_<false, true, false>(s);
        sfpi::dst_reg[U_MIX + g] = m * rs;
    }
}

// pre = sigmoid(a_pre m + b) + eps on lanes 0..3, post = magnitude * sigmoid(a_post m + b) + eps on lanes 4..7.
// Needs sfpu_reciprocal_init<false>().
inline void param_sigmoid() {
#pragma GCC unroll 2
    for (int g = 0; g < 2; g++) {
        sfpi::vFloat m = sfpi::dst_reg[U_MIX + g];
        sfpi::vFloat a = sfpi::dst_reg[U_SCALE];
        sfpi::vFloat b = sfpi::dst_reg[U_BASE];
        sfpi::vFloat z = m * a + b;
        sfpi::vFloat sg = ckernel::sfpu::_sfpu_sigmoid_<true>(z);
        sfpi::vFloat gain = sfpi::dst_reg[U_GAIN];
        sfpi::vFloat eps = sfpi::dst_reg[U_EPS];
        sfpi::dst_reg[U_G + g] = sg * gain + eps;
    }
}

// Every coefficient on all 8 lanes of its own cell of the coefficient page.
inline void param_broadcast() {
#pragma GCC unroll 2
    for (int g = 0; g < 2; g++) {
#pragma GCC unroll 8
        for (int o = 0; o < 8; o++) {
            sfpi::vFloat v = sfpi::dst_reg[U_G + g];
            sfpi::vFloat e = sfpi::dst_reg[U_LANE + o];
            sfpi::dst_reg[U_COEF + 2 * o + g] = hsum8(v * e);
        }
    }
}

// Root core: 1 / RMS(y) per token row from the K cores' lane sums of y^2 (exchange page in slot 0, core k at units
// 2 k + g). Needs sqrt_init<false>().
template <int K>
inline void stat_cells() {
#pragma GCC unroll 2
    for (int g = 0; g < 2; g++) {
        sfpi::vFloat s = sfpi::dst_reg[g];
#pragma GCC unroll 64
        for (int k = 1; k < K; k++) {
            sfpi::vFloat b = sfpi::dst_reg[2 * k + g];
            s = s + b;
        }
        s = hsum8(s);
        sfpi::vFloat inv_c = sfpi::dst_reg[U_INV_C];
        sfpi::vFloat eps = sfpi::dst_reg[U_NORM_EPS];
        s = s * inv_c + eps;
        sfpi::dst_reg[U_STAT + 2 * g] = ckernel::sfpu::_calculate_sqrt_body_<false, true, false>(s);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The split site (ihc_site.cpp `split` / `terms`; op.py IhcSite.split). With X_j the streams BEFORE the post-mix,
// F the sublayer output, post_j the coefficients of that post-mix and fn the NEXT pre-mix's projection, per row:
//     mix_o = A_o + G_o . F          A_o = sum_j fn_oj . X_j      G_o = sum_j post_j fn_oj
//     ss    = tr(Gram) + 2 sum_j post_j (X_j . F) + (sum_j post_j^2) (F . F)        Gram_ij = X_i . X_j
//     y'y   = pre'^T Gram pre' + 2 c sum_j pre'_j (X_j . F) + c^2 (F . F)           c = sum_j pre'_j post_j
//     x     = (sum_j (pre'_j s) X_j + (c s) F) * gamma                              s = rsqrt(y'y / C + eps)
// A, the Gram and G do not need F: the program BEFORE leaves them (its tail, `terms`): G in place of the first half
// of the fn pages (page 2 t + g: unit 8 hp + o = G_o of token rows 4 g .., the 8 columns of lane set hp of streams
// page t), and one page of partials behind it. After F a core does 13 dot products a row.
//
// The partial a core hands to the root (face 1 of the scratch slot, 8 units; + 4 g):
//     + 0   mixes: lane o = A_o (+ G_o . F)
//     + 1   Gram rows 0 | 1: lanes 0..3 = Gram_0j, lanes 4..7 = Gram_1j
//     + 2   Gram rows 2 | 3
//     + 3   lanes 0..3 = X_j . F, lane 4 = F . F (zero as the tail leaves it)
// Cells while a split site runs:
//     the constant slot's free half      U_PACC2 + 8 g + o: lane sums of G_o . F; after the partial: the post
//                                        coefficients this program was started with (U_SAVE + 2 j + g), for the
//                                        post-mix that follows the hand-over
//     scratch faces 0 and 2              U_XF + 16 g + {0..3: lane sums of X_j . F, 4: of F . F}; on the root after
//                                        the exchange U_SUM + 16 g + {0..3: the K partials summed, 4: post_j on
//                                        lane j, 5: F . F on all lanes}
//     the coefficient slot's second half U_MIX, U_G (the root, as above); U_PS + 2 j + g = pre'_j s, U_CS + g =
//                                        c s, U_S + g = s (all lanes; every core, with the coefficient page)
// Cells while a tail runs (everything else of the scratch, coefficient and constant slots is dead by then):
//     U_PACC2 + 8 g + o                  lane sums of A_o
//     U_GRAM0 / U_GRAM1 + 4 i + j        lane sums of X_i . X_j (g = 0: scratch faces 2, 3; g = 1: the coefficient
//                                        slot's second half)
constexpr int U_PACC2 = U_CONST + 2 * FACE;
constexpr int U_SAVE = U_CONST + 2 * FACE;
constexpr int U_XF = U_SCR;
constexpr int U_SUM = U_SCR;
constexpr int U_PS = U_COEF + 20;
constexpr int U_CS = U_COEF + 28;
constexpr int U_S = U_COEF + 30;
constexpr int U_GRAM0 = U_SCR + 2 * FACE;
constexpr int U_GRAM1 = U_COEF + 2 * FACE;

// The cells of a split site's dot products with F start at zero (the constant slot's free half is zero as unpacked;
// the scratch slot holds the tail's partials page, whose faces 0 and 2 are whatever the tail's sums left there).
inline void zero_xf() {
    sfpi::vFloat z = 0.0f;
#pragma GCC unroll 5
    for (int i = 0; i < 5; i++) {
        sfpi::dst_reg[U_XF + i] = z;
        sfpi::dst_reg[U_XF + 16 + i] = z;
    }
}

// X_j . F and F . F of one batch for token rows 4 G ..: the 4 streams pages in slots 0..3, the rows page of F in
// slot 4; lane sums.
#ifdef HY4_IHC_LOOPS
// A trip count the compiler cannot see: it unrolls every loop of a constant count completely (`#pragma GCC unroll 1`
// or not) and then folds what repeats into replays; with this the loop stays a loop.
inline __attribute__((always_inline)) int trips(int n) {
    __asm__ volatile("" : "+r"(n));
    return n;
}
// The walk over the 4 cells of a face of token rows 4 G .. (cells 2 G + {0, 1, 4, 5}): after an odd-numbered cell
// the base skips the other group's two cells; 4 steps leave the base one face on.
#define IHC_CELLS_BEGIN for (int ihc_i = ihc::trips(4); ihc_i != 0; ihc_i--) {
#define IHC_CELLS_END \
    sfpi::dst_reg++; \
    if (ihc_i & 1) { \
        sfpi::dst_reg++; \
        sfpi::dst_reg++; \
    } \
    }
// (the DEST base walks the 4 cells of a face, the 4 slots unrolled in the body: the same products, summed cell by
// cell instead of slot by slot: NOT the unrolled sweep's order)
template <int G>
inline void xf_rows() {
    sfpi::vFloat a0 = sfpi::dst_reg[U_XF + 16 * G + 0];
    sfpi::vFloat a1 = sfpi::dst_reg[U_XF + 16 * G + 1];
    sfpi::vFloat a2 = sfpi::dst_reg[U_XF + 16 * G + 2];
    sfpi::vFloat a3 = sfpi::dst_reg[U_XF + 16 * G + 3];
    sfpi::vFloat af = sfpi::dst_reg[U_XF + 16 * G + 4];
    IHC_CELLS_BEGIN
        {
#pragma GCC unroll 4
            for (int k = 0; k < 4; k++) {
                constexpr int c = 2 * G;
                sfpi::vFloat f = sfpi::dst_reg[U_ROWS + FACE * k + c];
                af = f * f + af;
                sfpi::vFloat x = sfpi::dst_reg[SLOT * k + 0 * FACE + c];
                a0 = x * f + a0;
                x = sfpi::dst_reg[SLOT * k + 1 * FACE + c];
                a1 = x * f + a1;
                x = sfpi::dst_reg[SLOT * k + 2 * FACE + c];
                a2 = x * f + a2;
                x = sfpi::dst_reg[SLOT * k + 3 * FACE + c];
                a3 = x * f + a3;
            }
        }
    IHC_CELLS_END
    sfpi::dst_reg[U_XF + 16 * G + 0 - FACE] = a0;
    sfpi::dst_reg[U_XF + 16 * G + 1 - FACE] = a1;
    sfpi::dst_reg[U_XF + 16 * G + 2 - FACE] = a2;
    sfpi::dst_reg[U_XF + 16 * G + 3 - FACE] = a3;
    sfpi::dst_reg[U_XF + 16 * G + 4 - FACE] = af;
}
#else
template <int G>
inline void xf_rows() {
    sfpi::vFloat a0 = sfpi::dst_reg[U_XF + 16 * G + 0];
    sfpi::vFloat a1 = sfpi::dst_reg[U_XF + 16 * G + 1];
    sfpi::vFloat a2 = sfpi::dst_reg[U_XF + 16 * G + 2];
    sfpi::vFloat a3 = sfpi::dst_reg[U_XF + 16 * G + 3];
    sfpi::vFloat af = sfpi::dst_reg[U_XF + 16 * G + 4];
#pragma GCC unroll 4
    for (int k = 0; k < 4; k++) {
#pragma GCC unroll 4
        for (int hp = 0; hp < 4; hp++) {
            const int c = cell(G, hp >> 1, hp & 1);
            sfpi::vFloat f = sfpi::dst_reg[U_ROWS + FACE * k + c];
            af = f * f + af;
            sfpi::vFloat x = sfpi::dst_reg[SLOT * k + 0 * FACE + c];
            a0 = x * f + a0;
            x = sfpi::dst_reg[SLOT * k + 1 * FACE + c];
            a1 = x * f + a1;
            x = sfpi::dst_reg[SLOT * k + 2 * FACE + c];
            a2 = x * f + a2;
            x = sfpi::dst_reg[SLOT * k + 3 * FACE + c];
            a3 = x * f + a3;
        }
    }
    sfpi::dst_reg[U_XF + 16 * G + 0] = a0;
    sfpi::dst_reg[U_XF + 16 * G + 1] = a1;
    sfpi::dst_reg[U_XF + 16 * G + 2] = a2;
    sfpi::dst_reg[U_XF + 16 * G + 3] = a3;
    sfpi::dst_reg[U_XF + 16 * G + 4] = af;
}
#endif

// The rows page in slot 4: faces 2, 3 over faces 0, 1 (the second half of a batch's G pages meets them there, so
// that one text of gf_page serves both halves).
inline void f_upper() {
#pragma GCC unroll 1
    for (int u = 0; u < 2 * FACE; u++) {
        sfpi::vFloat v = sfpi::dst_reg[U_ROWS + 2 * FACE];
        sfpi::dst_reg[U_ROWS] = v;
        sfpi::dst_reg++;
    }
}

// G_o . F for outputs 2 OP and 2 OP + 1, both token-row groups: the G pages of two streams pages in slots 0..3
// (slot 2 kk + g), their columns of F in faces 0, 1 of slot 4.
template <int OP>
inline void gf_page() {
    constexpr int o0 = 2 * OP;
    constexpr int o1 = 2 * OP + 1;
    sfpi::vFloat a00 = sfpi::dst_reg[U_PACC2 + o0];
    sfpi::vFloat a01 = sfpi::dst_reg[U_PACC2 + 8 + o0];
    sfpi::vFloat a10 = sfpi::dst_reg[U_PACC2 + o1];
    sfpi::vFloat a11 = sfpi::dst_reg[U_PACC2 + 8 + o1];
#pragma GCC unroll 2
    for (int kk = 0; kk < 2; kk++) {
#pragma GCC unroll 4
        for (int hp = 0; hp < 4; hp++) {
            sfpi::vFloat f = sfpi::dst_reg[U_ROWS + FACE * kk + cell(0, hp >> 1, hp & 1)];
            sfpi::vFloat w = sfpi::dst_reg[SLOT * (2 * kk + 0) + FACE * hp + o0];
            a00 = f * w + a00;
            w = sfpi::dst_reg[SLOT * (2 * kk + 0) + FACE * hp + o1];
            a10 = f * w + a10;
            f = sfpi::dst_reg[U_ROWS + FACE * kk + cell(1, hp >> 1, hp & 1)];
            w = sfpi::dst_reg[SLOT * (2 * kk + 1) + FACE * hp + o0];
            a01 = f * w + a01;
            w = sfpi::dst_reg[SLOT * (2 * kk + 1) + FACE * hp + o1];
            a11 = f * w + a11;
        }
    }
    sfpi::dst_reg[U_PACC2 + o0] = a00;
    sfpi::dst_reg[U_PACC2 + 8 + o0] = a01;
    sfpi::dst_reg[U_PACC2 + o1] = a10;
    sfpi::dst_reg[U_PACC2 + 8 + o1] = a11;
}

// Lane sums in consecutive cells -> one cell with sum l on lane l: out = [BASE] + sum_l hsum8([FROM + l]) * e_l,
// l < N, stored at TO. BASE < 0: out starts at zero. (The DEST base walks with l: one loop body.)
template <int FROM, int N, int TO, int BASE>
inline void lanes_of() {
    sfpi::vFloat out = 0.0f;
    if constexpr (BASE >= 0) {
        out = sfpi::dst_reg[BASE];
    }
#pragma GCC unroll 1
    for (int l = 0; l < N; l++) {
        sfpi::vFloat v = sfpi::dst_reg[FROM];
        v = hsum8(v);
        sfpi::vFloat e = sfpi::dst_reg[U_LANE];
        out = v * e + out;
        sfpi::dst_reg++;
    }
    sfpi::dst_reg[TO - N] = out;
}

// The post coefficients this program was started with, out of the coefficient slot (which the new page replaces).
inline void save_post() {
#pragma GCC unroll 8
    for (int i = 0; i < 8; i++) {
        sfpi::vFloat v = sfpi::dst_reg[U_COEF + 8 + i];
        sfpi::dst_reg[U_SAVE + i] = v;
    }
}

// Root: the K cores' partials (exchange pages in slots 0.., one face a core) summed for token rows 4 G ..
template <int K, int G>
inline void split_sum() {
    sfpi::vFloat m = 0.0f;
    sfpi::vFloat a = 0.0f;
    sfpi::vFloat b = 0.0f;
    sfpi::vFloat x = 0.0f;
#pragma GCC unroll 1
    for (int k = 0; k < K; k++) {
        sfpi::vFloat v = sfpi::dst_reg[4 * G + 0];
        m = m + v;
        v = sfpi::dst_reg[4 * G + 1];
        a = a + v;
        v = sfpi::dst_reg[4 * G + 2];
        b = b + v;
        v = sfpi::dst_reg[4 * G + 3];
        x = x + v;
#pragma GCC unroll 8
        for (int i = 0; i < FACE; i++) {
            sfpi::dst_reg++;
        }
    }
    sfpi::dst_reg[U_SUM + 16 * G + 0 - FACE * K] = m;
    sfpi::dst_reg[U_SUM + 16 * G + 1 - FACE * K] = a;
    sfpi::dst_reg[U_SUM + 16 * G + 2 - FACE * K] = b;
    sfpi::dst_reg[U_SUM + 16 * G + 3 - FACE * K] = x;
}

// Root: the normalised mixes of token rows 4 G .. from the sums (ss from the Gram's diagonal and the products with
// F). Needs sqrt_init<false>(). Leaves post_j on lane j and F . F for split_stat.
template <int G>
inline void split_norm() {
    // post_j (the coefficient page still holds the old ones) on lane j
    sfpi::vFloat pv = 0.0f;
#pragma GCC unroll 4
    for (int j = 0; j < 4; j++) {
        sfpi::vFloat p = sfpi::dst_reg[U_COEF + 2 * (4 + j) + G];
        sfpi::vFloat e = sfpi::dst_reg[U_LANE + j];
        pv = p * e + pv;
    }
    sfpi::dst_reg[U_SUM + 16 * G + 4] = pv;
    sfpi::vFloat xf = sfpi::dst_reg[U_SUM + 16 * G + 3];
    sfpi::vFloat ss = hsum8(xf * pv);  // sum_j post_j (X_j . F)
    ss = ss + ss;
    {
        sfpi::vFloat e4 = sfpi::dst_reg[U_LANE + 4];
        sfpi::vFloat ff = hsum8(xf * e4);
        sfpi::dst_reg[U_SUM + 16 * G + 5] = ff;
        sfpi::vFloat p2 = hsum8(pv * pv);
        ss = p2 * ff + ss;
    }
    {
        // the Gram's diagonal: lanes 0 and 5 of rows 0 | 1, lanes 2 and 7 of rows 2 | 3
        sfpi::vFloat ga = sfpi::dst_reg[U_SUM + 16 * G + 1];
        sfpi::vFloat e = sfpi::dst_reg[U_LANE + 0];
        sfpi::vFloat t = ga * e;
        e = sfpi::dst_reg[U_LANE + 5];
        t = ga * e + t;
        ga = sfpi::dst_reg[U_SUM + 16 * G + 2];
        e = sfpi::dst_reg[U_LANE + 2];
        t = ga * e + t;
        e = sfpi::dst_reg[U_LANE + 7];
        t = ga * e + t;
        t = hsum8(t);
        ss = ss + t;
    }
    sfpi::vFloat inv_n = sfpi::dst_reg[U_INV_N];
    sfpi::vFloat eps = sfpi::dst_reg[U_NORM_EPS];
    ss = ss * inv_n + eps;
    sfpi::vFloat rs = ckernel::sfpu::_calculate_sqrt_body_<false, true, false>(ss);
    sfpi::vFloat m = sfpi::dst_reg[U_SUM + 16 * G + 0];
    sfpi::dst_reg[U_MIX + G] = m * rs;
}

// Root: 1 / RMS(y) of token rows 4 G .. from the Gram and the new coefficients (after param_broadcast), and the
// cells of the fused mix + norm: pre'_j s, c s, s. Needs sqrt_init<false>().
template <int G>
inline void split_stat() {
    // pre'_j on lane j (lanes 4..7 zero), and the same on lanes 4..7
    sfpi::vFloat pv = 0.0f;
#pragma GCC unroll 4
    for (int j = 0; j < 4; j++) {
        sfpi::vFloat p = sfpi::dst_reg[U_COEF + 2 * j + G];
        sfpi::vFloat e = sfpi::dst_reg[U_LANE + j];
        pv = p * e + pv;
    }
    sfpi::vFloat ph = sfpi::subvec_shflror1(pv);
    ph = sfpi::subvec_shflror1(ph);
    ph = sfpi::subvec_shflror1(ph);
    ph = sfpi::subvec_shflror1(ph);
    // pre'^T Gram pre'
    sfpi::vFloat q = 0.0f;
    {
        sfpi::vFloat ga = sfpi::dst_reg[U_SUM + 16 * G + 1];
        sfpi::vFloat r = hsum8(ga * pv);
        sfpi::vFloat p = sfpi::dst_reg[U_COEF + 2 * 0 + G];
        q = r * p;
        r = hsum8(ga * ph);
        p = sfpi::dst_reg[U_COEF + 2 * 1 + G];
        q = r * p + q;
    }
    {
        sfpi::vFloat gb = sfpi::dst_reg[U_SUM + 16 * G + 2];
        sfpi::vFloat r = hsum8(gb * pv);
        sfpi::vFloat p = sfpi::dst_reg[U_COEF + 2 * 2 + G];
        q = r * p + q;
        r = hsum8(gb * ph);
        p = sfpi::dst_reg[U_COEF + 2 * 3 + G];
        q = r * p + q;
    }
    // c = sum_j pre'_j post_j; y'y = q + 2 c sum_j pre'_j (X_j . F) + c^2 (F . F)
    sfpi::vFloat c = sfpi::dst_reg[U_SUM + 16 * G + 4];
    c = hsum8(c * pv);
    {
        sfpi::vFloat xf = sfpi::dst_reg[U_SUM + 16 * G + 3];
        sfpi::vFloat t = hsum8(xf * pv);
        t = t + t;
        q = t * c + q;
        sfpi::vFloat ff = sfpi::dst_reg[U_SUM + 16 * G + 5];
        ff = ff * c;
        q = ff * c + q;
    }
    sfpi::dst_reg[U_CS + G] = c;
    sfpi::vFloat inv_c = sfpi::dst_reg[U_INV_C];
    sfpi::vFloat eps = sfpi::dst_reg[U_NORM_EPS];
    q = q * inv_c + eps;
    sfpi::vFloat s = ckernel::sfpu::_calculate_sqrt_body_<false, true, false>(q);
    sfpi::dst_reg[U_S + G] = s;
    c = sfpi::dst_reg[U_CS + G];
    sfpi::dst_reg[U_CS + G] = c * s;
#pragma GCC unroll 4
    for (int j = 0; j < 4; j++) {
        sfpi::vFloat p = sfpi::dst_reg[U_COEF + 2 * j + G];
        sfpi::dst_reg[U_PS + 2 * j + G] = p * s;
    }
}

#ifdef HY4_IHC_LOOPS
// The fused pre-mix and norm of one batch for token rows 4 G ..: x (slot 4, face k) = (sum_j (pre'_j s) * stream j
// of slot k + (c s) * F (slot 4, face k)) * gamma (slot 5, the rows page of the norm's weight). Every result is
// its own position's: the DEST base walks the 4 cells of a face (the 4 slots unrolled in the body), which gives
// the unrolled sweep's values in a quarter of its text.
template <int G>
inline void xn_rows() {
    sfpi::vFloat c0 = sfpi::dst_reg[U_PS + 2 * 0 + G];
    sfpi::vFloat c1 = sfpi::dst_reg[U_PS + 2 * 1 + G];
    sfpi::vFloat c2 = sfpi::dst_reg[U_PS + 2 * 2 + G];
    sfpi::vFloat c3 = sfpi::dst_reg[U_PS + 2 * 3 + G];
    sfpi::vFloat cf = sfpi::dst_reg[U_CS + G];
    IHC_CELLS_BEGIN
        {
#pragma GCC unroll 4
            for (int k = 0; k < 4; k++) {
                constexpr int c = 2 * G;  // (+ 4 h + p: the base)
                sfpi::vFloat x = sfpi::dst_reg[SLOT * k + 0 * FACE + c];
                sfpi::vFloat y = x * c0;
                x = sfpi::dst_reg[SLOT * k + 1 * FACE + c];
                y = x * c1 + y;
                x = sfpi::dst_reg[SLOT * k + 2 * FACE + c];
                y = x * c2 + y;
                x = sfpi::dst_reg[SLOT * k + 3 * FACE + c];
                y = x * c3 + y;
                x = sfpi::dst_reg[U_ROWS + FACE * k + c];
                y = x * cf + y;
                x = sfpi::dst_reg[U_SCR + FACE * k + c];
                sfpi::dst_reg[U_ROWS + FACE * k + c] = y * x;
            }
        }
    IHC_CELLS_END
}

// The post-mix of one batch for token rows 4 G .. with the saved coefficients (after the hand-over of x); the
// same walk.
template <int G>
inline void post_saved() {
    sfpi::vFloat p0 = sfpi::dst_reg[U_SAVE + 2 * 0 + G];
    sfpi::vFloat p1 = sfpi::dst_reg[U_SAVE + 2 * 1 + G];
    sfpi::vFloat p2 = sfpi::dst_reg[U_SAVE + 2 * 2 + G];
    sfpi::vFloat p3 = sfpi::dst_reg[U_SAVE + 2 * 3 + G];
    IHC_CELLS_BEGIN
        {
#pragma GCC unroll 4
            for (int k = 0; k < 4; k++) {
                constexpr int c = 2 * G;
                sfpi::vFloat f = sfpi::dst_reg[U_ROWS + FACE * k + c];
                sfpi::vFloat x = sfpi::dst_reg[SLOT * k + 0 * FACE + c];
                x = f * p0 + x;
                sfpi::dst_reg[SLOT * k + 0 * FACE + c] = x;
                x = sfpi::dst_reg[SLOT * k + 1 * FACE + c];
                x = f * p1 + x;
                sfpi::dst_reg[SLOT * k + 1 * FACE + c] = x;
                x = sfpi::dst_reg[SLOT * k + 2 * FACE + c];
                x = f * p2 + x;
                sfpi::dst_reg[SLOT * k + 2 * FACE + c] = x;
                x = sfpi::dst_reg[SLOT * k + 3 * FACE + c];
                x = f * p3 + x;
                sfpi::dst_reg[SLOT * k + 3 * FACE + c] = x;
            }
        }
    IHC_CELLS_END
}

#else
// The fused pre-mix and norm of one batch for token rows 4 G ..: x (slot 4, face k) = (sum_j (pre'_j s) * stream j
// of slot k + (c s) * F (slot 4, face k)) * gamma (slot 5, the rows page of the norm's weight).
template <int G>
inline void xn_rows() {
    sfpi::vFloat c0 = sfpi::dst_reg[U_PS + 2 * 0 + G];
    sfpi::vFloat c1 = sfpi::dst_reg[U_PS + 2 * 1 + G];
    sfpi::vFloat c2 = sfpi::dst_reg[U_PS + 2 * 2 + G];
    sfpi::vFloat c3 = sfpi::dst_reg[U_PS + 2 * 3 + G];
    sfpi::vFloat cf = sfpi::dst_reg[U_CS + G];
#pragma GCC unroll 4
    for (int k = 0; k < 4; k++) {
#pragma GCC unroll 4
        for (int hp = 0; hp < 4; hp++) {
            const int c = cell(G, hp >> 1, hp & 1);
            sfpi::vFloat x = sfpi::dst_reg[SLOT * k + 0 * FACE + c];
            sfpi::vFloat y = x * c0;
            x = sfpi::dst_reg[SLOT * k + 1 * FACE + c];
            y = x * c1 + y;
            x = sfpi::dst_reg[SLOT * k + 2 * FACE + c];
            y = x * c2 + y;
            x = sfpi::dst_reg[SLOT * k + 3 * FACE + c];
            y = x * c3 + y;
            x = sfpi::dst_reg[U_ROWS + FACE * k + c];
            y = x * cf + y;
            x = sfpi::dst_reg[U_SCR + FACE * k + c];
            sfpi::dst_reg[U_ROWS + FACE * k + c] = y * x;
        }
    }
}

// The post-mix of one batch for token rows 4 G .. with the saved coefficients (after the hand-over of x).
template <int G>
inline void post_saved() {
    sfpi::vFloat p0 = sfpi::dst_reg[U_SAVE + 2 * 0 + G];
    sfpi::vFloat p1 = sfpi::dst_reg[U_SAVE + 2 * 1 + G];
    sfpi::vFloat p2 = sfpi::dst_reg[U_SAVE + 2 * 2 + G];
    sfpi::vFloat p3 = sfpi::dst_reg[U_SAVE + 2 * 3 + G];
#pragma GCC unroll 4
    for (int k = 0; k < 4; k++) {
#pragma GCC unroll 4
        for (int hp = 0; hp < 4; hp++) {
            const int c = cell(G, hp >> 1, hp & 1);
            sfpi::vFloat f = sfpi::dst_reg[U_ROWS + FACE * k + c];
            sfpi::vFloat x = sfpi::dst_reg[SLOT * k + 0 * FACE + c];
            x = f * p0 + x;
            sfpi::dst_reg[SLOT * k + 0 * FACE + c] = x;
            x = sfpi::dst_reg[SLOT * k + 1 * FACE + c];
            x = f * p1 + x;
            sfpi::dst_reg[SLOT * k + 1 * FACE + c] = x;
            x = sfpi::dst_reg[SLOT * k + 2 * FACE + c];
            x = f * p2 + x;
            sfpi::dst_reg[SLOT * k + 2 * FACE + c] = x;
            x = sfpi::dst_reg[SLOT * k + 3 * FACE + c];
            x = f * p3 + x;
            sfpi::dst_reg[SLOT * k + 3 * FACE + c] = x;
        }
    }
}

#endif

// ---- the tail (`terms`): what the NEXT site's split form reads

// The tail's running sums start at zero: A (the constant slot's free half), the Gram (scratch faces 2, 3 and the
// coefficient slot's second half), and the partials page's face (scratch face 1).
inline void zero_terms() {
    sfpi::vFloat z = 0.0f;
#pragma GCC unroll 1
    for (int u = 0; u < 2 * FACE; u++) {
        sfpi::dst_reg[U_PACC2] = z;
        sfpi::dst_reg[U_GRAM0] = z;
        sfpi::dst_reg[U_GRAM1] = z;
        sfpi::dst_reg++;
    }
#pragma GCC unroll 8
    for (int u = 0; u < FACE; u++) {
        sfpi::dst_reg[U_PART + u - 2 * FACE] = z;
    }
}

// The site's own partial in a program with a tail (whose own projection runs proj_terms too): as
// partial_cells_sfpu, from the tail's cells (the same sums in the same order).
inline void partial_cells_terms() {
    sfpi::vFloat s = sfpi::dst_reg[U_ACCS + 0];
    sfpi::dst_reg[U_PART + 1] = s;
    s = sfpi::dst_reg[U_ACCS + 1];
    sfpi::dst_reg[U_PART + 3] = s;
}

// Outputs 2 OP and 2 OP + 1 of one streams page against its four fn pages, as proj_page, with the sums in the
// tail's cells.
template <int OP>
inline void proj_terms() {
    constexpr int o0 = 2 * OP;
    constexpr int o1 = 2 * OP + 1;
    sfpi::vFloat a00 = sfpi::dst_reg[U_PACC2 + o0];
    sfpi::vFloat a01 = sfpi::dst_reg[U_PACC2 + 8 + o0];
    sfpi::vFloat a10 = sfpi::dst_reg[U_PACC2 + o1];
    sfpi::vFloat a11 = sfpi::dst_reg[U_PACC2 + 8 + o1];
#pragma GCC unroll 4
    for (int j = 0; j < 4; j++) {
#pragma GCC unroll 4
        for (int hp = 0; hp < 4; hp++) {
            sfpi::vFloat xa = sfpi::dst_reg[U_ROWS + j * FACE + cell(0, hp >> 1, hp & 1)];
            sfpi::vFloat xb = sfpi::dst_reg[U_ROWS + j * FACE + cell(1, hp >> 1, hp & 1)];
            sfpi::vFloat w = sfpi::dst_reg[j * SLOT + FACE * hp + o0];
            a00 = xa * w + a00;
            a01 = xb * w + a01;
            w = sfpi::dst_reg[j * SLOT + FACE * hp + o1];
            a10 = xa * w + a10;
            a11 = xb * w + a11;
        }
    }
    sfpi::dst_reg[U_PACC2 + o0] = a00;
    sfpi::dst_reg[U_PACC2 + 8 + o0] = a01;
    sfpi::dst_reg[U_PACC2 + o1] = a10;
    sfpi::dst_reg[U_PACC2 + 8 + o1] = a11;
}

// Lane sums of X_i . X_j over one batch (the 4 streams pages in slots 0..3) for token rows 4 G .., into the Gram's
// cells (i, j) and (j, i); three pairs a sweep: S = 0: (0,0) (0,1) (0,2); 1: (0,3) (1,1) (1,2); 2: (1,3) (2,2)
// (2,3); 3: (3,3). The DEST base walks the batch's cells: one loop body.
template <int G, int S>
inline void gram_rows() {
    constexpr int U = G == 0 ? U_GRAM0 : U_GRAM1;
    constexpr int PI[4][3] = {{0, 0, 0}, {0, 1, 1}, {1, 2, 2}, {3, 3, 3}};
    constexpr int PJ[4][3] = {{0, 1, 2}, {3, 1, 2}, {3, 2, 3}, {3, 3, 3}};
    constexpr int N = S == 3 ? 1 : 3;
    sfpi::vFloat a0 = sfpi::dst_reg[U + 4 * PI[S][0] + PJ[S][0]];
    sfpi::vFloat a1 = sfpi::dst_reg[U + 4 * PI[S][1] + PJ[S][1]];
    sfpi::vFloat a2 = sfpi::dst_reg[U + 4 * PI[S][2] + PJ[S][2]];
#pragma GCC unroll 1
    for (int k = 0; k < 4; k++) {
#pragma GCC unroll 1
        for (int h = 0; h < 2; h++) {
#pragma GCC unroll 2
            for (int p = 0; p < 2; p++) {
                if constexpr (S == 0) {
                    sfpi::vFloat x0 = sfpi::dst_reg[0 * FACE + 2 * G];
                    sfpi::vFloat x = sfpi::dst_reg[1 * FACE + 2 * G];
                    a0 = x0 * x0 + a0;
                    a1 = x0 * x + a1;
                    x = sfpi::dst_reg[2 * FACE + 2 * G];
                    a2 = x0 * x + a2;
                } else if constexpr (S == 1) {
                    sfpi::vFloat x0 = sfpi::dst_reg[0 * FACE + 2 * G];
                    sfpi::vFloat x = sfpi::dst_reg[3 * FACE + 2 * G];
                    a0 = x0 * x + a0;
                    x0 = sfpi::dst_reg[1 * FACE + 2 * G];
                    a1 = x0 * x0 + a1;
                    x = sfpi::dst_reg[2 * FACE + 2 * G];
                    a2 = x0 * x + a2;
                } else if constexpr (S == 2) {
                    sfpi::vFloat x3 = sfpi::dst_reg[3 * FACE + 2 * G];
                    sfpi::vFloat x = sfpi::dst_reg[1 * FACE + 2 * G];
                    a0 = x * x3 + a0;
                    x = sfpi::dst_reg[2 * FACE + 2 * G];
                    a1 = x * x + a1;
                    a2 = x * x3 + a2;
                } else {
                    sfpi::vFloat x = sfpi::dst_reg[3 * FACE + 2 * G];
                    a0 = x * x + a0;
                }
                sfpi::dst_reg++;
            }
            sfpi::dst_reg++;
            sfpi::dst_reg++;
        }
#pragma GCC unroll 1
        for (int i = 0; i < SLOT - FACE; i++) {
            sfpi::dst_reg++;
        }
    }
    sfpi::dst_reg[U + 4 * PI[S][0] + PJ[S][0] - 4 * SLOT] = a0;
    sfpi::dst_reg[U + 4 * PJ[S][0] + PI[S][0] - 4 * SLOT] = a0;
    if constexpr (N == 3) {
        sfpi::dst_reg[U + 4 * PI[S][1] + PJ[S][1] - 4 * SLOT] = a1;
        sfpi::dst_reg[U + 4 * PJ[S][1] + PI[S][1] - 4 * SLOT] = a1;
        sfpi::dst_reg[U + 4 * PI[S][2] + PJ[S][2] - 4 * SLOT] = a2;
        sfpi::dst_reg[U + 4 * PJ[S][2] + PI[S][2] - 4 * SLOT] = a2;
    }
}

// G of one streams page for token rows 4 G ..: sum_j post_j * fn page j (slots 0..3), unit by unit; G = 0 into
// slot 4, G = 1 into slot 0 (run it last: it overwrites stream 0's fn page as it goes).
template <int G>
inline void g_page() {
    sfpi::vFloat p0 = sfpi::dst_reg[U_COEF + 2 * 4 + G];
    sfpi::vFloat p1 = sfpi::dst_reg[U_COEF + 2 * 5 + G];
    sfpi::vFloat p2 = sfpi::dst_reg[U_COEF + 2 * 6 + G];
    sfpi::vFloat p3 = sfpi::dst_reg[U_COEF + 2 * 7 + G];
#pragma GCC unroll 1
    for (int u = 0; u < SLOT; u++) {
        sfpi::vFloat w = sfpi::dst_reg[0];
        sfpi::vFloat acc = w * p0;
        w = sfpi::dst_reg[SLOT];
        acc = w * p1 + acc;
        w = sfpi::dst_reg[2 * SLOT];
        acc = w * p2 + acc;
        w = sfpi::dst_reg[3 * SLOT];
        acc = w * p3 + acc;
        sfpi::dst_reg[G == 0 ? U_ROWS : 0] = acc;
        sfpi::dst_reg++;
    }
}

// Probe (test_probe_lanes): what one SFPU register holds and what the lane rotation does. In: a page in slot 0.
// Out (slot 6): unit 0 = the register loaded from unit 0, 1 = that register rotated once, 2 = the register loaded
// from unit 1, 3 = hsum8 of the unit 0 register, 4 = unit 0 register * 3 + its own value (one multiply-add),
// 5 = unit 0 of slot 7 (the page unpacked there), 6 = rsqrt, 7 = sigmoid of the unit 0 register, 8..10 = the
// unit 0 register after an SFPU store to and load from slots 7, 5, 4.
inline void probe_cells() {
    sfpi::vFloat a = sfpi::dst_reg[0];
    sfpi::dst_reg[U_COEF + 0] = a;
    sfpi::vFloat r = sfpi::subvec_shflror1(a);
    sfpi::dst_reg[U_COEF + 1] = r;
    sfpi::vFloat b = sfpi::dst_reg[1];
    sfpi::dst_reg[U_COEF + 2] = b;
    sfpi::dst_reg[U_COEF + 3] = hsum8(a);
    sfpi::vFloat three = 3.0f;
    sfpi::dst_reg[U_COEF + 4] = a * three + a;
    sfpi::vFloat c = sfpi::dst_reg[U_CONST];
    sfpi::dst_reg[U_COEF + 5] = c;
    // units 8..10: the unit 0 register stored to slots 7, 5 and 4 by the SFPU and read back (SFPU access to the
    // upper slots, apart from whether the unpacker reaches them)
    sfpi::dst_reg[U_CONST + 2 * FACE] = a;
    sfpi::dst_reg[U_SCR] = a;
    sfpi::dst_reg[U_ROWS] = a;
    sfpi::vFloat b7 = sfpi::dst_reg[U_CONST + 2 * FACE];
    sfpi::dst_reg[U_COEF + 8] = b7;
    sfpi::vFloat b5 = sfpi::dst_reg[U_SCR];
    sfpi::dst_reg[U_COEF + 9] = b5;
    sfpi::vFloat b4 = sfpi::dst_reg[U_ROWS];
    sfpi::dst_reg[U_COEF + 10] = b4;
}

// Second DEST section of the probe: slots 6 and 7 as the first section left them (nothing clears DEST in between).
inline void probe_persist() {
    sfpi::vFloat a = sfpi::dst_reg[U_COEF + 0];
    sfpi::dst_reg[U_STAT + 0] = a;
    sfpi::vFloat c = sfpi::dst_reg[U_CONST + 1];
    sfpi::dst_reg[U_STAT + 1] = c;
}

inline void probe_rsqrt() {
    sfpi::dst_reg[U_COEF + 6] = ckernel::sfpu::_calculate_sqrt_body_<false, true, false>(sfpi::dst_reg[0]);
}

inline void probe_sigmoid() { sfpi::dst_reg[U_COEF + 7] = ckernel::sfpu::_sfpu_sigmoid_<true>(sfpi::dst_reg[0]); }

}  // namespace ihc

#endif  // TRISC_MATH

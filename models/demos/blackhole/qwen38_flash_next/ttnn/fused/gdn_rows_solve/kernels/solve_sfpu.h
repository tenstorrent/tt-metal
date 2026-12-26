// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gdn_rows_solve's vector math on dest (fp32).  A vector register holds four tile rows x eight columns of one parity,
// so the four verify rows of a short tile are the four sub-vectors of one register: a transpose puts row r of four
// registers into sub-vector 0 of register r (and back), and a row's own scalar is then a scalar of the whole register.

#pragma once

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {

using sfpi::dst_reg;
using sfpi::vFloat;

// dest offsets (vector registers): DT per tile; within one, G in {0, 1, 8, 9} = (face, column parity), + 2 per four
// rows
constexpr int SOLVE_DT = 32;

template <typename F>
sfpi_inline void solve_groups(F&& f) {
    f.template operator()<0>();
    f.template operator()<1>();
    f.template operator()<8>();
    f.template operator()<9>();
}

// Rows 0..3 at SRC (and at SRC2) -> row r in sub-vector 0 at DST + 2 r (DST2 + 2 r).
template <int SRC, int DST, int SRC2, int DST2>
__attribute__((noinline)) void solve_spread() {
    solve_groups([]<int G>() __attribute__((always_inline)) {
        vFloat a = dst_reg[SRC + G], b = 0.0f, c = 0.0f, d = 0.0f;
        vFloat e = dst_reg[SRC2 + G], f = 0.0f, g = 0.0f, h = 0.0f;
        sfpi::subvec_transp(a, b, c, d, e, f, g, h);
        dst_reg[DST + G] = a;
        dst_reg[DST + G + 2] = b;
        dst_reg[DST + G + 4] = c;
        dst_reg[DST + G + 6] = d;
        dst_reg[DST2 + G] = e;
        dst_reg[DST2 + G + 2] = f;
        dst_reg[DST2 + G + 4] = g;
        dst_reg[DST2 + G + 6] = h;
    });
}

// The dest layout of the solve: tile 0 = k S (rows 0..3) and q S (rows 4..7), tile 1 = v; spread into tiles 2 and 3.
constexpr int SOLVE_P = 2 * SOLVE_DT, SOLVE_Q = SOLVE_P + 16, SOLVE_V = 3 * SOLVE_DT, SOLVE_D = SOLVE_V + 16;

// acc = scale x [AT + 2 R] + sum_{i < N} coefs[i] x [V + 2 i], in place
template <int AT, int R, int N>
__attribute__((noinline)) void solve_accumulate(float scale, const volatile float* coefs) {
    const vFloat s = scale;
    if constexpr (N == 0) {
        solve_groups([&]<int G>()
                         __attribute__((always_inline)) { dst_reg[AT + G + 2 * R] = dst_reg[AT + G + 2 * R] * s; });
    } else if constexpr (N <= 2) {
        const vFloat c0 = coefs[0], c1 = coefs[N - 1];
        solve_groups([&]<int G>() __attribute__((always_inline)) {
            vFloat acc = dst_reg[AT + G + 2 * R] * s;
            acc = acc + dst_reg[SOLVE_V + G] * c0;
            if constexpr (N == 2) {
                acc = acc + dst_reg[SOLVE_V + G + 2] * c1;
            }
            dst_reg[AT + G + 2 * R] = acc;
        });
    } else {
        const vFloat c0 = coefs[0], c1 = coefs[1], c2 = coefs[2], c3 = coefs[N - 1];
        solve_groups([&]<int G>() __attribute__((always_inline)) {
            vFloat acc = dst_reg[AT + G + 2 * R] * s;
            acc = acc + dst_reg[SOLVE_V + G] * c0;
            acc = acc + dst_reg[SOLVE_V + G + 2] * c1;
            acc = acc + dst_reg[SOLVE_V + G + 4] * c2;
            if constexpr (N == 4) {
                acc = acc + dst_reg[SOLVE_V + G + 6] * c3;
            }
            dst_reg[AT + G + 2 * R] = acc;
        });
    }
}

// Row R's delta for raw k rows: ((v - n (k S')) beta) n, over v, and a copy that the later decays do not touch.
template <int R>
__attribute__((noinline)) void solve_delta(float norm, float beta) {
    const vFloat n = norm, scale = n * vFloat(beta);
    solve_groups([&]<int G>() __attribute__((always_inline)) {
        vFloat x = dst_reg[SOLVE_V + G + 2 * R] - n * dst_reg[SOLVE_P + G + 2 * R];
        x = x * scale;
        dst_reg[SOLVE_V + G + 2 * R] = x;
        dst_reg[SOLVE_D + G + 2 * R] = x;
    });
}

template <int AT, int N>
__attribute__((noinline)) void solve_scale(float scale) {
    const vFloat s = scale;
    solve_groups([&]<int G>() __attribute__((always_inline)) {
        dst_reg[AT + G] = dst_reg[AT + G] * s;
        if constexpr (N > 1) {
            dst_reg[AT + G + 2] = dst_reg[AT + G + 2] * s;
        }
        if constexpr (N > 2) {
            dst_reg[AT + G + 4] = dst_reg[AT + G + 4] * s;
        }
    });
}

// Elements of the gates (short tiles: row r at 16 r) and of the Gram tiles (row r of face 0 at 16 r).
struct SolveScalars {
    const volatile float *beta, *decay, *total;  // the head's column: + 16 r
    const volatile float *gram, *norm;
};

template <int R>
sfpi_inline void solve_row(const SolveScalars& s) {
    // with the earlier deltas decayed to this row: k_r S'_r = D_r (k_r S_0) + sum_{i < r} (k_r . k_i) delta_i
    solve_accumulate<SOLVE_P, R, R>(s.total[16 * R], s.gram + 16 * R);
    solve_delta<R>(s.norm[16 * R + R], s.beta[16 * R]);
    // o_r = q_r S_r (x its norm and 128^-1/2)
    solve_accumulate<SOLVE_Q, R, R + 1>(s.total[16 * R], s.gram + 16 * (4 + R));
    solve_scale<SOLVE_Q + 2 * R, 1>(s.norm[16 * (4 + R) + 4 + R]);
    if constexpr (R < 3) {
        solve_scale<SOLVE_V, R + 1>(s.decay[16 * (R + 1)]);
    }
}

// Dest in: tile 0 = X S, tile 1 = v; out (rows 0..3): tile 0 = o, tile 1 = o^2, tile 2 = the deltas.
inline void solve_rows(uint32_t gates, uint32_t gram, uint32_t head) {
    const volatile float* g = reinterpret_cast<const volatile float*>(gates) + head;
    const volatile float* x = reinterpret_cast<const volatile float*>(gram);
    const SolveScalars s{g, g + 128, g + 256, x, x + 1024};
    solve_spread<0, SOLVE_P, 2, SOLVE_Q>();
    solve_spread<SOLVE_DT, SOLVE_V, SOLVE_DT, SOLVE_V>();
    solve_row<0>(s);
    solve_row<1>(s);
    solve_row<2>(s);
    solve_row<3>(s);
    solve_groups([]<int G>() __attribute__((always_inline)) {
        vFloat a = dst_reg[SOLVE_Q + G], b = dst_reg[SOLVE_Q + G + 2], c = dst_reg[SOLVE_Q + G + 4],
               d = dst_reg[SOLVE_Q + G + 6];
        vFloat e = dst_reg[SOLVE_D + G], f = dst_reg[SOLVE_D + G + 2], g = dst_reg[SOLVE_D + G + 4],
               h = dst_reg[SOLVE_D + G + 6];
        sfpi::subvec_transp(a, b, c, d, e, f, g, h);
        dst_reg[G] = a;
        dst_reg[SOLVE_DT + G] = a * a;
        dst_reg[2 * SOLVE_DT + G] = e;
    });
}

// Tile 2 = the products of tile 1's rows 0 .. r (face 0 only: the heads' columns).
inline void solve_totals() {
    const auto group = []<int G>() __attribute__((always_inline)) {
        vFloat a = dst_reg[SOLVE_DT + G], b = 0.0f, c = 0.0f, d = 0.0f, e = 0.0f, f = 0.0f, g = 0.0f, h = 0.0f;
        sfpi::subvec_transp(a, b, c, d, e, f, g, h);
        b = b * a;
        c = c * b;
        d = d * c;
        sfpi::subvec_transp(a, b, c, d, e, f, g, h);
        dst_reg[2 * SOLVE_DT + G] = a;
    };
    group.template operator()<0>();
    group.template operator()<1>();
}

// Tile 1 = tile 0 + eps, rows 0..7 of face 0.
inline void solve_gram_eps(uint32_t eps) {
    const vFloat e = Converter::as_float(eps);
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        dst_reg[SOLVE_DT] = dst_reg[0] + e;
        sfpi::dst_reg++;
    }
}

// Rows 4..7 of face 0 of the tile x scale.
inline void solve_scale_q(uint32_t scale) {
    const vFloat s = Converter::as_float(scale);
    dst_reg[2] = dst_reg[2] * s;
    dst_reg[3] = dst_reg[3] * s;
}

// Rows 4..7 of a tile = 0 (a short tile's FPU result leaves the rows past it undefined).
inline void solve_clear_rest() {
    solve_groups([]<int G>() __attribute__((always_inline)) { dst_reg[G + 2] = 0.0f; });
}

// Tile = (tile x mean + eps)^-1/2's argument, rows 0..3 of the even columns of face 0.
inline void solve_mean_eps(uint32_t mean, uint32_t eps) {
    const vFloat m = Converter::as_float(mean), e = Converter::as_float(eps);
    dst_reg[0] = dst_reg[0] * m + e;
}

}  // namespace ckernel::sfpu
#endif

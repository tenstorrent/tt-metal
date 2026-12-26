// SFPU math of the verify pass (u_math.hpp for 8 rows). dst_reg[p]: 4 rows x 8 columns, rows 4 (p % 8 / 2).. of face p / 8 % 4 of tile p / 32,
// even or odd columns. A row tile (s.hpp) lies in one face: plane 4 f + 2 g + parity holds rows ("users") 4 g.. of its columns 16 f...
// A transposition of four registers turns "one register, four users" into "four registers, one user each" and back.
#pragma once
#include "bnd_compute.hpp"
#include "s.hpp"
#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <int... p>
sfpi_inline void u_zero(int at, std::integer_sequence<int, p...>) { ((dst_reg[at + p] = 0.0f), ...); }
sfpi_inline vFloat u_round(vFloat x) { return as<vFloat>(as<vInt>(x) + 0x1000); }  // see bnd.hpp: the matmul unpackers truncate

// tiles 0..n-1 hold four row tiles each: add them, in order, to the first face of tile 7
inline void u_acc_zero() { u_zero(224, std::make_integer_sequence<int, 8>{}); }
template <int p, int... t>
sfpi_inline void u_acc_plane(std::integer_sequence<int, t...>) {
    vFloat s = dst_reg[224 + p];
    ((s = s + dst_reg[32 * t + p], s = s + dst_reg[32 * t + 8 + p], s = s + dst_reg[32 * t + 16 + p], s = s + dst_reg[32 * t + 24 + p]), ...);
    dst_reg[224 + p] = s;
}
template <int n, int... p>
sfpi_inline void u_acc_(std::integer_sequence<int, p...>) { (u_acc_plane<p>(std::make_integer_sequence<int, n>{}), ...); }
template <int n>
inline void u_acc() { u_acc_<n>(std::make_integer_sequence<int, 8>{}); }

// the four chips' parts, a 16x32 tile each (two hidden tiles) -> tile 0
template <int... p>
sfpi_inline void u_sum4_(std::integer_sequence<int, p...>) {
    ((dst_reg[p] = ((vFloat(dst_reg[p]) + vFloat(dst_reg[32 + p])) + vFloat(dst_reg[64 + p])) + vFloat(dst_reg[96 + p])), ...);
}
inline void u_sum4() { u_sum4_(std::make_integer_sequence<int, 16>{}); }

// routing scores: tile 7 logits, tile 0 = N (rows 8-11 the biases) -> tile 7 sigmoid + bias
template <int p>
sfpi_inline void u_score() {
    vFloat a = sigmoid32(vFloat(dst_reg[224 + p]));
    dst_reg[224 + p] = a + dst_reg[p / 4 * 8 + 4 + p % 2];
}
template <int... p>
sfpi_inline void u_scores_(std::integer_sequence<int, p...>) { (u_score<p>(), ...); }
inline void u_scores() { u_scores_(std::make_integer_sequence<int, 8>{}); }

// ---- boundary, step a. Row tiles 0-3 = the chips' output, 4 = N (N32) -> 0 = a (o times the output norm's weight), and in tile 5
// for each user a row a and a row o, rounded, rows 2 and 3 zero: the matmul operand
template <int f, int g>
sfpi_inline void u_a_part() {
    constexpr int p = 4 * f + 2 * g, w = 160 + (2 * g + f) * 8;
    vFloat a = dst_reg[p], e = dst_reg[p + 1];
    a = a + dst_reg[32 + p]; e = e + dst_reg[33 + p];
    a = a + dst_reg[64 + p]; e = e + dst_reg[65 + p];
    a = a + dst_reg[96 + p]; e = e + dst_reg[97 + p];
    dst_reg[32 + p] = u_round(a); dst_reg[33 + p] = u_round(e);
    a = a * dst_reg[128 + 8 * f]; e = e * dst_reg[129 + 8 * f];
    dst_reg[p] = a; dst_reg[p + 1] = e;
    dst_reg[64 + p] = u_round(a); dst_reg[65 + p] = u_round(e);
    {
        vFloat r0 = dst_reg[64 + p], r1 = dst_reg[32 + p], r2 = 0.0f, r3 = 0.0f, r4 = dst_reg[65 + p], r5 = dst_reg[33 + p], r6 = 0.0f, r7 = 0.0f;
        subvec_transp(r0, r1, r2, r3, r4, r5, r6, r7);
        dst_reg[w] = r0; dst_reg[w + 2] = r1; dst_reg[w + 4] = r2; dst_reg[w + 6] = r3;
        dst_reg[w + 1] = r4; dst_reg[w + 3] = r5; dst_reg[w + 5] = r6; dst_reg[w + 7] = r7;
    }
}
inline void u_a() {
    u_a_part<0, 0>(); u_a_part<0, 1>();
    u_a_part<1, 0>(); u_a_part<1, 1>();
}

// products of 8 users: tiles 0 V.V^T, 1 V.W^T, 2 W.W^T, 3 V.F^T, 4 W.F^T (V: rows 4 u + stream i, W: rows 4 u: a, + 1: o; F: 4 c + i)
// -> tiles 5, 6: a face per user. rows 0-3 s_i.s_j at columns 4 (u % 4) + j; rows 4-7 s_i.a at column 4 (u % 4); rows 8-11 and
// 12-15 (columns 0-15 and 16-31 of F): row 0 s_i.F_(4c+i) at column 4c + i, row 1 a.F; rows 10, 11 also a.a and o.o at columns 4 (u % 4), + 1
template <int par>
sfpi_inline void u_own_stream(vFloat& a) {  // keep column 4c + i in row i only
    v_if((((vConstTileId & 14) + par) & 3) != (vConstTileId >> 4)) { a = 0.0f; }
    v_endif;
}
template <int out, int vf, int wf, int ww>
sfpi_inline void u_merge() {
    {
        vFloat a = dst_reg[vf];
        u_own_stream<0>(a);
        dst_reg[out] = a;
        a = dst_reg[vf + 1];
        u_own_stream<1>(a);
        dst_reg[out + 1] = a;
    }
    {
        vFloat r0 = dst_reg[out], r1 = dst_reg[wf], r2 = 0.0f, r3 = 0.0f, r4 = dst_reg[out + 1], r5 = dst_reg[wf + 1], r6 = 0.0f, r7 = 0.0f;
        if constexpr (ww >= 0) { r2 = dst_reg[ww]; r3 = dst_reg[ww]; r6 = dst_reg[ww + 1]; r7 = dst_reg[ww + 1]; }
        subvec_transp(r0, r1, r2, r3, r4, r5, r6, r7);
        r0 = r0 + r2; r0 = r0 + r3;  // rows 1-3 of these are zero
        r4 = r4 + r6; r4 = r4 + r7;
        dst_reg[out] = r0; dst_reg[out + 1] = r4;
        dst_reg[224] = r1; dst_reg[225] = r5;
    }
    vFloat a = dst_reg[out], b = dst_reg[224];
    v_if((vConstTileId >> 4) == 0) { a = a + b; }
    v_elseif((vConstTileId >> 4) == 3) { a = b; }
    v_endif;
    dst_reg[out] = a;
    a = dst_reg[out + 1]; b = dst_reg[225];
    v_if((vConstTileId >> 4) == 0) { a = a + b; }
    v_elseif((vConstTileId >> 4) == 3) { a = b; }
    v_endif;
    dst_reg[out + 1] = a;
}
template <int us>
sfpi_inline void u_user_stats() {
    constexpr int q = 2 * (us % 4), d = us / 4 * 24 + q, f = us / 4 * 16 + q, out = 160 + 8 * us;
    dst_reg[out] = vFloat(dst_reg[d]); dst_reg[out + 1] = vFloat(dst_reg[d + 1]);
    dst_reg[out + 2] = vFloat(dst_reg[32 + d]); dst_reg[out + 3] = vFloat(dst_reg[33 + d]);
    u_merge<out + 4, 96 + f, 128 + f, 64 + d>();
    u_merge<out + 6, 96 + f + 8, 128 + f + 8, -1>();
}
template <int... us>
sfpi_inline void u_stats_(std::integer_sequence<int, us...>) { (u_user_stats<us>(), ...); }
inline void u_stats() { u_stats_(std::make_integer_sequence<int, 8>{}); }

// ---- step b. Tiles 0 = V, 2 = K, row tile 4 = a, 5 = N (N32) -> 0 = V + u a, 2 = the same rounded, row tile 6 = the next input. Tile 7: scratch.
template <int par, int f, int g, int j>
sfpi_inline void u_b_one() {
    constexpr int us = 4 * (g % 2) + j, v = 32 * (g / 2) + (2 * (g % 2) + f) * 8 + 2 * j + par, k = 64 + 32 * (g / 2) + us / 2 * 8 + us % 2 * 4 + par;
    vFloat a = vFloat(dst_reg[224 + 2 * j + par]) * dst_reg[k] + dst_reg[v];
    dst_reg[v] = a;
    dst_reg[232 + 2 * j + par] = a * dst_reg[k + 2];
}
template <int par, int f, int g>
sfpi_inline void u_b_part() { u_b_one<par, f, g, 0>(); u_b_one<par, f, g, 1>(); u_b_one<par, f, g, 2>(); u_b_one<par, f, g, 3>(); }
template <int f, int g>
sfpi_inline void u_b_group() {
    constexpr int p = 4 * f + 2 * g;
    {
        vFloat r0 = dst_reg[128 + p], r4 = dst_reg[129 + p], r1 = r0, r2 = r0, r3 = r0, r5 = r4, r6 = r4, r7 = r4;
        subvec_transp(r0, r1, r2, r3, r4, r5, r6, r7);
        dst_reg[224] = r0; dst_reg[226] = r1; dst_reg[228] = r2; dst_reg[230] = r3;
        dst_reg[225] = r4; dst_reg[227] = r5; dst_reg[229] = r6; dst_reg[231] = r7;
    }
    u_b_part<0, f, g>();
    u_b_part<1, f, g>();
    vFloat r0 = dst_reg[232], r1 = dst_reg[234], r2 = dst_reg[236], r3 = dst_reg[238], r4 = dst_reg[233], r5 = dst_reg[235], r6 = dst_reg[237], r7 = dst_reg[239];
    subvec_transp(r0, r1, r2, r3, r4, r5, r6, r7);
    r0 = (r0 + r1) + (r2 + r3);
    r4 = (r4 + r5) + (r6 + r7);
    dst_reg[192 + p] = r0 * dst_reg[160 + 8 * f + 2];
    dst_reg[193 + p] = r4 * dst_reg[161 + 8 * f + 2];
}
template <int... p>
sfpi_inline void u_round_v_(std::integer_sequence<int, p...>) { ((dst_reg[64 + p] = u_round(dst_reg[p])), ...); }
inline void u_round_v() { u_round_v_(std::make_integer_sequence<int, 32>{}); }
inline void u_b() {
    u_b_group<0, 0>(); u_b_group<0, 1>();
    u_b_group<1, 0>(); u_b_group<1, 1>();
    u_round_v();
}
// row tile 4 -> tile 0: each user's row in its four rows (V of START), a rounded copy in 2
template <int from, int to, int f, int g>
sfpi_inline void u_spread() {
    constexpr int p = from + 4 * f + 2 * g, v = to + (2 * g + f) * 8;
    vFloat r0 = dst_reg[p], r4 = dst_reg[p + 1], r1 = r0, r2 = r0, r3 = r0, r5 = r4, r6 = r4, r7 = r4;
    subvec_transp(r0, r1, r2, r3, r4, r5, r6, r7);
    dst_reg[v] = r0; dst_reg[v + 2] = r1; dst_reg[v + 4] = r2; dst_reg[v + 6] = r3;
    dst_reg[v + 1] = r4; dst_reg[v + 3] = r5; dst_reg[v + 5] = r6; dst_reg[v + 7] = r7;
}
template <int from, int to>
sfpi_inline void u_spread_all() {
    u_spread<from, to, 0, 0>(); u_spread<from, to, 0, 1>();
    u_spread<from, to, 1, 0>(); u_spread<from, to, 1, 1>();
}
inline void u_start() {
    u_spread_all<128, 0>();
    u_round_v();
    u_zero(128, std::make_integer_sequence<int, 32>{});  // no output before the first layer: a = 0, W = 0
}

// ---- engram layers. This chip's part of the projections (row tile 0) plus a quarter of the biases (tile 1, N32, group g) -> 0
template <int g, int... p>
sfpi_inline void u_bias_(std::integer_sequence<int, p...>) { ((dst_reg[p] = vFloat(dst_reg[p]) + dst_reg[32 + p / 4 * 8 + 2 * g + p % 2]), ...); }
template <int g>
inline void u_bias() { u_bias_<g>(std::make_integer_sequence<int, 8>{}); }
// row tiles 0-3 = the chips' parts of one projection -> their sum in row tile 0
template <int... p>
sfpi_inline void u_sum4h_(std::integer_sequence<int, p...>) {
    ((dst_reg[p] = ((vFloat(dst_reg[p]) + vFloat(dst_reg[32 + p])) + vFloat(dst_reg[64 + p])) + vFloat(dst_reg[96 + p])), ...);
}
inline void u_sum4h() { u_sum4h_(std::make_integer_sequence<int, 8>{}); }
// row tiles 0-3 = key projections of the four streams -> tile 4 in the layout of V (row = stream)
template <int f, int g>
sfpi_inline void u_keys_part() {
    constexpr int p = 4 * f + 2 * g, v = 128 + (2 * g + f) * 8;
    vFloat r0 = dst_reg[p], r1 = dst_reg[32 + p], r2 = dst_reg[64 + p], r3 = dst_reg[96 + p], r4 = dst_reg[p + 1], r5 = dst_reg[33 + p], r6 = dst_reg[65 + p], r7 = dst_reg[97 + p];
    subvec_transp(r0, r1, r2, r3, r4, r5, r6, r7);
    dst_reg[v] = r0; dst_reg[v + 2] = r1; dst_reg[v + 4] = r2; dst_reg[v + 6] = r3;
    dst_reg[v + 1] = r4; dst_reg[v + 3] = r5; dst_reg[v + 5] = r6; dst_reg[v + 7] = r7;
}
inline void u_keys() {
    u_keys_part<0, 0>(); u_keys_part<0, 1>();
    u_keys_part<1, 0>(); u_keys_part<1, 1>();
}
inline void u_spread_value() { u_spread_all<0, 32>(); }  // row tile 0 -> tile 1
// partial sums of users 8 h.., tiles 0 = V, 1 = keys, 2 = value, half tile 3 = constants (rows 0-3 nn); tile 7: a face per user,
// planes 0 key^2, 1 key nn s, 2 value^2, 3 s^2, a row per stream
template <int us, int c>
sfpi_inline void u_dots_one() {
    constexpr int f = c / 2, par = c % 2, p = (us / 4 * 2 + f) * 8 + us % 4 * 2 + par, o = 224 + us % 4 * 8, n = 96 + 8 * f + par;
    vFloat k = dst_reg[32 + p], s = dst_reg[p];
    dst_reg[o] = k * k + dst_reg[o];
    dst_reg[o + 3] = s * s + dst_reg[o + 3];
    k = k * dst_reg[n];
    dst_reg[o + 1] = k * s + dst_reg[o + 1];
    s = dst_reg[64 + p];
    dst_reg[o + 2] = s * s + dst_reg[o + 2];
}
template <int first, int us>
sfpi_inline void u_dots_user() { u_dots_one<first + us, 0>(); u_dots_one<first + us, 1>(); u_dots_one<first + us, 2>(); u_dots_one<first + us, 3>(); }
template <int first>
inline void u_dots() { u_dots_user<first, 0>(); u_dots_user<first, 1>(); u_dots_user<first, 2>(); u_dots_user<first, 3>(); }
inline void u_tile7_zero() { u_zero(224, std::make_integer_sequence<int, 32>{}); }
// tiles 0 = V, 1 = value (users 8 h..), 2 = K of these users (rows 0-3 gate c, 4-7 c), half tile 3 = constants (4-7 scale gamma, 8-11 gamma)
// s_i += (gate_i c gamma + c scale_i gamma) value; tile 1 = the same rounded
template <int us, int c>
sfpi_inline void u_eng_one() {
    constexpr int f = c / 2, par = c % 2, p = (us / 4 * 2 + f) * 8 + us % 4 * 2 + par, k = 64 + us / 2 * 8 + us % 2 * 4 + par, n = 96 + 8 * f + par;
    vFloat a = vFloat(dst_reg[k]) * dst_reg[n + 4];
    a = vFloat(dst_reg[k + 2]) * dst_reg[n + 2] + a;
    a = a * dst_reg[32 + p] + dst_reg[p];
    dst_reg[p] = a;
    dst_reg[32 + p] = u_round(a);
}
template <int... us>
sfpi_inline void u_eng_(std::integer_sequence<int, us...>) { ((u_eng_one<us, 0>(), u_eng_one<us, 1>(), u_eng_one<us, 2>(), u_eng_one<us, 3>()), ...); }
inline void u_eng_add() { u_eng_(std::make_integer_sequence<int, 8>{}); }
// user core: tile 7 = the summed face -> tiles 0 and 3 as eng_root wants them
inline void u_eng_place() {
    vFloat a = dst_reg[224]; dst_reg[0] = a;
    a = dst_reg[225]; dst_reg[1] = a;
    a = dst_reg[226]; dst_reg[96] = a;
    a = dst_reg[227]; dst_reg[97] = a;
}

// ---- user core: tiles 0-6 = faces of 7 x 4 owners, summed in order into the first face of tile 7
inline void u_face_zero() { u_zero(224, std::make_integer_sequence<int, 8>{}); }
template <int p, int... t>
sfpi_inline void u_face_plane(std::integer_sequence<int, t...>) {
    vFloat s = dst_reg[224 + p];
    ((s = s + dst_reg[8 * t + p]), ...);
    dst_reg[224 + p] = s;
}
template <int faces>
inline void u_face_acc() {
    using S = std::make_integer_sequence<int, faces>;
    u_face_plane<0>(S{}); u_face_plane<1>(S{}); u_face_plane<2>(S{}); u_face_plane<3>(S{});
    u_face_plane<4>(S{}); u_face_plane<5>(S{}); u_face_plane<6>(S{}); u_face_plane<7>(S{});
}

// ---- hub
// rotary values: tile theta = [cos, sin] of the high part, 4 + theta of the low part (two faces each, 64 values per user)
template <int p>
sfpi_inline void u_rope_plane() {
    vFloat ch = dst_reg[p], sh = dst_reg[p + 16], cl = dst_reg[128 + p], sl = dst_reg[144 + p];
    dst_reg[p] = ch * cl - sh * sl;
    dst_reg[p + 16] = sh * cl + ch * sl;
}
template <int... p>
sfpi_inline void u_rope_(std::integer_sequence<int, p...>) { ((u_rope_plane<p>(), u_rope_plane<32 + p>()), ...); }
inline void u_rope() { u_rope_(std::make_integer_sequence<int, 16>{}); }

// ---- W cores
inline void u_zero1() { u_zero(0, std::make_integer_sequence<int, 16>{}); }
// shared expert: row tiles 0-3 = the four readers' parts of [gate | up] -> rows 0-7 of face 0 of tile 0: silu(gate) up
template <int p>
sfpi_inline void u_glu_plane() {
    vFloat a = dst_reg[p];
    a = a + dst_reg[32 + p]; a = a + dst_reg[64 + p]; a = a + dst_reg[96 + p];
    vFloat b = dst_reg[4 + p];
    b = b + dst_reg[36 + p]; b = b + dst_reg[68 + p]; b = b + dst_reg[100 + p];
    dst_reg[p] = a; dst_reg[4 + p] = b;
    vFloat y = sigmoid32(a);
    dst_reg[p] = y * dst_reg[p] * dst_reg[4 + p];
}
inline void u_glu4() { u_glu_plane<0>(); u_glu_plane<1>(); u_glu_plane<2>(); u_glu_plane<3>(); }
// drafter, a plain residual with bnd.hpp's scalars of stream 0: x' = x + u a, a = o times its norm's weight; u = 1 / rms(o), or 1 where o has no norm
// (PL_BASE: 1 with a norm, + 1: 1 without); the next input is k n x', k = 1 / rms(x'). The other three streams count nothing
inline void f_root() {
    constexpr float D = 1.0f / 3072.0f;
    vFloat u = rsqrt(vFloat(dst_reg[bnd::PL_OO]) * D + RMS_EPS);
    u = u * dst_reg[bnd::PL_BASE] + dst_reg[bnd::PL_BASE + 1];
    dst_reg[U] = u;
    vFloat x = u * dst_reg[bnd::PL_AA] + 2.0f * vFloat(dst_reg[bnd::PL_SA]);
    x = x * u + dst_reg[0];
    dst_reg[KK] = rsqrt(x * D + RMS_EPS);
    for (int i = 1; i < 4; ++i) {
        dst_reg++;
        dst_reg[U] = 0.0f;
        dst_reg[KK] = 0.0f;
    }
}
// hub, chain: tiles 0-3 = [32 W cores][8 x 16] -> their sum in rows 0-7 of tile 4
template <int p, int... w>
sfpi_inline void f_sum_part(std::integer_sequence<int, w...>) {
    vFloat s = 0.0f;
    ((s = s + dst_reg[4 * w + p]), ...);
    dst_reg[128 + p] = s;
}
inline void f_sum32() {
    using W = std::make_integer_sequence<int, 32>;
    f_sum_part<0>(W{}); f_sum_part<1>(W{}); f_sum_part<2>(W{}); f_sum_part<3>(W{});
}
// tile 0 = [4 chips][8 x 16], tile 1: the scale in 4 rows of 16 -> the sum times the scale in rows 0-7 of tile 4
inline void f_sum4() {
    using C = std::make_integer_sequence<int, 4>;
    f_sum_part<0>(C{}); f_sum_part<1>(C{}); f_sum_part<2>(C{}); f_sum_part<3>(C{});
    vFloat s = dst_reg[32];
    for (int p = 0; p < 4; ++p) {
        dst_reg[128] = vFloat(dst_reg[128]) * s;
        dst_reg++;
    }
}
// drafter, logit correction: tile 0 = [gate | up] of the hidden state's part, 1 = of the embedding's, times the row's factor (tile 2) -> silu(gate) up, rows 0-7
inline void f_glu() {
    for (int p = 0; p < 4; ++p) {
        vFloat r = dst_reg[64];
        dst_reg[0] = dst_reg[32] * r + dst_reg[0];
        dst_reg[4] = dst_reg[36] * r + dst_reg[4];
        vFloat y = sigmoid32(vFloat(dst_reg[0]));
        dst_reg[0] = y * dst_reg[0] * dst_reg[4];
        dst_reg++;
    }
}
// layer 0: row tile t = [gate | up] -> silu(gate) up in rows 0-7
inline void u_glu_tiles() {
    for (int t = 0; t < 4; ++t)
        for (int p = 0; p < 32; ++p) {
            if (p < 4) {
                vFloat y = sigmoid32(vFloat(dst_reg[0]));
                dst_reg[0] = y * dst_reg[0] * dst_reg[4];
            }
            dst_reg++;
        }
}
// gate: tile 0 = 128 logits per user (4 row tiles; 64 in a sparse layer), 2 = head values -> tile 2
inline void u_gate() {
    for (int p = 0; p < 32; ++p) {
        vFloat y = sigmoid32(vFloat(dst_reg[0]));
        dst_reg[64] = y * dst_reg[64];
        dst_reg++;
    }
}
// a part of the query, row tile 0, times the norm's weights (tile 1, N32, four equal rows); face 0 of tile 2: each user's sum of squares before that
template <int g>
sfpi_inline void u_qn_group() {
    vFloat s = 0.0f;
    { vFloat a = dst_reg[2 * g]; s = a * a + s; dst_reg[2 * g] = a * dst_reg[32]; }
    { vFloat a = dst_reg[2 * g + 1]; s = a * a + s; dst_reg[2 * g + 1] = a * dst_reg[33]; }
    { vFloat a = dst_reg[2 * g + 4]; s = a * a + s; dst_reg[2 * g + 4] = a * dst_reg[40]; }
    { vFloat a = dst_reg[2 * g + 5]; s = a * a + s; dst_reg[2 * g + 5] = a * dst_reg[41]; }
    s = colsum_(s);
    dst_reg[64 + 2 * g] = s;
    dst_reg[65 + 2 * g] = s;
}
inline void u_qn() { u_qn_group<0>(); u_qn_group<1>(); }
// user core: tile 4 = 32 sums of squares -> tile 5: the factor of the scores' exponents, log2(e) / 16 / rms
inline void u_qscale() {
    vFloat a = dst_reg[128], e = dst_reg[129];
    a = a + e;
    e = 0.0f;
    rowsum2(a, e);
    dst_reg[160] = a;
    a = colsum_(dst_reg[160]);
    dst_reg[160] = rsqrt(a * (1.0f / 1024.0f) + RMS_EPS) * (1.4426950408889634f / 16.0f);
}
inline void u_qrms() {  // the same without the scores' log2(e) / 16
    vFloat a = dst_reg[160] * (16.0f / 1.4426950408889634f);
    dst_reg[160] = a;
    dst_reg[161] = a;
}
// row tiles 0-2 times the row's value in face 0 of tile 3
inline void u_rows3() {
    for (int g = 0; g < 2; ++g) {
        vFloat f = dst_reg[96];
        dst_reg[0] = dst_reg[0] * f; dst_reg[1] = dst_reg[1] * f; dst_reg[4] = dst_reg[4] * f; dst_reg[5] = dst_reg[5] * f;
        dst_reg[32] = dst_reg[32] * f; dst_reg[33] = dst_reg[33] * f; dst_reg[36] = dst_reg[36] * f; dst_reg[37] = dst_reg[37] * f;
        dst_reg[64] = dst_reg[64] * f; dst_reg[65] = dst_reg[65] * f; dst_reg[68] = dst_reg[68] * f; dst_reg[69] = dst_reg[69] * f;
        dst_reg += 2;
    }
}
// sparse layers (dsa_out in dec_w_c.cpp). tiles 0, 1 = a user's sums of the chips [4 x 512], tile 2 rows 0-3 = their divisors; -> [512] / (sum of divisors + sink)
// (stored as vFloat: a vFloat16b is stored in the 16-bit layout of DEST, where row 16 is row 8 of the 32-bit one)
template <int... p>
sfpi_inline void u_dsa_out_(std::integer_sequence<int, p...>) {
    ((dst_reg[p] = vFloat(sfpi::convert<sfpi::vFloat16b>((vFloat(dst_reg[p]) + dst_reg[16 + p] + dst_reg[32 + p] + dst_reg[48 + p]) * dst_reg[80], sfpi::RoundMode::Nearest))), ...);
}
inline void u_dsa_out(uint32_t sink) {
    vFloat a = dst_reg[64], e = 0.0f;
    rowsum2(a, e);
    a = a + Converter::as_float(sink);
    vFloat y = approx_recip(a);
    y = y * (2.0f - a * y);
    y = y * (2.0f - a * y);
    dst_reg[80] = y;
    u_dsa_out_(std::make_integer_sequence<int, 16>{});
}
// rotary query: tile 0 = 64 values per user (two faces), 1 cos, 2 sin; pairs are neighbours
template <int p>
sfpi_inline void u_rot_pair() {
    vFloat x = dst_reg[p], y = dst_reg[p + 1];
    dst_reg[p] = x * dst_reg[32 + p] - y * dst_reg[64 + p];
    dst_reg[p + 1] = y * dst_reg[33 + p] + x * dst_reg[65 + p];
}
template <int... g>
sfpi_inline void u_rot_(std::integer_sequence<int, g...>) { (u_rot_pair<2 * g>(), ...); }
inline void u_rot() { u_rot_(std::make_integer_sequence<int, 8>{}); }
// tile 0 as a sum of two bf16: high parts in tile 0, low parts in tile 3
inline void u_split() {
    for (int p = 0; p < 16; ++p) {
        vFloat v = dst_reg[0], h = sfpi::convert<sfpi::vFloat16b>(v, sfpi::RoundMode::Nearest);
        dst_reg[0] = h;
        dst_reg[96] = vFloat(sfpi::convert<sfpi::vFloat16b>(v - h, sfpi::RoundMode::Nearest));  // vFloat: see u_dsa_out_
        dst_reg++;
    }
}

// sampler (sample_best in bnd.hpp): faces 0-1 of tile 0 = two row tiles, logits of 32 vocabulary entries each, tile 2 = PARM, tile 3 planes 2 g: best value
// so far of four users per column, + 1: its index on this core
inline void u_best_zero() {
    for (int g = 0; g < 2; ++g) {
        dst_reg[96 + 2 * g] = -3.0e38f;
        dst_reg[97 + 2 * g] = 0.0f;
    }
}
// t0: vocabulary entry of the first column, on this core
inline void u_best(uint32_t first, uint32_t t0, uint32_t valid, uint32_t noise) {
    for (uint32_t n = 0; n < 16; ++n) {
        const uint32_t p = n, g = n % 4 / 2, col = t0 + n / 4 * 16 + n % 2;
        vInt i = (vConstTileId & 14) + vInt((int)col);
        vFloat v = dst_reg[p];
        v = v * dst_reg[64 + 2 * g];
        if (noise) {  // see sample_best (bnd.hpp)
            dst_reg[104] = v;
            vUInt h = as<vUInt>(i) + vUInt(first);
            h = h + as<vUInt>(vFloat(dst_reg[80 + 2 * g]));
            h = hash32(h);
            h = hash32(h ^ as<vUInt>(vFloat(dst_reg[88 + 2 * g])));
            vFloat r = sfpi::convert<vFloat>(as<vInt>(h >> 1), RoundMode::Nearest) * 4.656612873e-10f + 2.3283064e-10f;
            dst_reg[105] = r;
            vFloat w = sfpi::max(1.0f - r, 5.9604645e-8f);
            vFloat e = -log32(w);
            r = dst_reg[105];
            v_if(r < 0.015625f) { e = (((r * 0.25f + 0.33333334f) * r + 0.5f) * r + 1.0f) * r; }
            v_endif;
            e = log32(e);
            v = dst_reg[104];
            v = v - e * dst_reg[72 + 2 * g];
            i = (vConstTileId & 14) + vInt((int)col);
        }
        v_if(i < (int)valid && v > dst_reg[96 + 2 * g]) {
            dst_reg[96 + 2 * g] = v;
            dst_reg[97 + 2 * g] = sfpi::convert<vFloat>(i, RoundMode::Nearest);
        }
        v_endif;
    }
}
}  // namespace ckernel::sfpu
#endif
#ifdef TRISC_PACK
#include "sfpu/ckernel_sfpu_converter.h"
namespace ckernel::sfpu {
// row tiles 0-3 as a matmul leaves them (rows 0-7 of two faces): every value to the nearest multiple of ulp(c), see OEX in u.hpp
template <int p>
sfpi_inline void u_grid4(sfpi::vFloat c) {
    sfpi::vFloat a = sfpi::dst_reg[p], b = sfpi::dst_reg[p + 1], d = sfpi::dst_reg[p + 2], e = sfpi::dst_reg[p + 3];
    a = a + c; b = b + c; d = d + c; e = e + c;
    a = a - c; b = b - c; d = d - c; e = e - c;
    sfpi::dst_reg[p] = a; sfpi::dst_reg[p + 1] = b; sfpi::dst_reg[p + 2] = d; sfpi::dst_reg[p + 3] = e;
}
inline void u_grid(uint32_t big) {
    sfpi::vFloat c = Converter::as_float(big);
    u_grid4<0>(c); u_grid4<8>(c);
    u_grid4<32>(c); u_grid4<40>(c);
    u_grid4<64>(c); u_grid4<72>(c);
    u_grid4<96>(c); u_grid4<104>(c);
}
}  // namespace ckernel::sfpu
#endif

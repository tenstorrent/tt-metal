// Prefill sparse attention, SFPU. Plane 16 f + 2 g + o of a tile = face row f, 8 more for the right face,
// group g of 4 rows, even or odd columns. 4 rows of a group are the 4 tokens that are pooled.
#pragma once
#ifdef TRISC_MATH
#include <utility>
#include "sfpi.h"
#include "ckernel_sfpu_exp.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
namespace ckernel::sfpu {
using namespace sfpi;
template <template <int> class F, int... p>
sfpi_inline void each(std::integer_sequence<int, p...>) { (F<p>::run(), ...); }
constexpr int group_of(int p) { return p % 8 / 2 + p / 16 * 4; }       // of the rows of plane p, 0-7
constexpr int plane_of(int g) { return g / 4 * 16 + g % 4 * 2; }        // first plane of a group
constexpr int quarter_of(int p) { return p % 2 + p % 16 / 8 * 2; }      // which 8 of the 32 columns
sfpi_inline vFloat nearest16(vFloat x) {
    vFloat y = convert<vFloat16b>(x, RoundMode::Nearest);
    return y;
}
sfpi_inline vFloat colsum_(vFloat a) {
    vFloat s = a;
    for (int i = 0; i < 7; ++i) {
        a = subvec_shflror1(a);
        s = s + a;
    }
    return s;
}
sfpi_inline vFloat rsqrt(vFloat x) {
    vFloat y = as<vFloat>(vInt(0x5f3759df) - as<vInt>(as<vUInt>(x) >> 1));
    vFloat hx = x * 0.5f;
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    return y;
}
// tiles 0-2 -> tile 3: per row the sum of the squares, in all columns of the group's first plane
template <int g> struct squares_ { static sfpi_inline void run() {
    constexpr int p = plane_of(g);
    vFloat s = 0.0f;
#define D_SQ(i) { vFloat x = dst_reg[p + i]; s = x * x + s; }
    D_SQ(0) D_SQ(1) D_SQ(8) D_SQ(9) D_SQ(32) D_SQ(33) D_SQ(40) D_SQ(41) D_SQ(64) D_SQ(65) D_SQ(72) D_SQ(73)
#undef D_SQ
    dst_reg[96 + p] = colsum_(s);
} };
inline void squares() { each<squares_>(std::make_integer_sequence<int, 8>{}); }
inline void zeros() { for (int p = 0; p < 32; ++p) { dst_reg[0] = 0.0f; dst_reg++; } }
// tile 0 = the sums -> 1 / rms over D values; rows from `n` on: 0
template <int D, int g>
sfpi_inline void inverse_rms_one(int n) {
    vFloat s = rsqrt(vFloat(dst_reg[plane_of(g)]) * (1.0f / D) + 1e-5f);
    v_if((vConstTileId >> 4) >= n - 4 * g) { s = 0.0f; }
    v_endif;
    dst_reg[plane_of(g)] = s;
}
template <int D, int... g>
sfpi_inline void inverse_rms_all(int n, std::integer_sequence<int, g...>) { (inverse_rms_one<D, g>(n), ...); }
template <int D>
inline void inverse_rms_n(int n) { inverse_rms_all<D>(n, std::make_integer_sequence<int, 8>{}); }
// tiles 0, 1 times 1 / rms (tile 3) times weights (tile 2); BF: rounded to bf16
template <int p, int T, bool BF>
sfpi_inline void scale_d() {
    constexpr int t = p / 32, q = p % 32;
    vFloat v = vFloat(dst_reg[p]) * dst_reg[96 + plane_of(group_of(q))] * dst_reg[64 + 4 * (T + t) + quarter_of(q)];
    if constexpr (BF) v = nearest16(v);
    dst_reg[p] = v;
}
template <int T, bool BF, int... p>
sfpi_inline void scale_ds(std::integer_sequence<int, p...>) { (scale_d<p, T, BF>(), ...); }
template <bool BF>
inline void scale_n(uint32_t t) {
    using S = std::make_integer_sequence<int, 64>;
    if (t == 0) scale_ds<0, BF>(S{});
    else if (t == 2) scale_ds<2, BF>(S{});
    else if (t == 4) scale_ds<4, BF>(S{});
    else scale_ds<6, BF>(S{});
}
// tile 0 = 32 of 64 rotary values, tile 1 = cos (even columns), sin (odd)
template <int i, bool BF>
sfpi_inline void turn_one() {
    constexpr int p = 2 * i;
    vFloat x = dst_reg[p], y = dst_reg[p + 1];
    if constexpr (BF) {  // tile 3: 1 / rms, 0 in rows that hold no token
        v_if(vFloat(dst_reg[96 + plane_of(group_of(p))]) == 0.0f) { x = 0.0f; y = 0.0f; }
        v_endif;
    }
    vFloat c = dst_reg[32 + p], s = dst_reg[33 + p];
    vFloat a = x * c - y * s;
    y = y * c + x * s;
    if constexpr (BF) { a = nearest16(a); y = nearest16(y); }
    dst_reg[p] = a;
    dst_reg[p + 1] = y;
}
template <bool BF, int... i>
sfpi_inline void turn_all(std::integer_sequence<int, i...>) { (turn_one<i, BF>(), ...); }
template <bool BF>
inline void turn() { turn_all<BF>(std::make_integer_sequence<int, 16>{}); }
// one group: rows across registers
template <int p, int T>
sfpi_inline void flip() {
    vFloat a = dst_reg[T + p], b = dst_reg[T + p + 1], c = dst_reg[T + p + 8], d = dst_reg[T + p + 9], z0 = 0.0f, z1 = 0.0f, z2 = 0.0f, z3 = 0.0f;
    subvec_transp(a, b, c, d, z0, z1, z2, z3);
    dst_reg[T + p] = a; dst_reg[T + p + 1] = b; dst_reg[T + p + 8] = c; dst_reg[T + p + 9] = d;
}
// tile 0 = gate logits, 1 = values, 2 = biases of the 4 places -> tile 0: softmax over the 4 rows, sum of the values, in all 4 rows
template <int g>
inline void pool_group() {
    constexpr int p = plane_of(g);
#define D_ROWS(X) X(0) X(1) X(8) X(9)
#define D_BIAS(i) dst_reg[p + i] = vFloat(dst_reg[p + i]) + dst_reg[64 + p + i];
    D_ROWS(D_BIAS)
    flip<p, 0>();
    flip<p, 32>();
    vFloat m = dst_reg[p];
    m = sfpi::max(m, vFloat(dst_reg[p + 1]));
    m = sfpi::max(m, vFloat(dst_reg[p + 8]));
    m = sfpi::max(m, vFloat(dst_reg[p + 9]));
    dst_reg[96 + p] = m;
    dst_reg[97 + p] = 0.0f;
    dst_reg[104 + p] = 0.0f;
#define D_ADD(i) { vFloat e = _sfpu_exp_fp32_accurate_<false>(sfpi::max(vFloat(dst_reg[p + i]) - vFloat(dst_reg[96 + p]), -80.0f)); \
                   dst_reg[97 + p] = e + dst_reg[97 + p]; dst_reg[104 + p] = e * dst_reg[32 + p + i] + dst_reg[104 + p]; }
    D_ROWS(D_ADD)
    vFloat s = dst_reg[97 + p], y = approx_recip(s);
    y = y * (2.0f - s * y);
    y = y * (2.0f - s * y);
    y = y * dst_reg[104 + p];
    dst_reg[p] = y; dst_reg[p + 1] = y; dst_reg[p + 8] = y; dst_reg[p + 9] = y;
    flip<p, 0>();
#undef D_ROWS
#undef D_BIAS
#undef D_ADD
}
inline void pool_groups() { pool_group<0>(); pool_group<1>(); pool_group<2>(); pool_group<3>(); pool_group<4>(); pool_group<5>(); pool_group<6>(); pool_group<7>(); }
inline void sigmoids(uint32_t n) {
    for (uint32_t p = 0; p < 32 * n; ++p) {
        vFloat x = _sfpu_exp_fp32_accurate_<false>(sfpi::min(-vFloat(dst_reg[0]), 80.0f)) + 1.0f;
        vFloat y = approx_recip(x);
        y = y * (2.0f - x * y);
        y = y * (2.0f - x * y);
        dst_reg[0] = nearest16(y);
        dst_reg++;
    }
}
inline void head_weights() {  // 1 / sqrt(16 * 128) belongs to them
    for (int p = 0; p < 32; ++p) { dst_reg[0] = vFloat(dst_reg[0]) * 0.022097086912079608f; dst_reg++; }
}
}  // namespace ckernel::sfpu
#endif

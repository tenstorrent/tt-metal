// Prefill sparse attention, SFPU. Planes as in p_k_sfpu.hpp: plane 16 f + 2 g + o of a tile = face row f, 8 more for the right face,
// group g of 4 rows, even or odd columns. 4 rows of a group are the 4 tokens that are pooled.
#pragma once
#ifdef TRISC_MATH
#include "p_k_sfpu.hpp"
namespace ckernel::sfpu {
template <int D>
inline void inverse_rms_n(int n) { inverse_rms<D>(n); }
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
    vFloat x = dst_reg[p], y = dst_reg[p + 1], c = dst_reg[32 + p], s = dst_reg[33 + p];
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
inline void head_weights() {  // 1 / sqrt(16 * 128) belongs to them
    for (int p = 0; p < 32; ++p) { dst_reg[0] = vFloat(dst_reg[0]) * 0.022097086912079608f; dst_reg++; }
}
}  // namespace ckernel::sfpu
#endif

// SFPU math of the attention's rotary parts and of the latent row (after bnd.hpp; planes as described there)
#pragma once
#ifdef TRISC_MATH
namespace ckernel::sfpu {
sfpi_inline vFloat to16(vFloat v) { return sfpi::convert<sfpi::vFloat16b>(v, sfpi::RoundMode::Nearest); }
// 64 values at planes a, a + 1, cos at c, c + 1, sin at c + 2, c + 3 (pairs are neighbours) -> rotated, as a sum of two
// bf16: high parts at planes o, o + 1, low parts at o + 2, o + 3
template <int o>
sfpi_inline void split16() {
    vFloat v = dst_reg[o];
    vFloat h = to16(v);
    dst_reg[o] = h;
    dst_reg[o + 2] = to16(v - h);
}
template <int a, int c, int o>
inline void rope_split() {
    vFloat x = dst_reg[a], y = dst_reg[a + 1];
    dst_reg[o] = x * dst_reg[c] - y * dst_reg[c + 3];
    dst_reg[o + 1] = y * dst_reg[c + 1] + x * dst_reg[c + 2];
    split16<o>();
    split16<o + 1>();
}
// tiles 0, 1: 64 values of each of the 32 W cores (one 4 x 16 group per core) -> their sum in group g of tile 3
template <int g>
inline void lat_sum() {
    constexpr int o = 96 + 2 * g;
    dst_reg[o] = 0.0f;
    dst_reg[o + 1] = 0.0f;
    using S = std::make_integer_sequence<int, 16>;
    sum_g_tile<o, 0, 0>(S{}); sum_g_tile<o, 1, 0>(S{});
    sum_g_tile<o, 0, 1>(S{}); sum_g_tile<o, 1, 1>(S{});
}
template <int... p>
sfpi_inline void lat_squares(std::integer_sequence<int, p...>) {
    vFloat a = 0.0f, e = 0.0f;
    ((a = vFloat(dst_reg[96 + 2 * p]) * vFloat(dst_reg[96 + 2 * p]) + a), ...);
    ((e = vFloat(dst_reg[97 + 2 * p]) * vFloat(dst_reg[97 + 2 * p]) + e), ...);
    a = a + e;
    e = 0.0f;
    rowsum2(a, e);
    dst_reg[94] = a;
}
// tile 3: 512 sums, tile 1: the norm's weight -> tile 2: x rsqrt(mean x^2 + eps) w, rounded to bf16
inline void lat_norm() {
    lat_squares(std::make_integer_sequence<int, 8>{});
    vFloat a = dst_reg[94], s = a;
    for (int i = 0; i < 7; ++i) {
        a = subvec_shflror1(a);
        s = s + a;
    }
    s = rsqrt(s * (1.0f / 512) + RMS_EPS);
    for (int p = 0; p < 16; ++p) dst_reg[64 + p] = to16(vFloat(dst_reg[96 + p]) * s * dst_reg[32 + p]);
}
inline void rope_split_q() { rope_split<0, 32, 64>(); }  // BSFPU takes a name without commas
inline void rope_split_q7() { rope_split<0, 36, 64>(); }  // at theta 1e7
inline void rope_split_lat() { rope_split<112, 0, 80>(); }
}  // namespace ckernel::sfpu
#endif

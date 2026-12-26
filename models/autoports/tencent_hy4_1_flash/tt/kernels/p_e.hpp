// Prefill, engram layer on the owner cores: one tile row of tokens, BN hidden tiles, four streams; BM cores per tile row, root first.
//   E_m = sum of the chips' parts + bias (m = 0-3 keys, 4 value); sums over all 3072: E_m^2 (0-4), E_i s_i nk_i nq_i (5-8), s_i^2 (9-12)
//   root: g_i = sum_i / (rms(E_i) rms(s_i) sqrt(3072)), gate_i = sigmoid(sign(g) sqrt(max(|g|, 1e-6))), c = 1 / rms(E_4), 0 for pad tokens
//   s_i += E_4 gamma c (gate_i + scale_i)
// E_PART bf16 [5][4 chips][BN]  E_VAL fp32 [BN]  E_C fp32 [BN][3]: tiles of 8 vectors: biases | nk 0-3, nq 0-3 | gamma, scales
// E_SUM fp32 [13]  E_MSG  E_SLOTS [BM] x 2 KB  E_RES, E_RET fp32 [2]: gates (plane 8 i + r), c (plane r)  E_MASK fp32
#pragma once
#include "p_b.hpp"
enum : uint32_t { NSUM = 13, EMSG = 2048, ERET = 2 * T32 };
#ifdef TRISC_MATH
namespace ckernel::sfpu {
constexpr float EPS_E = 1.1920929e-07f;
// vector v of a constants tile, at the columns of plane p of a data tile
constexpr int vec(int v, int p) { return v / 4 * 16 + p % 16 / 8 * 8 + v % 4 * 2 + p % 2; }
// tiles 0-3 parts, 4 biases, 5 = s_m, 6 = nk, nq -> 0 = E, 1 = E^2, 2 = E s nk nq, 3 = s^2
template <int p, int m> sfpi_inline void key_plane() {
    vFloat e = vFloat(dst_reg[p]) + dst_reg[32 + p];
    e = e + dst_reg[64 + p];
    e = e + dst_reg[96 + p];
    e = e + dst_reg[128 + vec(m, p)];
    dst_reg[p] = e;
    dst_reg[32 + p] = e * e;
    if constexpr (m < 4) {
        vFloat s = dst_reg[160 + p];
        vFloat a = e * s;
        a = a * dst_reg[192 + vec(m, p)];
        dst_reg[64 + p] = a * dst_reg[192 + vec(4 + m, p)];
        dst_reg[96 + p] = s * s;
    }
}
template <int p> struct key0_ { static sfpi_inline void run() { key_plane<p, 0>(); } };
template <int p> struct key1_ { static sfpi_inline void run() { key_plane<p, 1>(); } };
template <int p> struct key2_ { static sfpi_inline void run() { key_plane<p, 2>(); } };
template <int p> struct key3_ { static sfpi_inline void run() { key_plane<p, 3>(); } };
template <int p> struct key4_ { static sfpi_inline void run() { key_plane<p, 4>(); } };
PLANES(key0, 32)
PLANES(key1, 32)
PLANES(key2, 32)
PLANES(key3, 32)
PLANES(key4, 32)
template <int q> struct sums_zero_ { static sfpi_inline void run() { dst_reg[64 + q] = 0.0f; } };
PLANES(sums_zero, 16)
int sum_col;  // 2 x column of the message
// tile 0 -> its row sums into column sum_col / 2 of planes 2 r + to of tile 2
template <int r, int to> sfpi_inline void sum_plane() {
    constexpr int p = r / 4 * 16 + r % 4 * 2;
    vFloat a = vFloat(dst_reg[p]) + dst_reg[p + 1];
    a = a + dst_reg[p + 8];
    a = a + dst_reg[p + 9];
    a = colsum_(a);
    v_if((vConstTileId & 14) == sum_col) { dst_reg[64 + 2 * r + to] = a; }
    v_endif;
}
template <int r> struct sum_lo_ { static sfpi_inline void run() { sum_plane<r, 0>(); } };
template <int r> struct sum_hi_ { static sfpi_inline void run() { sum_plane<r, 1>(); } };
PLANES(sum_lo, 8)
PLANES(sum_hi, 8)
// tile 7 = sums over the members, 6 = mask (plane r) -> 0 = gates, 1 = c
template <int r, int j> sfpi_inline vFloat value_of() {
    vFloat s = dst_reg[224 + 2 * r + j / 8];
    v_if((vConstTileId & 14) != 2 * (j % 8)) { s = 0.0f; }
    v_endif;
    return colsum_(s);
}
template <int r, int i> sfpi_inline void one_gate() {
    dst_reg[64] = rsqrt(value_of<r, i>() * (1.0f / 3072.0f) + EPS_E);
    dst_reg[65] = rsqrt(value_of<r, 9 + i>() * (1.0f / 3072.0f) + EPS_E);
    vFloat g = value_of<r, 5 + i>() * dst_reg[64];
    g = g * dst_reg[65];
    g = g * 0.018042195912175804f;
    dst_reg[66] = g;
    vFloat a = sfpi::abs(g);
    v_if(a < 1e-6f) { a = 1e-6f; }
    v_endif;
    dst_reg[67] = a;
    vFloat z = rsqrt(a) * dst_reg[67];
    v_if(vFloat(dst_reg[66]) < 0.0f) { z = -z; }
    v_endif;
    dst_reg[8 * i + r] = sigmoid32(z);
}
template <int r> struct gates_ { static sfpi_inline void run() {
    one_gate<r, 0>();
    one_gate<r, 1>();
    one_gate<r, 2>();
    one_gate<r, 3>();
    dst_reg[32 + r] = rsqrt(value_of<r, 4>() * (1.0f / 3072.0f) + EPS_E) * dst_reg[192 + r];
} };
PLANES(gates, 8)
// 0 = E_4, 1-4 = s_i, 5 = gamma, scales, 6 = gates, 7 = c -> 1-4
template <int p, int i> sfpi_inline void add_stream(vFloat a) {
    vFloat w = vFloat(dst_reg[192 + 8 * i + row_of(p)]) + dst_reg[160 + vec(1 + i, p)];
    dst_reg[32 * (i + 1) + p] = a * w + dst_reg[32 * (i + 1) + p];
}
template <int p> struct engram_add_ { static sfpi_inline void run() {
    vFloat a = vFloat(dst_reg[p]) * dst_reg[160 + vec(0, p)];
    a = a * dst_reg[224 + row_of(p)];
    add_stream<p, 0>(a);
    add_stream<p, 1>(a);
    add_stream<p, 2>(a);
    add_stream<p, 3>(a);
} };
PLANES(engram_add, 32)
}  // namespace ckernel::sfpu
#endif

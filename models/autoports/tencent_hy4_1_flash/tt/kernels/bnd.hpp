// Layer boundary (norm of the block output, stream update, next hyper-connection mix, next input norm), one user.
// L1 map (offsets into a buffer at the same address on every core), CB ids, and the SFPU math.
//
// Tiles are fp32. An SFPU register dst_reg[p] ("plane") is 4 rows x 8 columns: rows 4(p%8/2)..+3 of face p/8, even
// columns for even p, odd columns for odd p. The four streams are the four rows of a plane, so per-stream scalars sit in rows.
//   V tile (64 hidden values = 2 tiles per owner): rows 0-3 streams s_i, rows 4-7 a = o * w (repeated), rows 8-11 o (repeated)
#pragma once
#include <cstdint>
namespace bnd {
constexpr uint32_t OWNERS = 48, SENDERS = 32, LANES = 2, T32 = 4096, PART = 128, PKT = OWNERS / LANES * PART;
// all cores
constexpr uint32_t SEM_K = 0, SEM_X = 16, SEM_G = 32, SEM_XG = 48, SEM_IN = 64, SEM_P = 80, SEM_O = 96, SEM_FAB = 128, RES = 256, K = 0xC000,
                   XALL = 0x14000, SIZE = 0x19000;
// W core: its partial sums of the block output, 3072 fp32. Owner: IN = 32 senders x 64 fp32; PO = their sum, bf16;
// P = the four chips' sums (bf16, 64 values each), two generations; VR = V rounded, the matmul operand
constexpr uint32_t OUT = 0x16000, IN = 0x16000, PO = 0x9800, P = 0x9000, VR = 0x1000, V = 0x3000, N = 0x5000, F = 0x7000, G = 0xA000, FO = 0xA800, X = 0xB000;
// lane: packets [generation & 1][chip], filled by the owners (own chip) and by the fabric
constexpr uint32_t LS = 0x1000;
// root
constexpr uint32_t GI = 0x1000, FI = 0x4000, O = 0xB000, GS = 0xD000, FS = 0xE000, T = 0x10000;
// CBs 0-6 carry a format and tile shape only, their addresses are set by hand; 8-11 are handshakes
constexpr uint32_t C_DST = 0, C_32 = 1, C_16 = 2, C_O16 = 3, C_O32 = 4, C_OX = 5, C_P = 6, H_STATS = 8, H_K = 9, H_P = 10, H_X = 11;
// root: scalars in the plane layout (lane = user)
constexpr uint32_t PL_SA = 16, PL_AA = 20, PL_OO = 21, PL_TMP = 22, PL_M = 32, PL_FD = 64, PL_POST = 96, PL_BASE = 100, PL_SCALE = 108, PL_U = 112,
                   PL_K = 116, PL_POST2 = 120;
constexpr uint32_t word_of(uint32_t p) { return p / 32 * 1024 + p % 32 / 8 * 256 + p % 8 / 2 * 64 + p % 2; }  // lane 0 of plane p
}  // namespace bnd

#ifdef TRISC_MATH
#include <utility>
#include "sfpi.h"
#include "ckernel_sfpu_exp.h"
namespace ckernel::sfpu {
using namespace sfpi;
constexpr float HC_EPS = 1e-6f, RMS_EPS = 1e-5f;

// a, e: sum over the four rows, repeated in all four rows. SFPTRANSP works on all eight registers: nothing else may be live.
sfpi_inline void rowsum2(vFloat& a, vFloat& e) {
    vFloat b = 0.0f, c = 0.0f, d = 0.0f, f = 0.0f, g = 0.0f, h = 0.0f;
    subvec_transp(a, b, c, d, e, f, g, h);
    a = (a + b) + (c + d);
    e = (e + f) + (g + h);
    b = a; c = a; d = a;
    f = e; g = e; h = e;
    subvec_transp(a, b, c, d, e, f, g, h);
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
sfpi_inline vFloat sigmoid32(vFloat z) {
    const vFloat x = _sfpu_exp_fp32_accurate_<false>(sfpi::min(-z, 88.0f)) + 1.0f;
    vFloat y = approx_recip(x);
    y = y * (2.0f - x * y);
    y = y * (2.0f - x * y);
    return y;
}

// The matmul unpackers TRUNCATE fp32 to 10 mantissa bits: every product is then low by the same ~7e-4, which 3072 terms do
// not average out. Adding half a unit of the last kept bit first makes it round to nearest (unbiased).
template <int from, int to>
sfpi_inline void round_plane() { dst_reg[to] = as<vFloat>(as<vInt>(vFloat(dst_reg[from])) + 0x1000); }
template <int... p>
sfpi_inline void round_planes(std::integer_sequence<int, p...>) {
    (round_plane<p, 32 + p>(), ...);          // rows 0-11, columns 0-15
    (round_plane<8 + p, 40 + p>(), ...);      // rows 0-11, columns 16-31
}

// planes odd + 2g for g over all 16 groups of tile t (groups are 16 columns wide, 4 rows)
template <int out, int... p>
sfpi_inline void sum_into(std::integer_sequence<int, p...>) {
    vFloat s = dst_reg[out];
    ((s = s + dst_reg[p]), ...);
    dst_reg[out] = s;
}
template <int out, int t, int odd, int... g>
sfpi_inline void sum_g_tile(std::integer_sequence<int, g...>) { sum_into<out + odd>(std::integer_sequence<int, (t * 32 + odd + 2 * g)...>{}); }

// owner, step 0. tiles 0-1 = IN, one 4 x 16 group per sender -> the first group of tile 2
inline void owner_sum() {
    dst_reg[64] = 0.0f;
    dst_reg[65] = 0.0f;
    using S = std::make_integer_sequence<int, 16>;
    sum_g_tile<64, 0, 0>(S{}); sum_g_tile<64, 1, 0>(S{});
    sum_g_tile<64, 0, 1>(S{}); sum_g_tile<64, 1, 1>(S{});
}

// owner, step 1. tile 0 = V, 1 = P (one 4 x 16 group per chip: hidden value 16 row + column), 2 = N (rows 0-3 w, rows 4-7 the next input norm's weight)
template <int f, int row>
sfpi_inline void owner_a_face() {
    vFloat a = dst_reg[32], e = dst_reg[33];
    a = a + dst_reg[34]; e = e + dst_reg[35];
    a = a + dst_reg[36]; e = e + dst_reg[37];
    a = a + dst_reg[38]; e = e + dst_reg[39];
    v_if((vConstTileId >> 4) != row) { a = 0.0f; e = 0.0f; }
    v_endif;
    rowsum2(a, e);
    dst_reg[f + 4] = a;
    dst_reg[f + 5] = e;
    dst_reg[f + 2] = a * dst_reg[64 + f];
    dst_reg[f + 3] = e * dst_reg[65 + f];
}
// afterwards tile 1 = V rounded for the matmuls (rows 0-11)
template <int half>
inline void owner_a() { owner_a_face<0, 2 * half>(); owner_a_face<8, 2 * half + 1>(); round_planes(std::make_integer_sequence<int, 6>{}); }

// owner, products V.F^T in tile 1: rows 0-3 s_i.F_c, rows 4-7 a.F_c, column c = 4k + i.
// -> row 0: s_i.F_(4k+i) at column 4k + i (each stream only against its own part), rows 1-3: a.F_c
template <int f>
sfpi_inline void owner_f_face() {
    vFloat a = dst_reg[32 + f], e = dst_reg[33 + f];
    v_if(((vConstTileId & 14) & 3) != (vConstTileId >> 4)) { a = 0.0f; }
    v_endif;
    v_if((((vConstTileId & 14) + 1) & 3) != (vConstTileId >> 4)) { e = 0.0f; }
    v_endif;
    rowsum2(a, e);
    v_if(vConstTileId >= 16) {
        a = dst_reg[34 + f];
        e = dst_reg[35 + f];
    }
    v_endif;
    dst_reg[32 + f] = a;
    dst_reg[33 + f] = e;
}
inline void owner_f() { owner_f_face<0>(); owner_f_face<8>(); }

// owner, step 2. tile 0 = V, 1 = K (rows 0-3 u_i, rows 4-7 k_i), 2 = N, 3 = the next input (rows 0-3)
template <int f>
sfpi_inline void owner_b_face() {
    vFloat a = dst_reg[f + 2] * dst_reg[32 + f] + dst_reg[f];
    dst_reg[f] = a;
    a = a * dst_reg[34 + f];
    vFloat e = dst_reg[f + 3] * dst_reg[33 + f] + dst_reg[f + 1];
    dst_reg[f + 1] = e;
    e = e * dst_reg[35 + f];
    rowsum2(a, e);
    dst_reg[96 + f] = a * dst_reg[66 + f];
    dst_reg[97 + f] = e * dst_reg[67 + f];
}
inline void owner_b() { owner_b_face<0>(); owner_b_face<8>(); }

// root: sums over the owners' 4-row groups; tile 3 holds the result (and the running sum)
inline void root_sum_g() {
    dst_reg[96] = 0.0f;
    dst_reg[97] = 0.0f;
    using S = std::make_integer_sequence<int, 16>;
    sum_g_tile<96, 0, 0>(S{}); sum_g_tile<96, 1, 0>(S{}); sum_g_tile<96, 2, 0>(S{});
    sum_g_tile<96, 0, 1>(S{}); sum_g_tile<96, 1, 1>(S{}); sum_g_tile<96, 2, 1>(S{});
}
// groups 32 columns wide: 4 in faces 0-1, 4 in faces 2-3; column part q = face % 2 * 8 + odd
template <int t, int q, int... g>
sfpi_inline void sum_f_tile(std::integer_sequence<int, g...>) { sum_into<96 + q>(std::integer_sequence<int, (t * 32 + q + g / 4 * 16 + g % 4 * 2)...>{}); }
template <int q>
sfpi_inline void sum_f_part() {
    using S = std::make_integer_sequence<int, 8>;
    sum_f_tile<0, q>(S{}); sum_f_tile<1, q>(S{}); sum_f_tile<2, q>(S{});
}
template <bool first>
inline void root_sum_f() {
    if constexpr (first) {
        dst_reg[96] = 0.0f; dst_reg[97] = 0.0f; dst_reg[104] = 0.0f; dst_reg[105] = 0.0f;
    }
    sum_f_part<0>(); sum_f_part<1>(); sum_f_part<8>(); sum_f_part<9>();
}

// root: the scalars. Every plane is one value per user (lane).
constexpr int U = bnd::PL_U, KK = bnd::PL_K, TM = bnd::PL_TMP;
template <int i>
sfpi_inline void root_u() { dst_reg[U + i] = dst_reg[bnd::PL_POST + i] * dst_reg[TM]; }
template <int i>
sfpi_inline void root_tr() {  // |s_i + u_i a|^2
    vFloat u = dst_reg[U + i];
    vFloat x = u * dst_reg[bnd::PL_AA] + 2.0f * vFloat(dst_reg[bnd::PL_SA + i]);
    dst_reg[TM + 1] = x * u + dst_reg[5 * i] + dst_reg[TM + 1];
}
template <int k, int i>
sfpi_inline vFloat root_m1() { return vFloat(dst_reg[U + i]) * dst_reg[bnd::PL_FD + 4 * k + i] + dst_reg[bnd::PL_M + 4 * k + i]; }
template <int k>
sfpi_inline void root_mix() {
    vFloat m = root_m1<k, 0>();
    m = m + root_m1<k, 1>();
    m = m + root_m1<k, 2>();
    m = m + root_m1<k, 3>();
    m = m * dst_reg[TM + 1];
    vFloat z = m * dst_reg[bnd::PL_SCALE + k / 4] + dst_reg[bnd::PL_BASE + k];
    vFloat y = sigmoid32(z);
    if constexpr (k >= 4) y = y * 2.0f;
    dst_reg[(k < 4 ? KK : bnd::PL_POST2) + k % 4] = y + HC_EPS;
}
template <int i>
sfpi_inline void root_q() {  // TM+2 = sum pre_i u_i, TM+3 = sum pre_i s_i.a, TM+4 = sum pre_i pre_j G_ij
    vFloat p = dst_reg[KK + i];
    dst_reg[TM + 2] = p * dst_reg[U + i] + dst_reg[TM + 2];
    dst_reg[TM + 3] = p * dst_reg[bnd::PL_SA + i] + dst_reg[TM + 3];
    vFloat r = vFloat(dst_reg[4 * i]) * dst_reg[KK];
    r = vFloat(dst_reg[4 * i + 1]) * dst_reg[KK + 1] + r;
    r = vFloat(dst_reg[4 * i + 2]) * dst_reg[KK + 2] + r;
    r = vFloat(dst_reg[4 * i + 3]) * dst_reg[KK + 3] + r;
    dst_reg[TM + 4] = r * p + dst_reg[TM + 4];
}
inline void root_math() {
    constexpr float D = 1.0f / 3072.0f;
    dst_reg[TM] = rsqrt(vFloat(dst_reg[bnd::PL_OO]) * D + RMS_EPS);
    root_u<0>(); root_u<1>(); root_u<2>(); root_u<3>();
    dst_reg[TM + 1] = 0.0f;
    root_tr<0>(); root_tr<1>(); root_tr<2>(); root_tr<3>();
    dst_reg[TM + 1] = rsqrt(vFloat(dst_reg[TM + 1]) * (0.25f * D) + RMS_EPS);
    root_mix<0>(); root_mix<1>(); root_mix<2>(); root_mix<3>();
    root_mix<4>(); root_mix<5>(); root_mix<6>(); root_mix<7>();
    dst_reg[TM + 2] = 0.0f; dst_reg[TM + 3] = 0.0f; dst_reg[TM + 4] = 0.0f;
    root_q<0>(); root_q<1>(); root_q<2>(); root_q<3>();
    vFloat p = dst_reg[TM + 2];
    vFloat x = p * dst_reg[bnd::PL_AA] + 2.0f * vFloat(dst_reg[TM + 3]);
    x = x * p + dst_reg[TM + 4];
    vFloat c = rsqrt(x * D + RMS_EPS);
    dst_reg[KK] = dst_reg[KK] * c;
    dst_reg[KK + 1] = dst_reg[KK + 1] * c;
    dst_reg[KK + 2] = dst_reg[KK + 2] * c;
    dst_reg[KK + 3] = dst_reg[KK + 3] * c;
}
}  // namespace ckernel::sfpu
#endif
#ifdef TRISC_MATH
namespace ckernel::sfpu {
// owner: IN2 = 8 rows of senders (shared expert, one per bank) and one row of two halves (post): 9 groups in tile 0 -> tile 2
inline void owner_sum9() {
    dst_reg[64] = 0.0f;
    dst_reg[65] = 0.0f;
    using S = std::make_integer_sequence<int, 9>;
    sum_g_tile<64, 0, 0>(S{});
    sum_g_tile<64, 0, 1>(S{});
}
// owner: tile 1 = P, the four chips' parts -> their sum in tile 2
inline void owner_sum4() {
    dst_reg[64] = 0.0f;
    dst_reg[65] = 0.0f;
    using S = std::make_integer_sequence<int, 4>;
    sum_g_tile<64, 1, 0>(S{});
    sum_g_tile<64, 1, 1>(S{});
}
// owner of routing scores: tile 2 = logits (64), tile 3 = their biases -> sigmoid + bias
inline void owner_scores() {
    vFloat a = sigmoid32(vFloat(dst_reg[64]));
    dst_reg[64] = a + dst_reg[96];
    a = sigmoid32(vFloat(dst_reg[65]));
    dst_reg[65] = a + dst_reg[97];
}
// topk: planes 0-15 score + bias of the chosen, 16-31 their biases, one value per user (lane) -> 0-15 the routing weights
template <int... p>
sfpi_inline void top_w(std::integer_sequence<int, p...>) {
    vFloat s = 0.0f;
    ((dst_reg[p] = vFloat(dst_reg[p]) - vFloat(dst_reg[16 + p]), s = s + dst_reg[p]), ...);
    vFloat y = approx_recip(s);
    y = y * (2.0f - s * y);
    y = y * (2.0f - s * y);
    y = y * 3.998f;
    ((dst_reg[p] = y * dst_reg[p]), ...);
}
inline void topk_weights() { top_w(std::make_integer_sequence<int, 16>{}); }
// root: tile 0 = 1024 values, tile 1 = the norm's weight -> tile 0 = x rsqrt(mean x^2 + eps) w
template <int n, int... p>
sfpi_inline void rms_planes(std::integer_sequence<int, p...>) {
    vFloat a = 0.0f, e = 0.0f;
    ((a = vFloat(dst_reg[2 * p]) * vFloat(dst_reg[2 * p]) + a), ...);
    ((e = vFloat(dst_reg[2 * p + 1]) * vFloat(dst_reg[2 * p + 1]) + e), ...);
    a = a + e;
    e = 0.0f;
    rowsum2(a, e);
    dst_reg[96] = a;
}
template <int n>
inline void rms_norm() {
    rms_planes<n>(std::make_integer_sequence<int, n / 64>{});
    vFloat a = dst_reg[96], s = a;
    for (int i = 0; i < 7; ++i) {  // the eight columns
        a = subvec_shflror1(a);
        s = s + a;
    }
    s = rsqrt(s * (1.0f / n) + RMS_EPS);
    for (int p = 0; p < n / 32; ++p) dst_reg[p] = vFloat(dst_reg[p]) * s * dst_reg[32 + p];
}
}  // namespace ckernel::sfpu
#endif

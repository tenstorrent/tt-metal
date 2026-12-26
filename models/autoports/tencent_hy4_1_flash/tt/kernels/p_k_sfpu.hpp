// Prefill sliding-window attention, SFPU, on the pack thread. DEST tile t is planes 32 t .. 32 t + 31: plane 16 f + 2 g + o of a tile = face row f (0, 1:
// rows 0-15, 16-31), 8 more for the right face, group g of 4 rows, even or odd columns.
#pragma once
#ifdef TRISC_PACK
#include <utility>
#include "sfpi.h"
#include "ckernel_sfpu_exp.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
namespace ckernel::sfpu {
using namespace sfpi;
inline void next_tile() {  // 64 rows of DEST
    for (int i = 0; i < 8; ++i) TTI_INCRWC(p_setrwc::CR_D, 8, 0, 0);
}
#define TILES(name, body, n)                                      \
    inline void name() {                                          \
        for (int t = 0; t < n; ++t) {                             \
            each<body>(std::make_integer_sequence<int, 32>{});    \
            next_tile();                                          \
        }                                                         \
    }
template <template <int> class F, int... p>
sfpi_inline void each(std::integer_sequence<int, p...>) { (F<p>::run(), ...); }
#define PLANES(name, body, n) inline void name() { each<body>(std::make_integer_sequence<int, n>{}); }
#define RUN static sfpi_inline void run()
constexpr int group_of(int p) { return p % 8 / 2 + p / 16 * 4; }       // of the rows of plane p, 0-7
constexpr int plane_of(int g) { return g / 4 * 16 + g % 4 * 2; }        // first plane of a group
constexpr int quarter_of(int p) { return p % 2 + p % 16 / 8 * 2; }      // which 8 of the 32 columns
constexpr float LOG2E_16 = 1.4426950216293334961f / 16;
// rounded to nearest with 24 - K significant bits
template <int K>
sfpi_inline vFloat keep(vFloat v) {
    vFloat c = v * (float)((1 << K) + 1);
    vFloat d = c - v;
    return c - d;
}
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
// 2^x for x in [-127, 128)
sfpi_inline vFloat exp2_(vFloat x) {
    vFloat z = sfpi::max(x + 127.0f, 0.0f);
    z = as<vFloat>(_float_to_int32_for_exp_21f_(z));
    vInt e = exexp(z, ExponentMode::Biased);
    vMag m = exman(z);
    vFloat f = convert<vFloat>(m, RoundMode::Nearest);
    f = (f * vConstFloatPrgm2 + vConstFloatPrgm1) * f + vConstFloatPrgm0;
    return setexp(f, e);
}
inline void constants() {
    vConstFloatPrgm0 = EXP_21F_C0;
    vConstFloatPrgm1 = EXP_21F_C1;
    vConstFloatPrgm2 = EXP_21F_C2;
}
// tiles 0-2 -> tile 3: per row the sum of the squares, in all columns of the group's first plane
template <int g> struct squares_ { RUN {
    constexpr int p = plane_of(g);
    vFloat s = 0.0f, x;
    x = dst_reg[p]; s = x * x + s; x = dst_reg[p + 1]; s = x * x + s; x = dst_reg[p + 8]; s = x * x + s; x = dst_reg[p + 9]; s = x * x + s;
    x = dst_reg[32 + p]; s = x * x + s; x = dst_reg[33 + p]; s = x * x + s; x = dst_reg[40 + p]; s = x * x + s; x = dst_reg[41 + p]; s = x * x + s;
    x = dst_reg[64 + p]; s = x * x + s; x = dst_reg[65 + p]; s = x * x + s; x = dst_reg[72 + p]; s = x * x + s; x = dst_reg[73 + p]; s = x * x + s;
    dst_reg[96 + p] = colsum_(s);
} };
PLANES(squares, squares_, 8)
// tile 0 = the sums -> 1 / rms; rows from `n` on: 0
template <int... g>
inline void inverse_rms_(float part, int n, std::integer_sequence<int, g...>) {
    (([&]() __attribute__((always_inline)) {
        vFloat s = rsqrt(vFloat(dst_reg[plane_of(g)]) * part + 1e-5f);
        v_if((vConstTileId >> 4) >= n - 4 * g) { s = 0.0f; }
        v_endif;
        dst_reg[plane_of(g)] = s;
    }()), ...);
}
inline void inverse_rms(float part, int n) { inverse_rms_(part, n, std::make_integer_sequence<int, 8>{}); }
// tiles 0, 1 times tile 3 (1 / rms) times the weights of tile 2: plane 4 t + quarter of columns, t = tile % 8. The pair's 8 weight planes
// go to the front first, so there is one copy of the long code.
template <int p, int K>
sfpi_inline void scale_plane() {
    constexpr int t = p / 32, q = p % 32;
    vFloat v = vFloat(dst_reg[p]) * dst_reg[96 + plane_of(group_of(q))] * dst_reg[64 + 4 * t + quarter_of(q)];
    if constexpr (K == 16) dst_reg[p] = nearest16(v);
    else dst_reg[p] = keep<K>(v);
}
template <int K, int... p>
sfpi_inline void scale_all(std::integer_sequence<int, p...>) { (scale_plane<p, K>(), ...); }
template <int T, int... p>
sfpi_inline void front(std::integer_sequence<int, p...>) { ((dst_reg[64 + p] = vFloat(dst_reg[64 + 4 * T + p])), ...); }
template <int K>
inline void scale(uint32_t t) {
    using S = std::make_integer_sequence<int, 8>;
    if (t == 2) front<2>(S{});
    else if (t == 4) front<4>(S{});
    else if (t == 6) front<6>(S{});
    scale_all<K>(std::make_integer_sequence<int, 64>{});
}
inline void scale_q(uint32_t t) { scale<17>(t); }  // 7 bits: SrcB of a two-phase matmul
inline void scale_k(uint32_t t) { scale<16>(t); }
// tile 0 = 32 of the 64 rotary values, tile 1 = cos (even columns), sin (odd), tile 3: 1 / rms, only its zeros matter
// -> tile 0 rotated, bf16; tile 1 the rest, bf16; tile 2 the value with 10 bits
template <int o>
sfpi_inline void split3(vFloat v) {
    dst_reg[64 + o] = keep<14>(v);
    vFloat h = nearest16(v);
    dst_reg[o] = h;
    dst_reg[32 + o] = nearest16(v - h);
}
template <int i> struct rope_k_ { RUN {
    constexpr int p = 2 * i;
    vFloat x = dst_reg[p], y = dst_reg[p + 1], c = dst_reg[32 + p], s = dst_reg[33 + p];
    v_if(vFloat(dst_reg[96 + plane_of(group_of(p))]) == 0.0f) { c = 0.0f; s = 0.0f; }
    v_endif;
    vFloat a = x * c - y * s;
    y = y * c + x * s;
    dst_reg[p + 1] = y;
    split3<p>(a);
    split3<p + 1>(dst_reg[p + 1]);
} };
PLANES(rope_k, rope_k_, 16)
template <int p> struct join_ { RUN { dst_reg[64 + p] = keep<14>(vFloat(dst_reg[p]) + dst_reg[32 + p]); } };
PLANES(join, join_, 32)
// tiles 0, 1 = the query's rotary values, tiles 2, 3 = cos, sin -> rotated, scaled, 11 bits
template <int i> struct rope_q_ { RUN {
    constexpr int p = 2 * i;
    vFloat x = dst_reg[p], y = dst_reg[p + 1], c = dst_reg[64 + p], s = dst_reg[65 + p];
    vFloat a = x * c - y * s;
    y = y * c + x * s;
    dst_reg[p] = keep<13>(a * LOG2E_16);
    dst_reg[p + 1] = keep<13>(y * LOG2E_16);
} };
PLANES(rope_q, rope_q_, 32)
template <int p> struct plain_q_ { RUN { dst_reg[p] = keep<17>(vFloat(dst_reg[p]) * LOG2E_16); } };
TILES(plain_q4, plain_q_, 4)
TILES(plain_q2, plain_q_, 2)
// Two planes at once, in L0-L2 and L3-L5, so that no instruction waits for the result of the one before it (exp2_ in this order).
template <int z, int e, int f>
__attribute__((always_inline)) inline void exp_front() {  // z = x + 127 > 0 -> exponent and mantissa of 2^x apart
    TTI_SFPEXEXP(0, z, e, 0); TTI_SFPEXEXP(0, z + 3, e + 3, 0);
    TTI_SFPEXMAN(0, z, z, 0); TTI_SFPEXMAN(0, z + 3, z + 3, 0);
    TTI_SFPSHFT(0, e, z, 0); TTI_SFPSHFT(0, e + 3, z + 3, 0);
    TTI_SFPEXEXP(0, z, e, 1); TTI_SFPEXEXP(0, z + 3, e + 3, 1);
    TTI_SFPEXMAN(0, z, z, 1); TTI_SFPEXMAN(0, z + 3, z + 3, 1);
    TTI_SFPCAST(z, z, 0); TTI_SFPCAST(z + 3, z + 3, 0);
    TTI_SFPMAD(z, 14, 13, f, 0); TTI_SFPMAD(z + 3, 14, 13, f + 3, 0);
    TTI_SFPMAD(f, z, 12, f, 0); TTI_SFPMAD(f + 3, z + 3, 12, f + 3, 0);
    TTI_SFPSETEXP(0, f, e, 0); TTI_SFPSETEXP(0, f + 3, e + 3, 0);
}
template <int from, int... p>  // planes 2 p and 2 p + 1 of a tile through the `len` recorded instructions
__attribute__((always_inline)) inline void pairs(uint32_t len, std::integer_sequence<int, p...>) {
    (([&]() __attribute__((always_inline)) {
        TTI_SFPLOAD(0, 0, 7, 4 * p);
        TTI_SFPLOAD(3, 0, 7, 4 * p + 2);
        TT_REPLAY(0, len, 0, 0);
        TTI_SFPSTORE(from, 0, 7, 4 * p);
        TTI_SFPSTORE(from + 3, 0, 7, 4 * p + 2);
    }()), ...);
}
__attribute__((noinline)) inline void sigmoid4() {
    TTI_SFPLOADI(6, 0, 0x42FE);  // 127
    TTI_SFPLOADI(7, 10, 0xAA3B);  // -log2(e)
    TTI_SFPLOADI(7, 8, 0xBFB8);
    load_replay_buf(0, 30, []() __attribute__((always_inline)) {
        TTI_SFPMAD(0, 7, 6, 0, 0); TTI_SFPMAD(3, 7, 6, 3, 0);
        exp_front<0, 1, 2>();
        TTI_SFPMAD(1, 10, 10, 1, 0); TTI_SFPMAD(4, 10, 10, 4, 0);
        TTI_SFPARECIP(0, 1, 2, 0); TTI_SFPARECIP(0, 4, 5, 0);
        TTI_SFPMAD(1, 2, 10, 1, 1); TTI_SFPMAD(4, 5, 10, 4, 1);  // 1 - x y
        TTI_SFPMAD(2, 1, 2, 2, 0); TTI_SFPMAD(5, 4, 5, 5, 0);
        TTI_SFP_STOCH_RND(0, 0, 9, 2, 2, 1); TTI_SFP_STOCH_RND(0, 0, 9, 5, 5, 1);
    });
    for (uint32_t t = 0; t < 4; ++t) {
        pairs<2>(30, std::make_integer_sequence<int, 16>{});
        next_tile();
    }
}
template <int p> struct round_ { RUN { dst_reg[p] = nearest16(dst_reg[p]); } };
TILES(round4, round_, 4)
template <int p> struct ones_ { RUN { dst_reg[p] = 1.0f; } };
PLANES(ones, ones_, 32)
template <int p> struct zeros_ { RUN { dst_reg[p] = 0.0f; } };
PLANES(zeros, zeros_, 32)
// The exponentials are in0: only 7 bits count. So half of the 7th is added, relative to the middle of [1, 2), and the rest cut off.
constexpr float HALF7 = 1.0f / 185;
// 2^x. lo: tile index of the window's oldest tile (column > row is inside) or -1, hi: of the newest (column <= row) or -1
template <int EDGE, int q>
sfpi_inline void exp_plane() {
    constexpr int d = q % 2 + q % 16 / 8 * 16 - 4 * group_of(q);
    vFloat y = exp2_(dst_reg[q]);
    y = y * HALF7 + y;
    if constexpr (EDGE == 1) {
        v_if((vConstTileId & 15) - (vConstTileId >> 4) + d <= 0) { y = 0.0f; }
        v_endif;
    }
    if constexpr (EDGE == 2) {
        v_if((vConstTileId & 15) - (vConstTileId >> 4) + d > 0) { y = 0.0f; }
        v_endif;
    }
    dst_reg[q] = y;
}
template <int EDGE, int... p>
sfpi_inline void exp_tile(std::integer_sequence<int, p...>) { (exp_plane<EDGE, p>(), ...); }
__attribute__((noinline)) inline void exps_inside(uint32_t from, uint32_t to) {
    TTI_SFPLOADI(7, 0, 0x3BB1);  // HALF7
    load_replay_buf(0, 24, []() __attribute__((always_inline)) {
        TTI_SFPADDI(0x42FE, 0, 0); TTI_SFPADDI(0x42FE, 3, 0);
        TTI_SFPSWAP(0, 0, 9, 1); TTI_SFPSWAP(0, 3, 9, 1);
        exp_front<0, 1, 2>();
        TTI_SFPMAD(1, 7, 1, 1, 0); TTI_SFPMAD(4, 7, 4, 4, 0);
    });
    for (uint32_t t = from; t < to; ++t) {
        pairs<1>(24, std::make_integer_sequence<int, 16>{});
        next_tile();
    }
}
// lo is the first of the n tiles, hi the last
inline void exps(uint32_t n, uint32_t lo, uint32_t hi) {
    using S = std::make_integer_sequence<int, 32>;
    const uint32_t a = lo < n, b = hi < n ? n - 1 : n;
    if (a) exp_tile<1>(S{}), next_tile();
    if (b > a) exps_inside(a, b);
    if (b < n) exp_tile<2>(S{});
}
// tile 3 = the row sums in all columns -> 1 / (sum + bias), in the first plane of each group; tiles 0-2 gates times that
template <int g>
sfpi_inline void recip_group(float bias) {
    constexpr int p = plane_of(g);
    vFloat s = vFloat(dst_reg[96 + p]) + bias;
    vFloat y = approx_recip(s);
    y = y * (2.0f - s * y);
    y = y * (2.0f - s * y);
    dst_reg[96 + p] = y;
}
template <int p> struct by3_ { RUN { dst_reg[p] = nearest16(vFloat(dst_reg[p]) * dst_reg[96 + plane_of(group_of(p % 32))]); } };
template <int... g>
sfpi_inline void recip_groups(float bias, std::integer_sequence<int, g...>) { (recip_group<g>(bias), ...); }
inline void recips(float bias) { recip_groups(bias, std::make_integer_sequence<int, 8>{}); }
inline void gates3() { each<by3_>(std::make_integer_sequence<int, 96>{}); }
// tiles 0, 1 times tiles 2, 3
template <int p> struct times_ { RUN { dst_reg[p] = nearest16(vFloat(dst_reg[p]) * dst_reg[64 + p]); } };
TILES(times2, times_, 2)
#undef PLANES
#undef TILES
#undef RUN
}  // namespace ckernel::sfpu
#endif

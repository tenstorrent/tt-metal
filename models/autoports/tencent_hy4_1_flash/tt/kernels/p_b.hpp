// Prefill, layer boundary: one tile row of tokens (32), BN hidden tiles and the four streams of them on this core; BM cores per
// tile row, the first is the root of the three reductions. Offsets from the arena's address come as defines:
// B_PART bf16, with B_PART8 bfp8 [4 chips][BN]  B_RES fp32 [4 streams][BN] (the residual, stays)  B_WN fp32 [BN]: vectors output norm, next input norm  B_F bf16 [BN][4 streams]  B_OS, B_X fp32 [BN]  B_V bf16 [BN][4]  B_OUT bf16 [BN]
// B_K constants of the root, one tile; B_S small tiles and message slots.
//
// Scalars per token travel in SFPU planes (4 rows x 8 columns): plane r = tokens 4 r .. 4 r + 3, the value repeated in all columns.
#pragma once
#include <cstdint>
constexpr uint32_t T32 = 4096, T16 = 2048, HT = 96;
// B_PP: PRE, POST (the next update's weights: stays). Inside B_S: Q sums over the core's hidden tiles, MSG to the root, SCALE, RES the root's
// results, SLOTS members' messages (root)
constexpr uint32_t S_PRE = B_PP, B_POST = B_PP + T32, S_Q = B_S, S_MSG = B_S + T32, S_SCALE = B_S + 2 * T32, S_RES = B_S + 3 * T32, S_SLOTS = B_S + 5 * T32;
// counters in the control block
enum : uint32_t { BC_GOT = 0x100, BC_DONE = 0x110, BC_STAMP = 0x140 };
// formats only: C_F32 (to dst), C_B16, C_FW, C_O32, C_O16. Handshakes: H_MSG, H_GO (root: messages are in), H_RED (root: reduced), H_RET, H_L1, H_PAR
#ifdef B_PART8
constexpr uint32_t C_PART = 5, TPART = 1088;  // the chips' parts of the output are bfp8
#else
constexpr uint32_t C_PART = 1, TPART = T16;
#endif
constexpr uint32_t C_F32 = 0, C_B16 = 1, C_FW = 2, C_O32 = 3, C_O16 = 4, H_MSG = 8, H_GO = 9, H_RED = 10, H_RET = 11, H_L1 = 12, H_PAR = 13;
// FUSED, one program with both of its exchanges (p_be_rd.cpp): H_IN the four parts are here, H_FIN the next input is in L1
constexpr uint32_t H_IN = 14, H_FIN = 15;
constexpr uint32_t MSG_BYTES[3] = {1024, 2048, 1024}, RET_BYTES[3] = {1024, 2 * T32, 1024}, RET_AT[3] = {S_SCALE, S_PRE, S_SCALE};
inline volatile uint32_t* W32(uint32_t a) { return reinterpret_cast<volatile uint32_t*>(a); }

#ifdef TRISC_MATH
#include "p_sfpu.hpp"
namespace ckernel::sfpu {
// tiles 0-3 the chips' parts -> 0 = o, 1 = o^2
template <int p> struct sum_parts_ { static sfpi_inline void run() {
    vFloat o = vFloat(dst_reg[p]) + dst_reg[32 + p];
    o = o + dst_reg[64 + p];
    o = o + dst_reg[96 + p];
    dst_reg[p] = o;
    dst_reg[32 + p] = o * o;
} };
PLANES(sum_parts, 32)
// tile 0 -> planes 0-7 of tile 1: sums over the row
template <int r> struct row_sums_ { static sfpi_inline void run() {
    constexpr int p = r / 4 * 16 + r % 4 * 2;
    vFloat a = vFloat(dst_reg[p]) + dst_reg[p + 1];
    a = a + dst_reg[p + 8];
    a = a + dst_reg[p + 9];
    dst_reg[32 + r] = colsum_(a);
} };
PLANES(row_sums, 8)
// tiles 0.. hold four members' planes 0-7 each -> tile 0: rsqrt(mean square)
template <int r, int... m>
sfpi_inline void scale_row(std::integer_sequence<int, m...>) {
    vFloat s = 0.0f;
    ((s = s + dst_reg[m * 8 + r]), ...);
    dst_reg[r] = rsqrt(s * (1.0f / 3072.0f) + RMS_EPS);
}
template <int r> struct scales_ { static sfpi_inline void run() { scale_row<r>(std::make_integer_sequence<int, BM>{}); } };
PLANES(scales, 8)
// 0 = o, 1-4 = s_i, 5 = output norm, 6 = post (plane 8 i + r), 7 = scale -> 1-4 = s_i + post_i a, 0 = their squares' sum
template <int p, int i>
sfpi_inline vFloat add_one(vFloat a, vFloat q) {
    vFloat s = a * dst_reg[192 + 8 * i + row_of(p)] + dst_reg[32 * (i + 1) + p];
    dst_reg[32 * (i + 1) + p] = s;
    return s * s + q;
}
template <int p> struct update_ { static sfpi_inline void run() {
    vFloat a = vFloat(dst_reg[p]) * dst_reg[160 + vec(0, p)];
    a = a * dst_reg[224 + row_of(p)];
    vFloat q = 0.0f;
    q = add_one<p, 0>(a, q);
    q = add_one<p, 1>(a, q);
    q = add_one<p, 2>(a, q);
    q = add_one<p, 3>(a, q);
    dst_reg[p] = q;
} };
PLANES(update, 32)
// fp32 -> bf16 to nearest, so that the packer has nothing left to round
template <int p> struct to_bf16_ { static sfpi_inline void run() { dst_reg[p] = nearest16(dst_reg[p]); } };
PLANES(to_bf16, 128)
// tile 0 = the products with F in columns 0-7, tile 1 = squares -> planes 0-15 of tile 2: columns 0-7 products, 8-15 the squares' sum
template <int r> struct mix_message_ { static sfpi_inline void run() {
    constexpr int p = r / 4 * 16 + r % 4 * 2;
    vFloat a = vFloat(dst_reg[32 + p]) + dst_reg[33 + p];
    a = a + dst_reg[40 + p];
    a = a + dst_reg[41 + p];
    a = colsum_(a);
    vFloat e = a;
    v_if((vConstTileId & 14) < 8) { a = dst_reg[p]; e = dst_reg[p + 1]; }
    v_endif;
    dst_reg[64 + 2 * r] = a;
    dst_reg[65 + 2 * r] = e;
} };
PLANES(mix_message, 8)
// tiles 0-5, two members each, added to planes 0-15 of tile 7
template <int q, int... m>
sfpi_inline void mix_add_(std::integer_sequence<int, m...>) {
    vFloat s = dst_reg[224 + q];
    ((s = s + dst_reg[m * 16 + q]), ...);
    dst_reg[224 + q] = s;
}
template <int q> struct mix_add12_ { static sfpi_inline void run() { mix_add_<q>(std::make_integer_sequence<int, 12>{}); } };
template <int q> struct mix_add6_ { static sfpi_inline void run() { mix_add_<q>(std::make_integer_sequence<int, 6>{}); } };
template <int q> struct mix_zero_ { static sfpi_inline void run() { dst_reg[224 + q] = 0.0f; } };
PLANES(mix_add12, 16)
PLANES(mix_add6, 16)
PLANES(mix_zero, 16)
// tile 7 = sums, tile 6 = constants (planes 0, 1 scales, 2, 3 bases; even, odd columns) -> tile 0 pre, tile 1 post, plane 8 i + r
template <int to>
sfpi_inline void one_column(vFloat y, int col) {
    v_if((vConstTileId & 14) != col) { y = 0.0f; }
    v_endif;
    dst_reg[to] = colsum_(y);
}
template <int r, int odd>
sfpi_inline void weights_half(vFloat c) {
    vFloat y = sigmoid32(vFloat(dst_reg[224 + 2 * r + odd]) * c * dst_reg[192 + odd] + dst_reg[194 + odd]);
    v_if((vConstTileId & 14) >= 4) { y = y * 2.0f; }
    v_endif;
    y = y + HC_EPS;
    dst_reg[64] = y;
    one_column<8 * odd + r>(dst_reg[64], 0);
    one_column<8 * (2 + odd) + r>(dst_reg[64], 2);
    one_column<32 + 8 * odd + r>(dst_reg[64], 4);
    one_column<32 + 8 * (2 + odd) + r>(dst_reg[64], 6);
}
template <int r> struct weights_ { static sfpi_inline void run() {
    vFloat s = dst_reg[224 + 2 * r];
    v_if((vConstTileId & 14) != 8) { s = 0.0f; }
    v_endif;
    dst_reg[65] = rsqrt(colsum_(s) * (1.0f / 12288.0f) + RMS_EPS);
    weights_half<r, 0>(dst_reg[65]);
    weights_half<r, 1>(dst_reg[65]);
} };
PLANES(weights, 8)
// 0-3 = s_i, 4 = pre, 5 = next input norm -> 0 = x w, 1 = x^2
template <int p> struct collapse_ { static sfpi_inline void run() {
    constexpr int r = row_of(p);
    vFloat x = vFloat(dst_reg[p]) * dst_reg[128 + r];
    x = vFloat(dst_reg[32 + p]) * dst_reg[136 + r] + x;
    x = vFloat(dst_reg[64 + p]) * dst_reg[144 + r] + x;
    x = vFloat(dst_reg[96 + p]) * dst_reg[152 + r] + x;
    dst_reg[32 + p] = x * x;
    dst_reg[p] = x * dst_reg[160 + vec(1, p)];
} };
PLANES(collapse, 32)
// 0 = x w, 1 = scale -> bf16
template <int p> struct finish_ { static sfpi_inline void run() { dst_reg[p] = nearest16(vFloat(dst_reg[p]) * dst_reg[32 + row_of(p)]); } };
PLANES(finish, 32)
}  // namespace ckernel::sfpu
#endif

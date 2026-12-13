// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// aten_unary — SFPU bodies (math thread). Included by aten_unary_compute.cpp after the op's LLK headers; the op's
// ATEN_UNARY_OP_<NAME> define selects which per-op pieces compile.
//
// Perf 1 (perf tournament, changelog.md "Perf 1"): every body is a per-face function (ITERATIONS rows) that the compute
// kernel runs through SFPU_UNARY_CALL(..., Mode), so it serves tile units (RC), half units (R) and quarter units
// (None = face 0) alike, and the bf16 round-to-nearest-even (RNE) is part of the op's own SFPU element:
// - RNE helpers: fp32 -> bf16 round to nearest, ties to even, on a register (bits + 0x7FFF + lsb, low half cleared,
//   kept as fp32 so the packer's conversion is exact). torch rounds a bf16 result once, ties to even; the packer rounds
//   ties away and SFPSTOCHRND's round-nearest does too (measured on a 1M-pattern fp32 probe), so this five-integer-op
//   sequence is the floor. Its constants sit in Prgm1 / Prgm2 when the op's init leaves them free, in ordinary LREGs
//   otherwise, never in a register the op's init owns.
// - aten_unary_row_rne: the op LLK's own per-row inline body (same function, same template arguments as its calculate_*
//   loop) with the RNE applied in-register before the store (sqrt, rsqrt, log, tanh, square).
// - aten_unary_rne_bf16_pass: the RNE as a second pass over the op's faces, inside the op's element (reciprocal, sin,
//   cos: no inline per-row body to attach it to).
// - rewritten bodies (gelu_tanh, exp, erf): the same functions at the same precision with fewer math-thread cycles per
//   row (constants held in registers, shorter dependency chains, cheaper division, guards the op makes dead dropped).
//   Blackhole's SFPU issues one instruction per cycle and stalls one cycle when an instruction reads the result of the
//   MAD-class instruction just before it, so a row costs (#instructions + #MAD-to-consumer pairs) cycles.
// - Perf 2 (perf tournament round 2) rewritten bodies, raw TTI, one per op for both dtypes (RNE flag): silu and sigmoid
//   (the exp(-|x|) form, no overflow guard, the second Newton step folded into the product) and gelu (the LLK's exact
//   erf form bit for bit, two rows per step, its coefficients in a per-unit DEST table).
// - ITERATIONS (Perf 2 row_scope): every body is a template on its rows per face; the compute kernel passes RI (CT arg
//   3), the SFPU iterations covering a decode tile's valid rows (8 = the whole face).
//
// Raw LLK justification (do not "fix" back to the kernel_lib structs: each replacement is a measured win, changelog.md
// Perf 1 and its Helper bypasses table):
// - ckl::Typecast<Float32, Float16_b> (the bf16 RNE as its own chain element) cannot be composed into the op's element:
//   its init programs Prgm0..2 + ADDR_MOD_6, the same registers every exact op init programs, so the two-element chain
//   re-ran both inits every tile and paid a second, non-unrolled SFPU pass. Fused: -3..-12% on the 13 bf16
//   rounding ops.
// - ckl::Exp / ckl::Erf / gelu_tanh_tile expose no way to keep a constant in a register across a face or to drop a
//   guard the composite op makes dead; the rewrites: gelu_tanh -10.4%, exp -8.9%, erf -8.7% over the fused LLK body.
//   gelu_tanh is raw TTI because sfpi gives no control over instruction order or register allocation, and its whole
//   gain over the sfpi form (8060 -> 7702 ns) is the removed MAD-shadow stalls.
// - the kernel_lib unary structs call *_tile(), which hardcodes VectorMode::RC, so none can run on a sub-tile unit.
// - Perf 2: silu_tile / ckl::Silu (R7's sfpi element), sigmoid_tile / ckl::Sigmoid (+ InLoopRne) and gelu_tile<false>
//   (+ the RNE pass) replaced by raw-TTI bodies: sfpi exposes no instruction order / register allocation (the sfpi form
//   of the same exp(-|x|) silu measured flat, 6486 vs 6481-6528 ns), no DEST-resident constants and no coefficient
//   shared by two rows (gelu's sfpi form: 74 instructions + 4 stalls per row). silu bf16 (1,128,3072) 6505 -> 5648 ns,
//   sigmoid bf16 (2,3,64,512) 4039 -> 3694, gelu bf16 (3,50,200) 4646 -> 3778-3824, gelu bf16 (1,128,3072) 9844 ->
//   6964.
//
// sfpi note: LREG11 cannot hold a programmable constant from sfpi code (the compiler folds reads of it as -1.0).

#include <limits>
#include <utility>  // std::integer_sequence (gelu's row pairs, DEST table)

// In-loop RNE placement per op (aten_unary_row_rne's ConstMode / Unroll8; global scope: the element structs that read
// them compile on all three TRISCs). Ops without an in-loop element: 0 / false, unused.
#if defined(ATEN_UNARY_OP_SQRT) || defined(ATEN_UNARY_OP_RSQRT)
constexpr int aten_unary_rne_consts = 0;  // 0x7FFF hoisted in an LREG (their inits own Prgm0..2)
constexpr bool aten_unary_rne_unroll8 = true;
#elif defined(ATEN_UNARY_OP_LOG)
constexpr int aten_unary_rne_consts = 2;  // per row: the body holds every LREG
constexpr bool aten_unary_rne_unroll8 = true;
#elif defined(ATEN_UNARY_OP_TANH)
constexpr int aten_unary_rne_consts = 2;
constexpr bool aten_unary_rne_unroll8 = false;
#elif defined(ATEN_UNARY_OP_SQUARE)
constexpr int aten_unary_rne_consts = 1;  // Prgm1 / Prgm2: its init programs at most Prgm0
constexpr bool aten_unary_rne_unroll8 = true;
#else
constexpr int aten_unary_rne_consts = 0;
constexpr bool aten_unary_rne_unroll8 = false;
#endif

#ifdef TRISC_MATH
namespace ckernel::sfpu {

// ============================================================================================ bf16 RNE
// fp32 -> bf16 round to nearest, ties to even, on a register; constants as operands (LREG or Prgm).
sfpi_inline sfpi::vFloat aten_unary_rne_bf16(sfpi::vFloat in, sfpi::vUInt half_m1, sfpi::vUInt hi_mask) {
    sfpi::vUInt bits = sfpi::as<sfpi::vUInt>(in);
    sfpi::vUInt lsb = (bits << 15) >> 31;  // bit 16: the bf16 LSB, the tie-breaker
    bits = bits + half_m1;
    bits = bits + lsb;
    bits = bits & hi_mask;
    return sfpi::as<sfpi::vFloat>(bits);
}
// Same, constants materialised per row (bodies that hold every LREG).
sfpi_inline sfpi::vFloat aten_unary_rne_bf16_perrow(sfpi::vFloat in) {
    const sfpi::vUInt half_m1 = 0x7fff;
    const sfpi::vUInt hi_mask = 0xffff0000;
    return aten_unary_rne_bf16(in, half_m1, hi_mask);
}
// Same with one constant: the low half cleared by two shifts (one LREG fewer live; log, tanh hold every other LREG).
sfpi_inline sfpi::vFloat aten_unary_rne_bf16_shiftmask(sfpi::vFloat in) {
    sfpi::vUInt bits = sfpi::as<sfpi::vUInt>(in);
    sfpi::vUInt lsb = (bits << 15) >> 31;
    const sfpi::vUInt half_m1 = 0x7fff;
    bits = bits + half_m1;
    bits = bits + lsb;
    bits = (bits >> 16) << 16;
    return sfpi::as<sfpi::vFloat>(bits);
}
// Constants in Prgm1 / Prgm2 (the element's init calls aten_unary_round_bf16_init; only for ops whose init leaves them
// free: square, sigmoid, exp, silu).
sfpi_inline sfpi::vFloat aten_unary_round_bf16_rne(sfpi::vFloat in) {
    return aten_unary_rne_bf16(
        in, sfpi::as<sfpi::vUInt>(sfpi::vConstIntPrgm1), sfpi::as<sfpi::vUInt>(sfpi::vConstIntPrgm2));
}
inline void aten_unary_round_bf16_init() {
    sfpi::vConstIntPrgm1 = 0x7fff;
    sfpi::vConstIntPrgm2 = 0xffff0000;
}

// The RNE as a pass over one face (the op's element runs it after the op's own SFPU call): constants loaded once per
// face into ordinary LREGs (no Prgm register: the op's constants survive, so the element's init is the op's alone and
// the chain runs it once), rows unrolled (the LLK typecast loop is `unroll 0`: unrolling alone measured -3%).
template <int ITERATIONS>
inline void aten_unary_rne_bf16_pass() {
    const sfpi::vUInt half_m1 = 0x7fff;
    const sfpi::vUInt hi_mask = 0xffff0000;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        const sfpi::vFloat v = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = aten_unary_rne_bf16(v, half_m1, hi_mask);
        sfpi::dst_reg++;
    }
}

// In-loop RNE: Body::f is the op LLK's own per-row inline body. ConstMode: 0 = 0x7FFF hoisted in an LREG for the face
// (mask one SFPLOADI per row), 1 = Prgm1 / Prgm2 (aten_unary_round_bf16_init), 2 = per row with the shift mask (bodies
// that hold every LREG: log, tanh fail to compile with a hoisted LREG). Unroll8 mirrors the op loop's own pragma.
#define ATEN_UNARY_ROW_RNE_PRGM                                   \
    {                                                             \
        const sfpi::vFloat x = sfpi::dst_reg[0];                  \
        sfpi::dst_reg[0] = aten_unary_round_bf16_rne(Body::f(x)); \
        sfpi::dst_reg++;                                          \
    }
#define ATEN_UNARY_ROW_RNE_PERROW                                     \
    {                                                                 \
        const sfpi::vFloat x = sfpi::dst_reg[0];                      \
        sfpi::dst_reg[0] = aten_unary_rne_bf16_shiftmask(Body::f(x)); \
        sfpi::dst_reg++;                                              \
    }
#define ATEN_UNARY_ROW_RNE_LREG                                               \
    {                                                                         \
        const sfpi::vFloat x = sfpi::dst_reg[0];                              \
        const sfpi::vUInt hi_mask = 0xffff0000;                               \
        sfpi::dst_reg[0] = aten_unary_rne_bf16(Body::f(x), half_m1, hi_mask); \
        sfpi::dst_reg++;                                                      \
    }
template <class Body, int ConstMode, bool Unroll8, int ITERATIONS>
inline void aten_unary_row_rne() {
    if constexpr (ConstMode == 2) {
        if constexpr (Unroll8) {
#pragma GCC unroll 8
            for (int d = 0; d < ITERATIONS; d++) {
                ATEN_UNARY_ROW_RNE_PERROW
            }
        } else {
            for (int d = 0; d < ITERATIONS; d++) {
                ATEN_UNARY_ROW_RNE_PERROW
            }
        }
    } else if constexpr (ConstMode == 1) {
        if constexpr (Unroll8) {
#pragma GCC unroll 8
            for (int d = 0; d < ITERATIONS; d++) {
                ATEN_UNARY_ROW_RNE_PRGM
            }
        } else {
            for (int d = 0; d < ITERATIONS; d++) {
                ATEN_UNARY_ROW_RNE_PRGM
            }
        }
    } else {
        const sfpi::vUInt half_m1 = 0x7fff;
        if constexpr (Unroll8) {
#pragma GCC unroll 8
            for (int d = 0; d < ITERATIONS; d++) {
                ATEN_UNARY_ROW_RNE_LREG
            }
        } else {
            for (int d = 0; d < ITERATIONS; d++) {
                ATEN_UNARY_ROW_RNE_LREG
            }
        }
    }
}
#undef ATEN_UNARY_ROW_RNE_PRGM
#undef ATEN_UNARY_ROW_RNE_PERROW
#undef ATEN_UNARY_ROW_RNE_LREG

// Per-op row bodies and RNE placement for aten_unary_row_rne (Body::f = the LLK's own inline body, with the template
// arguments its calculate_* loop passes).
#if defined(ATEN_UNARY_OP_SQRT)
struct AtenUnaryRowBody {  // calculate_sqrt<APPROX, 8, fp32, FAST_APPROX = false>
    static sfpi_inline sfpi::vFloat f(sfpi::vFloat x) { return _calculate_sqrt_body_<APPROX, false, false>(x); }
};
#elif defined(ATEN_UNARY_OP_RSQRT)
// calculate_rsqrt -> _calculate_sqrt_internal_<APPROX, 8, fp32, RECIPROCAL = true, FAST = false>
struct AtenUnaryRowBody {
    static sfpi_inline sfpi::vFloat f(sfpi::vFloat x) { return _calculate_sqrt_body_<APPROX, true, false>(x); }
};
#elif defined(ATEN_UNARY_OP_LOG)
struct AtenUnaryRowBody {  // calculate_log<APPROX, fast = false, HAS_BASE_SCALING = false, fp32>(0)
    static sfpi_inline sfpi::vFloat f(sfpi::vFloat x) { return calculate_log_body<false, false, true, false>(x, 0); }
};
#elif defined(ATEN_UNARY_OP_TANH)
struct AtenUnaryRowBody {  // calculate_tanh<fast = false, fp32>: _sfpu_tanh_fp32_accurate_ (loop without pragma)
    static sfpi_inline sfpi::vFloat f(sfpi::vFloat x) { return _sfpu_tanh_fp32_accurate_(x); }
};
#elif defined(ATEN_UNARY_OP_SQUARE)
struct AtenUnaryRowBody {  // calculate_square<APPROX, fp32>: x * x (one SFPMAD)
    static sfpi_inline sfpi::vFloat f(sfpi::vFloat x) { return x * x; }
};
#endif

#if defined(ATEN_UNARY_OP_SILU) || defined(ATEN_UNARY_OP_SIGMOID)
// ============================================================================================ silu / sigmoid (Perf 2)
// perf_experiments/silu_body (silu v9, sigmoid). One body per op for both dtypes (RNE = bf16 output, rounded
// in-register). The exp(-|x|) form: a = min(|x|, 88), e = exp(-a) in (0, 1] by _sfpu_exp_fp32_accurate_'s own
// arithmetic (m = round(a log2 e) out of one MAD (+ 1.5 2^23), g = m ln2 - a two-part (Cody-Waite), the same degree-6
// polynomial, e = 2^-m p(g) with 2^-m built as integer bits 0x3F800000 - (m << 23)), so e never overflows and no
// overflow guard / v_if is needed; m = 127 (|x| >= 87.68) gives 2^-m = +0, e = 0:
//   silu(x)    = n / (1 + e), n = max(x, x e)  (x >= 0: x / (1 + e); x < 0: x e / (1 + e)), torch's -0.0 below -88.72;
//   sigmoid(x) = n / (1 + e), n = max(e, copysign(1, x)).
// The quotient: approx_recip + one Newton step, the second Newton step folded into the final product
// (y1 = n s1, q1 = 1 - den s1, res = y1 q1 + y1). Precision (perf_experiments/silu_body): silu bf16 changes 1 of the
// 65536 bf16 outputs inside the input contract vs R7's body (x = 5.9375, both roundings pass the golden rule), f32
// <= 5 ulp from the LLK and <= 3 ulp from correctly rounded (mean 0.40); sigmoid bf16 changes none, f32 <= 4 ulp from
// the LLK, <= 3 from correctly rounded. Special values: float32 silu(+inf) = +inf (a predicated x where x >= +inf: the
// folded Newton step would give inf 0), silu(-inf) = NaN, NaN -> NaN; sigmoid(+-inf) = 1 / 0, float32 sigmoid(NaN) =
// NaN (the clamp's SFPSWAP drops a NaN; a guard restores it). Finite inputs are identical in both paths, so bf16 ==
// RNE(f32) holds bit for bit (test_aten_unary_r7_debug.py).
// Registers: c5..c2 in L4..L7 for the face (8 SFPLOADI per face); Prgm0 = log2 e, Prgm1 / Prgm2 = the Cody-Waite pair
// (aten_unary_silu_init). Raw TTI: each MAD's shadow holds an independent instruction (x s, the c6 load, the x reload,
// the RNE constant loads), no SFPSWAP reads a MAD result issued right before it (Blackhole scoreboard erratum).
// Cost model 56 -> 44 SFPU cycles per row (silu bf16); measured silu bf16 (1,128,3072) 6505 -> 5648 ns, sigmoid bf16
// (2,3,64,512) 4039 -> 3694 ns.
constexpr float AU_SILU_LN2_HI = 6.93145752e-1f;  // Cody-Waite split of ln 2 (_sfpu_exp_fp32_accurate_'s, positive)
constexpr float AU_SILU_LN2_LO = 1.42860677e-6f;

// Face-resident polynomial constants c5..c2 in L4..L7 (8 SFPLOADI per face).
inline void aten_unary_silu_load_poly_consts() {
    TTI_SFPLOADI(4, 2, 0x2F6E);  // L4 = c5 = 8.37312452e-3 (0x3C092F6E)
    TTI_SFPLOADI(4, 8, 0x3C09);
    TTI_SFPLOADI(5, 2, 0xADAD);  // L5 = c4 = 4.16695364e-2 (0x3D2AADAD)
    TTI_SFPLOADI(5, 8, 0x3D2A);
    TTI_SFPLOADI(6, 2, 0xAA28);  // L6 = c3 = 1.66664720e-1 (0x3E2AAA28)
    TTI_SFPLOADI(6, 8, 0x3E2A);
    TTI_SFPLOADI(7, 2, 0xFFFB);  // L7 = c2 = 4.99999851e-1 (0x3EFFFFFB)
    TTI_SFPLOADI(7, 8, 0x3EFF);
}

// Prgm0 = log2 e, Prgm1 / Prgm2 = ln 2 (hi, lo): silu's and sigmoid's init.
inline void aten_unary_silu_init() {
    sfpi::vConstFloatPrgm0 = 1.442695f;
    sfpi::vConstFloatPrgm1 = AU_SILU_LN2_HI;
    sfpi::vConstFloatPrgm2 = AU_SILU_LN2_LO;
}
#endif

#if defined(ATEN_UNARY_OP_SILU)
template <bool RNE, int ITERATIONS>
inline void aten_unary_silu() {
    aten_unary_silu_load_poly_consts();
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        TTI_SFPLOAD(0, 0, ADDR_MOD_7, 0);  // L0 = x
        TTI_SFPABS(0, 0, 1, 1);            // L1 = |x|
        TTI_SFPLOADI(2, 0, 0x42B0);        // L2 = 88.0
        TTI_SFPSWAP(0, 2, 1, 1);           // L1 = a = min(|x|, 88)
        TTI_SFPLOADI(3, 0, 0x4B40);        // L3 = 1.5 * 2^23
        TTI_SFPMAD(1, 12, 3, 2, 0);        // L2 = t = a log2e + 1.5 2^23 (bits: 0x4B400000 + m)
        TTI_SFPNOP;                        // t's MAD shadow (no free register for anything useful)
        TTI_SFPMAD(2, 10, 3, 3, 2);        // L3 = mf = t - 1.5 2^23 = m
        TTI_SFPSHFT(23, 2, 2, 5);          // L2 = m << 23
        TTI_SFPMAD(3, 13, 1, 1, 2);        // L1 = g = m ln2_hi - a
        TTI_SFPIADD(0, 10, 2, 6);          // L2 = s = 0x3F800000 - (m << 23) = 2^-m (m = 127: +0)
        TTI_SFPMAD(3, 14, 1, 1, 0);        // L1 = g = m ln2_lo + g
        TTI_SFPLOADI(3, 1, 0x15A5);        // L3 = c6 = 1.37805939e-3 (fp16-exact)
        TTI_SFPMAD(3, 1, 4, 3, 0);         // L3 = c6 g + c5
        TTI_SFPMUL(0, 2, 9, 0, 0);         // L0 = xs = x s
        TTI_SFPMAD(3, 1, 5, 3, 0);         //      r g + c4
        TTI_SFPMAD(3, 1, 6, 3, 0);         //      r g + c3
        TTI_SFPMAD(3, 1, 7, 3, 0);         //      r g + c2
        TTI_SFPMAD(3, 1, 10, 3, 0);        //      y = r g + 1
        TTI_SFPMAD(3, 1, 10, 3, 0);        //      r = y g + 1 = exp(g)
        TTI_SFPLOAD(1, 0, ADDR_MOD_7, 0);  // L1 = x (g dead)
        TTI_SFPMUL(0, 3, 9, 0, 0);         // L0 = n1 = xs r = x e
        TTI_SFPMAD(3, 2, 10, 2, 0);        // L2 = den = r s + 1 = 1 + e
        TTI_SFPSWAP(0, 0, 1, 1);           // L0 = n = max(x e, x)
        TTI_SFPARECIP(0, 2, 3, 0);         // L3 = s0 ~ 1 / den
        TTI_SFPMAD(2, 3, 10, 1, 1);        // L1 = q0 = 1 - den s0
        TTI_SFPMAD(3, 1, 3, 3, 0);         // L3 = s1 = s0 q0 + s0
        if constexpr (RNE) {
            TTI_SFPLOADI(1, 2, 0x7FFF);  // L1 = 0x7FFF (q0 dead)
        } else {
            TTI_SFPLOAD(1, 0, ADDR_MOD_7, 0);  // L1 = x (q0 dead): the +inf fix below
        }
        TTI_SFPMAD(2, 3, 10, 2, 1);  // L2 = q1 = 1 - den s1
        TTI_SFPMUL(0, 3, 9, 0, 0);   // L0 = y1 = n s1
        if constexpr (RNE) {
            TTI_SFPLOADI(3, 0, 0xFFFF);  // L3 = 0xFFFF0000 (s1 dead)
        } else {
            TTI_SFPLOADI(3, 0, 0x7F80);  // L3 = +inf (s1 dead)
        }
        TTI_SFPMAD(0, 2, 0, 0, 0);  // L0 = res = y1 q1 + y1
        if constexpr (RNE) {
            TTI_SFPSHFT(15, 0, 2, 5);     // L2 = res << 15
            TTI_SFPIADD(0, 1, 0, 4);      // L0 += 0x7FFF
            TTI_SFPSHFT(0xFE1, 2, 2, 5);  // L2 = lsb
            TTI_SFPIADD(0, 2, 0, 4);      // L0 += lsb
            TTI_SFPAND(0, 3, 0, 1);       // L0 &= 0xFFFF0000
        } else {
            TTI_SFPLE(0, 1, 3, 1);     // CC: +inf <= x
            TTI_SFPMOV(0, 1, 0, 0);    // L0 = x there (silu(+inf) = +inf)
            TTI_SFPENCC(3, 0, 0, 10);  // all lanes
        }
        TTI_SFPSTORE(0, 0, ADDR_MOD_7, 0);
        sfpi::dst_reg++;
    }
}
#endif

#if defined(ATEN_UNARY_OP_SIGMOID)
// sigmoid: the bf16 path has no NaN guard (finite inputs are identical in both paths; a bf16 NaN input is outside the
// contract).
template <bool RNE, int ITERATIONS>
inline void aten_unary_sigmoid() {
    aten_unary_silu_load_poly_consts();
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        TTI_SFPLOAD(0, 0, ADDR_MOD_7, 0);  // L0 = x
        TTI_SFPABS(0, 0, 1, 1);            // L1 = |x|
        TTI_SFPLOADI(2, 0, 0x42B0);        // L2 = 88.0
        TTI_SFPSWAP(0, 2, 1, 1);           // L1 = a = min(|x|, 88)
        TTI_SFPLOADI(3, 0, 0x4B40);        // L3 = 1.5 * 2^23
        TTI_SFPMAD(1, 12, 3, 2, 0);        // L2 = t = a log2e + 1.5 2^23
        TTI_SFPNOP;
        TTI_SFPMAD(2, 10, 3, 3, 2);  // L3 = m
        TTI_SFPSHFT(23, 2, 2, 5);    // L2 = m << 23
        TTI_SFPMAD(3, 13, 1, 1, 2);  // L1 = g = m ln2_hi - a
        TTI_SFPIADD(0, 10, 2, 6);    // L2 = s = 2^-m
        TTI_SFPMAD(3, 14, 1, 1, 0);  // L1 = g = m ln2_lo + g
        TTI_SFPLOADI(3, 1, 0x15A5);  // L3 = c6
        TTI_SFPMAD(3, 1, 4, 3, 0);   // L3 = c6 g + c5
        TTI_SFPSETSGN(0, 10, 0, 0);  // L0 = copysign(1.0, x)
        TTI_SFPMAD(3, 1, 5, 3, 0);   //      r g + c4
        TTI_SFPMAD(3, 1, 6, 3, 0);   //      r g + c3
        TTI_SFPMAD(3, 1, 7, 3, 0);   //      r g + c2
        TTI_SFPMAD(3, 1, 10, 3, 0);  //      y = r g + 1
        TTI_SFPMAD(3, 1, 10, 3, 0);  //      r = y g + 1 = exp(g)
        TTI_SFPMUL(3, 2, 9, 1, 0);   // L1 = e = r s (g dead)
        TTI_SFPMAD(3, 2, 10, 2, 0);  // L2 = den = r s + 1
        TTI_SFPSWAP(0, 1, 0, 1);     // L1 = n = max(e, +-1)
        TTI_SFPARECIP(0, 2, 3, 0);   // L3 = s0 ~ 1 / den
        TTI_SFPMAD(2, 3, 10, 0, 1);  // L0 = q0 = 1 - den s0
        TTI_SFPMAD(3, 0, 3, 3, 0);   // L3 = s1 = s0 q0 + s0
        if constexpr (RNE) {
            TTI_SFPLOADI(0, 2, 0x7FFF);  // L0 = 0x7FFF (q0 dead)
        } else {
            TTI_SFPLOAD(0, 0, ADDR_MOD_7, 0);  // L0 = x (q0 dead)
        }
        TTI_SFPMAD(2, 3, 10, 2, 1);  // L2 = q1 = 1 - den s1
        TTI_SFPMUL(1, 3, 9, 1, 0);   // L1 = y1 = n s1
        if constexpr (RNE) {
            TTI_SFPLOADI(3, 0, 0xFFFF);  // L3 = 0xFFFF0000 (s1 dead)
        } else {
            TTI_SFPLOADI(3, 0, 0x7F80);  // L3 = +inf
            TTI_SFPABS(0, 0, 0, 1);      // L0 = |x|
        }
        TTI_SFPMAD(1, 2, 1, 1, 0);  // L1 = res = y1 q1 + y1
        if constexpr (RNE) {
            TTI_SFPSHFT(15, 1, 2, 5);     // L2 = res << 15
            TTI_SFPIADD(0, 0, 1, 4);      // L1 += 0x7FFF
            TTI_SFPSHFT(0xFE1, 2, 2, 5);  // L2 = lsb
            TTI_SFPIADD(0, 2, 1, 4);      // L1 += lsb
            TTI_SFPAND(1, 3, 1, 1);       // L1 &= 0xFFFF0000
        } else {
            TTI_SFPLE(0, 3, 0, 1);             // CC: |x| <= +inf (all but NaN)
            TTI_SFPCOMPC(0, 0, 0, 0);          // CC: NaN lanes
            TTI_SFPLOAD(1, 0, ADDR_MOD_7, 0);  // L1 = x (NaN) there
            TTI_SFPENCC(3, 0, 0, 10);          // all lanes
        }
        TTI_SFPSTORE(1, 0, ADDR_MOD_7, 0);
        sfpi::dst_reg++;
    }
}
#endif

#if defined(ATEN_UNARY_OP_GELU_TANH)
// ============================================================================================ gelu_tanh
// torch's tanh form: 0.5 x (1 + tanh(u)), u = sqrt(2/pi) (x + 0.044715 x^3), tanh = _sfpu_tanh_fp32_accurate_
// (t = 0.5 expm1(2|u|), tanh|u| = t / (t + 1), reciprocal + one Newton step + residual correction).
constexpr float AU_GT_K = 0.044715f;
constexpr float AU_GT_C = 0.7978845608028654f;      // sqrt(2/pi) as float
constexpr float AU_GT_C2 = 2.0f * AU_GT_C;          // exact doubling: C2 * q == 2 * (C * q) bit for bit
constexpr float AU_LOG2E = 1.442695f;               // tanh_init's Prgm0 = 2 * 1.442695f (exact doubling)
constexpr float AU_NEG_LN2 = -0.6931471805599453f;  // tanh_init's Prgm1
constexpr float AU_TANH_C1 = 1.666667163e-1f;       // tanh_init's Prgm2
// gelu_tanh: |x| >= 6 has u >= 10.29, so tanh(u) rounds to exactly 1.0f; clamping |x| there leaves tanh unchanged
// and keeps every intermediate finite (2|u| <= 20.6, j <= 30, scale <= 2^29), which is what makes the saturation
// guard (v_if i < 61, y = 1) and the NaN trick dead: NaN / inf inputs carry through hx = 0.5 x in the final MAD.
constexpr float AU_GT_XCLAMP = 6.0f;
constexpr float AU_GT_K2 = 2.0f * 0.7978845608028654f * 0.044715f;  // 2 c K (loaded below as 0x3D922279)
// vs gelu_tanh_tile<fp32, fast = false> (perf_experiments/sfpu_bodies: its sfpi form is variant 4, this is variant 6):
// - u folded as x (2c + 2cK x^2) = 2u (one MAD fewer on the chain, two roundings instead of three: not bit-identical;
//   2 of 65536 bf16 outputs change, x = -4.21875 and -5, both in torch's cancellation tail and inside TOLERANCES;
//   f32 0 golden failures, worst 32 ulp from the LLK near x ~ -2 where 1 + tanh(u) cancels);
// - a = |w| (no u + u); the expm1 polynomial in Estrin form (depth 4 instead of 6, same coefficients); the scale 2^j
//   built by an integer shift; the division by reciprocal + one Newton step refined alongside the numerator; the result
//   as |hx| y + hx, so the sign needs no copysign and NaN / inf ride through hx = 0.5 x;
// - saturation by a clamp |x| <= 6 at the front instead of the v_if (i < 61): no predicate, so the integer exponent
//   does not stay live through the division and no SFPMOV y = 1 / SFPENCC;
// - hand-scheduled in raw TTI so no instruction reads the result of the MAD issued just before it, except the two
//   unavoidable tail pairs (y -> res -> RNE); sfpi's scheduler left 8 such stalls. Register map: L0..L6 working,
//   L7 = c2 for the face; Prgm0 = log2 e, Prgm1 = -ln 2, Prgm2 = c1 (aten_unary_gelu_tanh_init).
// Raw TTI justification: sfpi gives no control over instruction order or register allocation; the gain over the sfpi
// form (8060 -> 7702 ns on (1,128,3072) bf16) is exactly the MAD-shadow stalls. Blackhole instruction encodings.
template <bool RNE, int ITERATIONS>
inline void aten_unary_gelu_tanh() {
    TTI_SFPLOADI(7, 2 /*USHORT*/, 0xAACF);  // L7 = c2 = 4.166680202e-2 (0x3D2AAACF), for the face
    TTI_SFPLOADI(7, 8 /*UPPER*/, 0x3D2A);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        TTI_SFPLOAD(0, 0, ADDR_MOD_7, 0);         // L0 = x
        TTI_SFPABS(0, 0, 0, 1 /*FLOAT*/);         // L0 = |x|
        TTI_SFPLOADI(1, 0 /*BF16*/, 0x40C0);      // L1 = 6.0
        TTI_SFPSWAP(0, 1, 0, 1 /*VEC_MIN_MAX*/);  // L0 = min(|x|, 6) = xa
        TTI_SFPLOADI(2, 2, 0x2279);               // L2 = k2 = 2 c K (0x3D922279)
        TTI_SFPLOADI(2, 8, 0x3D92);
        TTI_SFPMUL(0, 0, 9, 1, 0);   // L1 = xa^2
        TTI_SFPLOADI(3, 2, 0x422A);  // L3 = c2c = 2c (0x3FCC422A)
        TTI_SFPLOADI(3, 8, 0x3FCC);
        TTI_SFPMAD(1, 2, 3, 1, 0);                              // L1 = p = xa^2 k2 + 2c
        TTI_SFPLOADI(2, 0, 14671);                              // L2 = c5 (bf16)
        TTI_SFPMUL(0, 1, 9, 0, 0);                              // L0 = w = xa p = 2|u|
        TTI_SFPLOADI(3, 1 /*FP16*/, 5557);                      // L3 = c4
        TTI_SFPMUL(0, 12, 9, 1, 0);                             // L1 = j = w log2 e
        TTI_SFPLOADI(4, 1, 8260);                               // L4 = c3
        TTI_SFP_STOCH_RND(0, 0, 9, 1, 1, 2 /*FP32_TO_UINT8*/);  // L1 = m = round(j)
        TTI_SFPIADD(126, 1, 5, 5 /*IMM, CC_NONE*/);             // L5 = m + 126
        TTI_SFPCAST(1, 1, 0);                                   // L1 = float(m)
        TTI_SFPMAD(1, 13, 0, 0, 0);                             // L0 = f = m (-ln 2) + w
        TTI_SFPSHFT(23, 5, 5, 7);                               // L5 = scale = 2^(m-1)
        TTI_SFPMAD(0, 2, 3, 2, 0);                              // L2 = C = f c5 + c4
        TTI_SFPMAD(0, 4, 7, 4, 0);                              // L4 = B = f c3 + c2
        TTI_SFPMUL(0, 0, 9, 3, 0);                              // L3 = s = f^2
        TTI_SFPLOADI(1, 0, 0x3F00);                             // L1 = 0.5
        TTI_SFPMAD(2, 3, 4, 2, 0);                              // L2 = D = C s + B
        TTI_SFPMAD(0, 14, 1, 1, 0);                             // L1 = A = f c1 + 0.5
        TTI_SFPMOV(0, 5, 6, 2);                                 // L6 = scale
        TTI_SFPMAD(2, 3, 1, 2, 0);                              // L2 = P = D s + A
        TTI_SFPADDI(0xBF00, 6, 0);                              // L6 = bias0 = scale - 0.5
        TTI_SFPMAD(2, 3, 0, 2, 0);                              // L2 = r = P s + f = expm1(f)
        TTI_SFPLOAD(4, 0, ADDR_MOD_7, 0);                       // L4 = x
        TTI_SFPMAD(2, 5, 6, 2, 0);                              // L2 = x0 = r scale + bias0
        TTI_SFPMULI(0x3F00, 4, 0);                              // L4 = hx = 0.5 x
        TTI_SFPADD(10, 2, 10, 0, 0);                            // L0 = x1 = x0 + 1
        TTI_SFPABS(0, 4, 3, 1);                                 // L3 = |hx|
        TTI_SFPARECIP(0, 0, 1, 0);                              // L1 = rcp ~ 1 / x1
        TTI_SFPMAD(0, 1, 10, 5, 1 /*NEG A*/);                   // L5 = t = 1 - x1 rcp
        TTI_SFPMUL(2, 1, 9, 6, 0);                              // L6 = y0 = x0 rcp
        TTI_SFPMAD(1, 5, 1, 1, 0);                              // L1 = rcp' = rcp t + rcp
        TTI_SFPMAD(6, 5, 6, 6, 0);                              // L6 = y0' = y0 t + y0
        if constexpr (RNE) {
            TTI_SFPLOADI(5, 2, 0x7FFF);  // L5 = 0x7FFF
        }
        TTI_SFPMAD(0, 6, 2, 2, 1);  // L2 = t2 = x0 - x1 y0'
        if constexpr (RNE) {
            TTI_SFPLOADI(0, 0, 0xFFFF);  // L0 = 0xFFFF0000
        }
        TTI_SFPMAD(2, 1, 6, 2, 0);  // L2 = y = t2 rcp' + y0' = tanh|u|
        TTI_SFPMAD(3, 2, 4, 2, 0);  // L2 = res = |hx| y + hx
        if constexpr (RNE) {
            TTI_SFPSHFT(15, 2, 1, 5);     // L1 = res << 15
            TTI_SFPSHFT(0xFE1, 1, 1, 5);  // L1 = lsb = L1 >> 31
            TTI_SFPIADD(0, 5, 2, 4);      // L2 += 0x7FFF
            TTI_SFPIADD(0, 1, 2, 4);      // L2 += lsb
            TTI_SFPAND(2, 0, 2, 1);       // L2 &= 0xFFFF0000
        }
        TTI_SFPSTORE(2, 0, ADDR_MOD_7, 0);
        sfpi::dst_reg++;
    }
}

inline void aten_unary_gelu_tanh_init() {
    sfpi::vConstFloatPrgm0 = AU_LOG2E;
    sfpi::vConstFloatPrgm1 = AU_NEG_LN2;
    sfpi::vConstFloatPrgm2 = AU_TANH_C1;
}
#endif

#if defined(ATEN_UNARY_OP_EXP)
// ============================================================================================ exp
// _sfpu_exp_fp32_accurate_ (Juffa): j = round(x log2 e), f = x - j ln2 (two-part Cody-Waite), exp(f) by a degree-6
// polynomial, 2^j by exponent add with the overflow (inf) / underflow (0, subnormals included) guards.
// Init: Prgm0 = log2(e) (the LLK loads it per row: 2 SFPLOADI), Prgm1 / Prgm2 = the RNE constants 0x7FFF /
// 0xFFFF0000 (bf16; zero per-row loads, R7's silu form); the Cody-Waite pair in LREGs for the face.
// Flags: ESTRIN = the inner polynomial c2 + c3 f + c4 f^2 + c5 f^3 + c6 f^4 as A + s (B + c6 s) (depth 3 instead of 4;
// the two final steps y = inner f + 1, r = y f + 1 are the LLK's), HOIST_C = one more coefficient (c2) in an LREG.
// The op runs <ESTRIN = false, HOIST_C = true> (sfpu_bodies variant 3: bit-identical to exp_tile<false> on every bf16
// input and on 262k f32 inputs; -8.9% over the fused LLK body on (1,16,128,128) bf16). The other flags are kept as
// measured alternatives (Estrin was not faster: the body is issue-bound once the constants are in registers).
template <bool RNE, int ITERATIONS, bool ESTRIN, bool HOIST_C, bool EARLY_I = false>
inline void aten_unary_exp_impl() {
    const sfpi::vFloat ln2_hi = -6.93145752e-1f;
    const sfpi::vFloat ln2_lo = -1.42860677e-6f;
    sfpi::vFloat c2r;
    if constexpr (HOIST_C) {
        c2r = 4.99999851e-1f;
    }
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat a = sfpi::dst_reg[0];
        sfpi::vFloat j = a * sfpi::vConstFloatPrgm0;
        sfpi::vSMag16 sm = sfpi::convert<sfpi::vSMag16>(j, sfpi::RoundMode::Nearest);
        j = sfpi::convert<sfpi::vFloat>(sm, sfpi::RoundMode::Nearest);
        sfpi::vInt i;
        if constexpr (EARLY_I) {  // sign-magnitude j -> two's complement now: only i stays live through the polynomial
            i = sfpi::abs(sfpi::as<sfpi::vInt>(sm));
            i = sfpi::as<sfpi::vInt>(sfpi::copysgn(sfpi::as<sfpi::vFloat>(i), j));
        }
        sfpi::vFloat f = j * ln2_hi + a;
        f = j * ln2_lo + f;
        sfpi::vFloat r;
        if constexpr (ESTRIN) {
            sfpi::vFloat s = f * f;
            sfpi::vFloat A;
            if constexpr (HOIST_C) {
                A = f * 1.66664720e-1f + c2r;
            } else {
                A = f * 1.66664720e-1f + 4.99999851e-1f;
            }
            sfpi::vFloat B = f * 8.37312452e-3f + 4.16695364e-2f;
            B = s * 1.37805939e-3f + B;
            r = B * s + A;
        } else {
            r = 1.37805939e-3f;
            r = r * f + 8.37312452e-3f;
            r = r * f + 4.16695364e-2f;
            r = r * f + 1.66664720e-1f;
            if constexpr (HOIST_C) {
                r = r * f + c2r;
            } else {
                r = r * f + 4.99999851e-1f;
            }
        }
        if constexpr (!EARLY_I) {
            i = sfpi::abs(sfpi::as<sfpi::vInt>(sm));
        }
        sfpi::vFloat y = r * f + 1.0f;
        if constexpr (!EARLY_I) {
            i = sfpi::as<sfpi::vInt>(sfpi::copysgn(sfpi::as<sfpi::vFloat>(i), j));
        }
        r = y * f + 1.0f;
        y *= std::numeric_limits<float>::infinity();
        sfpi::vInt e = sfpi::exexp(r, sfpi::ExponentMode::Biased) + i;
        v_if(sfpi::nearby(e < 255)) {
            y = sfpi::setexp(r, e);
            v_if(sfpi::nearby(e < 1)) { y = 0.0f; }
            v_endif;
        }
        v_endif;
        if constexpr (RNE) {
            y = aten_unary_round_bf16_rne(y);  // Prgm1 / Prgm2 (aten_unary_exp_init)
        }
        sfpi::dst_reg[0] = y;
        sfpi::dst_reg++;
    }
}
inline void aten_unary_exp_init() {
    sfpi::vConstFloatPrgm0 = 1.442695f;
    sfpi::vConstIntPrgm1 = 0x7fff;
    sfpi::vConstIntPrgm2 = 0xffff0000;
}
#endif

#if defined(ATEN_UNARY_OP_ERF)
// ============================================================================================ erf
// calculate_erf<fast = false> with INP_FLOAT32: |x| clamped to 10, the fp32 n15/d16 rational P(x)/Q(x) evaluated in
// z = x^2 (odd numerator x Pz(z), even denominator Qz(z)), clamped to [-1, 1]. Same coefficients, same Horner order
// (Pz and Qz bit-identical to the LLK's piecewise_rational_eval_parity_numer_denom), so the changes are:
// - evaluate on |x| and restore the sign at the end (P odd, Q even: the magnitude is the same), which turns the final
//   clamp into one SFPSWAP against 1.0 and drops the symmetric clamp's copysign;
// - the quotient by reciprocal + one Newton step + residual correction (y0 = P r, y = y0 + (P - Q y0) r: e^4 error,
//   one rounding) instead of P * reciprocal(Q) (two Newton steps, then a separately rounded product): fewer
//   instructions, no Prgm0 = 2.0, and no -0.0 constants;
// - six of the sixteen two-SFPLOADI coefficients held in registers (Prgm0..2 programmed by the init, three LREGs for
//   the face); the RNE constants then load per row (one SFPLOADI each).
constexpr float AU_ERF_N[8] = {
    1.1283791065e+00f,
    2.1477432549e-01f,
    6.2133435160e-02f,
    5.6230435148e-03f,
    6.1307044234e-04f,
    1.7678321456e-05f,
    2.7384647439e-08f,
    -2.8632063387e-10f};
constexpr float AU_ERF_D[9] = {
    1.0000000000e+00f,
    5.2367275953e-01f,
    1.2961706519e-01f,
    1.9642570987e-02f,
    1.9545555115e-03f,
    1.3179056987e-04f,
    1.3156344494e-06f,
    -3.5153888689e-09f,
    -6.7350725691e-12f};
// The op runs <NHOIST = 3, PDIV = true> (sfpu_bodies variant 4: bf16 in-contract inputs bit-identical to erf_tile;
// f32 within 2 ulp of it and closer to the true erf: relative RMS 6.56e-8 vs 7.32e-8; -8.7% over the fused LLK body).
template <bool RNE, int ITERATIONS, int NHOIST, bool PDIV = false>
inline void aten_unary_erf_impl() {
    // Prgm0 = D[1], Prgm1 = N[0], Prgm2 = N[1] (init); LREG-hoisted: N[2], D[2], D[3] (NHOIST >= 1, 2, 3)
    sfpi::vFloat hn2, hd2, hd3;
    if constexpr (NHOIST >= 1) {
        hn2 = AU_ERF_N[2];
    }
    if constexpr (NHOIST >= 2) {
        hd2 = AU_ERF_D[2];
    }
    if constexpr (NHOIST >= 3) {
        hd3 = AU_ERF_D[3];
    }
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat xa = sfpi::abs(sfpi::vFloat(sfpi::dst_reg[0]));
        xa = sfpi::min(xa, 10.0f);
        sfpi::vFloat z = xa * xa;
        sfpi::vFloat den = AU_ERF_D[8];
        den = den * z + AU_ERF_D[7];
        sfpi::vFloat num = AU_ERF_N[7];
        num = num * z + AU_ERF_N[6];
        den = den * z + AU_ERF_D[6];
        num = num * z + AU_ERF_N[5];
        den = den * z + AU_ERF_D[5];
        num = num * z + AU_ERF_N[4];
        den = den * z + AU_ERF_D[4];
        num = num * z + AU_ERF_N[3];
        if constexpr (NHOIST >= 3) {
            den = den * z + hd3;
        } else {
            den = den * z + AU_ERF_D[3];
        }
        if constexpr (NHOIST >= 1) {
            num = num * z + hn2;
        } else {
            num = num * z + AU_ERF_N[2];
        }
        if constexpr (NHOIST >= 2) {
            den = den * z + hd2;
        } else {
            den = den * z + AU_ERF_D[2];
        }
        num = num * z + sfpi::vConstFloatPrgm2;  // N[1]
        den = den * z + sfpi::vConstFloatPrgm0;  // D[1]
        num = num * z + sfpi::vConstFloatPrgm1;  // N[0]
        den = den * z + 1.0f;                    // D[0]
        sfpi::vFloat p = num * xa;
        // p / den: reciprocal + one Newton step + residual correction
        sfpi::vFloat rcp = sfpi::approx_recip(den);
        sfpi::vFloat t = -den * rcp + 1.0f;
        sfpi::vFloat y;
        if constexpr (PDIV) {  // y0 = p rcp refined alongside rcp (one MAD more, two dependent MADs fewer)
            sfpi::vFloat y0 = p * rcp;
            rcp = rcp * t + rcp;
            y0 = y0 * t + y0;
            t = -den * y0 + p;
            y = t * rcp + y0;
        } else {
            rcp = rcp * t + rcp;
            sfpi::vFloat y0 = p * rcp;
            t = -den * y0 + p;
            y = t * rcp + y0;
        }
        y = sfpi::min(y, 1.0f);
        y = sfpi::copysgn(y, sfpi::vFloat(sfpi::dst_reg[0]));
        if constexpr (RNE) {
            y = aten_unary_rne_bf16_perrow(y);
        }
        sfpi::dst_reg[0] = y;
        sfpi::dst_reg++;
    }
}
inline void aten_unary_erf_init() {
    sfpi::vConstFloatPrgm0 = AU_ERF_D[1];
    sfpi::vConstFloatPrgm1 = AU_ERF_N[0];
    sfpi::vConstFloatPrgm2 = AU_ERF_N[1];
}
#endif

#if defined(ATEN_UNARY_OP_GELU)
// ============================================================================================ gelu (exact erf form)
// Perf 2 (perf_experiments/gelu_body, variant 7): calculate_gelu<false, fp32> (ckernel_sfpu_gelu.h) bit for bit, bf16
// and float32 (every bf16 input, 524288 float32 inputs, every sfpu_tile_scope / sub-tile unit mode: 0 differing
// outputs), in 54.5 (bf16) / 48.5 (f32) SFPU instructions per row instead of the LLK's 84 + the 7-instruction RNE pass:
// - the LLK's arithmetic: s = min(|x| / sqrt 2, 10), z = s^2, the n15/d16 parity rational P(s) / Q(s) with the LLK's
//   coefficients and Horner order (numerator coefficients halved: exact, so P / 2 bit for bit), the LLK's division
//   rcp = approx_recip(Q), y1 = rcp (2 - Q rcp), y = y1 (2 - Q y1) (sfpu_reciprocal<2>; its v_if (t < 0) is always
//   taken: Q >= 1 here), erf / 2 = (P / 2) y, and the LLK's x (0.5 + 0.5 erf) as x (0.5 + setsgn(erf / 2, x)), on |s|
//   (P odd, Q even: the same magnitude bit for bit);
// - the LLK's guards without its compares: erf / 2 clamped to (1 - 2^-24) / 2 gives x 2^-25 exactly where the LLK's
//   stuck-erf guard does (erf == -1 -> x 2^-25) and x where it clamps erf to 1; the saturation (x <= GELU_SAT ->
//   x - x: 0, NaN for -inf) is erf / 2 = 0.5 under one SFPLE, so x (0.5 - 0.5);
// - the bf16 RNE in-register before the store (no second pass over the faces);
// - two rows per step: every coefficient is read once per row pair and feeds both rows' MADs, and the two rows'
//   independent chains interleave, so no instruction waits on the MAD just before it;
// - the sixteen coefficients and 1 / sqrt 2 come from a DEST table (one SFPLOAD each instead of two SFPLOADI),
//   written per unit by aten_unary_gelu_erf_table into DEST tile slots 1-3 of the unit's DEST section (each visited
//   face of those slots holds its own copy, so the per-face body reads constant K at a fixed offset from its row).
//   The pack clears the section after every unit (ZEROACC CLR_HALF), hence the rewrite per unit (17 SFPLOADI pairs +
//   17 SFPSTORE per visited face). Needs the unit's tile in DEST slot 0 with slots 1-3 free (the op: one unit per
//   DEST window; fp32 DEST, half sync: 4 tile slots per section).
// Registers: L0 = coefficient, L1 = sB, L2 = zA, L3 = zB, L4 = numA, L5 = numB, L6 = denA, L7 = denB in the Horner
// (sA waits in DEST slot 3 at row A's own position); Prgm0 = 2.0 (the division holds all eight LREGs), Prgm1 =
// (1 - 2^-24) / 2 (a constant SFPSWAP operand), Prgm2 = GELU_SAT (the SFPLE operand).
// Raw TTI justification (helper bypassed: gelu_tile<fast_and_approx = false> / calculate_gelu, via the scoped LLK
// element + aten_unary_rne_bf16_pass): sfpi cannot keep constants in DEST, share a loaded coefficient between two
// rows, or fix instruction order and register allocation (its gelu at the same arithmetic, v2 in
// perf_experiments/gelu_body, needs 74 instructions + 4 stalls per row); measured -16.4% on gelu bf16 (3, 50, 200)
// (4612 -> 3858 ns), -30% on (1, 128, 3072) bf16, -15% on the float32 cells. Blackhole encodings; no MAD-class result
// feeds the instruction right after it, and none feeds an SFPSWAP / SFPIADD / SFPAND / SFPSHFT directly (BH
// scoreboard erratum, sfpi-gcc xtt_dynamic_bug).
// DEST table, constant K at slot (1 + K / 8), row 2 (K % 8) of each visited face: the LLK's coefficients in use order
// (A = GELU_ERF_NUM odd entries halved, B = GELU_ERF_DEN even entries; B0 = 1 is LREG10).
constexpr uint32_t AU_GELU_ERF_TABLE[16] = {
    0xAF1D680C,
    0x326B3B7A,
    0xACECF824,
    0xB1719360,  // A7 A6 B8 B7
    0x37144BE8,
    0x35B094DB,
    0x39A0B676,
    0x390A3143,  // A5 B6 A4 B5
    0x3B384182,
    0x3B001800,
    0x3CFE7FA1,
    0x3CA0E975,  // A3 B4 A2 B3
    0x3DDBEDCD,
    0x3E04BA56,
    0x3F106EBA,
    0x3F060F6B  // A1 B2 A0 B1
};
constexpr uint32_t AU_GELU_ERF_INV_SQRT2 = 0x3F3504F3;   // the LLK's INV_SQRT2
constexpr uint32_t AU_GELU_ERF_HALF_ONE_M = 0x3EFFFFFF;  // (1 - 2^-24) / 2
constexpr uint32_t AU_GELU_ERF_SAT = 0xC0B15CEF;         // the LLK's GELU_SAT = -5.54259443
constexpr uint32_t AU_GELU_ERF_SCRATCH = 192;            // slot 3, the row's own position: sA
constexpr uint32_t AU_GELU_ERF_C_OFFSET = 192 + 2;       // slot 3, row 1's position (odd rows hold no sA): 1 / sqrt 2
constexpr uint32_t au_gelu_erf_offset(int k) {
    return 64u * (1u + static_cast<uint32_t>(k) / 8u) + 2u * (static_cast<uint32_t>(k) % 8u);
}

// one Horner step for both rows: coefficient K (DEST) into L0, chain registers XA / XB, z in L2 / L3
template <int K, int R, uint32_t XA, uint32_t XB>
inline void aten_unary_gelu_erf_step() {
    TTI_SFPLOAD(0, 0, ADDR_MOD_7, au_gelu_erf_offset(K) - 2 * R);
    TTI_SFPMAD(XA, 2, 0, XA, 0);
    TTI_SFPMAD(XB, 3, 0, XB, 0);
}

// rows A = 2 P and B = 2 P + 1 of the face
template <bool RNE, int P>
inline void aten_unary_gelu_erf_pair() {
    constexpr int R = 2 * P;
    TTI_SFPLOAD(0, 0, ADDR_MOD_7, 0);                             // L0 = xA
    TTI_SFPLOAD(1, 0, ADDR_MOD_7, 2);                             // L1 = xB
    TTI_SFPLOAD(2, 0, ADDR_MOD_7, AU_GELU_ERF_C_OFFSET - 2 * R);  // L2 = 1 / sqrt 2
    TTI_SFPABS(0, 0, 0, 1);
    TTI_SFPABS(0, 1, 1, 1);
    TTI_SFPMUL(0, 2, 9, 0, 0);  // |xA| / sqrt 2
    TTI_SFPMUL(1, 2, 9, 1, 0);
    TTI_SFPLOADI(2, 0 /*BF16*/, 0x4120);  // 10.0, twice: SFPSWAP writes the max into its VC
    TTI_SFPLOADI(3, 0 /*BF16*/, 0x4120);
    TTI_SFPSWAP(0, 2, 0, 1);                                       // L0 = sA = min(., 10)
    TTI_SFPSWAP(0, 3, 1, 1);                                       // L1 = sB
    TTI_SFPLOAD(4, 0, ADDR_MOD_7, au_gelu_erf_offset(0) - 2 * R);  // numA = A7
    TTI_SFPSTORE(0, 0, ADDR_MOD_7, AU_GELU_ERF_SCRATCH);           // sA -> DEST
    TTI_SFPMUL(0, 0, 9, 2, 0);                                     // L2 = zA = sA^2
    TTI_SFPMUL(1, 1, 9, 3, 0);                                     // L3 = zB
    TTI_SFPLOAD(5, 0, ADDR_MOD_7, au_gelu_erf_offset(0) - 2 * R);  // numB = A7
    TTI_SFPLOAD(6, 0, ADDR_MOD_7, au_gelu_erf_offset(2) - 2 * R);  // denA = B8
    TTI_SFPLOAD(7, 0, ADDR_MOD_7, au_gelu_erf_offset(2) - 2 * R);  // denB = B8
    aten_unary_gelu_erf_step<1, R, 4, 5>();                        // num = num z + A6
    aten_unary_gelu_erf_step<3, R, 6, 7>();                        // den = den z + B7
    aten_unary_gelu_erf_step<4, R, 4, 5>();                        // A5
    aten_unary_gelu_erf_step<5, R, 6, 7>();                        // B6
    aten_unary_gelu_erf_step<6, R, 4, 5>();                        // A4
    aten_unary_gelu_erf_step<7, R, 6, 7>();                        // B5
    aten_unary_gelu_erf_step<8, R, 4, 5>();                        // A3
    aten_unary_gelu_erf_step<9, R, 6, 7>();                        // B4
    aten_unary_gelu_erf_step<10, R, 4, 5>();                       // A2
    aten_unary_gelu_erf_step<11, R, 6, 7>();                       // B3
    aten_unary_gelu_erf_step<12, R, 4, 5>();                       // A1
    aten_unary_gelu_erf_step<13, R, 6, 7>();                       // B2
    aten_unary_gelu_erf_step<14, R, 4, 5>();                       // A0
    aten_unary_gelu_erf_step<15, R, 6, 7>();                       // B1
    TTI_SFPLOAD(0, 0, ADDR_MOD_7, AU_GELU_ERF_SCRATCH);            // L0 = sA
    TTI_SFPMAD(6, 2, 10, 6, 0);                                    // QA = den zA + 1
    TTI_SFPMAD(7, 3, 10, 7, 0);                                    // QB
    TTI_SFPMUL(4, 0, 9, 4, 0);                                     // L4 = P(sA) / 2 = num sA
    TTI_SFPMUL(5, 1, 9, 5, 0);                                     // L5 = P(sB) / 2
    TTI_SFPARECIP(0, 6, 0, 0);                                     // L0 = rcpA ~ 1 / QA
    TTI_SFPARECIP(0, 7, 1, 0);                                     // L1 = rcpB
    TTI_SFPMAD(6, 0, 12, 2, 1);                                    // L2 = 2 - QA rcpA (Prgm0 = 2.0)
    TTI_SFPMAD(7, 1, 12, 3, 1);
    TTI_SFPMUL(0, 2, 9, 0, 0);  // L0 = y1A
    TTI_SFPMUL(1, 3, 9, 1, 0);
    TTI_SFPMAD(6, 0, 12, 2, 1);  // L2 = 2 - QA y1A
    TTI_SFPMAD(7, 1, 12, 3, 1);
    TTI_SFPMUL(0, 2, 9, 0, 0);  // L0 = yA ~ 1 / QA
    TTI_SFPMUL(1, 3, 9, 1, 0);
    TTI_SFPMUL(4, 0, 9, 4, 0);         // L4 = erf / 2 (A)
    TTI_SFPMUL(5, 1, 9, 5, 0);         // L5 = erf / 2 (B)
    TTI_SFPLOAD(2, 0, ADDR_MOD_7, 0);  // L2 = xA (fillers: MUL -> SFPSWAP)
    TTI_SFPLOAD(3, 0, ADDR_MOD_7, 2);  // L3 = xB
    TTI_SFPSWAP(0, 13, 4, 1);          // erf / 2 = min(erf / 2, Prgm1 = (1 - 2^-24) / 2)
    TTI_SFPSWAP(0, 13, 5, 1);
    TTI_SFPLOAD(6, 0, ADDR_MOD_7, 0);     // L6 = xA (sign source)
    TTI_SFPLOAD(7, 0, ADDR_MOD_7, 2);     // L7 = xB
    TTI_SFPLE(0, 14, 2, 1);               // CC: xA <= GELU_SAT (Prgm2)
    TTI_SFPLOADI(4, 0 /*BF16*/, 0x3F00);  //   erf / 2 = 0.5: x (0.5 - 0.5)
    TTI_SFPENCC(3, 0, 0, 10);
    TTI_SFPLE(0, 14, 3, 1);  // CC: xB <= GELU_SAT
    TTI_SFPLOADI(5, 0 /*BF16*/, 0x3F00);
    TTI_SFPENCC(3, 0, 0, 10);
    TTI_SFPSETSGN(0, 4, 6, 0);  // L6 = erf / 2 with xA's sign
    TTI_SFPSETSGN(0, 5, 7, 0);
    TTI_SFPADDI(0x3F00, 6, 0);  // mA = 0.5 + 0.5 erf (0.5 erf exact)
    TTI_SFPADDI(0x3F00, 7, 0);
    if constexpr (RNE) {
        TTI_SFPLOADI(0, 2 /*USHORT*/, 0x7FFF);
        TTI_SFPMUL(2, 6, 9, 2, 0);            // resA = xA mA
        TTI_SFPMUL(3, 7, 9, 3, 0);            // resB
        TTI_SFPLOADI(1, 0 /*BF16*/, 0xFFFF);  // 0xFFFF0000
        TTI_SFPSHFT(15, 2, 4, 5);             // fp32 -> bf16 round to nearest even, in place: lsb = (res << 15) >> 31,
        TTI_SFPSHFT(15, 3, 5, 5);             // res = (res + 0x7FFF + lsb) & 0xFFFF0000 (aten_unary_rne_bf16)
        TTI_SFPSHFT(0xFE1, 4, 4, 5);
        TTI_SFPSHFT(0xFE1, 5, 5, 5);
        TTI_SFPIADD(0, 0, 2, 4);
        TTI_SFPIADD(0, 0, 3, 4);
        TTI_SFPIADD(0, 4, 2, 4);
        TTI_SFPIADD(0, 5, 3, 4);
        TTI_SFPAND(2, 1, 2, 1);
        TTI_SFPAND(3, 1, 3, 1);
    } else {
        TTI_SFPMUL(2, 6, 9, 2, 0);  // resA = xA mA
        TTI_SFPMUL(3, 7, 9, 3, 0);  // resB
    }
    TTI_SFPSTORE(2, 0, ADDR_MOD_7, 0);
    TTI_SFPSTORE(3, 0, ADDR_MOD_7, 2);
    sfpi::dst_reg++;
    sfpi::dst_reg++;
}

template <bool RNE, int... Ps>
inline void aten_unary_gelu_erf_pairs(std::integer_sequence<int, Ps...>) {
    (aten_unary_gelu_erf_pair<RNE, Ps>(), ...);
}

// One face (ITERATIONS rows, two at a time); the element writes the DEST table first (aten_unary_gelu_erf_table).
template <bool RNE, int ITERATIONS>
inline void aten_unary_gelu_erf() {
    static_assert(ITERATIONS % 2 == 0, "aten_unary_gelu_erf: rows in pairs");
    aten_unary_gelu_erf_pairs<RNE>(std::make_integer_sequence<int, ITERATIONS / 2>{});
}

inline void aten_unary_gelu_erf_init() {
    sfpi::vConstFloatPrgm0 = 2.0f;
    sfpi::vConstIntPrgm1 = static_cast<int>(AU_GELU_ERF_HALF_ONE_M);
    sfpi::vConstIntPrgm2 = static_cast<int>(AU_GELU_ERF_SAT);
}

// The DEST table for a unit: call with the SFPU's DEST base at the unit's tile (after _llk_math_eltwise_sfpu_start_),
// before the faces run; MODE = the unit's VectorMode (the faces it visits).
template <uint32_t OFF, int MODE>
inline void aten_unary_gelu_erf_store_faces() {
    TTI_SFPSTORE(0, 0, ADDR_MOD_7, OFF);  // face 0
    if constexpr (MODE == 4 /*RC*/ || MODE == 1 /*R*/) {
        TTI_SFPSTORE(0, 0, ADDR_MOD_7, OFF + 16);  // face 1
    }
    if constexpr (MODE == 4 /*RC*/ || MODE == 2 /*C*/) {
        TTI_SFPSTORE(0, 0, ADDR_MOD_7, OFF + 32);  // face 2
    }
    if constexpr (MODE == 4 /*RC*/) {
        TTI_SFPSTORE(0, 0, ADDR_MOD_7, OFF + 48);  // face 3
    }
}
template <int K, int MODE>
inline void aten_unary_gelu_erf_table_entry() {
    TTI_SFPLOADI(0, 2 /*USHORT*/, AU_GELU_ERF_TABLE[K] & 0xFFFF);
    TTI_SFPLOADI(0, 8 /*UPPER*/, AU_GELU_ERF_TABLE[K] >> 16);
    aten_unary_gelu_erf_store_faces<au_gelu_erf_offset(K), MODE>();
}
template <int MODE, int... Ks>
inline void aten_unary_gelu_erf_table_entries(std::integer_sequence<int, Ks...>) {
    (aten_unary_gelu_erf_table_entry<Ks, MODE>(), ...);
}
template <int MODE>
inline void aten_unary_gelu_erf_table() {
    aten_unary_gelu_erf_table_entries<MODE>(std::make_integer_sequence<int, 16>{});
    TTI_SFPLOADI(0, 2 /*USHORT*/, AU_GELU_ERF_INV_SQRT2 & 0xFFFF);
    TTI_SFPLOADI(0, 8 /*UPPER*/, AU_GELU_ERF_INV_SQRT2 >> 16);
    aten_unary_gelu_erf_store_faces<AU_GELU_ERF_C_OFFSET, MODE>();
}

// ============================================================================================ gelu, bfloat16 results
// The bfloat16 path (gelu-bf16, 2026-12-13): within 1 bfloat16 ULP of torch for x > -4.4 (every bfloat16 input), 49
// SFPU instructions per row from sfpi (the exact form: 54.5 + its RNE pass, raw TTI), -8.5% per call at ViT's
// [10, 197, 3072] (91.3 -> 83.5 us; the op's floor, a DRAM pass, is 59.9 us: aten_unary abs) and -5.5% at BGE-M3's
// [4096, 4096] (231.3 -> 218.6, floor 156.1). The exact form above (float32 results) stays as it is.
//   gelu(x) = relu(x) - |x| Phi(-|x|),  Phi(-z) = exp(-z^2 / 2) h(z),  h(z) = erfcx(z / sqrt 2) / 2
// h is smooth and slowly varying on [0, 6] (0.5 at 0, 0.066 at 6): a cubic in t = 1 / (1 + A z) fits it to 1.1e-3
// relative (A = 0.400390625; t by SFPARECIP and one Newton step, whose sign is folded into the coefficients: s = -t).
// exp(-z^2 / 2): the 21f exp of the LLK's piecewise gelu tail (SFPARECIP's exponential mode is no use here: it returns
// garbage below x ~ -2).
// z is clamped to 6 inside (gelu(6) is 6 in bfloat16; the exp's input range). H = exp(.) h is snapped to the 2^-25 grid,
// (H - 0.375) + 0.375: torch's float32 1 + erf(.) holds multiples of 2^-24, so below x ~ -4.8 its gelu is a staircase
// that the snap follows (13 bfloat16 inputs in [-5.34, -4.47], results ~1e-7, still differ by one step of that grid:
// torch's erff rounds them the other way). x <= -5.5625 (every bfloat16 x whose torch gelu is 0) gives x * 0: -0.0, and
// NaN for -inf, as the exact form. relu(x) = (x + |x|) / 2 keeps +inf at +inf (as the exact form) and NaN at NaN.
constexpr float AU_GELU_BF16_A = 0.400390625f;                   // bfloat16-exact
constexpr uint32_t AU_GELU_BF16_K0 = 0xBBD0C7D5;                 // -h's cubic in s = -t: K0 + K1 s + K2 s^2 + K3 s^3
constexpr uint32_t AU_GELU_BF16_K1 = 0x3DF23B86;
constexpr uint32_t AU_GELU_BF16_K2 = 0xBE6DE98B;
constexpr float AU_GELU_BF16_K3 = 0.1435546875f;                 // bfloat16-exact
constexpr float AU_GELU_BF16_SAT = -5.5625f;                     // bfloat16-exact: torch's gelu is 0 from here down

inline void aten_unary_gelu_bf16_init() {
    sfpi::vConstIntPrgm0 = static_cast<int>(AU_GELU_BF16_K0);
    sfpi::vConstIntPrgm1 = static_cast<int>(AU_GELU_BF16_K1);
    sfpi::vConstIntPrgm2 = static_cast<int>(AU_GELU_BF16_K2);
}

template <bool RNE, int ITERATIONS>
inline void aten_unary_gelu_bf16() {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vFloat z = sfpi::abs(x);
        sfpi::vFloat zc = sfpi::min(z, 6.0f);
        sfpi::vFloat den = zc * AU_GELU_BF16_A + 1.0f;
        sfpi::vFloat t = sfpi::approx_recip(den);
        sfpi::vFloat s = t * (den * t - 2.0f);  // -(1 / den), one Newton step
        sfpi::vFloat p = s * AU_GELU_BF16_K3 + sfpi::vConstFloatPrgm2;
        p = p * s + sfpi::vConstFloatPrgm1;
        p = p * s + sfpi::vConstFloatPrgm0;  // -h(zc)
        sfpi::vFloat q = zc * zc;
        constexpr float NEG_HALF_ONE_LN2 = -0.72134752044f;  // -0.5 / ln 2
        sfpi::vFloat xlog2 = q * NEG_HALF_ONE_LN2 + 127.0f;
        sfpi::vInt zi = _float_to_int32_for_exp_21f_(xlog2);
        sfpi::vInt ep = sfpi::exexp(sfpi::as<sfpi::vFloat>(zi), sfpi::ExponentMode::Biased);
        sfpi::vMag fp = sfpi::exman(sfpi::as<sfpi::vFloat>(zi));
        sfpi::vFloat fr = sfpi::convert<sfpi::vFloat>(fp, sfpi::RoundMode::Nearest);
        fr = PolynomialEvaluator::eval(fr, 1.0017248f, 7.839635491371155e-08f, 4.791750143340323e-15f);
        sfpi::vFloat e = sfpi::setexp(fr, ep);
        sfpi::vFloat h = e * p;  // -Phi(-zc)
        h = (h - 0.375f) + 0.375f;  // torch's 2^-25 grid
        sfpi::vFloat r = (x + z) * 0.5f + zc * h;
        v_if(x <= AU_GELU_BF16_SAT) { r = x * 0.0f; }
        v_endif;
        sfpi::vFloat rb = sfpi::convert<sfpi::vFloat16b>(r, sfpi::RoundMode::Nearest);  // fp32 DEST: a float store
        sfpi::dst_reg[0] = rb;
        sfpi::dst_reg++;
    }
}
#endif

}  // namespace ckernel::sfpu
#endif  // TRISC_MATH

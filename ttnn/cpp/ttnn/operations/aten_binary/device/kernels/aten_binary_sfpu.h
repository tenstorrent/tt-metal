// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_binary SFPU microcode: the bodies of the compute kernel's two custom DEST-only chain elements, both at fp32
// DEST. The microcode is math-thread only; every compute thread includes the header for its two feature switches.
//
//   * BinaryRneBf16<op>   D0 = RNE_bf16(D0 op D1), op in {add, sub, mul} (bf16, alpha == 1; Refinement 4).
//       aten_binary_rne_bf16_macro_*   SFPLOADMACRO-pipelined (Perf 2): 5 issued instructions per row.
//       aten_binary_rne_bf16[_init]    sfpi (Refinement 4): 10 issued instructions per row. Kept ONLY where
//                                      SFPLOADMACRO cannot run (ATEN_BINARY_SFPU_MACRO == 0: not Blackhole, or a
//                                      DISABLE_SFPLOADMACRO build, e.g. the simulator).
//   * DivFast<bf16>       D0 = D0 / D1 [narrowed to bf16 in the same pass] (Perf 2), replacing ckl::DivBinary +
//                         the separate RNE Typecast pass. Blackhole only (SFPARECIP, SFPSTOCHRND); elsewhere the
//                         compute kernel keeps DivBinary + Typecast (ATEN_BINARY_FAST_DIV == 0).
//
// Raw LLK / custom SFPU (kernel-lib bypass, measured; see changelog "Perf 2" "Helper bypasses"):
//   * BinaryRneBf16 bypasses ckl::AddBinary / SubBinary / MulBinary + ckl::Typecast (capability: no element fuses the
//     bf16 RNE into the op at fp32 DEST), and its macro form also bypasses sfpi and the SFPU_BINARY_CALL /
//     _llk_math_eltwise_binary_sfpu_params_ wrapper (capability: sfpi cannot emit SFPLOADMACRO, instruction templates
//     or SFPCONFIG macro sequences, and the params wrapper splits a tile into 4 faces of 8 rows, draining the
//     software pipeline 4 times per tile). Measured (Blackhole P150b, zones off, median of 3): golden COL bf16 mul
//     (2,8,64,128)x(1,8,64,1) 2659 -> 2544 ns; bf16 mul (1,128,3072) 7326 -> 6956 ns; compute alone 2038 -> 1490 ns.
//   * DivFast bypasses ckl::DivBinary (calculate_sfpu_binary_div) and, for bf16, ckl::Typecast<Float32, Float16_b>
//     (capability: no element computes float division in fewer SFPU instructions at fp32 DEST, and none fuses the
//     bf16 rounding into the div pass at fp32 DEST: DivBinary rounds only at bf16 DEST). Measured: bf16 div
//     (1,128,3072) 10195 -> 7825 ns (median of 3); compute alone 6007 -> 3521 ns.
// Do not "fix" these back to the helpers: that undoes the measured wins above.

#pragma once

// SFPLOADMACRO and the encodings below are Blackhole's; a DISABLE_SFPLOADMACRO build (TT_METAL_DISABLE_SFPLOADMACRO,
// set for the simulator) has no SFPLOADMACRO. approx_recip (SFPARECIP) and the SFPSTOCHRND fp32 -> fp16b round are
// Blackhole instructions.
// The two switches are visible to every compute thread (the chain elements are compiled on all three); the microcode
// itself is math-thread only.
#if defined(ARCH_BLACKHOLE) && !defined(DISABLE_SFPLOADMACRO)
#define ATEN_BINARY_SFPU_MACRO 1
#else
#define ATEN_BINARY_SFPU_MACRO 0
#endif
#if defined(ARCH_BLACKHOLE)
#define ATEN_BINARY_FAST_DIV 1
#else
#define ATEN_BINARY_FAST_DIV 0
#endif

#ifdef TRISC_MATH
#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "sfpi.h"
#if ATEN_BINARY_SFPU_MACRO
#include "lltt.h"
#endif

namespace ckernel::sfpu {

// =====================================================================================================================
// BinaryRneBf16, sfpi form (Refinement 4): one face of out = RNE_bf16(in0 op in1). Only where SFPLOADMACRO cannot run.
// =====================================================================================================================
template <BinaryOp BINOP, int ITERATIONS>
inline void aten_binary_rne_bf16(const uint32_t dst_in0, const uint32_t dst_in1, const uint32_t dst_out) {
    constexpr uint32_t dst_tile_size_sfpi = 32;  // rows of one tile in DEST, as sfpi addresses them
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        const sfpi::vFloat in0 = sfpi::dst_reg[dst_in0 * dst_tile_size_sfpi];
        const sfpi::vFloat in1 = sfpi::dst_reg[dst_in1 * dst_tile_size_sfpi];
        sfpi::vFloat result;
        if constexpr (BINOP == BinaryOp::ADD) {
            result = in0 + in1;
        } else if constexpr (BINOP == BinaryOp::SUB) {
            result = in0 - in1;
        } else {
            static_assert(BINOP == BinaryOp::MUL, "aten_binary: fused RNE covers add / sub / mul");
            result = in0 * in1;
        }
        // float32_to_bf16_rne with its three constants held in the programmable constant registers (loaded once by
        // aten_binary_rne_bf16_init). The bit-16 extraction is masked, so the shift kind does not matter.
        sfpi::vInt bits = sfpi::as<sfpi::vInt>(result);
        const sfpi::vInt lsb = (bits >> 16) & sfpi::vConstIntPrgm0;  // 1: the bf16 mantissa LSB (ties to even)
        bits = bits + sfpi::vConstIntPrgm1 + lsb;                    // + 0x7FFF + lsb
        bits = bits & sfpi::vConstIntPrgm2;                          // & 0xFFFF0000
        sfpi::dst_reg[dst_out * dst_tile_size_sfpi] = sfpi::as<sfpi::vFloat>(bits);
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE, BinaryOp BINOP>
inline void aten_binary_rne_bf16_init() {
    sfpu_binary_init<APPROXIMATION_MODE, BINOP>();
    sfpi::vConstIntPrgm0 = 1;
    sfpi::vConstIntPrgm1 = 0x7FFF;
    sfpi::vConstIntPrgm2 = 0xFFFF0000;
}

#if ATEN_BINARY_SFPU_MACRO
// =====================================================================================================================
// BinaryRneBf16, SFPLOADMACRO form (Perf 2). Bit-identical to aten_binary_rne_bf16: the SAME fp32 op instruction with
// the SAME operand roles as sfpi's lowering (mul = SFPMUL VA=in1 VB=in0 VC=0.0; add = SFPADD VA=1.0 VB=in1 VC=in0;
// sub = the same with mod1=1, negating the VA*VB term) and the SAME integer RNE
//   r = (x + 0x7FFF + ((x >> 16) & 1)) & 0xFFFF0000
// — only the issue schedule differs: SFPLOADMACROs schedule work on the MAD / Round / Simple / Store sub-units, so a
// row costs 5 issued instructions instead of 10 (~12 cycles measured).
//
// Schedule, period 5 issued instructions per row; delays count elapsed SFPU instructions (UnitDelayKind =
// WaitForElapsedInstructions): an op scheduled with delay d fires with the (d+1)-th instruction after its macro.
// Registers: B = L4 (in1; dead before the next row's load), row parity p: T = L(p), X = L(2+p). The product is
// computed twice (T and X): templates substitute only VD and one of VB / VC, so the lsb extraction could not read X
// from a template whose VD is T.
//   5r+0  SFPLOAD       B <- in1[r]
//   5r+1  SFPLOADMACRO  T <- in0[r] (macro 1): MAD T = op(T, B) @5r+2 | Round T >>= 16 @5r+5 | Simple T &= 1 @5r+6
//   5r+2  SFPLOADMACRO  X <- in0[r] (macro 0): MAD X = op(X, B) @5r+3 | Simple X += 0x7FFF @5r+7 | Store X @5r+10
//   5r+3  SFPIADD       X(r-1) += T(r-1)
//   5r+4  SFPAND        X(r-1) &= 0xFFFF0000
// Slot occupancy mod 5: Load {0,1,2}, MAD {2,3}, Round {0}, Simple {1,2,3,4}, Store {0}.
// Hardware facts the schedule respects (measured on Blackhole with an fp32 bit probe, perf_experiments/
// binary_chain_latency/test_bcl_probe.py):
//   * a Round-unit and a Simple-unit LREG write in the same cycle (scheduled or explicit) lose one of the writes, as do
//     two Simple ops in one cycle: the Round slot is disjoint from every Simple slot;
//   * an explicit SFPSHFT2 with the immediate-shift mod has no VB operand field (the template's shift is SFPSHFT2);
//   * template writes (VD = 12..15) must precede the vConstIntPrgm* writes (L12..L14) in the init.
// MAD latency 2, Simple / Round latency 1 (consistent with the Blackhole LLK macro tables).
// =====================================================================================================================
constexpr uint32_t ATEN_BINARY_MACRO_LB = p_sfpu::LREG4;

// Per-block init: ADDR_MOD_6 (dest += 2 per row), the 4 instruction templates, the 2 macros, the macro config, then
// the RNE constants (L12 = 1, L13 = 0x7FFF, L14 = 0xFFFF0000).
template <BinaryOp BINOP>
inline void aten_binary_rne_bf16_macro_init() {
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);

    // InstructionTemplate[0]: the op, with sfpi's operand roles. mul: VB := VD (macro bit 0x80); add / sub: VC := VD.
    if constexpr (BINOP == BinaryOp::MUL) {
        TTI_SFPMUL(ATEN_BINARY_MACRO_LB, 0, p_sfpu::LCONST_0, 12, 0);  // VD = in1 * in0 + 0.0
    } else if constexpr (BINOP == BinaryOp::ADD) {
        TTI_SFPADD(p_sfpu::LCONST_1, ATEN_BINARY_MACRO_LB, 0, 12, 0);  // VD = 1.0 * in1 + in0
    } else {
        static_assert(BINOP == BinaryOp::SUB, "aten_binary: fused RNE covers add / sub / mul");
        TTI_SFPADD(p_sfpu::LCONST_1, ATEN_BINARY_MACRO_LB, 0, 12, 1);  // VD = -(1.0 * in1) + in0
    }
    constexpr uint32_t op_sub = BINOP == BinaryOp::MUL ? 0x80 : 0x00;
    // InstructionTemplate[1]: VD += L13 (0x7FFF)
    TTI_SFPIADD(0, p_sfpu::LREG13, 13, sfpi::SFPIADD_MOD1_CC_NONE);
    // InstructionTemplate[2]: VD = VB >> 16, VB := VD (Round sub-unit)
    TTI_SFPSHFT2((-16) & 0xFFF, 0, 14, sfpi::SFPSHFT2_MOD1_SHFT_IMM);
    // InstructionTemplate[3]: VD &= L12 (1)
    TTI_SFPAND(0, p_sfpu::LREG12, 15, 0);

    // Macro 0 (X): MAD op @d0, Simple +0x7FFF @d4, Store VD @d7.
    {
        constexpr uint32_t simple_bits = 0x80 | 0x00 | (4 << 3) | (4 + 1);
        constexpr uint32_t mad_bits = op_sub | 0x00 | (0 << 3) | (4 + 0);
        constexpr uint32_t round_bits = 0;
        constexpr uint32_t store_bits = 0x00 | 0x00 | (7 << 3) | 3;
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 0, 0);
    }
    // Macro 1 (T): MAD op @d0, Round >>16 @d3, Simple &1 @d4.
    {
        constexpr uint32_t simple_bits = 0x80 | 0x00 | (4 << 3) | (4 + 3);
        constexpr uint32_t mad_bits = op_sub | 0x00 | (0 << 3) | (4 + 0);
        constexpr uint32_t round_bits = 0x80 | 0x00 | (3 << 3) | (4 + 2);
        constexpr uint32_t store_bits = 0;
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 1, 0);
    }
    // Misc: StoreMod0 DEFAULT, UsesLoadMod0ForStore {1,1}, UnitDelayKind {1,1} (WaitForElapsedInstructions).
    TTI_SFPCONFIG(0x330, 8, 1);
    // RNE constants last: the macro programming above goes through L0 + SFPCONFIG.
    sfpi::vConstIntPrgm0 = 1;           // L12
    sfpi::vConstIntPrgm1 = 0x7FFF;      // L13
    sfpi::vConstIntPrgm2 = 0xFFFF0000;  // L14
}

// One row's 5 instructions: row loads with parity P, explicit RNE tail of the previous row (parity 1-P).
template <uint32_t P>
inline void aten_binary_rne_bf16_macro_row(uint32_t off0, uint32_t off1) {
    constexpr uint32_t T = P, X = 2 + P;
    constexpr uint32_t Tp = 1 - P, Xp = 3 - P;
    TT_SFPLOAD(ATEN_BINARY_MACRO_LB, InstrModLoadStore::DEFAULT, ADDR_MOD_7, off1);
    TT_SFPLOADMACRO((1 << 2) | (T & 3), InstrModLoadStore::DEFAULT, ADDR_MOD_7, off0 | (T >> 2));
    TT_SFPLOADMACRO((0 << 2) | (X & 3), InstrModLoadStore::DEFAULT, ADDR_MOD_6, off0 | (X >> 2));
    TTI_SFPIADD(0, Tp, Xp, sfpi::SFPIADD_MOD1_CC_NONE);
    TTI_SFPAND(0, p_sfpu::LREG14, Xp, 0);
}

// A whole 32x32 tile (32 rows of the SFPU's 32 lanes; the dest counter steps 2 per row through all 4 faces) in ONE
// software pipeline between _llk_math_eltwise_sfpu_start_ / _done_. out = in0's slot.
inline void aten_binary_rne_bf16_macro_tile(const uint32_t dst_in0, const uint32_t dst_in1) {
    const uint32_t off0 = (dst_in0 * 32) << 1;
    const uint32_t off1 = (dst_in1 * 32) << 1;
    // Prologue: row 0 (parity 0), no previous row.
    TT_SFPLOAD(ATEN_BINARY_MACRO_LB, InstrModLoadStore::DEFAULT, ADDR_MOD_7, off1);
    TT_SFPLOADMACRO((1 << 2) | 0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, off0);
    TT_SFPLOADMACRO((0 << 2) | 2, InstrModLoadStore::DEFAULT, ADDR_MOD_6, off0);
    TTI_SFPNOP;
    TTI_SFPNOP;
    // Rows 1..30 as 15 (odd, even) row pairs from the replay buffer.
    lltt::record(0, 10);
    aten_binary_rne_bf16_macro_row<1>(off0, off1);
    aten_binary_rne_bf16_macro_row<0>(off0, off1);
#pragma GCC unroll 0
    for (int i = 0; i < 15; ++i) {
        lltt::replay(0, 10);
    }
    // Row 31 (parity 1) + row 30's tail.
    lltt::replay(0, 5);
    // Epilogue: row 31's tail at the same schedule slots, then drain its store (@ +7 after its macro 0).
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPIADD(0, 1, 3, sfpi::SFPIADD_MOD1_CC_NONE);
    TTI_SFPAND(0, p_sfpu::LREG14, 3, 0);
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
}

template <BinaryOp BINOP>
inline void aten_binary_rne_bf16_macro_call(const uint32_t dst_in0, const uint32_t dst_in1) {
    _llk_math_eltwise_sfpu_start_(0);
    aten_binary_rne_bf16_macro_tile(dst_in0, dst_in1);
    _llk_math_eltwise_sfpu_done_();
}
#endif  // ATEN_BINARY_SFPU_MACRO

#if ATEN_BINARY_FAST_DIV
// =====================================================================================================================
// DivFast (Perf 2): float division at fp32 DEST, bf16 narrowing fused into the same pass. 18 SFPU instructions per row
// (+2 loads, 1 store; fp32: 19) instead of DivBinary's 33 + the bf16 Typecast pass's 7.
//   ma = setexp(a, 126)            sign(a) * [0.5, 1)
//   mb = setexp(b, 127)            sign(b) * [1, 2)
//   q  ~ ma / mb  in (0.25, 1)     fp32: DivBinary's own Newton quotient (seed + 1 Newton step + residual
//                                  correction), bit-identical to it, halved. bf16: seed + a cubic correction
//                                  q0 * (1 + e + e^2), e = 1 - mb*r, |rel err| ~ e^3.
//   fa = copyexp(1.0, a)           2^ea, +0 for a zero/subnormal a, +inf for an inf/NaN a
//   fb = copyexp(1.0, ~b)          2^(1-eb) (~b's exponent field is 255 - Eb), +inf for a zero/subnormal b, +0 for an
//                                  inf/NaN b; always a normal power of two for a normal b
//   a / b = q * fa * fb, multiplied MAX FIRST: x1 = q * max(fa, fb), out = x1 * min(fa, fb). max >= 1: x1 cannot over-
//     or underflow; max < 1: x1 > out, so x1 is normal whenever out is. Both factors are powers of two, so each
//     product is exact unless the FINAL one over- or underflows, which the MAD saturates / flushes like DivBinary's
//     final multiply.
//   Specials fall out of the factors: x/0 -> +-inf; 0/0 -> inf*0 = NaN; inf/x -> inf; x/inf -> 0; inf/inf -> NaN;
//   0/x -> 0 with the IEEE sign. NaN operands: mask(max(|a|, |b|) > +inf) (all-ones NaN, else +0) is the final MAD's
//   addend.
// bf16 rounding: a bf16 quotient A/B (8-bit significands) is never a bf16 rounding midpoint and sits at least
// 2^-16.86 (relative) from every one (exhaustive over all 128 x 128 significand pairs; (233, 241) is the closest). Any
// approximation within that distance rounds to torch's correctly rounded bf16 result under ANY round-to-nearest, so
// the narrowing is one SFPSTOCHRND fp32 -> fp16b in round-to-nearest mode (not stochastic). Measured 0 ULP vs torch on
// every normal bf16 input set incl. all 16384 significand pairs x signs x exponent offsets (perf_experiments/
// div_fast_rne/); fp32 results equal DivBinary's on every nonzero result, and zero results now carry the IEEE sign.
// Programmable constants: fp32 (Newton): Prgm0 = 2.0, Prgm1 = +inf bits. bf16 (cubic): Prgm0 = +inf bits.
// =====================================================================================================================
template <bool BF16>
inline void aten_binary_div_init() {
    if constexpr (BF16) {
        sfpi::vConstIntPrgm0 = 0x7F800000;
    } else {
        sfpi::vConstFloatPrgm0 = 2.0f;
        sfpi::vConstIntPrgm1 = 0x7F800000;
    }
}

template <bool BF16>
sfpi_inline sfpi::vFloat aten_binary_div_inf() {
    if constexpr (BF16) {
        return sfpi::vConstFloatPrgm0;
    } else {
        return sfpi::vConstFloatPrgm1;
    }
}

template <bool BF16>
sfpi_inline sfpi::vFloat aten_binary_div_row(const sfpi::vFloat a, const sfpi::vFloat b) {
    // NaN operands first (setsgn writes a new register, so a / b stay live): all-ones (a NaN) where
    // max(|a|, |b|) > +inf, +0 elsewhere.
    auto [alo, ahi] = sfpi::min_max(sfpi::setsgn(a, 0), sfpi::setsgn(b, 0));
    const sfpi::vFloat nan_in = sfpi::as<sfpi::vFloat>(sfpi::mask(ahi > aten_binary_div_inf<BF16>()));
    const sfpi::vFloat ma = sfpi::setexp(a, 126);  // sign(a) * [0.5, 1)
    const sfpi::vFloat mb = sfpi::setexp(b, 127);  // sign(b) * [1, 2)
    sfpi::vFloat r = sfpi::approx_recip(mb);
    sfpi::vFloat q;
    if constexpr (!BF16) {
        // DivBinary's sfpu_reciprocal_iter<1, true> + residual step: 2 - mb*r = -(mb*r - 2) exactly, and
        // r * (2 - mb*r) + 0 = r * -t - 0 for the nonzero product, so every value is DivBinary's (q halved).
        const sfpi::vFloat t = sfpi::vConstFloatPrgm0 - mb * r;
        r = r * t;
        q = ma * r;
        const sfpi::vFloat residual = ma - q * mb;
        q = q + residual * r;
    } else {
        const sfpi::vFloat e = 1.0f - mb * r;  // seed error: 1/mb = r / (1 - e)
        const sfpi::vFloat q0 = ma * r;
        const sfpi::vFloat t = e * e + e;
        q = q0 * t + q0;  // q0 * (1 + e + e^2), |rel err| ~ e^3
    }
    // Scale factors (last uses of b and a: copyexp rewrites them in place); the larger one multiplies first.
    sfpi::vFloat fb = sfpi::copyexp(1.0f, sfpi::as<sfpi::vFloat>(~sfpi::as<sfpi::vInt>(b)));
    sfpi::vFloat fa = sfpi::copyexp(1.0f, a);
    auto [lo, hi] = sfpi::min_max(fa, fb);
    const sfpi::vFloat x1 = q * hi;
    sfpi::vFloat out = x1 * lo - nan_in;  // x - (+0) keeps the product's zero sign
    if constexpr (BF16) {
        out = sfpi::as<sfpi::vFloat>(sfpi::convert<sfpi::vFloat16b>(out, sfpi::RoundMode::Nearest));
    }
    return out;
}

// One face (ITERATIONS rows) of out = a / b [narrowed to bf16]. Unrolled 8: the compiler moves the row body into the
// replay buffer.
template <bool BF16, int ITERATIONS>
inline void aten_binary_div(const uint32_t dst_in0, const uint32_t dst_in1, const uint32_t dst_out) {
    constexpr uint32_t dst_tile_size_sfpi = 32;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        const sfpi::vFloat a = sfpi::dst_reg[dst_in0 * dst_tile_size_sfpi];
        const sfpi::vFloat b = sfpi::dst_reg[dst_in1 * dst_tile_size_sfpi];
        sfpi::dst_reg[dst_out * dst_tile_size_sfpi] = aten_binary_div_row<BF16>(a, b);
        sfpi::dst_reg++;
    }
}
#endif  // ATEN_BINARY_FAST_DIV

}  // namespace ckernel::sfpu
#endif  // TRISC_MATH

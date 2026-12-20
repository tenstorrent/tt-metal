// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "sfpu/ckernel_sfpu_converter.h"

#include "ckernel_sfpu_recip.h"

namespace ckernel::sfpu {

// ============================================================================================================
// FP32: erfc(x) = 1 - erf(x)
//               = (2 / sqrt(pi)) * integral_x^inf exp(-w^2) dw
//
// Let a = min(|x|, 5). For negative inputs, erfc(-a) = 2 - erfc(a) so only a in [0, 5] is evaluated.
// Since exp(-a^2) decays rapidly over the interval [2, 5) (about 10 orders of magnitude), we can factor out exp(-a^2)
// so that we only need to fit the remaining part which changes gently.
//
// Formula:
//     erfc(a) = exp(-a^2) * t * Q(t - c),      Q is a degree-9 polynomial and t = 1 / (1 + a/2)
//
// To get the above result, we define w = a + v/(2a) and dw = dv/(2a), this helps us factor out exp(-a^2).
// On simplification, we get
//     erfc(a) = exp(-a^2) / (a * sqrt(pi)) * integral_0^inf exp(-v - v^2/(4a^2)) dv
// Since 1/a is unbounded in [0, 5], we define t = 1 / (1 + a/2).
//     a = 0 => t = 1
//     a = 5 => t = 2/7  -> t is a bounded variable in [2/7, 1]
// This lets us define a function Q(t-c) such that
//     erfc(a) ~= exp(-a^2) * t * Q(t - c),     where c = 323/512 = 0.630859375.
// The polynomial is centred at c so its coefficients are small and well-conditioned.
// Since c is a multiple of 2^-9, t - c is exact in fp32 for t in [0.25, 1).
// c = 323/512 was picked so that rounding c0 and c1 to fp32 costs at most 0.007 and 0.11 ULP.
//
// This code also uses u = 1/(2 + a) = t/2, which saves the multiply by 1/2.
//   denom   = 2 + a = d_hi + d_lo           d_hi = float(a + 2);  d_lo = a + (2 - d_hi) is the exact rounding error
//   u0      = 1/d_hi (to ~13 bits)          quadratic estimate (~7 bits) plus one Newton step  y <- y + y * (1 - m * y)
//   eps     = u0 * d_hi - 1 + u0 * d_lo     = u0 * denom - 1, the true residual (each multiply-add rounds once)
//   u       = u0 - u0 * eps                 = u0 * (1 - eps)
// Since 1/denom = u0/(1 + eps) = u0 * (1 - eps + eps^2 - ...), the remaining error is eps^2 ~ 2^-26, below fp32
// rounding. This residual step replaces the second Newton iteration.
//
// Wormhole has no reciprocal estimate instruction. u0 is built the way sfpu_reciprocal_iter<1> builds it:
//   m       = significand of d_hi, in [1, 2);  d_hi = m * 2^E
//   y       = k2 - k1*m + k0*m^2            quadratic estimate of 1/m (k0, k1, k2 live in vConstFloatPrgm0..2 and are
//                                           set by erfc_init), then one Newton step
//   u0      = y * 2^-E                      the power of two comes from the exponent field of d_hi
// d_hi is in [2, 7]. It is positive, finite and non-zero. This code drops the sign, zero and infinity handling of
// sfpu_reciprocal_iter. The scale is built as 0.5 * (~neg_d_hi with its mantissa cleared), which is exactly +2^-E, and
// the product y * scale needs no sign fix-up.
// The kernel carries the negated values neg_d_hi = -d_hi, neg_d_lo = -d_lo and neg_eps = -eps. Then the residual and
// the final correction are single multiply-adds with no negation step:
//     neg_eps = u0 * neg_d_hi + 1 + u0 * neg_d_lo        u = u0 * neg_eps + u0
// The reciprocal constants occupy vConstFloatPrgm0..2 (the BF16 kernel below reads them too). Q's c0 and c1 are
// loaded as immediates here.
//
// Since 2u = t exactly:
//     R = t * Q(t - c) = u * Q2(2u - c),     where Q2 = 2*Q (ERFC_Q_COEFFS are the coefficients of Q2)
//
// STEPS PER LANE:
//   1. a = min(|x|, 5)
//   2. u = 1/(2 + a) using an exact split of the denominator and a residual correction
//   3. split a^2 = hi + lo
//        a_hi = a with the low 12 mantissa bits cleared -> 12 significant bits (1 implicit + 11 stored)
//        hi   = a_hi * a_hi -> a 12-bit by 12-bit product needs 24 bits, exact in fp32
//        lo   = (a - a_hi) * (a + a_hi) ~= a^2 - a_hi^2     (a - a_hi is exact; |lo| < 0.02 for a <= 5)
//        arg = -(hi+lo) is in [-25, 0] (smallest result exp(-25) = 1.4e-11)
//      then exp(arg) by Cody-Waite range reduction:
//        We want arg = j*ln2 + f so that exp(x) = 2^j * exp(f) with integer j and |f| <~ ln2/2 (+ |lo|).
//        Rearranging,
//        j ~ round(-hi * log2(e))              integer in [-36, 0]
//        f ~ -hi - j*ln2_hi - j*ln2_lo - lo,   ln2 = ln2_hi + ln2_lo is closely representable in FP32.
//        Taylor expand exp(f) and keep the 1 + f term outside so that only a small part is rounded:
//            exp(f) = 1 + f + f^2 * rho(f)
//        where rho(f) = (e^f - 1 - f)/f^2 = 1/2 + f/6 + f^2/24 + ... varies slowly, so it is fitted by a polynomial in
//        f (Horner coefficients P0, P1, C2, C3, C4). Multiplying by 2^j in fp representation is just 1.m * 2^(E + j -
//        127) which is equivalent to adding j. So  2^j * exp(f) is equivalent to adding j to the biased exponent of
//        exp(f).
//   4. Q2 by Horner's rule, degree 9, in s = u - c/2 (that is (2u - c)/2) with the coefficients c_k * 2^k
//   5. erfc(a) = (exp(-a^2) * u) * Q2
//   6. erfc(x) = sg * erfc(a) + (1 - sg),  sg = copysign(1, x):  erfc(a) for x >= 0, 2 - erfc(a) for x < 0
//      sg is +-1. Then copying its sign onto e * u equals sg * (e * u) exactly, and the final multiply-add uses it
//      directly.
// ============================================================================================================

constexpr float ERFC_Q_CENTER = 6.308593750e-01f;
constexpr float ERFC_Q_HALF_CENTER = ERFC_Q_CENTER * 0.5f;
constexpr std::array<float, 10> ERFC_Q_COEFFS = {
    1.221113920e+00f,
    1.678530216e+00f,
    1.193264365e+00f,
    8.548802882e-02f,
    -4.240161776e-01f,
    -3.436279296e-02f,
    2.180175782e-01f,
    -4.714965820e-02f,
    -1.016845703e-01f,
    6.689453124e-02f};

// Q2(s) = sum c_k * s^k with s = 2u - c. The kernel uses s' = u - c/2 = s/2. The coefficient of s'^k is c_k * 2^k.
// Scaling by a power of two is exact, and it commutes with rounding. Horner in s' rounds exactly like Horner in s.
constexpr std::array<float, 10> erfc_q2_coeffs() {
    std::array<float, 10> r{};
    float scale = 1.0f;
    for (int k = 0; k < 10; ++k) {
        r[k] = ERFC_Q_COEFFS[k] * scale;
        scale *= 2.0f;
    }
    return r;
}
constexpr std::array<float, 10> ERFC_Q2_COEFFS = erfc_q2_coeffs();

// Mask to clear low 12 mantissa bits
constexpr std::uint32_t ERFC_A_HI_MASK = 0xFFFFF000U;
// Inputs with |x| >= 5 are clamped to 5 (the tail is tracked in #51137).
constexpr float ERFC_CLAMP = 5.0f;

// Constants of exp(f), |f| <~ 0.37.  They are the fp16-friendly refit of _sfpu_exp_fp32_accurate_ coefficients.
constexpr float ERFC_EXP_LOG2E = 1.442382812e+00f;
constexpr float ERFC_EXP_NEG_LN2_HI = -6.933593750e-01f;
constexpr float ERFC_EXP_NEG_LN2_LO = 2.121944417e-04f;  // -(ln2 - 0.693359375)
constexpr float ERFC_EXP_P0 = 1.390457153e-03f;
constexpr float ERFC_EXP_P1 = 8.377075195e-03f;
constexpr float ERFC_EXP_C2 = 4.166688485e-02f;
constexpr float ERFC_EXP_C3 = 1.666643702e-01f;
constexpr float ERFC_EXP_C4 = 0.5f;
// 1.5 * 2^23. Adding it to a float32 rounds that value to an integer which stays in the low mantissa bits.
constexpr float ERFC_EXP_ROUND_MAGIC = 12582912.0f;

inline bool bf16_dest_erfc();
template <int ITERATIONS>
inline void calculate_erfc_bf16();
// Whether BF16 DEST runs the generated erfc kernel as one call over the whole tile.
inline constexpr bool erfc_bf16_whole_tile = true;

// The ORDER below is deliberate. WH has no hardware interlock: when an instruction needs the result of the one right
// before it, the compiler has to insert an SFPNOP between them. This applies to multiply-add results. This kernel has
// long chains of dependent multiply-adds (the reciprocal, the exp polynomial and the Q2 polynomial). Independent chains
// are interleaved to fill those gaps. Only 8 general LREGs exist and there is no spilling. Each chain has to finish
// before too many others start.
// The order was picked by compiling candidates and counting the SFPU instructions of the loop body.
// Regrouping the statements keeps the results but can add NOPs.
template <int ITERATIONS = 8, bool is_fp32_dest_acc_en = true>
inline void calculate_erfc() {
    if constexpr (!is_fp32_dest_acc_en && ITERATIONS == 32) {
        if (bf16_dest_erfc()) {
            calculate_erfc_bf16<ITERATIONS>();
            return;
        }
    }
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x0 = sfpi::dst_reg[0];
        // Clamp x >= 5 returns erfc(5) and x <= -5 returns 2 - erfc(5) ~= 2
        sfpi::vFloat a = sfpi::min(sfpi::abs(x0), ERFC_CLAMP);
        // neg_d_hi = -d_hi with d_hi = fl(2 + a). Rounding is symmetric. This equals fl(-a - 2).
        sfpi::vFloat neg_a = -a;
        sfpi::vFloat neg_d_hi = neg_a - 2.0f;
        // a_hi = a with the low 12 mantissa bits cleared
        sfpi::vFloat a_hi = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vUInt>(a) & ERFC_A_HI_MASK);
        // neg_m = -m: the mantissa of d_hi with the sign and exponent of -1
        sfpi::vFloat neg_m = sfpi::copyman(-1.0f, neg_d_hi);
        // y = k2 - k1*m + k0*m^2 ~= 1/m by Horner's rule in -m
        sfpi::vFloat y = sfpi::vConstFloatPrgm1 + sfpi::vConstFloatPrgm0 * neg_m;
        // The exponent field of ~neg_d_hi is 255 - (biased exponent of d_hi) and its sign bit is 0
        sfpi::vUInt scale_bits = ~sfpi::as<sfpi::vUInt>(neg_d_hi);
        // scale = 2^(128 - biased exponent of d_hi), the mantissa of ~neg_d_hi is cleared
        sfpi::vFloat scale = sfpi::setman(sfpi::as<sfpi::vFloat>(scale_bits), 0);
        y = sfpi::vConstFloatPrgm2 + y * neg_m;
        // scale = 2^(127 - biased exponent of d_hi) = 2^-E
        scale *= 0.5f;
        // y_err = 1 - m*y, the error of the estimate
        sfpi::vFloat y_err = 1.0f + neg_m * y;
        // d_hi = fl(2 + a)
        sfpi::vFloat d_hi = -neg_d_hi;
        // Newton step: y = y + y * (1 - m*y)
        y = y + y * y_err;
        sfpi::vFloat hi = a_hi * a_hi;
        // u0 = 1/d_hi
        sfpi::vFloat u0 = y * scale;
        // lo = a^2 - a_hi^2 = (a - a_hi) * (a + a_hi)
        sfpi::vFloat a_lo = a - a_hi;
        // neg_eps = -eps = 1 - u0 * d_hi - u0 * d_lo
        sfpi::vFloat neg_eps = u0 * neg_d_hi + 1.0f;
        sfpi::vFloat a_sum = a + a_hi;
        // d_lo = a - (d_hi - 2): d_hi - 2 is exact, and so is the subtraction
        sfpi::vFloat d_m2 = d_hi - 2.0f;
        // exp(arg) = 2^j * exp(f)
        sfpi::vFloat arg = -hi;
        // neg_d_lo = -d_lo
        sfpi::vFloat neg_d_lo = d_m2 - a;
        sfpi::vFloat lo = a_lo * a_sum;
        // Adding 1.5*2^23 rounds arg*log2(e) to an integer; j is that integer and its low bits stay in tmp
        sfpi::vFloat tmp = arg * ERFC_EXP_LOG2E + ERFC_EXP_ROUND_MAGIC;
        neg_eps = u0 * neg_d_lo + neg_eps;
        sfpi::vFloat j = tmp - ERFC_EXP_ROUND_MAGIC;
        // f = -hi - j*ln2
        sfpi::vFloat f = j * ERFC_EXP_NEG_LN2_HI + arg;
        f = j * ERFC_EXP_NEG_LN2_LO + f;
        // rho(f) = (e^f - 1 - f)/f^2 by Horner's rule in f
        sfpi::vFloat rho = ERFC_EXP_P0;
        f = f - lo;
        rho = rho * f + ERFC_EXP_P1;
        rho = rho * f + ERFC_EXP_C2;
        rho = rho * f + ERFC_EXP_C3;
        // u = 1/(2 + a) = t/2 = u0 * (1 - eps)
        sfpi::vFloat u = u0 * neg_eps + u0;
        // sg = +1 for x >= 0 and -1 for x < 0
        sfpi::vFloat sg = sfpi::copysgn(sfpi::vFloat(1.0f), x0);
        sfpi::vFloat c9 = ERFC_Q2_COEFFS[9];
        // Horner chain for Q2(s), s = u - c/2 = (2u - c)/2. Its steps sit between the exp steps on purpose (see ORDER
        // above).
        sfpi::vFloat s = u - ERFC_Q_HALF_CENTER;
        // j (the low bits of tmp) shifted into the exponent field
        sfpi::vInt j_bits = sfpi::as<sfpi::vInt>(tmp) << 23;
        rho = rho * f + ERFC_EXP_C4;
        sfpi::vFloat q = c9 * s + ERFC_Q2_COEFFS[8];
        sfpi::vFloat cc7 = ERFC_Q2_COEFFS[7];
        q = q * s + cc7;
        sfpi::vFloat cc6 = ERFC_Q2_COEFFS[6];
        q = q * s + cc6;
        // exp(f) = (rho * f + 1) * f + 1
        sfpi::vFloat h = rho * f + 1.0f;
        sfpi::vFloat cc5 = ERFC_Q2_COEFFS[5];
        q = q * s + cc5;
        sfpi::vFloat ef = h * f + 1.0f;
        sfpi::vFloat cc3 = ERFC_Q2_COEFFS[3];
        sfpi::vFloat cc4 = ERFC_Q2_COEFFS[4];
        // e = exp(-a^2): add j to the biased exponent of exp(f)
        sfpi::vFloat e = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(ef) + j_bits);
        q = q * s + cc4;
        // 1 - sg = 0 for x >= 0 and 2 for x < 0
        sfpi::vFloat one_minus_sg = 1.0f - sg;
        q = q * s + cc3;
        sfpi::vFloat cc2 = ERFC_Q2_COEFFS[2];
        // e * u = exp(-a^2) * u
        sfpi::vFloat eu = e * u;
        q = q * s + cc2;
        q = q * s + ERFC_Q2_COEFFS[1];
        q = q * s + ERFC_Q2_COEFFS[0];
        // sg is +-1. Copying its sign onto eu equals sg * eu. A sign copy has no multiply-add latency.
        sfpi::vFloat sg_eu = sfpi::copysgn(eu, sg);
        // erfc(x) = sg*(eu*q) + (1 - sg): erfc(a) for x >= 0, 2 - erfc(a) for x < 0
        sfpi::dst_reg[0] = sg_eu * q + one_minus_sg;
        sfpi::dst_reg++;
    }
}

inline void init_erfc_bf16();

template <bool APPROXIMATION_MODE>
void erfc_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    sfpu_reciprocal_init</*APPROXIMATE=*/false>();
}

}  // namespace ckernel::sfpu

#include "ckernel_sfpu_erfc_bf16.h"

// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_sfpu_tanh.h"
#include "cmath_common.h"

namespace ckernel::sfpu {

// Whether BF16 DEST runs the generated tanhshrink kernel as one call over the whole tile.
inline constexpr bool tanhshrink_bf16_whole_tile = false;

// tanhshrink(x) = x - tanh(x).
// For small |x|, tanh(x) ~= x, so the subtractive form x - tanh(x) suffers catastrophic
// cancellation in bf16 (both operands round to the same value -> result 0). Instead, for
// |x| <= 1 we evaluate tanhshrink directly via the factored odd polynomial x^3 * Q(x^2)
// (Q is a minimax fit of (x - tanh(x))/x^3 on [0,1]); this preserves the x^3 leading
// behaviour and has no cancellation. For |x| > 1 the cancellation is mild, so we return
// x - tanh(x): bf16 uses a degree-3 tanh polynomial, fp32 the sigmoid form
// tanh(|x|) = 2 / (1 + 2^(-2 log2(e) |x|)) - 1 with an accurate 2^g and Newton reciprocal.
//
// Instruction count: a float literal that is not exactly bf16 costs two SFPLOADI, so
//  - tanhshrink_init() parks constants in vConstFloatPrgm0..2 (free operands): fp32 Q0, Q1 and -2.0;
//    bf16 Q0, Q1 and a1,
//  - the other bf16 coefficients and the fp32 c5, c6 are bf16-exact (one SFPLOADI each),
//  - bf16 declares Q2, Q3 and P0 before the loop, so they load once per call, not per row.

// fp32 Dest: tanhshrink of Dest rows 0 and 1 in one pass. Per row this is the same SFPMAD/SFPADD
// sequence with the same fp32 constants as the one-row loop body, so the outputs are bit-identical:
//  - the large-|x| path runs first on every lane of both rows (its lanes with |x| <= 1 are discarded),
//    the small path second, then a per-row v_if picks; x is re-read from Dest instead of kept live,
//    so both rows fit the 8 LRegs;
//  - the two rows' chains alternate, so no SFPMAD waits on its predecessor and each coefficient
//    SFPLOADI serves both rows;
//  - the rounding constant 2^23 + 2^22 is loaded once per pass for both rows;
//  - -2.0 sits in vConstFloatPrgm2 for the Newton steps and 2 y - 1 (Q2 is a literal);
//  - y * n has no "- 0.0": y * n is positive and normal, so adding -0.0 cannot change it.
inline void tanhshrink_fp32_two_rows() {
    constexpr float kNeg2Log2e = -2.88539008178e+00f;
    // |x| clamped to 9 (tanh(9) rounds to 1.0 in fp32): t = -2 log2(e) |x| in [-26, 0].
    sfpi::vFloat a0 = sfpi::dst_reg[0];
    sfpi::vFloat a1 = sfpi::dst_reg[1];
    a0 = sfpi::setsgn(a0, 0);
    a1 = sfpi::setsgn(a1, 0);
    a0 = sfpi::min(a0, 9.0f);
    a1 = sfpi::min(a1, 9.0f);
    const sfpi::vFloat k = kNeg2Log2e;
    sfpi::vFloat t0 = a0 * k;
    sfpi::vFloat t1 = a1 * k;
    // e^(-2|x|) = 2^t = 2^j * 2^g with j = round(t) (low bits of tmp) and g = t - j in [-0.5, 0.5].
    const sfpi::vFloat c231 = 12582912.0f;  // 2^23 + 2^22
    sfpi::vFloat tmp0 = t0 + c231;
    sfpi::vFloat tmp1 = t1 + c231;
    sfpi::vFloat g0 = t0 - (tmp0 - c231);
    sfpi::vFloat g1 = t1 - (tmp1 - c231);
    // Degree-5 minimax 2^g, Horner.
    sfpi::vFloat c = 1.3275146484375e-03f;
    sfpi::vFloat c4 = 9.6718287095e-03f;
    sfpi::vFloat r0 = g0 * c + c4;
    sfpi::vFloat r1 = g1 * c + c4;
    c = 5.5507119745e-02f;
    r0 = r0 * g0 + c;
    r1 = r1 * g1 + c;
    c = 2.4022237957e-01f;
    r0 = r0 * g0 + c;
    r1 = r1 * g1 + c;
    c = 6.9314700365e-01f;
    r0 = r0 * g0 + c;
    r1 = r1 * g1 + c;
    r0 = r0 * g0 + 1.0f;
    r1 = r1 * g1 + 1.0f;
    // 2^j: setexp takes the exponent from bits [7:0], where tmp holds j; + 127 adds the bias.
    sfpi::vFloat s0 = r0 * sfpi::setexp(1.0f, sfpi::as<sfpi::vInt>(tmp0) + 127) + 1.0f;
    sfpi::vFloat s1 = r1 * sfpi::setexp(1.0f, sfpi::as<sfpi::vInt>(tmp1) + 127) + 1.0f;
    // 1/s by two Newton steps from the LUT seed; s in [1, 1.14] on the lanes kept (|x| > 1).
    sfpi::vFloat y0 = sfpi::approx_recip(s0);
    sfpi::vFloat y1 = sfpi::approx_recip(s1);
    // -2.0 sits in vConstFloatPrgm2: n = s y + (-2) and h = -(y (-2)) - 1 are the same single SFPMADs
    // as s y - 2 and 2 y - 1 (sign flips and the product by 2 are exact).
    sfpi::vFloat n0 = s0 * y0 + sfpi::vConstFloatPrgm2;
    sfpi::vFloat n1 = s1 * y1 + sfpi::vConstFloatPrgm2;
    y0 = y0 * -n0;
    y1 = y1 * -n1;
    n0 = s0 * y0 + sfpi::vConstFloatPrgm2;
    n1 = s1 * y1 + sfpi::vConstFloatPrgm2;
    y0 = y0 * -n0;
    y1 = y1 * -n1;
    sfpi::vFloat h0 = -(y0 * sfpi::vConstFloatPrgm2) - 1.0f;  // tanh(|x|)
    sfpi::vFloat h1 = -(y1 * sfpi::vConstFloatPrgm2) - 1.0f;
    sfpi::vFloat d0 = sfpi::dst_reg[0];
    sfpi::vFloat d1 = sfpi::dst_reg[1];
    d0 = sfpi::setsgn(d0, 0);
    d1 = sfpi::setsgn(d1, 0);
    d0 = d0 - h0;  // |x| - tanh(|x|)
    d1 = d1 - h1;

    // Small |x| path: x^3 * Q(x^2), degree 6 in x^2 (Q0, Q1 in vConstFloatPrgm0..1).
    sfpi::vFloat x0 = sfpi::dst_reg[0];
    sfpi::vFloat x1 = sfpi::dst_reg[1];
    sfpi::vFloat u0 = x0 * x0;
    sfpi::vFloat u1 = x1 * x1;
    c = 4.177093505859375e-04f;
    sfpi::vFloat q5 = -2.50244140625e-03f;
    sfpi::vFloat q0 = u0 * c + q5;
    sfpi::vFloat q1 = u1 * c + q5;
    c = 8.2110390067e-03f;
    q0 = q0 * u0 + c;
    q1 = q1 * u1 + c;
    c = -2.1656692028e-02f;
    q0 = q0 * u0 + c;
    q1 = q1 * u1 + c;
    c = 5.393417924642563e-02f;
    q0 = q0 * u0 + c;
    q1 = q1 * u1 + c;
    q0 = q0 * u0 + sfpi::vConstFloatPrgm1;
    q1 = q1 * u1 + sfpi::vConstFloatPrgm1;
    q0 = q0 * u0 + sfpi::vConstFloatPrgm0;
    q1 = q1 * u1 + sfpi::vConstFloatPrgm0;
    x0 = sfpi::dst_reg[0];
    x1 = sfpi::dst_reg[1];
    x0 = x0 * u0;
    x1 = x1 * u1;
    q0 = x0 * q0;
    q1 = x1 * q1;
    x0 = sfpi::dst_reg[0];
    x1 = sfpi::dst_reg[1];
    sfpi::vFloat res0 = q0;
    sfpi::vFloat res1 = q1;

    v_if(sfpi::setsgn(x0, 0) > sfpi::vFloat(1.0f)) { res0 = sfpi::copysgn(d0, x0); }
    v_endif;
    sfpi::dst_reg[0] = res0;
    v_if(sfpi::setsgn(x1, 0) > sfpi::vFloat(1.0f)) { res1 = sfpi::copysgn(d1, x1); }
    v_endif;
    sfpi::dst_reg[1] = res1;
}

template <bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_tanhshrink() {
    if constexpr (is_fp32_dest_acc_en && ITERATIONS > 1) {
#pragma GCC unroll 4
        for (int d = 0; d < ITERATIONS / 2; d++) {
            tanhshrink_fp32_two_rows();
            sfpi::dst_reg += 2;
        }
        if constexpr (ITERATIONS % 2 == 0) {
            return;
        }
    }
    const sfpi::vFloat bq2 = 4.78515625e-02f, bq3 = -1.055908203125e-02f, bp0 = 6.2255859375e-02f;
    constexpr int kRows = (is_fp32_dest_acc_en && ITERATIONS > 1) ? ITERATIONS % 2 : ITERATIONS;
#pragma GCC unroll 8
    for (int d = 0; d < kRows; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vFloat ax = sfpi::setsgn(x, 0);  // |x|

        // --- small |x| path: tanhshrink(x) = x^3 * Q(x^2) ---
        // bf16 needs degree 3 in x^2; fp32 degree 6 (plain Horner: the even/odd split costs an extra op).
        // fp32: Q0, Q1 in vConstFloatPrgm0..1; bf16: Q0, Q1 in vConstFloatPrgm0..1.
        sfpi::vFloat u = x * x;
        sfpi::vFloat Q;
        if constexpr (is_fp32_dest_acc_en) {
            Q = PolynomialEvaluator::eval<PolynomialEvaluator::NoSplit>(
                u,
                sfpi::vConstFloatPrgm0,
                sfpi::vConstFloatPrgm1,
                5.393417924642563e-02f,
                -2.1656692028e-02f,
                8.2110390067e-03f,
                -2.50244140625e-03f,
                4.177093505859375e-04f);
        } else {
            Q = PolynomialEvaluator::eval(u, sfpi::vConstFloatPrgm0, sfpi::vConstFloatPrgm1, bq2, bq3);
        }
        sfpi::vFloat result = x * u * Q;  // default = small path

        // --- large |x| path: x - tanh(x) ---
        v_if(ax > sfpi::vFloat(1.0f)) {
            if constexpr (is_fp32_dest_acc_en) {
                // Evaluate on |x| (tanhshrink is odd). Clamp |x| to 9 (tanh(9) rounds to 1.0 in fp32)
                // so the saturation tail and +/-inf stay exact and t is bounded to [-26, -2.88].
                sfpi::vFloat axc = sfpi::min(ax, 9.0f);
                // e^(-2|x|) = 2^t = 2^j * 2^g with j = round(t) and g = t - j in [-0.5, 0.5]
                // (exact reduction, no ln2 multiply).
                constexpr float kNeg2Log2e = -2.88539008178e+00f;
                sfpi::vFloat t = axc * kNeg2Log2e;
                const sfpi::vFloat c231 = 12582912.0f;  // 2^23 + 2^22
                sfpi::vFloat tmp = t + c231;
                sfpi::vFloat g = t - (tmp - c231);
                // Degree-5 minimax 2^g (relative error ~1e-7, weighted by <= 0.21 in the result).
                sfpi::vFloat r = PolynomialEvaluator::eval<PolynomialEvaluator::NoSplit>(
                    g,
                    1.0f,
                    6.9314700365e-01f,
                    2.4022237957e-01f,
                    5.5507119745e-02f,
                    9.6718287095e-03f,
                    1.3275146484375e-03f);
                // 2^j: setexp takes the exponent from bits [7:0], where tmp holds j; + 127 adds the bias.
                sfpi::vFloat scale = sfpi::setexp(1.0f, sfpi::as<sfpi::vInt>(tmp) + 127);
                sfpi::vFloat s = r * scale + 1.0f;  // 1 + e^(-2|x|), in [1, 1.14]
                // 1/s by two Newton steps from the LUT seed. s is finite and >= 1, so the
                // zero / infinity NaN guard of _sfpu_reciprocal_ is not needed.
                sfpi::vFloat y = sfpi::approx_recip(s);
                sfpi::vFloat nt = s * y - 2.0f;
                y = y * -nt - 0.0f;
                nt = s * y - 2.0f;
                y = y * -nt - 0.0f;
                sfpi::vFloat tanh_ax = 2.f * y - 1.0f;  // tanh(|x|)
                result = sfpi::copysgn(ax - tanh_ax, x);
            } else {
                // tanh(|x|) via a degree-3 minimax fit on [1,3.3] (a1 in vConstFloatPrgm2).
                // The poly crosses 1.0 monotonically near x~3.05 and stays >1 beyond, so the
                // clamp to 1.0 holds the saturation tail exactly (including +/-inf).
                sfpi::vFloat p =
                    PolynomialEvaluator::eval(ax, bp0, sfpi::vConstFloatPrgm2, -4.12109375e-01f, 5.4443359375e-02f);
                p = sfpi::min(p, 1.0f);
                sfpi::vFloat tanhx = sfpi::copysgn(p, x);  // tanh(-x) = -tanh(x)
                result = x - tanhx;
            }
        }
        v_endif;

        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }

        sfpi::dst_reg[0] = result;
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en>
inline void tanhshrink_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    if constexpr (is_fp32_dest_acc_en) {
        // Q0, Q1 of the fp32 small-|x| polynomial.
        sfpi::vConstFloatPrgm0 = 3.333333134651184e-01f;
        sfpi::vConstFloatPrgm1 = -1.3333125412464142e-01f;
        // -2.0 for the Newton steps of 1/s (two-row loop).
        sfpi::vConstFloatPrgm2 = -2.0f;
    } else {
        // Q0, Q1 of the bf16 small-|x| polynomial and a1 of the large-|x| tanh polynomial.
        sfpi::vConstFloatPrgm0 = 3.333e-01f;
        sfpi::vConstFloatPrgm1 = -1.322e-01f;
        sfpi::vConstFloatPrgm2 = 1.058f;
    }
}

}  // namespace ckernel::sfpu

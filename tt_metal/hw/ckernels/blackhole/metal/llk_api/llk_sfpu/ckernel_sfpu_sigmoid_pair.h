// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
//
// Both logistic values s(x) and s(-x), s(x) = 1 / (1 + exp(-x)), from one exp and one reciprocal, for SFPU kernels
// that need the pair: silu'(x) = s(x) * (1 + x * s(-x)) uses both. Two steps:
//
//   es = sigmoid_pair_exp(x)           exp(-|x|) * 2^64, so that exp(-|x|) stays normal down to x = -64 - 126 ln 2
//   sigmoid_pair(es, s_abs, s_neg_abs)   s(|x|) and s(-|x|); the caller orders them by x's sign
//
// Where s(-|x|) is below the smallest normal (x < about -87), es * s_abs still holds s(-|x|) * 2^64 for a caller
// that rounds at that scale and scales back.
// sigmoid_pair_exp reads three constants from vConstFloatPrgm0-2: call sigmoid_pair_init() in the op's init.

#pragma once

#include "sfpi.h"

namespace ckernel::sfpu {

// log2(e) and the two highest coefficients of the degree-5 polynomial for 2^r on [-0.5, 0.5]. None is BF16 or FP16,
// so as literals each would take two SFPLOADIs per use.
inline void sigmoid_pair_init() {
    sfpi::vConstFloatPrgm0 = 1.4426950216293335f;
    sfpi::vConstFloatPrgm1 = 0.00958237424492836f;
    sfpi::vConstFloatPrgm2 = 0.05590646713972092f;
}

// exp(-|x|) * 2^64, as 2^t with t = -|x| log2(e) split into an integer n and a rest r in [-0.5, 0.5]: n goes into the
// exponent and 2^r is a polynomial. t is clamped at -191, where 2^(t + 64) is below the smallest normal; any lane
// whose scaled exponent is not positive is 0. A NaN x gives a NaN.
sfpi_inline sfpi::vFloat sigmoid_pair_exp(sfpi::vFloat x) {
    using namespace sfpi;
    vFloat t = -setsgn(x, 0) * vConstFloatPrgm0;  // t <= 0
    v_if(t < -191.0f) { t = -191.0f; }
    v_endif;
    // Adding 1.5 * 2^23 rounds t to an integer in the low mantissa bits of f.
    vFloat f = t + 12582912.0f;
    vFloat n = f - 12582912.0f;
    vInt k = as<vInt>(f) - 1262485504;  // the integer n, from f's bits
    vFloat r = t - n;
    vFloat p = vConstFloatPrgm1 * r + vConstFloatPrgm2;
    p = p * r + 0.24024108052253723f;
    p = p * r + 0.6931241750717163f;
    p = p * r + 1.0f;
    vInt exponent = exexp(p, ExponentMode::Biased) + k + 64;
    v_if(exponent <= 0) { p = 0.0f; }
    v_else { p = setexp(p, exponent); }
    v_endif;
    return p;
}

// From es = sigmoid_pair_exp(x): s_abs = s(|x|) = 1 / (1 + e) and s_neg_abs = s(-|x|) = e * s_abs, e = exp(-|x|).
// The reciprocal is the hardware's 7-bit estimate and two Newton steps, an error of about 2^-28 on 1 + e in [1, 2].
sfpi_inline void sigmoid_pair(sfpi::vFloat es, sfpi::vFloat& s_abs, sfpi::vFloat& s_neg_abs) {
    using namespace sfpi;
    vFloat e = es * 5.421010862427522e-20f;  // 2^-64
    vFloat denominator = e + 1.0f;
    vFloat p = approx_recip(denominator);
    p = p * (-denominator * p + 2.0f);
    p = p * (-denominator * p + 2.0f);
    s_abs = p;
    s_neg_abs = e * p;
}

}  // namespace ckernel::sfpu

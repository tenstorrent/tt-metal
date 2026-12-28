// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <limits>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "sfpi.h"
#include "ckernel_sfpu_exp.h"

namespace ckernel::sfpu {

// A float32's exponent bias, and the biased exponent of inf and NaN.
constexpr int LDEXP_FP32_EXPONENT_BIAS = 127;
constexpr int LDEXP_FP32_EXPONENT_INF_NAN = 255;

// The Wormhole and Blackhole kernel, with a plain store and dst_reg++, so that api/compute/ldexp.h builds for Quasar. It does not run there:
// Quasar takes ldexp through ttnn.experimental.quasar.ldexp, whose binary_ng never calls ldexp_binary_tile, and the
// main binary_ng that does cannot build its program on Quasar (its data movement kernels are not Quasar kernels).

// ldexp(a, b) = a * 2^b, without forming 2^b on its own. 2^b alone leaves the float range for b < -126 and
// b >= 128 although a * 2^b can still be a normal value (a = max bfloat16, b = -127.5 gives 1.4).
//
// b = n + f with n = rint(b) and f in [-0.5, 0.5], and a = m * 2^(ea - 127) with m in [1, 2). m * 2^f, taken as
// m + m * (2^f - 1) in one multiply-add so that a 2^f within half an ulp of 1 still moves m, is the only rounding and
// stays a normal value whatever a and b are; ea - 127 and n are then added to its biased exponent, which
// is exact. Past either end of the exponent range the result saturates to a signed inf or flushes to a signed zero, as
// the hardware does for subnormals. 2^f is exp2's fp32 minimax polynomial.
sfpi_inline sfpi::vFloat _sfpu_ldexp_fp32_(sfpi::vFloat a, sfpi::vFloat b) {
    // Adding 1.5 * 2^23 rounds to an integer, to nearest even, and leaves it in the low mantissa bits as a two's
    // complement integer. Any |n| above 512 saturates either way: a's own exponent spans less than that.
    constexpr float ROUND_TO_INT = 12582912.0f;
    constexpr int ROUND_TO_INT_BITS = 0x4B400000;
    const sfpi::vFloat b_clamped = sfpi::clamp(b, -512.0f, 512.0f);
    const sfpi::vFloat t = b_clamped + ROUND_TO_INT;
    const sfpi::vFloat f = b_clamped - (t - ROUND_TO_INT);
    const sfpi::vInt ea = sfpi::exexp(a, sfpi::ExponentMode::Biased);
    const sfpi::vFloat m = sfpi::setexp(a, LDEXP_FP32_EXPONENT_BIAS);

    sfpi::vFloat r = 0x1.41cp-13f;
    r = r * f + 0x1.5f4p-10f;
    r = r * f + 0x1.3b4p-7f;
    r = r * f + sfpi::vConstFloatPrgm2;
    r = r * f + sfpi::vConstFloatPrgm1;
    r = r * f + sfpi::vConstFloatPrgm0;
    r = r * f;
    // Added to result's debiased exponent, which makes it the biased exponent of the scaled value.
    const sfpi::vInt shift = ea + (sfpi::as<sfpi::vInt>(t) - ROUND_TO_INT_BITS);

    sfpi::vFloat result = m * r + m;

    // Zero and a flushed subnormal give a signed zero, inf and NaN stay as they are; a finite a takes its own
    // exponent and n back.
    sfpi::vInt e = sfpi::exexp(result);
    v_if(ea == 0) { result = sfpi::copysgn(sfpi::vFloat(0.0f), a); }
    v_elseif(ea == LDEXP_FP32_EXPONENT_INF_NAN) { result = a; }
    v_else {
        e += shift;
        v_if(e >= LDEXP_FP32_EXPONENT_INF_NAN) { result = sfpi::copysgn(sfpi::vFloat(std::numeric_limits<float>::infinity()), result); }
        v_elseif(e < 1) { result = sfpi::copysgn(sfpi::vFloat(0.0f), result); }
        v_else { result = sfpi::setexp(result, e); }
        v_endif;
    }
    v_endif;

    // b = +inf scales by inf and b = -inf by 0, so 0 * 2^inf and inf * 2^-inf are NaN; a NaN b stays NaN. A product
    // with 0 comes back as +0, so a's sign is put back.
    v_if(sfpi::exexp(b, sfpi::ExponentMode::Biased) == LDEXP_FP32_EXPONENT_INF_NAN) {
        sfpi::vFloat scale = b;
        v_if(b == -std::numeric_limits<float>::infinity()) { scale = 0.0f; }
        v_endif;
        result = sfpi::copysgn(a * scale, a);
    }
    v_endif;

    return result;
}

// The bfloat16 form takes ldexp(a, b) = (a * y) * y with y = 2^(b / 2). With b clamped to [-253.5, 254], which already
// saturates every bfloat16 a, b / 2 is in [-126.75, 127], so y is computed by exp2's bfloat16 body (its mantissa split)
// without a's exponent ever entering it, and a * y lies between a and the result. The multiplies themselves saturate
// to a signed inf or flush to zero, and they keep a zero or an inf a as it is (a bfloat16 DEST holds no -0, even for a
// plain multiply). The rounding of y counts twice; with a quintic for 2^u instead of exp2's quadratic, every pair of
// bfloat16 operands whose product lies within 2^-12 of the overflow midpoint lands on the same side as the exact
// product (the closest lies 2^-21.3 from it), and the rest of the range is within one bfloat16 ulp.
sfpi_inline sfpi::vFloat _sfpu_ldexp_bf16_(sfpi::vFloat a, sfpi::vFloat b) {
    // Biased as exp2 takes it, w = b / 2 + 127 is in [0.25, 254]. Below 1, y would be subnormal, which the multiplies
    // read as 0, although a * 2^-253 is normal for |a| >= 2^127. So y takes max(w, 1) and the product min(w, 1): a
    // bfloat16 b below -252 is -253, for which that is 1/2 = 2^(w - 1), or clamped to -253.5, for which 1/4 leaves
    // a * 2^-254, subnormal for any finite a and flushed by the multiplies. A factor of 0 there would make an inf a
    // NaN, which Blackhole does not store back as the signed inf.
    const auto [s, xlog2] = sfpi::min_max(sfpi::clamp(b, -253.5f, 254.0f) * 0.5f + static_cast<float>(LDEXP_FP32_EXPONENT_BIAS), sfpi::vFloat(1.0f));
    const sfpi::vInt z = _float_to_int32_for_exp_21f_(xlog2);
    const sfpi::vInt exponential_part = sfpi::exexp(sfpi::as<sfpi::vFloat>(z), sfpi::ExponentMode::Biased);
    sfpi::vFloat frac = sfpi::convert<sfpi::vFloat>(sfpi::exman(sfpi::as<sfpi::vFloat>(z)), sfpi::RoundMode::Nearest);
    // 2^u for u = frac / 2^23 in [0, 1), with the 2^-23 folded into the coefficients: 1 + a relative minimax quintic,
    // within 2^-21.9 as evaluated in float32 and in [1, 2) as setexp needs. The two leading coefficients are bfloat16
    // values, each a single immediate load. exp2's own quadratic (2^-9.2) and a cubic (2^-13.5) both round products
    // just below the overflow midpoint up to inf once y is squared: the cubic does so for 90 of the 426 pairs within
    // 2^-12 of it.
    frac = ((((sfpi::vFloat(0x1.eap-125f) * frac + sfpi::vFloat(0x1.28p-99f)) * frac + sfpi::vConstFloatPrgm2) * frac +
             sfpi::vConstFloatPrgm1) *
                frac +
            sfpi::vConstFloatPrgm0) *
               frac +
           1.0f;
    const sfpi::vFloat y = sfpi::setexp(frac, exponential_part);
    // A non-finite b goes through the clamp too: b = -inf gives 0, or inf for an inf a, and b = +inf gives a signed
    // inf, or 0 for a zero a, the limit of ldexp(0, b) over finite b. The fp32 form returns NaN for 0 * 2^inf and
    // inf * 2^-inf; a bfloat16 destination stores NaN as inf, and checking for those two cases here costs about a
    // fifth of a bfloat8_b ldexp.
    return a * y * y * s;
}

// APPROXIMATION_MODE is accepted and ignored: both forms are exact up to their one rounding.
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void calculate_sfpu_ldexp(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    constexpr std::uint32_t dst_tile_size_sfpi = 32;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        const sfpi::vFloat a = sfpi::dst_reg[dst_index_in0 * dst_tile_size_sfpi];
        const sfpi::vFloat b = sfpi::dst_reg[dst_index_in1 * dst_tile_size_sfpi];
        sfpi::vFloat result;
        if constexpr (is_fp32_dest_acc_en) {
            result = _sfpu_ldexp_fp32_(a, b);
        } else {
            // SFPSTORE truncates to bfloat16; round to nearest instead, ties away from zero.
            result = sfpi::convert<sfpi::vFloat16b>(_sfpu_ldexp_bf16_(a, b), sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi] = result;
        sfpi::dst_reg++;
    }
}

// The fp32 polynomial's last three coefficients, the ones exp2_init loads for an fp32 destination, or the bfloat16
// quintic's lower three, none of which fits a single immediate load.
template <bool is_fp32_dest_acc_en>
inline void calculate_sfpu_ldexp_init() {
    if constexpr (is_fp32_dest_acc_en) {
        sfpi::vConstFloatPrgm0 = 0x1.62e42ep-1f;
        sfpi::vConstFloatPrgm1 = 0x1.ebfba0p-3f;
        sfpi::vConstFloatPrgm2 = 0x1.c6afd8p-5f;
    } else {
        sfpi::vConstFloatPrgm0 = 0x1.62e450p-24f;
        sfpi::vConstFloatPrgm1 = 0x1.ebe5a6p-49f;
        sfpi::vConstFloatPrgm2 = 0x1.c8d526p-74f;
    }
}

}  // namespace ckernel::sfpu

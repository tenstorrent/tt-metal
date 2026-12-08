// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <limits>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "sfpi.h"

namespace ckernel::sfpu {

// ldexp(a, b) = a * 2^b, without forming 2^b on its own. 2^b alone leaves the float range for b < -126 and
// b >= 128 although a * 2^b can still be a normal value (a = max bfloat16, b = -127.5 gives 1.4).
//
// b = n + f with n = rint(b) and f in [-0.5, 0.5]. a * 2^f is the only rounding, with 2^f from exp2's fp32
// minimax polynomial, and n is then added to the biased exponent of that product, which is exact. Past either end
// of the exponent range the result saturates to a signed inf or flushes to a signed zero, as the hardware does for
// subnormals.
sfpi_inline sfpi::vFloat _sfpu_ldexp_(sfpi::vFloat a, sfpi::vFloat b) {
    // Any |n| above 512 saturates: a's own exponent spans less than that.
    const sfpi::vFloat b_clamped = sfpi::clamp(b, -512.0f, 512.0f);
    const sfpi::vSMag16 sm = sfpi::convert<sfpi::vSMag16>(b_clamped, sfpi::RoundMode::Nearest);
    const sfpi::vFloat n = sfpi::convert<sfpi::vFloat>(sm, sfpi::RoundMode::Nearest);
    const sfpi::vFloat f = b_clamped - n;

    // exp2's polynomial for 2^f, interleaved with the conversion of n from sign-magnitude to two's complement.
    sfpi::vFloat r = 0x1.41cp-13f;
    r = r * f + 0x1.5f4p-10f;
    r = r * f + 0x1.3b4p-7f;
    sfpi::vInt i = sfpi::abs(sfpi::as<sfpi::vInt>(sm));
    r = r * f + sfpi::vConstFloatPrgm2;
    i = sfpi::as<sfpi::vInt>(sfpi::copysgn(sfpi::as<sfpi::vFloat>(i), n));
    r = r * f + sfpi::vConstFloatPrgm1;
    r = r * f + sfpi::vConstFloatPrgm0;
    r = r * f + 1.0f;

    sfpi::vFloat result = a * r;

    // Zero, a flushed subnormal, inf and NaN keep their value; a finite product takes n in its exponent.
    sfpi::vInt e = sfpi::exexp(result, sfpi::ExponentMode::Biased);
    v_if(e == 0) { result = sfpi::copysgn(sfpi::vFloat(0.0f), result); }
    v_elseif(e < 255) {
        e += i;
        v_if(e >= 255) { result = sfpi::copysgn(sfpi::vFloat(std::numeric_limits<float>::infinity()), result); }
        v_elseif(e < 1) { result = sfpi::copysgn(sfpi::vFloat(0.0f), result); }
        v_else { result = sfpi::setexp(result, e); }
        v_endif;
    }
    v_endif;

    // b = +inf scales by inf and b = -inf by 0, so 0 * 2^inf and inf * 2^-inf are NaN; a NaN b stays NaN.
    v_if(sfpi::exexp(b, sfpi::ExponentMode::Biased) == 255) {
        sfpi::vFloat scale = b;
        v_if(b == -std::numeric_limits<float>::infinity()) { scale = 0.0f; }
        v_endif;
        result = a * scale;
    }
    v_endif;

    return result;
}

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void calculate_sfpu_ldexp(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    constexpr std::uint32_t dst_tile_size_sfpi = 32;
    for (int d = 0; d < ITERATIONS; d++) {
        const sfpi::vFloat a = sfpi::dst_reg[dst_index_in0 * dst_tile_size_sfpi];
        const sfpi::vFloat b = sfpi::dst_reg[dst_index_in1 * dst_tile_size_sfpi];
        sfpi::vFloat result = _sfpu_ldexp_(a, b);
        if constexpr (!is_fp32_dest_acc_en) {
            // SFPSTORE truncates to bfloat16; round to nearest even instead.
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi] = result;
        sfpi::dst_reg++;
    }
}

// The polynomial's last three coefficients, the ones exp2_init loads for an fp32 destination. ldexp needs them for
// either destination precision.
inline void calculate_sfpu_ldexp_init() {
    sfpi::vConstFloatPrgm0 = 0x1.62e42ep-1f;
    sfpi::vConstFloatPrgm1 = 0x1.ebfba0p-3f;
    sfpi::vConstFloatPrgm2 = 0x1.c6afd8p-5f;
}

}  // namespace ckernel::sfpu

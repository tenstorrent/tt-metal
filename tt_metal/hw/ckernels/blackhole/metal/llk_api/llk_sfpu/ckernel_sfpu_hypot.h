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

// hypot(a, b) = sqrt(a^2 + b^2) without forming a^2 or b^2 at a's and b's own scale. a^2 alone flushes to zero below
// 2^-63 and overflows from 2^64, although hypot is a normal value over the whole float range up to its own overflow.
//
// With m = max(|a|, |b|), n = min(|a|, |b|) and e = m's biased exponent, both are scaled by 2^(128 - e), a normal value
// for every normal m, so m' is in [2, 4) and the scaling is exact (n' may flush to zero, but then n'^2 is below m'^2's
// ulp). r = sqrt(m'^2 + n'^2) is in [2, 4 * sqrt(2)), and r / 2 times 2^(e - 127), again a normal value, scales it
// back; past the top of the range that multiply saturates to inf.
template <bool is_fp32_dest_acc_en>
sfpi_inline sfpi::vFloat _sfpu_hypot_(sfpi::vFloat a, sfpi::vFloat b) {
    const auto [n, m] = sfpi::min_max(sfpi::abs(a), sfpi::abs(b));
    const sfpi::vInt e = sfpi::exexp(m, sfpi::ExponentMode::Biased);
    const sfpi::vFloat scale = sfpi::setexp(sfpi::vFloat(1.0f), sfpi::vInt(255) - e);
    const sfpi::vFloat ms = m * scale;
    const sfpi::vFloat ns = n * scale;
    const sfpi::vFloat s = ms * ms + ns * ns;

    // sqrt(s) for s in [4, 32), by ckernel_sfpu_sqrt.h's algorithms without their zero, inf and negative cases: an
    // initial reciprocal root from the bit pattern, then one polynomial step and a Newton step on the root for 23 bits,
    // or a single step for the 10 a bfloat16 result needs.
    sfpi::vFloat y = sfpi::as<sfpi::vFloat>(sfpi::vConstIntPrgm0 - sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(s) >> 1));
    sfpi::vFloat sy = s * y;
    sfpi::vFloat r;
    if constexpr (is_fp32_dest_acc_en) {
        const sfpi::vFloat c = -y * sy;
        y = y * (sfpi::vConstFloatPrgm1 + c * (sfpi::vConstFloatPrgm2 + c));
        sy = s * y;
        r = (1.0f - y * sy) * (0.5f * sy) + sy;
    } else {
        r = sy * (sfpi::vConstFloatPrgm1 - y * sy);
    }

    sfpi::vFloat result = sfpi::addexp(r, -1) * sfpi::setexp(sfpi::vFloat(1.0f), e);
    // A zero or flushed m makes both operands zero. An inf or NaN m: hypot(±inf, x) is inf even for a NaN x, and a
    // NaN otherwise gives NaN; SFPSWAP orders the magnitudes as integers, so a NaN is the larger one.
    v_if(e == 0) { result = 0.0f; }
    v_elseif(e == 255) {
        result = m;
        const sfpi::vInt inf_bits = sfpi::as<sfpi::vInt>(sfpi::vFloat(std::numeric_limits<float>::infinity()));
        v_if(sfpi::as<sfpi::vInt>(n) == inf_bits) { result = n; }
        v_endif;
    }
    v_endif;
    return result;
}

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void calculate_sfpu_hypot(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    constexpr std::uint32_t dst_tile_size_sfpi = 32;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        const sfpi::vFloat a = sfpi::dst_reg[dst_index_in0 * dst_tile_size_sfpi];
        const sfpi::vFloat b = sfpi::dst_reg[dst_index_in1 * dst_tile_size_sfpi];
        sfpi::vFloat result = _sfpu_hypot_<is_fp32_dest_acc_en>(a, b);
        if constexpr (!is_fp32_dest_acc_en) {
            // SFPSTORE truncates to bfloat16; round to nearest even instead.
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi] = result;
        sfpi::dst_reg++;
    }
}

// The sqrt constants, as sqrt_init loads them for the 23-bit and the approximate algorithm.
template <bool is_fp32_dest_acc_en>
inline void calculate_sfpu_hypot_init() {
    if constexpr (is_fp32_dest_acc_en) {
        sfpi::vConstIntPrgm0 = 0x5f1110a0;
        sfpi::vConstFloatPrgm1 = 2.2825186f;
        sfpi::vConstFloatPrgm2 = 2.2533049f;
    } else {
        sfpi::vConstIntPrgm0 = 0x5f0b3892;
        sfpi::vConstFloatPrgm1 = 1.89099014875f;
    }
}

}  // namespace ckernel::sfpu

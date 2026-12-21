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

// The Wormhole and Blackhole kernel, unchanged, so that api/compute/hypot.h builds for Quasar. It does not run there:
// Quasar takes hypot through ttnn.experimental.quasar.hypot, whose binary_ng still lowers HYPOT to the SQUARE chain,
// and the main binary_ng that calls hypot_binary_tile cannot build its program on Quasar (its data movement kernels are
// not Quasar kernels).

// hypot(a, b) = sqrt(a^2 + b^2) without forming a^2 or b^2 at a's and b's own scale. a^2 alone flushes to zero below
// 2^-63 and overflows from 2^64, although hypot is a normal value over the whole float range up to its own overflow.
//
// With m = max(|a|, |b|), n = min(|a|, |b|) and e = m's biased exponent, both are scaled by 2^(128 - e), a normal value
// for every normal m, so m' is in [2, 4) and the scaling is exact (n' may flush to zero, but then n'^2 is below m'^2's
// ulp). r = sqrt(m'^2 + n'^2) is in [2, 4 * sqrt(2)), and r / 2 times 2^(e - 127), again a normal value, scales it
// back; past the top of the range that multiply saturates to inf. The SFPU loads a subnormal operand as zero, so a
// subnormal n is dropped even when n'^2 would count, and a subnormal m gives 0.
template <bool is_fp32_dest_acc_en>
sfpi_inline sfpi::vFloat _sfpu_hypot_(sfpi::vFloat a, sfpi::vFloat b) {
    // setsgn rather than abs, which keeps a -NaN's sign and would sort it below every magnitude.
    auto [n, m] = sfpi::min_max(sfpi::setsgn(a, 0), sfpi::setsgn(b, 0));
    // hypot(±inf, x) is inf even for a NaN x. With both signs clear SFPSWAP orders the magnitudes as integers, so a
    // NaN is the larger one; an inf n then makes m inf, and only m is needed past this point.
    const sfpi::vInt inf_bits = sfpi::as<sfpi::vInt>(sfpi::vFloat(std::numeric_limits<float>::infinity()));
    v_if(sfpi::as<sfpi::vInt>(n) == inf_bits) { m = n; }
    v_endif;
    const sfpi::vFloat scale =
        sfpi::setexp(sfpi::vFloat(1.0f), sfpi::vInt(255) - sfpi::exexp(m, sfpi::ExponentMode::Biased));
    const sfpi::vFloat ms = m * scale;
    const sfpi::vFloat ns = n * scale;
    const sfpi::vFloat ns2 = ns * ns;
    const sfpi::vFloat s = ms * ms + ns2;

    // sqrt(s) for s in [4, 32), the 23-bit algorithm of the Wormhole and Blackhole ckernel_sfpu_sqrt.h without its
    // zero, inf and negative cases: an initial reciprocal root from the bit pattern, one polynomial step and a final
    // Newton step on the root. A bfloat16 result needs all 23 bits too: hypot(max bfloat16, 2.1e37) is within 2^-17 of
    // the midpoint to inf.
    sfpi::vFloat y = sfpi::as<sfpi::vFloat>(sfpi::vConstIntPrgm0 - sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(s) >> 1));
    sfpi::vFloat sy = s * y;
    const sfpi::vFloat c = -y * sy;
    y = y * (sfpi::vConstFloatPrgm1 + c * (sfpi::vConstFloatPrgm2 + c));
    sy = s * y;
    sfpi::vFloat r;
    if constexpr (is_fp32_dest_acc_en) {
        // The Newton step on the operands rather than on s, which has already rounded away the low bits of ns^2:
        // the residual ms^2 + ns^2 - sy^2 is (ms - sy) * (ms + sy) + ns^2, where ms - sy is exact (sy is within a
        // factor of 2 of ms). When n << m, r is then rounded once from a value good to about 2^-39, so only a hypot that
        // close to a rounding midpoint can round the other way (hypot(FLT_MAX, 0x1p+116) is 1.3e-15 above the overflow
        // one). ns^2 and ms + sy are each rounded before the multiply-add, which for n near m leaves about 2^-25 relative
        // in r: still faithfully rounded, with a band of about 1e-8 around the overflow threshold.
        r = (ms - sy) * (ms + sy) + ns2;
        r = r * sfpi::addexp(y, -1 /*delta*/) + sy;
    } else {
        r = (1.0f - y * sy) * sfpi::addexp(sy, -1 /*delta*/) + sy;
    }

    // m's exponent is taken again here rather than kept live through the root.
    const sfpi::vInt e = sfpi::exexp(m, sfpi::ExponentMode::Biased);
    sfpi::vFloat result = sfpi::addexp(r, -1 /*delta*/) * sfpi::setexp(sfpi::vFloat(1.0f), e);
    // A zero or flushed m makes both operands zero; an inf or NaN m is the result.
    v_if(e == 0) { result = 0.0f; }
    v_elseif(e == 255) { result = m; }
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
            // SFPSTORE truncates to bfloat16; round to nearest instead, ties away from zero.
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi] = result;
        sfpi::dst_reg++;
    }
}

// The 23-bit sqrt's seed and coefficients: sqrt_23_bit_seed, sqrt_23_bit_c1 and sqrt_23_bit_c2 in the Wormhole and
// Blackhole ckernel_sfpu_sqrt.h. Quasar's sqrt uses another algorithm, so they are repeated here.
constexpr std::uint32_t hypot_sqrt_seed = 0x5f1110a0;
constexpr float hypot_sqrt_c1 = 2.2825186f;
constexpr float hypot_sqrt_c2 = 2.2533049f;

inline void calculate_sfpu_hypot_init() {
    sfpi::vConstIntPrgm0 = hypot_sqrt_seed;
    sfpi::vConstFloatPrgm1 = hypot_sqrt_c1;
    sfpi::vConstFloatPrgm2 = hypot_sqrt_c2;
}

}  // namespace ckernel::sfpu

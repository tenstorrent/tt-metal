// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// Rounds every value of a face to the grid of the block-float format the packer then writes (MANT_BITS = 7 for
// Bfp8_b, 3 for Bfp4_b), so the pack has nothing left to round: to nearest, ties to even, as the host does. A block
// is one Dest row of 16 values sharing the largest exponent among them. One SFPLOAD holds the even or odd columns
// of four rows, eight lanes per row, so the block maximum is the lanewise max of the even and odd loads followed by
// a butterfly over each group of eight lanes.
//
// Each block is scaled by 2^(127 - block_exp), which puts its largest value in [1, 2) and is exact. There one grid
// step is 2^(1 - MANT_BITS), so adding 1.5 * 2^(24 - MANT_BITS) lands where one float ulp is one step: the add rounds
// to the grid, and subtracting the constant back is exact. A value that rounds up past the largest mantissa is clamped
// back to it, as the host does, and the result is scaled back. Blocks of inf/NaN, or whose largest value is at least
// 2^127 (no exact down-scale to [1, 2) exists for them), are left to the packer.
// The host aligns each mantissa to the block exponent with a right shift, which drops the bits below 2^-23 of the
// block scaled to [1, 2), and rounds what is left. Clearing those bits of a scaled value v (the lowest 127 - exponent
// of its mantissa, all of them below 2^-23) keeps a value just above a tie on the host's side of it. Only a Float32
// source has such bits near a tie: a bfloat16 or bfloat8_b value with any of them is below 2^-16 of its block, which
// rounds to 0 either way.
sfpi_inline sfpi::vFloat round_to_bfp_host_aligned(sfpi::vFloat v) {
    const sfpi::vInt dropped = 127 - sfpi::exexp(v, sfpi::ExponentMode::Biased);
    v_if(dropped >= 24) { v = 0.0f; }
    v_elseif(dropped > 0) {
        v = sfpi::as<sfpi::vFloat>(
            sfpi::shft(sfpi::shft(sfpi::as<sfpi::vUInt>(v), 0 - dropped, sfpi::ShiftMode::Logical), dropped));
    }
    v_endif;
    return v;
}

template <bool APPROXIMATION_MODE, int ITERATIONS, std::uint32_t MANT_BITS, bool INPUT_FP32 = false>
inline void calculate_round_to_bfp() {
    static_assert(MANT_BITS == 7 || MANT_BITS == 3, "Bfp8_b keeps 7 mantissa bits, Bfp4_b 3");
    constexpr float ROUNDING_CONSTANT = 1.5f * static_cast<float>(1u << (24 - MANT_BITS));
    // The largest grid value once the block is scaled to [1, 2).
    constexpr float LARGEST = 2.0f - 1.0f / static_cast<float>(1u << (MANT_BITS - 1));
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS / 2; d++) {
        sfpi::vFloat even = sfpi::dst_reg[0];
        sfpi::vFloat odd = sfpi::dst_reg[1];

        sfpi::vFloat block_max = sfpi::max(sfpi::abs(even), sfpi::abs(odd));
        sfpi::vFloat rotated = sfpi::subvec_shflror1(block_max);
        block_max = sfpi::max(block_max, rotated);
        rotated = sfpi::subvec_shflror1(block_max);
        rotated = sfpi::subvec_shflror1(rotated);
        block_max = sfpi::max(block_max, rotated);
        rotated = sfpi::subvec_shflror1(block_max);
        rotated = sfpi::subvec_shflror1(rotated);
        rotated = sfpi::subvec_shflror1(rotated);
        rotated = sfpi::subvec_shflror1(rotated);
        block_max = sfpi::max(block_max, rotated);
        sfpi::vInt block_exp = sfpi::exexp(block_max, sfpi::ExponentMode::Biased);

        v_if(block_exp > 0 && block_exp < 254) {
            const sfpi::vFloat to_unit = sfpi::setexp(sfpi::vFloat(1.0f), 254 - block_exp);
            const sfpi::vFloat from_unit = sfpi::setexp(sfpi::vFloat(1.0f), block_exp);
            sfpi::vFloat even_scaled = even * to_unit;
            sfpi::vFloat odd_scaled = odd * to_unit;
            if constexpr (INPUT_FP32) {
                even_scaled = round_to_bfp_host_aligned(even_scaled);
                odd_scaled = round_to_bfp_host_aligned(odd_scaled);
            }
            const sfpi::vFloat even_rounded = (even_scaled + ROUNDING_CONSTANT) - ROUNDING_CONSTANT;
            const sfpi::vFloat odd_rounded = (odd_scaled + ROUNDING_CONSTANT) - ROUNDING_CONSTANT;
            sfpi::dst_reg[0] =
                sfpi::copysgn(sfpi::min(sfpi::abs(even_rounded), sfpi::vFloat(LARGEST)) * from_unit, even);
            sfpi::dst_reg[1] = sfpi::copysgn(sfpi::min(sfpi::abs(odd_rounded), sfpi::vFloat(LARGEST)) * from_unit, odd);
        }
        v_endif;
        sfpi::dst_reg += 2;
    }
}

}  // namespace sfpu
}  // namespace ckernel

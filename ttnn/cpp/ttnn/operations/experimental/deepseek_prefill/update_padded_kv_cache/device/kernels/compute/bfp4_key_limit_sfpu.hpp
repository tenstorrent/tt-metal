// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Encoder of limited BFP4 index keys, shared by update_padded_kv_cache and indexer_fused: every value of a DEST tile is
// clamped to +-limit and rounded to BFP4 as the host packs it (the 16 values of a face row share the largest exponent
// E; each value goes to the nearest multiple of 2^(E - 2), ties to even, at most 7 of them). The packer that follows
// then only copies bits; on its own it truncates to BFP4. Decode's key write rounds by the same rule, so both sides
// store the same bytes.
//
// An SFPU vector holds 4 face rows x 8 even or odd columns, so a group's largest value is the maximum over its even and
// odd vectors and then over the 8 lanes of its row. Fp32 DEST values are first rounded to BF16 as the packer rounds
// them, since decode encodes BF16 keys. Groups whose largest magnitude is below 2^-124 become 0.
#pragma once

#include <cstdint>

#include "api/compute/compute_kernel_api.h"

#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {

// Magnitude bits of a BFP4 value.
constexpr int kBfp4MagnitudeBits = 3;

// Each lane: the maximum of itself and the lane `distance` away.
sfpi_inline sfpi::vFloat bfp4_max_across(sfpi::vFloat v, int distance) {
    sfpi::vFloat other = v;
#pragma GCC unroll 8
    for (int i = 0; i < distance; ++i) {
        other = sfpi::subvec_shflror1(other);
    }
    return sfpi::max(v, other);
}

// `value` to the grid of a group whose largest biased exponent is `exponent`.
sfpi_inline sfpi::vFloat bfp4_round(sfpi::vFloat value, sfpi::vInt exponent) {
    constexpr int fraction_bits = kBfp4MagnitudeBits - 1;
    constexpr float largest = 2.0f - 1.0f / (1 << fraction_bits);
    // Adding 2^23 steps rounds to a whole step.
    const sfpi::vFloat shift = sfpi::setexp(sfpi::vFloat(1.0f), exponent + (23 - fraction_bits));
    sfpi::vFloat magnitude = sfpi::setsgn(value, 0);
    magnitude = magnitude + shift;
    magnitude = magnitude - shift;
    magnitude = sfpi::min(magnitude, sfpi::setexp(sfpi::vFloat(largest), exponent));
    sfpi::vFloat rounded = sfpi::copysgn(magnitude, value);
    v_if(magnitude == 0.0f) { rounded = 0.0f; }
    v_endif;
    v_if(exponent < kBfp4MagnitudeBits) { rounded = 0.0f; }
    v_endif;
    return rounded;
}

template <std::uint32_t LIMIT_BITS, bool is_fp32_dest_acc_en>
sfpi_inline sfpi::vFloat bfp4_limited_load(int vector) {
    constexpr float limit = __builtin_bit_cast(float, LIMIT_BITS);
    sfpi::vFloat value = sfpi::dst_reg[vector];
    if constexpr (is_fp32_dest_acc_en) {
        value = sfpi::convert<sfpi::vFloat16b>(value, sfpi::RoundMode::Nearest);
    }
    return sfpi::min(sfpi::max(value, -limit), limit);
}

// One face, in 4-row groups.
template <std::uint32_t LIMIT_BITS, bool is_fp32_dest_acc_en, int ITERATIONS = 4>
inline void calculate_bfp4_key_limit() {
    for (int d = 0; d < ITERATIONS; ++d) {
        sfpi::vFloat even = bfp4_limited_load<LIMIT_BITS, is_fp32_dest_acc_en>(0);
        sfpi::vFloat odd = bfp4_limited_load<LIMIT_BITS, is_fp32_dest_acc_en>(1);
        sfpi::vFloat largest = sfpi::max(sfpi::abs(even), sfpi::abs(odd));
        largest = bfp4_max_across(largest, 4);
        largest = bfp4_max_across(largest, 2);
        largest = bfp4_max_across(largest, 1);
        const sfpi::vInt exponent = sfpi::exexp(largest, sfpi::ExponentMode::Biased);
        sfpi::dst_reg[0] = bfp4_round(even, exponent);
        sfpi::dst_reg[1] = bfp4_round(odd, exponent);
        sfpi::dst_reg += 2;
    }
}

}  // namespace ckernel::sfpu
#endif

// Declared on every compute thread; the SFPU code above exists only on the math one.
ALWI void bfp4_key_limit_tile_init() { MATH((SFPU_UNARY_INIT(unused))); }

template <std::uint32_t LIMIT_BITS>
ALWI void bfp4_key_limit_tile(std::uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_bfp4_key_limit, (LIMIT_BITS, DST_ACCUM_MODE), idst, VectorMode::RC));
}

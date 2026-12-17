// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "llk_defs.h"

// Helper function for _sfpu_binary_power_
// This function is based on _float32_to_int32_, but expects a positive input, which simplifies the code
// and makes it faster
sfpi_inline sfpi::vInt _float_to_int32_positive_(sfpi::vFloat in) {
    sfpi::vInt exp = sfpi::exexp(in);  // extract exponent
    // In-range value, computed for every lane: the mantissa with its implicit one, shifted left by
    // (exponent - 23) (23 is the number of float32 mantissa bits). SFPSHFT has no side effects, so lanes that
    // are out of range (|in| < 1.0 shifts right by up to 150; exp >= 31 overflows) just produce a value the
    // fix-ups below overwrite. Keeping it out of the predicate avoids the PUSHC/POPC and register shuffles of
    // a three-arm v_if / v_elseif / v_else chain.
    sfpi::vInt man = sfpi::exman(in, sfpi::MantissaMode::ImplicitOne);
    sfpi::vInt result = sfpi::shft(man, exp - 23, sfpi::ShiftMode::Logical);
    v_if(exp < 0) { result = 0; }                                          // |in| < 1.0 (incl. zero and denormals)
    v_elseif(exp >= 31) { result = std::numeric_limits<int32_t>::max(); }  // overflow: saturate to INT32_MAX
    v_endif;
    return result;
}

// Convert float32 to bfloat16 using IEEE 754 Round-to-Nearest-Even (RNE)
// This implements the "add 0x7fff + LSB" algorithm for correct tie-breaking
sfpi_inline sfpi::vFloat float32_to_bf16_rne(sfpi::vFloat in) {
    // Get the float32 bits as unsigned integer
    sfpi::vUInt bits = sfpi::as<sfpi::vUInt>(in);

    // Extract the LSB of what will become the bf16 mantissa (bit 16 of float32)
    // This is needed for the tie-breaker: round to even
    sfpi::vUInt lsb = (bits >> 16) & 1;

    // Add 0x7fff + lsb to implement RNE:
    // - If lower 16 bits > 0x8000: overflow → rounds up
    // - If lower 16 bits < 0x8000: no overflow → rounds down
    // - If lower 16 bits = 0x8000 (tie) and lsb=0: 0x7fff+0=0xffff, no overflow → stays even
    // - If lower 16 bits = 0x8000 (tie) and lsb=1: 0x7fff+1=0x8000, overflow → rounds up to even
    bits = bits + 0x7fffU + lsb;

    // Clear the lower 16 bits to get bf16 in upper 16 bits (bf16 format in float32)
    bits = bits & 0xFFFF0000U;

    // Reinterpret back as float
    return sfpi::as<sfpi::vFloat>(bits);
}

// Rounds an fp32 result to bf16 for a Float16_b Dest, ties away from zero. A 32-bit or Float16 Dest is left to the
// store.
template <bool is_fp32_dest_acc_en, DataFormat DEST_16BIT_FORMAT>
sfpi_inline sfpi::vFloat round_to_dest(sfpi::vFloat result) {
    if constexpr (is_fp32_dest_acc_en || DEST_16BIT_FORMAT != DataFormat::Float16_b) {
        return result;
    } else {
        return sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
    }
}

// Round-to-nearest-even variant. A 32-bit or Float16 Dest is left to the store. Invalid asks the
// compute API to infer the Dest format, so its default cannot silently round a Float16 Dest to BF16.
template <bool is_fp32_dest_acc_en, DataFormat DEST_16BIT_FORMAT>
sfpi_inline sfpi::vFloat round_to_dest_rne(sfpi::vFloat result) {
    if constexpr (is_fp32_dest_acc_en) {
        return result;
    } else if constexpr (DEST_16BIT_FORMAT == DataFormat::Float16_b) {
        return float32_to_bf16_rne(result);
    } else if constexpr (DEST_16BIT_FORMAT == DataFormat::Invalid) {
        const std::uint32_t format = ckernel::math::src_zero_flag_srcb_fmt;
        if (
            format == ckernel::to_underlying(DataFormat::Float16_b) || format == ckernel::to_underlying(DataFormat::Bfp8_b) ||
            format == ckernel::to_underlying(DataFormat::Bfp4_b) || format == ckernel::to_underlying(DataFormat::Bfp2_b)) {
            return float32_to_bf16_rne(result);
        }
        return result;
    } else {
        return result;
    }
}

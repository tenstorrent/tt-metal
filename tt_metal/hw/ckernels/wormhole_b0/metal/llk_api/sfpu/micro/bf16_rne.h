// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "sfpi.h"

namespace llk::sfpu {

// kBf16RneBias is the round-half-down bias, kBf16RneMask keeps the 16 bits a bf16 holds, and
// kBf16LsbBit is the float32 bit that becomes the bf16 mantissa LSB (the tie-breaker).
constexpr std::uint32_t kBf16RneBias = 0x7fffU;
constexpr std::uint32_t kBf16RneMask = 0xFFFF0000U;
constexpr std::uint32_t kBf16LsbBit = 16;

/**
 * @brief Round fp32 to bf16, ties to even.
 *
 * Bind the constants once, before the loop over Dest vectors: a literal is reloaded on every vector.
 *
 * @param in: Value to round
 * @param bias: kBf16RneBias
 * @param mask: kBf16RneMask
 */
sfpi_inline sfpi::vFloat float32_to_bf16_rne(sfpi::vFloat in, const sfpi::vUInt bias, const sfpi::vUInt mask) {
    sfpi::vUInt bits = sfpi::as<sfpi::vUInt>(in);

    // The tie-breaker: the LSB of what will become the bf16 mantissa, isolated by a logical
    // shift pair, which takes immediates and so needs no constant LREG (a mask would).
    sfpi::vUInt lsb = (bits << (31 - kBf16LsbBit)) >> 31;

    // Add 0x7fff + lsb to implement RNE:
    // - If lower 16 bits > 0x8000: overflow → rounds up
    // - If lower 16 bits < 0x8000: no overflow → rounds down
    // - If lower 16 bits = 0x8000 (tie) and lsb=0: 0x7fff+0=0xffff, no overflow → stays even
    // - If lower 16 bits = 0x8000 (tie) and lsb=1: 0x7fff+1=0x8000, overflow → rounds up to even
    bits = bits + bias + lsb;

    // Clear the lower 16 bits to get bf16 in upper 16 bits (bf16 format in float32)
    bits = bits & mask;

    return sfpi::as<sfpi::vFloat>(bits);
}

/**
 * @brief Round fp32 to bf16, ties to even, for a loop with no two LREGs to spare for the constants.
 *
 * @param in: Value to round
 */
sfpi_inline sfpi::vFloat float32_to_bf16_rne(sfpi::vFloat in) {
    return float32_to_bf16_rne(in, kBf16RneBias, kBf16RneMask);
}

}  // namespace llk::sfpu

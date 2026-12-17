// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <limits>

#include "llk_defs.h"
#include "sfpi.h"

// Helper function for _sfpu_binary_power_
// This function is based on _float32_to_int32_, but expects a positive input, which simplifies the code
// and makes it faster.
// A default plus two nested v_if (no v_elseif / v_else) compiles to plain SETCC-predicated moves,
// without the CC-stack PUSHC/POPC and COMPC a three-way ladder needs. Regions:
// exp < 0 -> 0; exp > 30 (including inf/NaN) -> INT32_MAX; otherwise man << (exp - 23).
sfpi_inline sfpi::vInt _float_to_int32_positive_(sfpi::vFloat in) {
    sfpi::vInt exp = exexp(in);  // extract exponent
    sfpi::vInt result = 0;       // |in| < 1 (exp < 0) truncates to 0
    v_if(exp >= 0) {
        // set to int32 max value in case of overflow (exp > 30)
        result = std::numeric_limits<std::int32_t>::max();
        v_if(exp < 31) {
            // extract mantissa
            result = exman(in, sfpi::MantissaMode::ImplicitOne);
            // shift by (exp - 23): left if positive, right if negative
            sfpi::vInt shift = exp - 23;  // 23 is number of mantissa bits in float32
            result = sfpi::shft(result, shift, sfpi::ShiftMode::Logical);
        }
        v_endif;
    }
    v_endif;
    return result;
}

// Float32 -> bfloat16 IEEE 754 Round-to-Nearest-Even (RNE): the "add 0x7fff + LSB" algorithm.
// kBf16RneBias is the round-half-down bias, kBf16RneMask keeps the 16 bits a bf16 holds, and
// kBf16LsbBit is the float32 bit that becomes the bf16 mantissa LSB (the tie-breaker).
constexpr std::uint32_t kBf16RneBias = 0x7fffU;
constexpr std::uint32_t kBf16RneMask = 0xFFFF0000U;
constexpr std::uint32_t kBf16LsbBit = 16;

// RNE with the two constants bound by the caller. sfpi re-materialises an integer literal
// (SFPLOADI) at every use, so a caller that binds kBf16RneBias and kBf16RneMask once before
// its row loop keeps them in two LREGs for the whole face instead of reloading them per row.
sfpi_inline sfpi::vFloat float32_to_bf16_rne(sfpi::vFloat in, const sfpi::vUInt bias, const sfpi::vUInt mask) {
    // Get the float32 bits as unsigned integer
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

    // Reinterpret back as float
    return sfpi::as<sfpi::vFloat>(bits);
}

// RNE with the constants loaded at the call. For callers that cannot spare two LREGs across
// their loop (addcdiv, binary_div: all 8 are live inside the reciprocal).
sfpi_inline sfpi::vFloat float32_to_bf16_rne(sfpi::vFloat in) {
    return float32_to_bf16_rne(in, kBf16RneBias, kBf16RneMask);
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
        // The one-instruction conversion resolves exact ties away from zero on WH, not to even.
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

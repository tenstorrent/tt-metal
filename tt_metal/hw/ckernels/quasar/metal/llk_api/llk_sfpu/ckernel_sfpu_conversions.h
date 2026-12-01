// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <limits>

#include "llk_defs.h"
#include "sfpi.h"
#include "ckernel_sfpu_operand.h"

namespace ckernel {
namespace sfpu {

// Helper function for _sfpu_binary_power_
// This function is based on _float32_to_int32_, but expects a positive input, which simplifies the code
// and makes it faster
sfpi_inline sfpi::vInt _float_to_int32_positive_(sfpi::vFloat in) {
    sfpi::vInt result;
    sfpi::vInt exp = exexp(in);  // extract exponent
    v_if(exp < 0) { result = 0; }
    v_elseif(exp > 30)  // overflow occurs above this range
    {
        // set to int32 max value in case of overflow
        result = std::numeric_limits<std::int32_t>::max();
    }
    v_else {
        // extract mantissa
        sfpi::vInt man = exman(in, sfpi::MantissaMode::ImplicitOne);
        // shift the mantissa by (23-exponent) to the right
        sfpi::vInt shift = exp - 23;  // 23 is number of mantissa bits in float32
        man = shft(man, shift, sfpi::ShiftMode::Logical);

        result = man;
    }
    v_endif;
    return result;
}

/**
 * @brief Converts float32 to bfloat16, IEEE 754 round to nearest, ties to even.
 *
 * SFPSTORE truncates fp32 -> bf16, so a 16-bit Dest result is rounded before the store. Quasar's
 * SFPSTOCHRND round-to-nearest breaks ties to even (WH/BH: away from zero), so one instruction
 * does it. A NaN stays a quiet NaN; a denormal becomes a signed zero, as the bf16 store makes it.
 *
 * @param in: float32 value to convert
 * @return bf16 value packed in the upper 16 bits of a float32
 */
sfpi_inline sfpi::vFloat float32_to_bf16_rne(sfpi::vFloat in) {
    return sfpi::convert<sfpi::vFloat16b>(in, sfpi::RoundMode::Nearest);
}

// Rounds an fp32 result to bf16 for a Float16_b Dest; a 32-bit or Float16 Dest is left to the store.
template <bool is_fp32_dest_acc_en, DataFormat DEST_16BIT_FORMAT>
sfpi_inline sfpi::vFloat round_to_dest(sfpi::vFloat result) {
    if constexpr (is_fp32_dest_acc_en || DEST_16BIT_FORMAT != DataFormat::Float16_b) {
        return result;
    } else {
        return sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
    }
}

/** @brief Dest store policy: rounds to bf16 (RNE) before SFPSTORE when ROUND_TO_BF16; LAYOUT is the store format. */
template <bool ROUND_TO_BF16, sfpi::DataLayout LAYOUT>
struct DestBf16RneFormat : SfpiFormat<LAYOUT, sfpi::vFloat> {
    // The rounding sits between the op and the SFPSTORE, so only the unrounded store is a plain one.
    static constexpr bool plain_store = !ROUND_TO_BF16;

    template <SfpuReg REG>
    sfpi_inline static void store(int index, sfpi::vFloat value) {
        static_assert(REG == SfpuReg::Dest, "bf16 RNE store policy is Dest-only");
        if constexpr (ROUND_TO_BF16) {
            value = float32_to_bf16_rne(value);
        }
        SfpiFormat<LAYOUT, sfpi::vFloat>::template store<REG>(index, value);
    }
};

}  // namespace sfpu
}  // namespace ckernel

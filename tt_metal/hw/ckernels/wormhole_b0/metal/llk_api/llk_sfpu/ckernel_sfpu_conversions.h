// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <limits>

#include "llk_defs.h"
#include "sfpi.h"
#include "sfpu/micro/bf16_rne.h"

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

// The legacy kernels name these unqualified.
using llk::sfpu::float32_to_bf16_rne;
using llk::sfpu::kBf16RneBias;
using llk::sfpu::kBf16RneMask;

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

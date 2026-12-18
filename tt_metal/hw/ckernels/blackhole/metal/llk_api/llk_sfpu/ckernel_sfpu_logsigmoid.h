// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_conversions.h"
#include "sfpu/ckernel_sfpu_converter.h"
#include "ckernel_sfpu_polyval.h"
#include "ckernel_sfpu_exp.h"

namespace ckernel {
namespace sfpu {

template <
    bool APPROXIMATION_MODE,
    int ITERATIONS = 8,
    bool is_fp32_dest_acc_en = true,
    DataFormat DEST_16BIT_FORMAT = DataFormat::Invalid>
inline void calculate_logsigmoid(
    const uint dst_index_in0,  // Index for input (x)
    const uint dst_index_in1,  // Index for exp(-x)
    const uint dst_index_out)  // Index for output
{
    if constexpr (!is_fp32_dest_acc_en && DEST_16BIT_FORMAT == DataFormat::Invalid) {
        // Resolve the Dest format once per call, not on every row.
        if (dest_holds_bf16()) {
            calculate_logsigmoid<APPROXIMATION_MODE, ITERATIONS, false, DataFormat::Float16_b>(
                dst_index_in0, dst_index_in1, dst_index_out);
        } else {
            calculate_logsigmoid<APPROXIMATION_MODE, ITERATIONS, false, DataFormat::Float16>(
                dst_index_in0, dst_index_in1, dst_index_out);
        }
        return;
    }
    // The four highest polynomial coefficients, loaded once and kept in the four LRegs the row leaves free
    // (sfpi (through 7.89.0) never lifts a literal out of a loop by itself, so each otherwise costs an SFPLOADI pair
    // per row). LRegs only, no programmable constants: the Blackhole logsigmoid_init is empty, and the fast
    // exp that produces exp(-x) right before this op owns the Prgm registers.
    sfpi::vFloat c5 = -0.00028794066747650504f;
    sfpi::vFloat c6 = 5.3185409342404455e-05f;
    sfpi::vFloat c7 = 7.1853546614875086e-06f;
    sfpi::vFloat c8 = 7.4961114648886e-08f;

    // logsigmoid(x) = -softplus(-x)
    for (int d = 0; d < ITERATIONS; d++) {
        constexpr uint dst_tile_size_sfpi = 32;

        // Read inputs from destination registers
        sfpi::vFloat x = sfpi::dst_reg[dst_index_in0 * dst_tile_size_sfpi];
        sfpi::vFloat exp_neg_x = sfpi::dst_reg[dst_index_in1 * dst_tile_size_sfpi];

        // Save original x as result; negate x since we compute softplus(-x)
        sfpi::vFloat result = x;
        x = -x;

        v_if(x < -4.0f) {
            // For very negative: use exp
            result = -exp_neg_x;
        }
        // x >= -4 is implied here: v_elseif runs only where the v_if above was false, and Blackhole float
        // compares are a sign-magnitude total order (-NaN < -Inf < ... < +Inf < +NaN, see
        // ckernel_sfpu_relu.h), so `not (x < -4)` already means x >= -4 for every bit pattern, NaN included.
        // (The explicit `x >= -4.0f &&` it replaces cost an SFPLOADI and an SFPLE per row.)
        v_elseif(x < 4.0f) {
            // Polynomial approximation for softplus(-x) in the mid-range
            result = PolynomialEvaluator::eval(
                x,
                0.6924354434013367f,
                0.49275708198547363f,
                0.12142381817102432f,
                0.0031102809589356184f,
                -0.00330807245336473f,
                c5,
                c6,
                c7,
                c8);
            result = -result;
        }
        v_endif;
        result = round_to_dest_rne<is_fp32_dest_acc_en, DEST_16BIT_FORMAT>(result);
        sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi] = result;
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE>
void logsigmoid_init() {}

}  // namespace sfpu
}  // namespace ckernel

// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_conversions.h"
#include "cmath_common.h"

using namespace sfpi;

namespace ckernel {
namespace sfpu {

#define POLYVAL10(coef10, coef9, coef8, coef7, coef6, coef5, coef4, coef3, coef2, coef1, coef0, t4)               \
    ((coef0 +                                                                                                     \
      (coef1 +                                                                                                    \
       (coef2 +                                                                                                   \
        (coef3 +                                                                                                  \
         (coef4 + (coef5 + (coef6 + (coef7 + (coef8 + (coef9 + coef10 * t4) * t4) * t4) * t4) * t4) * t4) * t4) * \
            t4) *                                                                                                 \
           t4) *                                                                                                  \
          t4) *                                                                                                   \
     t4)
inline void i0_init() { math::reset_counters(p_setrwc::SET_ABD_F); }

template <
    bool APPROXIMATION_MODE,
    int ITERATIONS = 8,
    bool is_fp32_dest_acc_en = true,
    DataFormat DEST_16BIT_FORMAT = DataFormat::Invalid>
inline void calculate_i0() {
    if constexpr (!is_fp32_dest_acc_en && DEST_16BIT_FORMAT == DataFormat::Invalid) {
        // Resolve the Dest format once per call, not on every row.
        if (dest_holds_bf16()) {
            calculate_i0<APPROXIMATION_MODE, ITERATIONS, false, DataFormat::Float16_b>();
        } else {
            calculate_i0<APPROXIMATION_MODE, ITERATIONS, false, DataFormat::Float16>();
        }
        return;
    }
#pragma GCC unroll 0

    for (int d = 0; d < ITERATIONS; d++) {
        vFloat result = 0.0f;
        vFloat input = dst_reg[0];
        vFloat x = input * input;

        result = 1.0f + POLYVAL10(
                            1.50E-22f,
                            7.24E-20f,
                            2.90E-17f,
                            9.39E-15f,
                            2.40E-12f,
                            4.71E-10f,
                            6.78E-08f,
                            0.000006781684028f,
                            0.0004340277778f,
                            0.015625f,
                            0.25f,
                            x);

        result = round_to_dest_rne<is_fp32_dest_acc_en, DEST_16BIT_FORMAT>(result);
        dst_reg[0] = result;
        dst_reg++;
    }
}

}  // namespace sfpu
}  // namespace ckernel

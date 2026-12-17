// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_sfpu_conversions.h"
#include "ckernel_sfpu_recip.h"
#include "cmath_common.h"

namespace ckernel::sfpu {

template <
    bool APPROXIMATION_MODE,
    int ITERATIONS,
    bool is_fp32_dest_acc_en = true,
    DataFormat DEST_16BIT_FORMAT = DataFormat::Invalid>
inline void calculate_softsign() {
    if constexpr (!is_fp32_dest_acc_en && DEST_16BIT_FORMAT == DataFormat::Invalid) {
        // Resolve the Dest format once per call, not on every row.
        if (dest_holds_bf16()) {
            calculate_softsign<APPROXIMATION_MODE, ITERATIONS, false, DataFormat::Float16_b>();
        } else {
            calculate_softsign<APPROXIMATION_MODE, ITERATIONS, false, DataFormat::Float16>();
        }
        return;
    }
    // SFPU microcode
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat v = sfpi::dst_reg[0];
        sfpi::vFloat tmp = sfpi::abs(v) + 1.0f;
        tmp = sfpu_reciprocal<APPROXIMATION_MODE>(tmp);
        sfpi::vFloat result = v * tmp;
        result = round_to_dest_rne<is_fp32_dest_acc_en, DEST_16BIT_FORMAT>(result);
        sfpi::dst_reg[0] = result;
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE>
void init_softsign() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    sfpu_reciprocal_init<APPROXIMATION_MODE>();
}

}  // namespace ckernel::sfpu

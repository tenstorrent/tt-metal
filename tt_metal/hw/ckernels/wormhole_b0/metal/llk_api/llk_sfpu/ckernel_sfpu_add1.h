// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_conversions.h"

using namespace sfpi;

namespace ckernel {
namespace sfpu {

template <
    bool APPROXIMATION_MODE,
    int ITERATIONS = 8,
    bool is_fp32_dest_acc_en = true,
    DataFormat DEST_16BIT_FORMAT = DataFormat::Float16_b>
inline void calculate_add1() {
    for (int d = 0; d < ITERATIONS; d++) {
        vFloat val = dst_reg[0];
        vFloat result = 1.0f + val;
        result = round_to_dest_rne<is_fp32_dest_acc_en, DEST_16BIT_FORMAT>(result);
        dst_reg[0] = result;
        dst_reg++;
    }
}

}  // namespace sfpu
}  // namespace ckernel

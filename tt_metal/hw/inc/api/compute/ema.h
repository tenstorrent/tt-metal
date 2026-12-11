// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/common_globals.h"
#ifdef TRISC_MATH
#include "llk_math_ema_sfpu_entry.h"
#endif

namespace ckernel {
ALWI void ema_init(uint32_t alpha, uint32_t beta) {
    MATH_WORK((llk_math_ema_sfpu_init()));
    MATH_WORK((llk_math_ema_sfpu_load_alpha_beta(alpha, beta)));
}

ALWI void ema_clear_previous_output() { MATH_WORK((llk_math_ema_sfpu_clear_previous_output())); }

ALWI void ema_tile(uint32_t input_dst_index) { MATH_WORK((llk_math_ema_sfpu_tile(input_dst_index))); }

}  // namespace ckernel

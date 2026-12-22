// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "api/compute/common_globals.h"

// Quasar only: the LLK half is under tt_metal/hw/ckernels/quasar/metal/llk_api/experimental/llk_sfpu/.
#if defined(TRISC_MATH) && defined(ARCH_QUASAR)
#include "experimental/llk_sfpu/ckernel_sfpu_sdpa_scaled_exp.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif

namespace ckernel {

#ifdef ARCH_QUASAR

/**
 * DST[idst] = exp(DST[idst] * scale) on the full tile, approximate (LUT) exp, in one SFPU pass.
 * scale_fp32 is the fp32 bit pattern of the scale. Requires exp_tile_init<true>().
 */
ALWI void sdpa_scaled_exp_tile(uint32_t idst, uint32_t scale_fp32) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_sdpa_scaled_exp,
        (true /*APPROXIMATION_MODE*/, 8 /*ITERATIONS*/),
        idst,
        VectorMode::RC,
        scale_fp32));
}

#endif

}  // namespace ckernel

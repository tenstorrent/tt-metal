// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/compute_kernel_api.h"
#if defined(TRISC_MATH) || defined(TRISC_PACK)
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif

// relu(x)^2 as one unary SFPU op on a DEST tile: the ungated ReLU^2 expert (Amazon Ergo).
// (MATH here; the flat expert runs it on PACK)
#if defined(TRISC_MATH) || defined(TRISC_PACK)
namespace ckernel::sfpu {
template <int ITERATIONS = 8>
inline void calculate_relu_squared() {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat v = sfpi::dst_reg[0];
        v_if(v < 0.0f) { v = 0.0f; }
        v_endif;
        sfpi::dst_reg[0] = v * v;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif  // TRISC_MATH || TRISC_PACK

namespace ckernel {
ALWI void relu_squared_tile_init() { MATH((SFPU_UNARY_INIT(unused))); }

ALWI void relu_squared_tile(uint32_t idst) {
    MATH((SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_relu_squared, (8 /* ITERATIONS */), idst, ckernel::VectorMode::RC)));
}
}  // namespace ckernel

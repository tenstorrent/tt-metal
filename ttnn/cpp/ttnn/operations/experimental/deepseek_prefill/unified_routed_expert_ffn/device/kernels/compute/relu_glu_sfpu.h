// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/compute/compute_kernel_api.h"
#ifdef TRISC_MATH
#include "llk_math_eltwise_binary_sfpu_macros.h"
#endif

// relu(gate) * up as one binary SFPU op over gate and up already in DEST. With the gate weights
// equal to the up weights it is the ungated ReLU^2 expert, relu(x @ up)^2 (Amazon Ergo).
#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void calculate_relu_glu(const uint gate_tile_idx, const uint up_tile_idx, const uint out_tile_idx) {
    constexpr uint dst_tile_size = 32;  // 32 rows per tile in SFPU addressing
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat gate = sfpi::dst_reg[gate_tile_idx * dst_tile_size];
        v_if(gate < 0.0f) { gate = 0.0f; }
        v_endif;
        sfpi::dst_reg[out_tile_idx * dst_tile_size] = gate * sfpi::dst_reg[up_tile_idx * dst_tile_size];
        sfpi::dst_reg++;
    }
}

inline void relu_glu_init() {}
}  // namespace ckernel::sfpu
#endif  // TRISC_MATH

namespace ckernel {
ALWI void relu_glu_tile_init() { MATH((SFPU_BINARY_INIT_FN_NO_ARGS(unused, ckernel::sfpu::relu_glu_init))); }

ALWI void relu_glu_tile(uint32_t gate, uint32_t up, uint32_t out) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_relu_glu,
        (DST_ACCUM_MODE, 8 /* ITERATIONS */),
        gate,
        up,
        out,
        ckernel::VectorMode::RC)));
}
}  // namespace ckernel

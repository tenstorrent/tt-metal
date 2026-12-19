// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/compute/sfpu_binary_bcast.h"
#include "../terminal/readout.hpp"

// The incoming BF16 (or decoded binary16) TP sum is still in FP32 DST0.
// Keep the 768 live values and 256 zero pads in registers through RMSNorm.
// Only the final product sent to the expansion workers is packed to BF16.
ALWI void normalize_routed_sum() {
    // DST1 supplies zero mean to the scalar LayerNorm helper. DST2 holds
    // squares, then their sum and finally the reciprocal RMS in element 0.
    sub_binary_tile_init();
    sub_binary_tile(1, 1, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 0, 2);
    sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
    sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_COL>(2);
    sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(2);
    binop_with_scalar_tile_init();
    scalar_op<MUL_UNARY>(2, 0x3aaaaaab);  // 1/768
    scalar_op<ADD_UNARY>(2, 0x3727c5ac);  // 1e-5
    rsqrt_tile_init();
    rsqrt_scalar(2);
    sfpu_normalize_bcast_scalar_init();
    sfpu_normalize_bcast_scalar(0, 1, 2);
    // The caller owns CB16. Gamma and the incoming packets both use BF16.
    copy_init(16);
    copy_tile(16, 0, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
}

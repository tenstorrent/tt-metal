// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../kernels/gemm.hpp"

// Variant of matmul_block_k<true> with a stationary A operand. The
// eight RHS masks for a single tile are consecutive in the local CB.
// Preserve state tracking and the platform throttle on a Blackhole.
namespace ckernel {
template <unsigned W>
ALWI void stationary_product(unsigned x, unsigned dest, uint32_t call_line = __builtin_LINE()) {
    LLK_SAN_FUNCTION();
    state_configure(W, 0, call_line);
    UNPACK(({
        for (uint32_t lane = 0; lane < 8; ++lane) {
            llk_unpack_AB_matmul(0, W, x, lane, 1, 1, 1);
        }
    }));
    MATH((matmul_block_math_dynamic_throttle<true>(0, W, dest, 0, 1, 1, 8)));
}
}  // namespace ckernel

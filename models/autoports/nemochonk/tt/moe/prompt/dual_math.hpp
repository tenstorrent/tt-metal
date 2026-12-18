// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/compute/matmul.h"

// Use after matmul_init(activation, weight, 1) for a split MXFP4
// transposed weight on Blackhole. The non-row MOP puts the weight
// in SrcA and the BF16 activation in SrcB.
namespace dual_math {
#ifdef TRISC_MATH
template <uint32_t passes>
constexpr auto fidelity = passes == 3 ? MathFidelity::HiFi3 : MathFidelity::HiFi2;
#endif

template <uint32_t passes>
inline void init(uint32_t activation, uint32_t weight) {
    static_assert(passes == 2 || passes == 3);
#ifdef TRISC_MATH
    llk_math_matmul_init<fidelity<passes>, MM_THROTTLE>(activation, weight, 1);
    if constexpr (passes == 2) {
        // The low SrcA significand is zero. Skip phase 1 and retain
        // phase 2 for the low bit of SrcB. Preserve the reset fields
        // from the standard non-row matmul ADDR_MOD_5.
        ckernel::addr_mod_t{
            .srca = {.incr = 0, .clr = 1, .cr = 1},
            .srcb = {.incr = 0, .clr = 1, .cr = 1},
            .dest = {.incr = 0, .clr = 1, .cr = 1},
            .fidelity = {.incr = 2, .clr = 0},
        }
            .set(ckernel::ADDR_MOD_5);
    }
#endif
}

template <uint32_t passes>
inline void tile(uint32_t activation, uint32_t weight, uint32_t row, uint32_t column, uint32_t dst) {
    UNPACK((llk_unpack_AB_matmul(activation, weight, row, column)));
    MATH((llk_math_matmul<fidelity<passes>, MM_THROTTLE>(dst)));
}
#ifdef NEMO_DUAL_ROWS
// Full 32x32 input and transposed weights. Unpack the activation once
// per K and step across the weight columns in their original [N,K] order.
template <uint32_t k>
inline void row_init(uint32_t activation) {
    static_assert(k == 24 || k == 32);
    static_assert(NEMO_EXPERT_PHASES == 2);
    constexpr uint32_t cols = 96 / k;
    matmul_block_init<true>(activation, 1, 1, cols, 1, k);
#ifdef TRISC_MATH
    static_assert(MM_THROTTLE == 0);
    llk_math_matmul_init<fidelity<2>, MM_THROTTLE, true>(activation, 1, 1, cols, 1);
    // ADDR_MOD_5 returns to the current tile base. The row MOP
    // steps to subsequent tiles with ADDR_MOD_6 and resets at the end.
    ckernel::addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 1},
        .srcb = {.incr = 0, .clr = 1, .cr = 1},
        .dest = {.incr = 0, .clr = 0, .cr = 1},
        .fidelity = {.incr = 2, .clr = 0},
    }
        .set(ckernel::ADDR_MOD_5);
#endif
}

template <uint32_t k, uint32_t w>
inline void row_plane(uint32_t activation) {
    [[maybe_unused]] constexpr uint32_t cols = 96 / k;
    UNPACK(({
        // The page size changes from 576 to 320 bytes on plane 2.
        llk_unpack_AB_matmul_set_in1_column_stride(w, k);
        for (uint32_t i = 0; i < k; ++i) {
            llk_unpack_AB_matmul(activation, w, i, i, cols, 1, k);
        }
    }));
    MATH((llk_math_matmul<fidelity<2>, MM_THROTTLE, true>(0, cols, 1, k)));
}
#endif
}  // namespace dual_math

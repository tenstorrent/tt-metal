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
}  // namespace dual_math

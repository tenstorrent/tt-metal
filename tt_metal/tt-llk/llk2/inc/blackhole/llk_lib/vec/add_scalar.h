// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// vec_add_scalar: x + s (the norms' epsilon; 1.0's add_unary_tile), s an FP32 bit pattern; x is the first operand, as in 1.0's calculate_binop_with_scalar.
// A 16-bit Dest keeps the high half of the result, as 1.0. Forms: Exact. Regions: All, LeftFaces.

#include <cstdint>

#include "llk_lib/vec/common.h"

namespace llk::llk_lib
{

template <>
struct vec_function<VecFunction::AddScalar>
{
    template <vec_params P>
    static void init()
    {
    }

#if LLK2_SFPU_THREAD
    template <vec_params P, class Loop>
    __attribute__((always_inline)) static void face(const Loop loop, const std::uint32_t scalar)
    {
        const sfpi::vFloat s = vec_scalar(scalar);
        loop(
            [&]() __attribute__((always_inline))
            {
                const sfpi::vFloat x = sfpi::dst_reg[0];
                sfpi::dst_reg[0]     = x + s;
            });
    }
#endif
};

} // namespace llk::llk_lib

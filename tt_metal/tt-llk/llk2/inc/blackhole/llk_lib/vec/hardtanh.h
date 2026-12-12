// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// vec_hardtanh: min(max(x, lo), hi), lo and hi FP32 bit patterns (1.0's clamp_tile). The max and min are SFPSWAP
// on the sign-magnitude total order (-NaN < -inf < ... < -0 < +0 < ... < +inf < +NaN), as 1.0's.
// With a 16-bit Dest, max(x, lo) is stored and read back before the min, as 1.0 does: the store keeps the high half
// of a lo that is not a bf16 value, and the min then sees that. With a 32-bit Dest the round trip is the identity and
// is left out. Forms: Exact. Regions: All, LeftFaces.

#include <cstdint>

#include "llk_lib/vec/common.h"

namespace llk::llk_lib
{

template <>
struct vec_function<VecFunction::Hardtanh>
{
    template <vec_params P>
    static void init()
    {
    }

#if LLK2_SFPU_THREAD
    template <vec_params P, class Loop>
    __attribute__((always_inline)) static void face(const Loop loop, const std::uint32_t lo, const std::uint32_t hi)
    {
        const sfpi::vFloat vlo = vec_scalar(lo);
        const sfpi::vFloat vhi = vec_scalar(hi);
        if constexpr (P.dest_fp32)
        {
            loop(
                [&]() __attribute__((always_inline))
                {
                    const sfpi::vFloat x = sfpi::dst_reg[0];
                    sfpi::dst_reg[0]     = sfpi::min(sfpi::max(x, vlo), vhi);
                });
        }
        else
        {
            loop(
                [&]() __attribute__((always_inline))
                {
                    sfpi::dst_reg[0] = sfpi::max(sfpi::vFloat(sfpi::dst_reg[0]), vlo);
                    sfpi::dst_reg[0] = sfpi::min(sfpi::vFloat(sfpi::dst_reg[0]), vhi);
                });
        }
    }
#endif
};

} // namespace llk::llk_lib

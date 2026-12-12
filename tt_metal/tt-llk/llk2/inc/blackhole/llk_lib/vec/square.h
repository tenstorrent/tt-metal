// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// vec_square: x * x. With a 16-bit Dest the product is rounded to bf16, nearest even, before the store (the 16-bit
// store keeps the high half only), as 1.0's calculate_square does; with a 32-bit Dest it is stored as it is.
// Forms: Exact. Regions: All, LeftFaces.

#include "llk_lib/vec/common.h"

namespace llk::llk_lib
{

template <>
struct vec_function<VecFunction::Square>
{
    template <vec_params P>
    static void init()
    {
    }

#if LLK2_SFPU_THREAD
    template <vec_params P, class Loop>
    __attribute__((always_inline)) static void face(const Loop loop)
    {
        if constexpr (P.dest_fp32)
        {
            loop(
                []() __attribute__((always_inline))
                {
                    const sfpi::vFloat x = sfpi::dst_reg[0];
                    sfpi::dst_reg[0]     = x * x;
                });
        }
        else
        {
            // bits + 0x7fff + (bit 16 of bits): round to nearest even on the high half. The low half is left as it
            // falls; the 16-bit store drops it.
            const sfpi::vUInt lsb_mask = 1;
            const sfpi::vUInt half     = 0x7fff;
            loop(
                [&]() __attribute__((always_inline))
                {
                    const sfpi::vFloat x  = sfpi::dst_reg[0];
                    sfpi::vUInt bits      = sfpi::as<sfpi::vUInt>(x * x);
                    const sfpi::vUInt lsb = (bits >> 16) & lsb_mask;
                    bits                  = bits + half + lsb;
                    sfpi::dst_reg[0]      = sfpi::as<sfpi::vFloat>(bits);
                });
        }
    }
#endif
};

} // namespace llk::llk_lib

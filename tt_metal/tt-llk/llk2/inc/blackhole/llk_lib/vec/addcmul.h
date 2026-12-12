// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// vec_addcmul: a + v * b * c (1.0's addcmul_tile), v an FP32 bit pattern; three Dest operands, the result in a.
// A vec_ternary function (llk_lib/vec_ternary.h walks the tiles): face() is one whole tile, 1.0's VectorMode::None
// with 32 iterations on Blackhole, a, b and c at sfpi rows ia, ib, ic from the tile base.
//
// Arithmetic as 1.0's calculate_addcmul, so it is bit-exact: p = v * b (SFPMUL), then p * c + a (one SFPMAD: no
// rounding between the second product and the sum); with a 16-bit Dest the sum is rounded to bf16 by SFP_STOCH_RND
// (sfpi convert, RoundMode::Nearest: on Blackhole ties go away from zero, per sfpi_constants.h) before the store.
// Two rows per iteration, both products before both MADs (1.0's order, which keeps the SFPU pipeline free of NOPs).

#include <cstdint>

#include "llk_lib/vec/common.h"

namespace llk::llk_lib
{

template <>
struct vec_function<VecFunction::Addcmul>
{
    template <vec_params P>
    static constexpr bool whole_tile()
    {
        return true;
    }

    template <vec_params P>
    static void init()
    {
    }

#if LLK2_SFPU_THREAD
    template <vec_params P, class Loop>
    __attribute__((always_inline)) static void face(
        const Loop, const std::uint32_t ia, const std::uint32_t ib, const std::uint32_t ic, const std::uint32_t value)
    {
        static_assert(Loop::iterations % 2 == 0 && Loop::step == 1, "vec_addcmul: rows in pairs, one vector apart");
        const sfpi::vFloat v = vec_scalar(value);
#pragma GCC unroll 8
        for (std::uint32_t i = 0; i < Loop::iterations; i += 2)
        {
            const sfpi::vFloat a0 = sfpi::dst_reg[ia];
            const sfpi::vFloat b0 = sfpi::dst_reg[ib];
            const sfpi::vFloat c0 = sfpi::dst_reg[ic];
            const sfpi::vFloat a1 = sfpi::dst_reg[ia + 1];
            const sfpi::vFloat b1 = sfpi::dst_reg[ib + 1];
            const sfpi::vFloat c1 = sfpi::dst_reg[ic + 1];
            const sfpi::vFloat p0 = v * b0;
            const sfpi::vFloat p1 = v * b1;
            const sfpi::vFloat r0 = p0 * c0 + a0;
            const sfpi::vFloat r1 = p1 * c1 + a1;
            if constexpr (P.dest_fp32)
            {
                sfpi::dst_reg[ia]     = r0;
                sfpi::dst_reg[ia + 1] = r1;
            }
            else
            {
                sfpi::dst_reg[ia]     = sfpi::convert<sfpi::vFloat16b>(r0, sfpi::RoundMode::Nearest);
                sfpi::dst_reg[ia + 1] = sfpi::convert<sfpi::vFloat16b>(r1, sfpi::RoundMode::Nearest);
            }
            sfpi::dst_reg += 2;
        }
    }
#endif
};

} // namespace llk::llk_lib

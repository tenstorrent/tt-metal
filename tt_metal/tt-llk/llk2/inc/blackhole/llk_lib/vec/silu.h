// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// vec_silu: x * sigmoid(x) = x / (1 + e^-x). 1.0's calculate_silu (silu_tile), operation for operation, so the result
// is 1.0's bit for bit. Per vector: d = 1 + e^-x, then x times the reciprocal of d, by SFPARECIP and Newton steps:
//   32-bit Dest  e^-x by Juffa's fp32 exp (vec_exp_detail::exp_fp32_value), two Newton steps
//                (recip_detail::newton<2>)
//   16-bit Dest  e^-x by exp_21f, not rounded (vec_exp_detail::exp_21f_value), one Newton step (newton<1>), the
//                product rounded to bf16 nearest-even before the store
// The same code for 1.0's APPROX and not (silu_init<APPROX> always runs the exact sigmoid), so Exact is the only form.
// Regions All and LeftFaces; either thread.
//
// init: Prgm0 = 2.0 (the Newton constant) and Prgm1 = 1/ln2 (both exps), 1.0's sigmoid_init<false>. Each face loads
// the exp's other constants into LRegs once for its 8 vectors, as 1.0 does per face: c0, c1, c2 (16-bit Dest), -ln2_hi
// and p0 (32-bit Dest; p1 stays a per-vector immediate, x being live through the sigmoid).

#include "llk_lib/vec/common.h"
#include "llk_lib/vec/exp.h"
#include "llk_lib/vec/recip.h"

namespace llk::llk_lib
{

template <>
struct vec_function<VecFunction::Silu>
{
    template <vec_params P>
    static void init()
    {
        static_assert(P.form == VecForm::Exact && P.region != VecRegion::LeftFacesEvenColumns, "vec_silu: Exact, All or LeftFaces");
#if LLK2_SFPU_THREAD
        sfpi::vConstFloatPrgm0 = 2.0f;
        sfpi::vConstFloatPrgm1 = vec_exp_detail::sfpi_log2e;
#endif
    }

#if LLK2_SFPU_THREAD
    template <vec_params P, class Loop>
    __attribute__((always_inline)) static void face(const Loop loop)
    {
        using namespace vec_exp_detail;
        if constexpr (P.dest_fp32)
        {
            sfpi::vFloat neg_ln2_hi = sfpi_neg_ln2_hi, p0 = sfpi_fp32_p0;
            loop(
                [&]() __attribute__((always_inline))
                {
                    sfpi::vFloat x      = sfpi::dst_reg[0];
                    sfpi::vFloat e      = exp_fp32_value(-x, sfpi::vConstFloatPrgm1, neg_ln2_hi, p0, sfpi_fp32_p1);
                    sfpi::vFloat d      = 1.0f + e;
                    sfpi::vFloat result = x * recip_detail::newton<2>(d);
                    sfpi::dst_reg[0]    = result;
                });
        }
        else
        {
            sfpi::vFloat c0 = sfpi_21f_c0, c1 = sfpi_21f_c1, c2 = sfpi_21f_c2;
            loop(
                [&]() __attribute__((always_inline))
                {
                    sfpi::vFloat x      = sfpi::dst_reg[0];
                    sfpi::vFloat e      = exp_21f_value(-x, sfpi::vConstFloatPrgm1, c0, c1, c2);
                    sfpi::vFloat d      = 1.0f + e;
                    sfpi::vFloat result = x * recip_detail::newton<1>(d);
                    sfpi::dst_reg[0]    = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
                });
        }
    }
#endif
};

} // namespace llk::llk_lib

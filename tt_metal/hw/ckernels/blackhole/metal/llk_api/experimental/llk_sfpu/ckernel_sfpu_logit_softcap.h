// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

// SFPU helper for Gemma-style final logit softcapping:
//   y = cap * tanh(x)
// The caller pre-scales x by folding 1 / cap into the vocab weights.

#pragma once

#include <cstdint>

#ifdef TRISC_PACK
#include "ckernel_sfpu_tanh.h"

namespace ckernel {
namespace sfpu {

// Polynomial variant with explicit destination precision. This overload keeps
// the fused Blaze epilogue's rounding; the accurate two-argument API below is unchanged.
// Requires tanh_init<false, false>() regardless of destination precision. Reinitialize
// after switching variants or another SFPU init overwrites vConstFloatPrgm0/1/2.
template <bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_logit_softcap(std::uint32_t cap_bits) {
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vFloat t = _sfpu_tanh_polynomial_(x);
        sfpi::vFloat cap = sfpi::as<sfpi::vFloat>(sfpi::vInt(cap_bits));
        sfpi::vFloat result = cap * t;
        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::as<sfpi::vFloat>(sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest));
        }
        sfpi::dst_reg[0] = result;
        sfpi::dst_reg++;
    }
}

// Accurate variant. Requires tanh_init<false, true>(). Reinitialize after switching
// variants or another SFPU init overwrites the shared vConstFloatPrgm0/1/2 constants.
template <int ITERATIONS>
inline void calculate_logit_softcap(std::uint32_t cap_bits, std::uint32_t) {
    if constexpr (ITERATIONS >= 2) {
        if ((cap_bits & 0xFFFFu) == 0) {
            const std::uint16_t cap_fp16b = static_cast<std::uint16_t>(cap_bits >> 16);
#pragma GCC unroll 4
            for (int d = 0; d < ITERATIONS / 2; d++) {
                _sfpu_tanh_fp32_accurate_x2_tti_<true>(cap_fp16b);
            }
            if constexpr (ITERATIONS % 2 != 0) {
                sfpi::vFloat cap = sfpi::as<sfpi::vFloat>(sfpi::vInt(cap_bits));
                sfpi::dst_reg[0].mode(ADDR_MOD_6) = cap * _sfpu_tanh_fp32_accurate_(sfpi::dst_reg[0]);
            }
            return;
        }
    }
    sfpi::vFloat cap = sfpi::as<sfpi::vFloat>(sfpi::vInt(cap_bits));
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::dst_reg[0] = cap * _sfpu_tanh_fp32_accurate_(sfpi::dst_reg[0]);
        sfpi::dst_reg++;
    }
}

}  // namespace sfpu
}  // namespace ckernel
#endif  // TRISC_PACK

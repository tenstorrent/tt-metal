// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// llk-lib, vec: silu_glu, silu(gate) * up of two Dest tiles into a third (ext.vec_binary_family, vec_silu_glu).
// Moved 1:1 from tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_silu_glu.h (calculate_silu_glu
// <fp32 = true, 8> and silu_glu_init), the same SFPI expression sequence:
//   e^-|z| by the exponent ALU: w_c = |z| * (-1 / ln 2) + 127 held at 0.5 (so e^-|z| underflows to 0), split into
//   the integer part (the exponent) and the fraction w_f; 2^w_f by a cubic; gate_n = z, or z * w for z < 0;
//   out = gate_n * 1 / (1 + w) (SFPARECIP and one Newton step) * up, + 0 so a NaN of any input reaches out.
// Within 0.523 bf16 ULP of the exact value (1.0's own bound). The FP32 Dest arm only (resolver/vec_binary.h).

#pragma once

#include <cstdint>

#include "llk_lib/vec/common.h"

#ifdef LLK2_SFPU_THREAD

namespace llk::llk_lib
{

/// -1 / ln 2: the exponent of e^-|z| in base 2 per unit of |z|, programmable constant 0.
inline constexpr float vec_silu_glu_neg_log2e = -1.4426950216293335f;

/// silu_glu's init: Prgm0 = -1 / ln 2 (1.0's silu_glu_init; its counter reset is vec_binary_configure's).
inline void vec_silu_glu_init()
{
    sfpi::vConstFloatPrgm0 = vec_silu_glu_neg_log2e;
}

/// 1 / a: SFPARECIP and one Newton step (1.0's _silu_glu_reciprocal_).
sfpi_inline sfpi::vFloat vec_silu_glu_reciprocal(const sfpi::vFloat a)
{
    sfpi::vFloat y = sfpi::approx_recip(a);
    sfpi::vFloat t = a * y - 2.0f;
    return y * -t - 0.0f;
}

/// out = silu(gate) * up on Iterations iterations from the Dest row counter on; SFPI row addresses (Dest rows / 2).
template <int Iterations>
inline void vec_silu_glu_iterations(const std::uint32_t gate, const std::uint32_t up, const std::uint32_t out)
{
    using namespace sfpi;
#pragma GCC unroll 8
    for (int d = 0; d < Iterations; d++)
    {
        vFloat gate_x = dst_reg[gate];
        vFloat gate_a = sfpi::setsgn(gate_x, 0);
        vFloat w_c    = gate_a * vConstFloatPrgm0 + 127.0f;
        vFloat w_z    = sfpi::max(w_c, 0.5f);
        vInt w_m      = sfpi::exman(w_z, sfpi::MantissaMode::ImplicitOne);
        vInt w_s      = sfpi::shft(w_m, sfpi::exexp(w_z), sfpi::ShiftMode::Logical);
        vFloat w_y    = sfpi::as<vFloat>(w_s);
        vMag w_q      = sfpi::exman(w_y);
        vFloat w_f    = sfpi::convert<vFloat>(w_q, RoundMode::Nearest);
        vFloat w      = 1.305414094153441e-22f;
        w             = w * w_f + 3.235038207097512e-15f;
        w             = w * w_f + 8.286510677635306e-08f;
        w             = w * w_f + 1.0f;
        w             = sfpi::setexp(w, sfpi::exexp(w_y, ExponentMode::Biased));
        vFloat gate_n = gate_x;
        v_if (gate_x < 0.0f)
        {
            gate_n = gate_n * w;
        }
        v_endif;
        vFloat w1    = w + 1.0f;
        vFloat num   = gate_n;
        vFloat up_x  = dst_reg[up];
        vFloat nan_z = 0.0f;
        vFloat den   = w1;
        vFloat res   = num * vec_silu_glu_reciprocal(den);
        res          = res * up_x + nan_z;
        dst_reg[out] = res;
        dst_reg++;
    }
}

} // namespace llk::llk_lib

#endif // LLK2_SFPU_THREAD

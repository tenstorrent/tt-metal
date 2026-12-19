// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "api/compute/situ_glu.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
inline void ink_situ_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    // The sigmoid uses only literals. Program the three upper-order
    // coefficients once, reused on both halves of every face.
    sfpi::vConstFloatPrgm0 = 1.4097247624454587e-08f;
    sfpi::vConstFloatPrgm1 = 2.1120236577313374e-05f;
    sfpi::vConstFloatPrgm2 = 8.072834938007485e-07f;
}

// Use the same rational approximation as the controller. The denominator
// is positive and bounded, so two corrections to the hardware reciprocal
// suffice without any special handling of zero or infinity.
sfpi_inline sfpi::vFloat ink_tanh(sfpi::vFloat x) {
    sfpi::vFloat u = sfpi::min(sfpi::setsgn(x, 0), 8.5f);
    sfpi::vFloat t = u * u;
    sfpi::vFloat p = t * sfpi::vConstFloatPrgm0 + sfpi::vConstFloatPrgm1;
    sfpi::vFloat q = t * sfpi::vConstFloatPrgm2 + 0.0003335561452293039f;
    p = t * p + 0.0035257419973683236f;
    q = t * q + 0.025990844821325593f;
    p = t * p + 0.13406141983129874f;
    q = t * q + 0.46739453362641f;
    p = t * p + 0.9999999455052736f;
    q = t * q + 1.f;
    p = u * p;
    sfpi::vFloat r = sfpi::approx_recip(q);
#pragma GCC unroll 2
    for (unsigned i = 0; i < 2; ++i) {
        sfpi::vFloat product = sfpi::setsgn(r * q, 0);
        r = r * (2.f - product);
    }
    return sfpi::copysgn(sfpi::min(p * r, 1.f), x);
}

// Keep the same SFPU sequence in the decoder and grouped prefill even
// when the two surrounding kernels have very different register pressure.
template <int N>
__attribute__((noinline)) void ink_situ(unsigned, unsigned, unsigned) {
    // Gate and up are adjacent FP32 destination tiles. Both consumers
    // use tiles 0 and 1 with the output overwriting the gate.
    for (int i = 0; i < N; ++i) {
        sfpi::vFloat g = sfpi::dst_reg[0];
        sfpi::vFloat sig = _situ_glu_sigmoid_<true>(g);
        sfpi::vFloat a = 4.f * ink_tanh(g * 0.25f) * sig;
        sfpi::vFloat u = sfpi::dst_reg[32];
        sfpi::dst_reg[0] = a * (25.f * ink_tanh(u * 0.04f));
        sfpi::dst_reg++;
    }
    if constexpr (N == 2) {
        // The first four rows use one vector for even columns and one
        // for odd columns. Advance through the rest of this face.
#pragma GCC unroll 6
        for (int i = 2; i < 8; ++i) {
            sfpi::dst_reg++;
        }
    }
}
#ifdef INK_MOE_FOLD_GLU
#if !defined(INK_MOE_FOLD_SHORT) || !defined(INK_MOE_FOLD) || defined(INK_MOE_RESIDENT) || !defined(INK_MOE_OUTER) || \
    defined(INK_MOE_FINE_A)
#error "Combined gate requires scaled, folded decoder products"
#endif
// A decoder destination has at most three valid rows. Keep the two
// BF16 input terms separate up to this point. Scalar arguments carry
// the unrounded FP32 factors. Tile two supplies the route weights.
template <int N>
__attribute__((noinline)) void folded_situ(unsigned, unsigned, unsigned, unsigned gate, unsigned down) {
#pragma GCC unroll 2
    for (int i = 0; i < N; ++i) {
        const sfpi::vFloat factor = sfpi::as<sfpi::vFloat>(sfpi::vUInt(gate));
        sfpi::vFloat g = sfpi::vFloat(sfpi::dst_reg[i]) + sfpi::vFloat(sfpi::dst_reg[16 + i]);
        sfpi::vFloat u = sfpi::vFloat(sfpi::dst_reg[32 + i]) + sfpi::vFloat(sfpi::dst_reg[48 + i]);
        sfpi::dst_reg[i] = g * factor;
        sfpi::dst_reg[32 + i] = u * factor;
    }
    for (int i = 0; i < N; ++i) {
        sfpi::vFloat g = sfpi::dst_reg[0];
        sfpi::vFloat sig = _situ_glu_sigmoid_<true>(g);
        sfpi::vFloat a = 4.f * ink_tanh(g * 0.25f) * sig;
        sfpi::vFloat u = sfpi::dst_reg[32];
        sfpi::vFloat value = a * (25.f * ink_tanh(u * 0.04f));
        sfpi::vFloat route = sfpi::dst_reg[64];
        const sfpi::vFloat factor = sfpi::as<sfpi::vFloat>(sfpi::vUInt(down));
        sfpi::vFloat result = (value * route) * factor;
        sfpi::vFloat rounded = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        sfpi::dst_reg[0] = rounded;
        sfpi::dst_reg[16] = result - rounded;
        sfpi::dst_reg++;
    }
#pragma GCC unroll 6
    for (int i = N; i < 8; ++i) {
        sfpi::dst_reg++;
    }
}
#endif
}  // namespace ckernel::sfpu
#endif

namespace ckernel {
inline void ink_situ_tile([[maybe_unused]] bool single = false) {
    MATH((SFPU_BINARY_INIT_FN_NO_ARGS(situ_glu, sfpu::ink_situ_init)));
#ifdef INK_MOE_SINGLE
    if (single) {
        MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, ink_situ, (2), 0, 1, 0, VectorMode::R)));
        return;
    }
#endif
#if defined(INK_MOE_LOW_X) || defined(INK_MOE_LOW_A)
    [[maybe_unused]] constexpr auto mode = VectorMode::R;
#else
    [[maybe_unused]] constexpr auto mode = VectorMode::RC;
#endif
    MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, ink_situ, (8), 0, 1, 0, mode)));
}
#ifdef INK_MOE_FOLD_GLU
__attribute__((noinline)) inline void ink_folded_gate([[maybe_unused]] unsigned gate, [[maybe_unused]] unsigned down) {
    MATH((SFPU_BINARY_INIT_FN_NO_ARGS(situ_glu, sfpu::ink_situ_init)));
    MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, folded_situ, (2), 0, 1, 0, VectorMode::R, gate, down)));
}
#endif
}  // namespace ckernel

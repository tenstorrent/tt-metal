// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#ifndef INK_STRIPE_RATIONAL
#error "Controller SFPU path must use the rational activation"
#endif

#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <int N>
inline void controller_tanh() {
#pragma GCC unroll 8
    for (unsigned d = 0; d < N; ++d) {
        sfpi::vFloat x = sfpi::dst_reg[0];
#ifdef INK_CORRECT_CTRL
        x = x + sfpi::dst_reg[16];
#endif
        auto u = sfpi::min(sfpi::setsgn(x, 0), 8.5f);
        sfpi::vFloat t = u * u;
        sfpi::vFloat p = t * 1.4097247624454587e-08f + 2.1120236577313374e-05f;
        p = t * p + 0.0035257419973683236f;
        p = t * p + 0.13406141983129874f;
        p = t * p + 0.9999999455052736f;
        p = u * p;
        sfpi::vFloat q = t * 8.072834938007485e-07f + 0.0003335561452293039f;
        q = t * q + 0.025990844821325593f;
        q = t * q + 0.46739453362641f;
        q = t * q + 1.f;
        sfpi::vInt seed = 0x7ef311c3;
        sfpi::vFloat r = sfpi::as<sfpi::vFloat>(seed - sfpi::as<sfpi::vInt>(q));
#pragma GCC unroll 3
        for (unsigned k = 0; k < 3; ++k) {
            // Positive q and r. Round their product before the subtraction,
            // just as on the vector path.
            auto prod = sfpi::setsgn(r * q, 0);
            r = r * (2.f - prod);
        }
        sfpi::dst_reg[0] = sfpi::copysgn(p * r, x);
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif
namespace ckernel {
inline void controller_tanh_tile([[maybe_unused]] uint32_t tile) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, controller_tanh, (8), tile, VectorMode::R));
}
#ifdef INK_CTRL_SHORT
inline void controller_tanh_row([[maybe_unused]] uint32_t tile) {
    // A row band has two 4x8 SFPU slots per face, even at B1.
    // The LLK advances to the next face independently of the trip count.
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, controller_tanh, (2), tile, VectorMode::R));
}
#endif
}  // namespace ckernel

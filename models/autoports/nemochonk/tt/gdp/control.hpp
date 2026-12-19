// SPDX-License-Identifier: Apache-2.0
#pragma once
#ifndef NEMO_GDP_HALF
#error Binary16 controls require binary16 W1 projections
#endif

// Values arrive in ordinary BF16 CBs. Only the beta and dt projections
// carry half_control() words. The log-rate and bias remain BF16 scalars.
namespace gdp_control {
#ifdef TRISC_MATH
inline sfpi::vFloat decode(sfpi::vFloat wire) {
    using namespace sfpi;
    vUInt code = as<vUInt>(sfpi::abs(wire));
    // Move the ten binary16 fraction bits into the FP32 fraction.
    // Exponent adjustment (127 - 15 - 6) << 23, less the 128-code bias.
    vFloat mag = as<vFloat>((code >> 3) + 0x34f00000U);
    v_if(mag < 0x1p-20f) {
        // Binary16 subnormals, including unencoded zeros in padding.
        mag = sfpi::max((mag + mag) - 0x1p-20f, 0.0f);
    }
    v_endif;
    v_if(as<vInt>(sfpi::abs(wire)) >= 0x7f800000) { mag = sfpi::abs(wire); }
    v_endif;
    return sfpi::copysgn(mag, wire);
}

template <uint32_t steps>
inline void face() {
    for (uint32_t i = 0; i < steps; ++i) {
        sfpi::dst_reg[0] = decode(sfpi::dst_reg[0]);
        sfpi::dst_reg++;
    }
}
#endif

template <uint32_t steps = 8>
ALWI void restore(uint32_t dst, VectorMode mode = VectorMode::RC) {
    binop_with_scalar_tile_init();
    MATH((_llk_math_eltwise_unary_sfpu_params_(face<steps>, dst, mode)));
}
}  // namespace gdp_control

// SPDX-License-Identifier: Apache-2.0
#pragma once

#if (defined(NEMO_ROUND_SOURCES) || NEMO_GDP_HALF == 3) && defined(TRISC_MATH)
// As in ckernel_sfpu_conversions.h, round ties to even before the
// next unpack. FPU source registers retain 10 fraction bits.
template <uint32_t steps>
inline void nearest_face() {
    for (uint32_t row = 0; row < steps; ++row) {
        sfpi::vFloat val = sfpi::dst_reg[0];
        sfpi::vUInt bits = sfpi::as<sfpi::vUInt>(val);
        sfpi::vUInt odd = (bits >> 13) & 1;
        bits = (bits + 0x0fffU + odd) & 0xffffe000U;
        sfpi::dst_reg[0] = sfpi::as<sfpi::vFloat>(bits);
        sfpi::dst_reg++;
    }
}
#endif

template <uint32_t steps = 8>
ALWI void round_source([[maybe_unused]] uint32_t dst, [[maybe_unused]] bool top = false) {
#ifdef NEMO_ROUND_SOURCES
    binop_with_scalar_tile_init();
    MATH((_llk_math_eltwise_unary_sfpu_params_(nearest_face<steps>, dst, top ? VectorMode::R : VectorMode::RC)));
#endif
}

// Blackhole PckDestRdCtrl rounds to ten fraction bits independently of the
// packed format. The next unconditional one-argument pack reconfiguration
// drains the packer and resets this field, including on FP32 -> FP32.
ALWI void round_pack_mantissa() {
#if (defined(NEMO_GDP_PACK_ROUND) || defined(NEMO_GDP_WIDE_GATE) || defined(NEMO_GDP_INPUT)) && defined(TRISC_PACK)
    ckernel::cfg_reg_rmw_tensix<PCK_DEST_RD_CTRL_Round_10b_mant_RMW>(1);
#endif
}

ALWI void round_pack_source() {
#ifdef NEMO_GDP_PACK_ROUND
    round_pack_mantissa();
#endif
}

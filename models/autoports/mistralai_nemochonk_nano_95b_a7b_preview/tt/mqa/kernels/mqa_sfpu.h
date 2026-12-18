// SPDX-License-Identifier: Apache-2.0
// fp32 DEST -> nearest bf16 value before a bf16 pack. The packer truncates fp32 to bf16 (toward zero): a value packed
// that way and used as a value (not inside a ratio that cancels it) shrinks by 2^-9 on average, e.g. the combiner's
// normalized chip partials gave the stage output a gain of 0.9975. Rounded first, the pack is exact.
#pragma once

#include "llk_math_eltwise_unary_sfpu_init.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"

namespace mqa_sfpu {

// nearest value with 7 explicit mantissa bits (ties away from zero; carries into the exponent correctly)
FORCE_INLINE sfpi::vFloat round_bf16(sfpi::vFloat v) {
    sfpi::vInt u = sfpi::as<sfpi::vInt>(v);
    u = u + 0x8000;
    u = u & sfpi::vInt(0xFFFF0000u);
    return sfpi::as<sfpi::vFloat>(u);
}

inline void calculate_round_bf16() {
#pragma GCC unroll 0
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = round_bf16(x);
        sfpi::dst_reg++;
    }
}

inline void round_bf16_init() { ::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::unused>([]() {}); }

// rows 0..15 of a tile (faces 0, 1): the head rows
inline void round_bf16_rows16(uint32_t dst_index) {
    _llk_math_eltwise_unary_sfpu_params_(calculate_round_bf16, dst_index, VectorMode::R);
}

// a whole tile
inline void round_bf16_tile(uint32_t dst_index) {
    _llk_math_eltwise_unary_sfpu_params_(calculate_round_bf16, dst_index, VectorMode::RC);
}

}  // namespace mqa_sfpu

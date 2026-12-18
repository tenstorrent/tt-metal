// SPDX-License-Identifier: Apache-2.0
// Round an activation to what the matmul engine multiplies exactly at LoFi.
//
// At LoFi (and HiFi2) the FPU takes the top 1+6 mantissa bits of srcB, the activation operand of custom_mm and
// matmul_tiles; a bf16 activation has 1+7, so the dropped bit truncates toward zero and every matvec output
// shrinks (measured gain 0.953 to 0.9935). Every producer of a matvec input therefore rounds its fp32 result to
// nearest at 1+6 mantissa bits before packing: then the pack to bf16 is exact and LoFi truncates nothing, with no
// bias and no extra FPU passes (HiFi3 would cost 3x the FPU cycles; at B=16 that is above the DRAM time).
#pragma once

#include "llk_math_eltwise_unary_sfpu_init.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"

namespace ncf_sfpu {

// fp32 -> nearest value with 6 explicit mantissa bits (ties away from zero; carries into the exponent correctly)
FORCE_INLINE sfpi::vFloat round_srcb(sfpi::vFloat v) {
    sfpi::vInt u = sfpi::as<sfpi::vInt>(v);
    u = u + 0x10000;
    u = u & sfpi::vInt(0xFFFE0000u);
    return sfpi::as<sfpi::vFloat>(u);
}

// fp32 -> nearest TF32 (1+10 mantissa bits). The unpacker truncates fp32 operands of the FPU to TF32: on the hub's
// sum-of-squares matmuls that truncation biased the norm by +5e-4 (two truncations of -2^-11 relative each, rsqrt
// halves them). Rounded first, the truncation is exact.
FORCE_INLINE sfpi::vFloat round_tf32(sfpi::vFloat v) {
    sfpi::vInt u = sfpi::as<sfpi::vInt>(v);
    u = u + 0x1000;
    u = u & sfpi::vInt(0xFFFFE000u);
    return sfpi::as<sfpi::vFloat>(u);
}

inline void calculate_round_tf32() {
#pragma GCC unroll 0
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = round_tf32(x);
        sfpi::dst_reg++;
    }
}

// a whole 32x32 fp32 DEST tile
inline void round_tf32_tile(uint32_t dst_index) {
    _llk_math_eltwise_unary_sfpu_params_(calculate_round_tf32, dst_index, VectorMode::RC);
}

template <int ITERATIONS>
inline void calculate_round_srcb() {
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = round_srcb(x);
        sfpi::dst_reg++;
    }
}

// fp32 -> nearest bf16 (1+7 mantissa bits, ties away from zero): the packer truncates fp32 to bf16 (-2^-9 relative
// on average), so a bf16 output that is not a matvec input (e.g. the MQA stage's q / K|V) is rounded first.
FORCE_INLINE sfpi::vFloat round_bf16(sfpi::vFloat v) {
    sfpi::vInt u = sfpi::as<sfpi::vInt>(v);
    u = u + 0x8000;
    u = u & sfpi::vInt(0xFFFF0000u);
    return sfpi::as<sfpi::vFloat>(u);
}

template <int ITERATIONS>
inline void calculate_round_bf16() {
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = round_bf16(x);
        sfpi::dst_reg++;
    }
}

inline void round_bf16_tile(uint32_t dst_index) {
    _llk_math_eltwise_unary_sfpu_params_(calculate_round_bf16<8>, dst_index, VectorMode::R);
}

inline void round_srcb_init() { ::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::unused>([]() {}); }

// custom_mm [R,32] output tile (two faces)
inline void round_srcb_tile(uint32_t dst_index) {
    _llk_math_eltwise_unary_sfpu_params_(calculate_round_srcb<8>, dst_index, VectorMode::R);
}

}  // namespace ncf_sfpu

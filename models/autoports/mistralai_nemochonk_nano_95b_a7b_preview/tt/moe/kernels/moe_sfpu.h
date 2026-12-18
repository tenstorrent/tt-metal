// SPDX-License-Identifier: Apache-2.0
// SFPU passes of the MoE decode roles (fp32 DEST). Include under TRISC_MATH only.
//   act_tile(d):        d = relu(16 tanh(d / 16))^2               (expert activation, same tanh as softcap_tile)
//   sq_round_tile(s,d): d = round_srcb(s * s)                      (squares fed to a LoFi row-sum matmul: exact)
//   round_tile(d):      d = round_srcb(d)                          (1+6 mantissa bits, tt/fused/kernels/sfpu_round.h)
#pragma once

#include "ckernel_sfpu_tanh.h"
#include "llk_math_eltwise_unary_sfpu_init.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "../../fused/kernels/sfpu_round.h"

namespace moe_sfpu {

constexpr uint32_t T = 32;  // DEST tile stride in sfpi rows (fp32)

template <int ITERATIONS>
inline void act_face() {
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat t = ckernel::sfpu::_sfpu_tanh_polynomial_(sfpi::dst_reg[0] * 0.0625f) * 16.0f;
        v_if(t < 0.0f) { t = 0.0f; }
        v_endif;
        sfpi::dst_reg[0] = t * t;
        sfpi::dst_reg++;
    }
}

// src tile offset (in tiles) relative to the destination tile
inline void sq_round_face(int off) {
#pragma GCC unroll 0
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat v = sfpi::dst_reg[off * T];
        sfpi::dst_reg[0] = ncf_sfpu::round_srcb(v * v);
        sfpi::dst_reg++;
    }
}

inline void init() { ::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::unused>([]() {}); }
// act_tile needs the tanh polynomial constants: MATH(SFPU_UNARY_INIT(softcap)) right before it (api softcap.h)

inline void act_tile(uint32_t d) { _llk_math_eltwise_unary_sfpu_params_(act_face<8>, d, VectorMode::RC); }
inline void sq_round_tile(uint32_t s, uint32_t d) {
    _llk_math_eltwise_unary_sfpu_params_(sq_round_face, d, VectorMode::RC, (int)s - (int)d);
}
inline void round_tile(uint32_t d) {
    _llk_math_eltwise_unary_sfpu_params_(ncf_sfpu::calculate_round_srcb<8>, d, VectorMode::RC);
}

}  // namespace moe_sfpu

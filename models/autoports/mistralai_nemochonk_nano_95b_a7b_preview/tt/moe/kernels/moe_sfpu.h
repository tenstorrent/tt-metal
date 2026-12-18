// SPDX-License-Identifier: Apache-2.0
// SFPU passes of the MoE decode roles (fp32 DEST). Include under TRISC_MATH only.
//
// Every operand is an [R,32] tile (R <= 8): its two faces are faces 0 and 1 of the DEST tile slot, so each pass runs
// with VectorMode::R (2 faces, half the work of RC) and does all its arithmetic in one pass (one init, no
// per-op passes). Offsets are in DEST tile slots relative to the pass's tile.
//
//   act_w_round(d, w):   d = round_srcb(relu(16 tanh(d/16))^2 * dst[w])   expert activation x routing weight, rounded
//                                                                          to 1+6 bits for the LoFi W2 matmul
//   sum(d, n):           d = sum_{q<n} dst[d+q]
//   sum_sq(d, n, o):     s = sum_{q<n} dst[d+q];  d = s;  o = round_srcb(s*s)
//   sum_rms(d, n, k, e): d = rsqrt(sum_{q<n} dst[d+q] * k + e)             (needs rms_init: rsqrt constants)
//   norm3(d):            d+q = round_srcb(dst[d+q] * dst[d+3] * dst[d+4+q]), q < 3
//   add_to(d, o):        o = dst[d] + dst[o]                               (router key = p + bias)
//   act_tile(d):         d = relu(16 tanh(d/16))^2                         (RC)
// act passes need the tanh polynomial constants: MATH(SFPU_UNARY_INIT(softcap)) (api softcap.h) before them.
#pragma once

#include "ckernel_sfpu_tanh.h"
#include "ckernel_sfpu_rsqrt.h"
#include "sfpu/ckernel_sfpu_converter.h"
#include "llk_math_eltwise_unary_sfpu_init.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "../../fused/kernels/sfpu_round.h"

namespace moe_sfpu {

constexpr int T = 32;  // DEST tile stride in sfpi rows (fp32)

FORCE_INLINE sfpi::vFloat bits(uint32_t b) { return sfpi::vFloat(ckernel::sfpu::Converter::as_float(b)); }

FORCE_INLINE sfpi::vFloat relu2c(sfpi::vFloat x) {
    sfpi::vFloat t = ckernel::sfpu::_sfpu_tanh_polynomial_(x * 0.0625f) * 16.0f;
    v_if(t < 0.0f) { t = 0.0f; }
    v_endif;
    return t * t;
}

template <int ITERATIONS>
inline void act_face() {
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::dst_reg[0] = relu2c(sfpi::dst_reg[0]);
        sfpi::dst_reg++;
    }
}

inline void act_w_round_face(int w) {
#pragma GCC unroll 0
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat a = relu2c(sfpi::dst_reg[0]) * sfpi::dst_reg[w * T];
        sfpi::dst_reg[0] = ncf_sfpu::round_srcb(a);
        sfpi::dst_reg++;
    }
}

inline void sum_face(int n) {
#pragma GCC unroll 0
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat s = sfpi::dst_reg[0];
        for (int q = 1; q < n; ++q) {
            s += sfpi::dst_reg[q * T];
        }
        sfpi::dst_reg[0] = s;
        sfpi::dst_reg++;
    }
}

inline void sum_sq_face(int n, int o) {
#pragma GCC unroll 0
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat s = sfpi::dst_reg[0];
        for (int q = 1; q < n; ++q) {
            s += sfpi::dst_reg[q * T];
        }
        sfpi::dst_reg[0] = s;
        sfpi::dst_reg[o * T] = ncf_sfpu::round_srcb(s * s);
        sfpi::dst_reg++;
    }
}

inline void sum_rms_face(int n, uint32_t k, uint32_t e) {
#pragma GCC unroll 0
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat s = sfpi::dst_reg[0];
        for (int q = 1; q < n; ++q) {
            s += sfpi::dst_reg[q * T];
        }
        sfpi::vFloat v = s * bits(k) + bits(e);
        sfpi::dst_reg[0] = ckernel::sfpu::_calculate_sqrt_body_<false, true, false>(v);
        sfpi::dst_reg++;
    }
}

inline void norm3_face() {
#pragma GCC unroll 0
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat r = sfpi::dst_reg[3 * T];
        sfpi::dst_reg[0] = ncf_sfpu::round_srcb(sfpi::dst_reg[0] * r * sfpi::dst_reg[4 * T]);
        sfpi::dst_reg[1 * T] = ncf_sfpu::round_srcb(sfpi::dst_reg[1 * T] * r * sfpi::dst_reg[5 * T]);
        sfpi::dst_reg[2 * T] = ncf_sfpu::round_srcb(sfpi::dst_reg[2 * T] * r * sfpi::dst_reg[6 * T]);
        sfpi::dst_reg++;
    }
}

inline void add_to_face(int o) {
#pragma GCC unroll 0
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat a = sfpi::dst_reg[0];
        sfpi::dst_reg[o * T] = a + sfpi::dst_reg[o * T];
        sfpi::dst_reg++;
    }
}

inline void init() { ::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::unused>([]() {}); }
inline void rms_init() {
    ::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::rsqrt>(ckernel::sfpu::rsqrt_init<false>);
}

inline void act_tile(uint32_t d) { _llk_math_eltwise_unary_sfpu_params_(act_face<8>, d, VectorMode::RC); }
inline void act_w_round(uint32_t d, uint32_t w) {
    _llk_math_eltwise_unary_sfpu_params_(act_w_round_face, d, VectorMode::R, (int)w - (int)d);
}
inline void sum(uint32_t d, uint32_t n) { _llk_math_eltwise_unary_sfpu_params_(sum_face, d, VectorMode::R, (int)n); }
inline void sum_sq(uint32_t d, uint32_t n, uint32_t o) {
    _llk_math_eltwise_unary_sfpu_params_(sum_sq_face, d, VectorMode::R, (int)n, (int)o - (int)d);
}
inline void sum_rms(uint32_t d, uint32_t n, uint32_t k, uint32_t e) {
    _llk_math_eltwise_unary_sfpu_params_(sum_rms_face, d, VectorMode::R, (int)n, k, e);
}
inline void norm3(uint32_t d) { _llk_math_eltwise_unary_sfpu_params_(norm3_face, d, VectorMode::R); }
inline void add_to(uint32_t d, uint32_t o) {
    _llk_math_eltwise_unary_sfpu_params_(add_to_face, d, VectorMode::R, (int)o - (int)d);
}

}  // namespace moe_sfpu

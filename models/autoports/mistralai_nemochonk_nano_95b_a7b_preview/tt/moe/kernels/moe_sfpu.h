// SPDX-License-Identifier: Apache-2.0
// SFPU passes of the MoE decode roles (fp32 DEST). Include under TRISC_MATH only.
//
// Every operand is an [R,32] tile (R <= 8): its two faces are faces 0 and 1 of the DEST tile slot, so each pass runs
// with VectorMode::R (2 faces, half the work of RC) and does all its arithmetic in one pass (one init, no
// per-op passes). Offsets are in DEST tile slots relative to the pass's tile. Template IT = SFPU iterations per face
// (2 rows each; 8 = the whole face): IT = R covers the data rows whether DEST holds the [R,32] tile face-aligned
// (rows 0..R-1 of each face) or compact (face 1's rows right after face 0's: rows 0..2R-1 of face 0); passes on
// small R skip the empty rows (R = 1: 2 of 8 iterations; one load = 4 rows of even or odd columns).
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

// SFPU iterations per face for [R,32] operands (see the header comment): R with MOE_SFPU_ROWS=1 (role.py:
// NEMO_MOE_SFPU_ROWS), else the whole face
#if defined(MOE_SFPU_ROWS) && MOE_SFPU_ROWS
// One SFPU load covers 4 DEST rows of the even (or the odd) columns, so an iteration pair covers 4 rows: R = 1 needs 2
// iterations, not 1 (moe_rows at 4c98039: IT = 1 left the odd columns untouched, B = 1 routes and z wrong; R = 8 PASS).
template <uint32_t R>
constexpr int it_for = R < 8 ? (R < 2 ? 2 : (int)R) : 8;
#else
template <uint32_t R>
constexpr int it_for = 8;
#endif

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

template <int IT>
inline void act_w_round_face(int w) {
#pragma GCC unroll 0
    for (int d = 0; d < IT; d++) {
        sfpi::vFloat a = relu2c(sfpi::dst_reg[0]) * sfpi::dst_reg[w * T];
        sfpi::dst_reg[0] = ncf_sfpu::round_srcb(a);
        sfpi::dst_reg++;
    }
}

template <int IT>
inline void sum_face(int n) {
#pragma GCC unroll 0
    for (int d = 0; d < IT; d++) {
        sfpi::vFloat s = sfpi::dst_reg[0];
        for (int q = 1; q < n; ++q) {
            s += sfpi::dst_reg[q * T];
        }
        sfpi::dst_reg[0] = s;
        sfpi::dst_reg++;
    }
}

template <int IT>
inline void sum_sq_face(int n, int o) {
#pragma GCC unroll 0
    for (int d = 0; d < IT; d++) {
        sfpi::vFloat s = sfpi::dst_reg[0];
        for (int q = 1; q < n; ++q) {
            s += sfpi::dst_reg[q * T];
        }
        sfpi::dst_reg[0] = s;
        sfpi::dst_reg[o * T] = ncf_sfpu::round_srcb(s * s);
        sfpi::dst_reg++;
    }
}

template <int IT>
inline void sum_rms_face(int n, uint32_t k, uint32_t e) {
#pragma GCC unroll 0
    for (int d = 0; d < IT; d++) {
        sfpi::vFloat s = sfpi::dst_reg[0];
        for (int q = 1; q < n; ++q) {
            s += sfpi::dst_reg[q * T];
        }
        sfpi::vFloat v = s * bits(k) + bits(e);
        sfpi::dst_reg[0] = ckernel::sfpu::_calculate_sqrt_body_<false, true, false>(v);
        sfpi::dst_reg++;
    }
}

template <int IT>
inline void norm3_face() {
#pragma GCC unroll 0
    for (int d = 0; d < IT; d++) {
        sfpi::vFloat r = sfpi::dst_reg[3 * T];
        sfpi::dst_reg[0] = ncf_sfpu::round_srcb(sfpi::dst_reg[0] * r * sfpi::dst_reg[4 * T]);
        sfpi::dst_reg[1 * T] = ncf_sfpu::round_srcb(sfpi::dst_reg[1 * T] * r * sfpi::dst_reg[5 * T]);
        sfpi::dst_reg[2 * T] = ncf_sfpu::round_srcb(sfpi::dst_reg[2 * T] * r * sfpi::dst_reg[6 * T]);
        sfpi::dst_reg++;
    }
}

template <int IT>
inline void add_to_face(int o) {
#pragma GCC unroll 0
    for (int d = 0; d < IT; d++) {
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
template <int IT = 8>
inline void act_w_round(uint32_t d, uint32_t w) {
    _llk_math_eltwise_unary_sfpu_params_(act_w_round_face<IT>, d, VectorMode::R, (int)w - (int)d);
}
template <int IT = 8>
inline void sum(uint32_t d, uint32_t n) {
    _llk_math_eltwise_unary_sfpu_params_(sum_face<IT>, d, VectorMode::R, (int)n);
}
template <int IT = 8>
inline void sum_sq(uint32_t d, uint32_t n, uint32_t o) {
    _llk_math_eltwise_unary_sfpu_params_(sum_sq_face<IT>, d, VectorMode::R, (int)n, (int)o - (int)d);
}
template <int IT = 8>
inline void sum_rms(uint32_t d, uint32_t n, uint32_t k, uint32_t e) {
    _llk_math_eltwise_unary_sfpu_params_(sum_rms_face<IT>, d, VectorMode::R, (int)n, k, e);
}
template <int IT = 8>
inline void norm3(uint32_t d) { _llk_math_eltwise_unary_sfpu_params_(norm3_face<IT>, d, VectorMode::R); }
template <int IT = 8>
inline void add_to(uint32_t d, uint32_t o) {
    _llk_math_eltwise_unary_sfpu_params_(add_to_face<IT>, d, VectorMode::R, (int)o - (int)d);
}

}  // namespace moe_sfpu

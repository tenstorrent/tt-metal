// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// One SFPU pass for both SwiGLU-gating gradients, from three BF16 DEST tiles: gate at idst, dL/dh at
// idst + 1 and up at idst + 2. It overwrites gate with dL/d(gate) and dL/dh with dL/d(up):
//   dL/d(gate) = dL/dh * up * silu'(gate),  silu'(x) = s(x) * (1 + x * s(-x))
//   dL/d(up)   = dL/dh * x * s(x)
// s(x) and s(-x) come from one exp and one reciprocal, the core of ttnn's silu_bw kernel
// (ckernel_sfpu_silu_bw_bf16.h). Both gradients are evaluated in fp32 registers and rounded to BF16 once, so
// dL/d(gate) is not rounded twice.
//
// KERNEL-SIDE ONLY: include this from a compute kernel .cpp.

#pragma once

#include <cstdint>
#include <limits>

#include "api/compute/common_globals.h"

#ifdef TRISC_MATH
#include "llk_assert.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"
#endif

namespace ttml::metal::sfpu {

#ifdef TRISC_MATH

template <int ITERATIONS = 32>
inline void calculate_swiglu_gate_bw() {
    using namespace sfpi;
    constexpr int kTile = 32;  // SFPU rows per 32x32 tile
    // The SFPU has few LRegs: x, dL/dh and up are read from DEST where they are used rather than held.
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        // es = exp(-|x|) * 2^64, from 2^t with t = -|x| / ln 2 split into an integer and a polynomial in the rest.
        vFloat es;
        {
            vFloat a = setsgn(vFloat(dst_reg[d]), 0);
            vFloat core_t = (-a) * vConstFloatPrgm0;  // log2(e); core_t <= 0
            v_if(core_t < -191.0f) {
                core_t = -191.0f;
            }
            v_endif;
            vFloat core_f = core_t + 12582912.0f;
            vFloat core_n = core_f - 12582912.0f;
            vInt core_k = as<vInt>(core_f) - 1262485504;
            vFloat core_r = core_t - core_n;
            vFloat core = vConstFloatPrgm1 * core_r + vConstFloatPrgm2;
            core = core * core_r + 0.24024108052253723f;
            core = core * core_r + 0.6931241750717163f;
            core = core * core_r + 1.0f;
            vInt core_e = exexp(core, ExponentMode::Biased) + core_k + 64;
            v_if(core_e <= 0) {
                core = 0.0f;
            }
            v_else {
                core = setexp(core, core_e);
            }
            v_endif;
            es = core;
        }
        // P = 1 / (1 + e), e = exp(-|x|): the hardware's 7-bit reciprocal and two Newton steps, an error of about
        // 2^-28 on 1 + e in [1, 2]. s(x) and s(-x) are P and N = e * P in the order of x's sign.
        vFloat P;
        vFloat N;
        {
            vFloat e = es * 5.421010862427522e-20f;
            vFloat denominator = e + 1.0f;
            P = approx_recip(denominator);
            P = P * (-denominator * P + 2.0f);
            P = P * (-denominator * P + 2.0f);
            N = e * P;
        }
        vFloat x = dst_reg[d];
        vFloat S = P;
        vFloat T = N;
        v_if(x < 0.0f) {
            S = N;
            T = P;
            // For x <= -64, s(x) < 2^-92: both products are formed with s(x) at 2^64 times its value, so they stay
            // in range near the bottom of fp32, rounded to BF16 there and scaled back below. s(x) * 2^64 is below
            // 2^-28, so they cannot overflow.
            v_if(x <= -64.0f) {
                S = es * P;
            }
            v_endif;
        }
        v_endif;
        // For |x| >= 1, x * s(x) is normal; for |x| < 1 it can fall below the smallest normal, and dL/dh * x cannot
        // overflow, so dL/dh * x is formed first.
        vFloat dh = dst_reg[kTile + d];
        vFloat dup = dh * (x * S);
        v_if(setsgn(x, 0) < 1.0f) {
            dup = (dh * x) * S;
        }
        v_endif;
        // dL/d(gate) = dL/dh * (up * silu'(x)), unless up * silu'(x) leaves the normal range, which a normal
        // dL/d(gate) does not rule out. The other orders keep the intermediate normal wherever dL/d(gate) is:
        // - up * silu'(x) underflows (biased exponent 0) only for |up| < 1 and |silu'(x)| < 1, so dL/dh * silu'(x)
        //   lies between dL/d(gate) and dL/dh in magnitude;
        // - it overflows only for |silu'(x)| > 1 with |up| near the largest BF16, so dL/dh * up is below
        //   dL/d(gate) and far above the smallest normal in magnitude.
        vFloat g = S * (1.0f + (T * x));
        vFloat up = dst_reg[2 * kTile + d];
        vFloat first = up * g;
        vFloat second = dh;
        vInt q_exp = exexp(first, ExponentMode::Biased);
        v_if(q_exp == 0 && exexp(up, ExponentMode::Biased) != 0) {
            first = dh * g;
            second = up;
        }
        v_elseif(q_exp == 255) {
            first = dh * up;
            second = g;
        }
        v_endif;
        vFloat dgate = first * second;
        x = dst_reg[d];
        v_if(x <= -64.0f) {
            dgate = convert<vFloat16b>(dgate, RoundMode::Nearest) * 5.421010862427522e-20f;
            dup = convert<vFloat16b>(dup, RoundMode::Nearest) * 5.421010862427522e-20f;
        }
        v_endif;
        dgate = convert<vFloat16b>(dgate, RoundMode::Nearest);
        dup = convert<vFloat16b>(dup, RoundMode::Nearest);
        // DEST holds x as BF16 bits: exponent 7:0, mantissa 14:8, sign 15. An infinite or NaN x gives a NaN dL/d(gate),
        // as ttnn::silu_bw does, and a NaN x a NaN dL/d(up).
        vUInt raw = dst_reg[d].mode<::sfpi::DataLayout::U16>();
        v_if((raw & 0x00ff) == 0x00ff) {
            dgate = std::numeric_limits<float>::quiet_NaN();
            v_if((raw & 0x7f00) != 0) {
                dup = std::numeric_limits<float>::quiet_NaN();
            }
            v_endif;
        }
        v_endif;
        dst_reg[d] = dgate;
        dst_reg[kTile + d] = dup;
    }
}

// Three constants of calculate_swiglu_gate_bw that are neither BF16 nor FP16, which would take two loads each.
inline void swiglu_gate_bw_init() {
    sfpi::vConstFloatPrgm0 = 1.4426950216293335f;   // log2(e)
    sfpi::vConstFloatPrgm1 = 0.00958237424492836f;  // the two highest coefficients of 2^r on [-0.5, 0.5]
    sfpi::vConstFloatPrgm2 = 0.05590646713972092f;
}

#endif  // TRISC_MATH

}  // namespace ttml::metal::sfpu

namespace ckernel {

#ifdef TRISC_MATH
namespace sfpu {

// SFPU_UNARY_CALL resolves its functor as ::ckernel::sfpu::FN, hence this forwarder.
template <int ITERATIONS>
inline void _calculate_swiglu_gate_bw_() {
    ttml::metal::sfpu::calculate_swiglu_gate_bw<ITERATIONS>();
}

}  // namespace sfpu
#endif  // TRISC_MATH

MATH(static_assert(!DST_ACCUM_MODE, "swiglu_gate_bw_tile evaluates BF16 DEST"));

/**
 * Initializes swiglu_gate_bw_tile. Must be called before swiglu_gate_bw_tile.
 */
ALWI void swiglu_gate_bw_tile_init() {
    MATH(SFPU_UNARY_INIT(unused));
    MATH(ttml::metal::sfpu::swiglu_gate_bw_init());
}

/**
 * Both SwiGLU-gating gradients of one tile: DEST tiles idst, idst + 1 and idst + 2 hold gate, dL/dh and up;
 * dL/d(gate) replaces gate and dL/d(up) replaces dL/dh.
 */
ALWI void swiglu_gate_bw_tile(uint32_t idst) {
    MATH(LLK_ASSERT(
        (idst + 3 <= get_dest_max_tiles_rt<DST_SYNC_MODE, DstTileShape::Tile32x32>()),
        "swiglu_gate_bw_tile needs DEST tiles idst to idst + 2"));
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, _calculate_swiglu_gate_bw_, (32), idst, VectorMode::None));
}

}  // namespace ckernel

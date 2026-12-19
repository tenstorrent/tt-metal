// SPDX-License-Identifier: Apache-2.0
#pragma once

#ifdef NEMO_PROMPT_ACTIVATION
// The precise tanh used by tanh_tile operates on FP32 destination
// registers. Keep the two power-of-two factors on their original sides
// of tanh and square, and touch each active face only once.
#if defined(TRISC_MATH) || (defined(NEMO_PACK_ACT) && defined(TRISC_PACK))
#if NEMO_PROMPT_ACTIVATION == 3
// See reference/activation_fit.py. All denominator coefficients are
// positive on [0,9]. Beyond 9, tanh(x) is within 3.1e-8 of unity.
inline sfpi::vFloat rational_tanh(sfpi::vFloat value) {
    using namespace sfpi;
    vFloat x = sfpi::min(sfpi::max(value, 0.0f), 9.0f);
    vFloat t = x * x;
    vFloat p = 1.37167566e-08f;
    vFloat q = 7.92581091e-07f;
    p = p * t + 2.08740203e-05f;
    q = q * t + 3.31211893e-04f;
    p = p * t + 3.51185631e-03f;
    q = q * t + 2.59390585e-02f;
    p = p * t + 1.33947849e-01f;
    q = q * t + 4.67281073e-01f;
    p = p * t + 1.0f;
    q = q * t + 1.0f;
    vFloat inv = approx_recip(q);
    vFloat residual = -q * inv + 1.0f;
    inv = inv * residual + inv;
    vFloat y = p * inv;
    residual = -q * y + p;
    y = residual * inv + y;
    return sfpi::min(x * y, 1.0f);
}
#elif NEMO_PROMPT_ACTIVATION == 2
// Specialize Blackhole ckernel_sfpu_tanh.h for max(tanh(x), 0)
// on finite FP32 expert outputs. tanh(16) rounds to one. Clamping
// keeps expm1 in range and avoids the signed saturation path.
inline sfpi::vFloat positive_tanh(sfpi::vFloat value) {
    using namespace sfpi;
    vFloat x = sfpi::min(sfpi::max(value, 0.0f), 16.0f);
    vFloat scaled = x * vConstFloatPrgm0;
    vFloat twice = x + x;
    vMag m = convert<vUInt8>(scaled, RoundMode::Nearest);
    vInt index = m;
    vFloat j = convert<vFloat>(m, RoundMode::Nearest);
    vFloat f = j * vConstFloatPrgm1 + twice;
    vFloat r = 1.974105835e-04f;
    r = r * f + 1.393318176e-3f;
    r = r * f + 8.331298828e-3f;
    r = r * f + 4.166680202e-2f;
    vFloat square = f * f;
    r = r * f + vConstFloatPrgm2;
    vFloat half = 0.5f;
    r = __builtin_rvtt_sfpmad(r.get(), f.get(), half.get(), SFPMAD_MOD1_OFFSET_NONE);
    vInt exponent = index + 126;
    r = r * square + f;
    vFloat scale = setexp(vFloat(0.0f), exponent);
    vFloat bias = scale - half;
    vFloat n = r * scale + bias;
    vFloat d = n + 1.0f;
    vFloat inv = approx_recip(d);
    vFloat t = -d * inv + 1.0f;
    inv = inv * t + inv;
    vFloat y = n * inv;
    vInt e = exexp(x, ExponentMode::Biased);
    t = -d * y + n;
    v_if(e >= 115) { x = t * inv + y; }
    v_endif;
    return x;
}
#endif
#if NEMO_ACTIVE_ROWS == 2
#define NEMO_FACE_STEPS steps
template <int steps>
inline void prompt_face_steps()
#else
#define NEMO_FACE_STEPS 8
inline void prompt_face()
#endif
{
#if NEMO_ACTIVE_ROWS == 2
    static_assert(steps == 2 || steps == 4 || steps == 8);
#endif
    for (int i = 0; i < NEMO_FACE_STEPS; ++i) {
        auto x = sfpi::vFloat(sfpi::dst_reg[0]) * 0.0625f;
#if NEMO_PROMPT_ACTIVATION == 3
        auto y = rational_tanh(x);
#elif NEMO_PROMPT_ACTIVATION == 2
        auto y = positive_tanh(x);
#else
        auto y = sfpi::max(ckernel::sfpu::_sfpu_tanh_fp32_accurate_(x), 0.0f);
#endif
        sfpi::dst_reg[0] = (y * y) * 256.0f;
        sfpi::dst_reg++;
    }
}
#undef NEMO_FACE_STEPS
#if NEMO_ACTIVE_ROWS == 2
inline void prompt_face() { prompt_face_steps<8>(); }
#endif
#endif
template <int Rows>
inline void activate_prompt(uint32_t tile) {
    static_assert(Rows == 16 || Rows == 32);
    MATH((_llk_math_eltwise_unary_sfpu_params_(prompt_face, tile, Rows == 16 ? VectorMode::R : VectorMode::RC)));
}
#endif

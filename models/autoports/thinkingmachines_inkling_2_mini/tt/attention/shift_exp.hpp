// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#ifdef TRISC_MATH
namespace ckernel::sfpu {
inline void ink_init_exp() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    sfpi::vConstFloatPrgm0 = 1.44269504089f;
    sfpi::vConstFloatPrgm1 = -0.69314718056f;
    sfpi::vConstFloatPrgm2 = 0.00836915f;
}

// Retain each separate FP32 round of (QK * scale) - peak. Scaling is
// positive, so restoring the original sign is exact and prevents
// contraction into one fused multiply-add at the subtraction.
template <unsigned Tile>
inline void ink_scaled_exp() {
    using namespace sfpi;
    constexpr unsigned delta = 32 * (5 - Tile);
#pragma GCC unroll 8
    for (unsigned i = 0; i < 8; ++i) {
        vFloat qk = dst_reg[0];
        vFloat peak = dst_reg[delta];
        vFloat score = copysgn(qk * (0.08838834764831845f / (1u << 18)), qk);
        vFloat x = max(score - peak, -80.f);
        vFloat n = x * vConstFloatPrgm0 + 12582912.f;
        vFloat r = (n - 12582912.f) * vConstFloatPrgm1 + x;
        vFloat p = r * vConstFloatPrgm2 + 0.04191751f;
        p = p * r + 0.16666505f;
        p = p * r + 0.49998869f;
        p = p * r + 1.f;
        p = p * r + 1.f;
        dst_reg[0] = as<vFloat>((as<vInt>(n) << 23) + as<vInt>(p));
        dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

namespace ckernel {
template <unsigned Tile>
inline void ink_scaled_exp_tile() {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, ink_scaled_exp, (Tile), Tile, VectorMode::RC));
}
inline void ink_scaled_exp_block() {
    MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::exponential>(sfpu::ink_init_exp)));
    ink_scaled_exp_tile<0>();
    ink_scaled_exp_tile<1>();
    ink_scaled_exp_tile<2>();
    ink_scaled_exp_tile<3>();
}
}  // namespace ckernel

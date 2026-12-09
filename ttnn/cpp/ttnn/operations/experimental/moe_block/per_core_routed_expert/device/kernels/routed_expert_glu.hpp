// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The routed experts' GLU activation on the SFPU, fp32 dest, binary (gate tile, up tile -> out tile). Self-contained:
// include it from a compute kernel and call routed_expert_glu_init / routed_expert_glu_tile from the thread that runs
// the SFPU (PACK or MATH).
//
// SWIGLU_OAI: (clamp(up, +-7) + 1) * g * sigmoid(1.702 g), g = clamp(gate, -50, 7); otherwise SiLU-GLU:
// up * gate * sigmoid(gate), the sigmoid's argument clamped to [-50, 80] (below -50 the output is ~1e-20 instead of
// ~0). The sigmoid's exp as 2^a with the scale folded into one multiply (a = g * -1.702 / ln2, or -gate / ln2), a
// polynomial of degree EXP_DEG for 2^f on f = a - round(a) in [-1/2, 1/2], and the reciprocal of 1 + 2^a (finite and >=
// 1 after the clamps) by NEWTON Newton steps from SFPARECIP's estimate, with no special cases. Max relative error of
// the 2^f polynomial: 1.7e-7 (degree 5), 2.9e-6 (4), 1.0e-4 (3), 2.0e-3 (2); each term is 3 SFPU instructions per row,
// each Newton step 2. EXP_DEG 5, NEWTON 2 is fp32-accurate (relative error ~3e-7, 46 instructions). The default, 3 and
// 1 (38 instructions), rounds ~0.8 % of the bf16 outputs one ulp away from 5 / 2; in MAGI-2 it leaves the MoE layer
// error and the pipeline's CLIP unchanged and cuts the routed experts' time ~5.6 % (degree 2 is no faster there and
// moves ~14 % of the outputs).

#pragma once

#if defined(TRISC_PACK) || defined(TRISC_MATH)
#include "ckernel_sfpu_recip.h"
#include "llk_math_eltwise_binary_sfpu_macros.h"

namespace ckernel::sfpu {

// 2^f ~ 1 + f (c[0] + f (c[1] + ...)) on [-1/2, 1/2], minimax in relative error with the constant term 1.
template <int DEG>
struct RoutedExpertExp2Poly;
template <>
struct RoutedExpertExp2Poly<5> {
    static constexpr float c[5] = {
        6.931470036506653e-1f,
        2.4022242426872253e-1f,
        5.550733581185341e-2f,
        9.671512991189957e-3f,
        1.326472731307149e-3f};
};
template <>
struct RoutedExpertExp2Poly<4> {
    static constexpr float c[4] = {6.931241751e-01f, 2.402409911e-01f, 5.590642616e-02f, 9.582852945e-03f};
};
template <>
struct RoutedExpertExp2Poly<3> {
    static constexpr float c[3] = {6.932829022e-01f, 2.422109693e-01f, 5.500892922e-02f};
};
template <>
struct RoutedExpertExp2Poly<2> {
    static constexpr float c[2] = {7.029418349e-01f, 2.398640513e-01f};
};

template <int DEG>
sfpi_inline sfpi::vFloat routed_expert_exp2_poly(const sfpi::vFloat f) {
    using P = RoutedExpertExp2Poly<DEG>;
    sfpi::vFloat r = f * P::c[DEG - 1] + P::c[DEG - 2];
    if constexpr (DEG >= 5) {
        r = r * f + P::c[2];
    }
    if constexpr (DEG >= 4) {
        r = r * f + P::c[1];
    }
    if constexpr (DEG >= 3) {
        r = r * f + P::c[0];
    }
    return r * f + 1.0f;
}

template <int ITERATIONS, bool SWIGLU_OAI, int EXP_DEG, int NEWTON>
inline void calculate_routed_expert_glu(const uint gate_tile_idx, const uint up_tile_idx, const uint out_tile_idx) {
    static_assert(EXP_DEG >= 2 && EXP_DEG <= 5 && NEWTON >= 1 && NEWTON <= 2);
    constexpr uint dst_tile_size = 32;
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat gate = sfpi::dst_reg[gate_tile_idx * dst_tile_size];
        sfpi::vFloat a;
        if constexpr (SWIGLU_OAI) {
            gate = sfpi::clamp(gate, -50.0f, 7.0f);
            a = gate * sfpi::vConstFloatPrgm1;  // -1.702 / ln2
        } else {
            a = sfpi::clamp(gate, -50.0f, 80.0f) * sfpi::vConstFloatPrgm1;  // -1 / ln2
        }
        // 2^a = 2^j * 2^f, j = round(a)
        sfpi::vSMag16 sm = sfpi::convert<sfpi::vSMag16>(a, sfpi::RoundMode::Nearest);
        sfpi::vFloat j = sfpi::convert<sfpi::vFloat>(sm, sfpi::RoundMode::Nearest);
        sfpi::vFloat r = routed_expert_exp2_poly<EXP_DEG>(a - j);
        sfpi::vInt i = sfpi::abs(sfpi::as<sfpi::vInt>(sm));
        i = sfpi::as<sfpi::vInt>(sfpi::copysgn(sfpi::as<sfpi::vFloat>(i), j));
        sfpi::vFloat den = sfpi::setexp(r, sfpi::exexp(r, sfpi::ExponentMode::Biased) + i) + 1.0f;
        sfpi::vFloat sig = sfpu_reciprocal_iter<NEWTON, true>(den);
        sfpi::vFloat up = sfpi::dst_reg[up_tile_idx * dst_tile_size];  // loaded late: fewer live registers
        if constexpr (SWIGLU_OAI) {
            up = sfpi::clamp(up, -7.0f, 7.0f) + 1.0f;
        }
        sfpi::dst_reg[out_tile_idx * dst_tile_size] = up * (gate * sig);
        sfpi::dst_reg++;
    }
}

template <bool SWIGLU_OAI>
inline void routed_expert_glu_init_constants() {
    recip_init<false, false>();
    sfpi::vConstFloatPrgm1 = SWIGLU_OAI ? -2.4554669857025146f : -1.4426950216293335f;
}

}  // namespace ckernel::sfpu

namespace ckernel {

template <bool SWIGLU_OAI>
inline void routed_expert_glu_init() {
    llk_math_eltwise_binary_sfpu_init<SfpuType::unused>(ckernel::sfpu::routed_expert_glu_init_constants<SWIGLU_OAI>);
}

// out = act(gate, up) on whole tiles in dest.
template <bool SWIGLU_OAI, int EXP_DEG = 3, int NEWTON = 1>
inline void routed_expert_glu_tile(uint32_t gate, uint32_t up, uint32_t out) {
    SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_routed_expert_glu,
        (8, SWIGLU_OAI, EXP_DEG, NEWTON),
        gate,
        up,
        out,
        ckernel::VectorMode::RC);
}

}  // namespace ckernel
#endif

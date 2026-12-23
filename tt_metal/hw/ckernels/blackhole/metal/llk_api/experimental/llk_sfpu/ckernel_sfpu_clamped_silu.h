// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

// Shared SFPU activation functions for clamped SiLU (GPT-OSS SwiGLU).
// Used by both the standalone ClampedSilu micro-op and fused activation
// inside DRAMStreamingMatmul.

#pragma once

#include <cstdint>

// Fused activation mode constants for DRAMStreamingMatmul.
static constexpr std::uint32_t FUSED_ACT_NONE = 0;
static constexpr std::uint32_t FUSED_ACT_SILU = 1;
static constexpr std::uint32_t FUSED_ACT_CLAMPED_GATE = 2;
static constexpr std::uint32_t FUSED_ACT_CLAMPED_UP = 3;
static constexpr std::uint32_t FUSED_ACT_GELU = 4;
static constexpr std::uint32_t FUSED_ACT_CLAMP_ONLY = 5;
static constexpr std::uint32_t FUSED_ACT_SITU_GATE = 6;
static constexpr std::uint32_t FUSED_ACT_SCALED_TANH = 7;
static constexpr std::uint32_t FUSED_ACT_SILU_SCALED = 8;

// MATH as well as PACK: MatmulSwiGLU drives these from the math thread.
#if defined(TRISC_PACK) || defined(TRISC_MATH)
#include "ckernel_sfpu_sigmoid.h"
#include "ckernel_sfpu_silu.h"

namespace ckernel {
namespace sfpu {

template <bool ALPHA_NEG, typename C0, typename C1, typename C2>
sfpi_inline sfpi::vFloat _sfpu_clamped_silu_gate_bf16_(
    sfpi::vFloat xc, sfpi::vFloat neg_abs_alpha_over_ln2, C0 c0, C1 c1f, C2 c2f) {
    sfpi::vFloat xlog2 = sfpi::abs(xc) * neg_abs_alpha_over_ln2 + (127.0f + SILU_BF16_SHIFT);
    xlog2 = sfpi::max(xlog2, 0.0f);
    sfpi::vFloat tk = _silu_exp2_(xlog2, c0, c1f, c2f);
    sfpi::vFloat inv = SILU_BF16_SCALE;
    sfpi::vFloat d = tk * inv + 1.0f;
    sfpi::vFloat xc_tk = xc * tk;
    sfpi::vFloat y = sfpi::approx_recip(d);
    sfpi::vFloat nr = sfpi::vConstFloatPrgm0 - d * y;
    xc_tk = xc_tk * inv;
    if constexpr (ALPHA_NEG) {
        v_if(xc > 0.0f) {
            xc = xc_tk;
        }
        v_endif;
    } else {
        v_if(xc < 0.0f) {
            xc = xc_tk;
        }
        v_endif;
    }
    return (xc * y) * nr;
}

// Gate activation: clamp(x, max=limit) * sigmoid(alpha * clamp(x, max=limit))
template <bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_clamped_silu_gate(std::uint32_t limit_bits, std::uint32_t alpha_bits) {
    if constexpr (!is_fp32_dest_acc_en) {
        const bool alpha_neg = (alpha_bits & 0x80000000u) != 0;
        const std::uint32_t neg_abs_alpha_bits = alpha_bits | 0x80000000u;
        sfpi::vFloat neg_abs_alpha_over_ln2 = sfpi::as<sfpi::vFloat>(sfpi::vInt(neg_abs_alpha_bits)) * EXP_21F_ONE_LN2;
        sfpi::vFloat c0 = EXP_21F_C0, c1 = SILU_C1F, c2 = SILU_C2F;

        if (alpha_neg) {
#pragma GCC unroll 8
            for (int d = 0; d < ITERATIONS; d++) {
                sfpi::vFloat x = sfpi::dst_reg[0];
                sfpi::vFloat limit_f = sfpi::as<sfpi::vFloat>(sfpi::vInt(limit_bits));
                sfpi::vFloat xc = sfpi::min(x, limit_f);
                sfpi::vFloat result = _sfpu_clamped_silu_gate_bf16_<true>(xc, neg_abs_alpha_over_ln2, c0, c1, c2);
                result = sfpi::as<sfpi::vFloat>(sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest));
                sfpi::dst_reg[0].mode(ADDR_MOD_6) = result;
            }
        } else {
#pragma GCC unroll 8
            for (int d = 0; d < ITERATIONS; d++) {
                sfpi::vFloat x = sfpi::dst_reg[0];
                sfpi::vFloat limit_f = sfpi::as<sfpi::vFloat>(sfpi::vInt(limit_bits));
                sfpi::vFloat xc = sfpi::min(x, limit_f);
                sfpi::vFloat result = _sfpu_clamped_silu_gate_bf16_<false>(xc, neg_abs_alpha_over_ln2, c0, c1, c2);
                result = sfpi::as<sfpi::vFloat>(sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest));
                sfpi::dst_reg[0].mode(ADDR_MOD_6) = result;
            }
        }
    } else {
        sfpi::vFloat alpha_f = sfpi::as<sfpi::vFloat>(sfpi::vInt(alpha_bits));
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            sfpi::vFloat x = sfpi::dst_reg[0];
            sfpi::vFloat limit_f = sfpi::as<sfpi::vFloat>(sfpi::vInt(limit_bits));

            x = sfpi::min(x, limit_f);

            sfpi::vFloat sig = _sfpu_sigmoid_<is_fp32_dest_acc_en>(alpha_f * x);
            sfpi::vFloat result = x * sig;

            sfpi::dst_reg[0] = result;
            sfpi::dst_reg++;
        }
    }
}

// Up activation: clamp(x, -limit, limit) + 1.0
template <bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_clamped_up(std::uint32_t limit_bits) {
    sfpi::vFloat limit_f = sfpi::as<sfpi::vFloat>(sfpi::vInt(limit_bits));
#pragma GCC unroll 4
    for (int d = 0; d < (ITERATIONS / 2) * 2; d += 2) {
        sfpi::vFloat x0 = sfpi::dst_reg[0];
        sfpi::vFloat x1 = sfpi::dst_reg[1];

        sfpi::vFloat a0 = sfpi::abs(x0);
        sfpi::vFloat a1 = sfpi::abs(x1);

        v_if (a0 > limit_f) {
            a0 = limit_f;
        }
        v_endif;

        v_if (a1 > limit_f) {
            a1 = limit_f;
        }
        v_endif;

        sfpi::vFloat r0 = sfpi::copysgn(a0, x0);
        sfpi::vFloat r1 = sfpi::copysgn(a1, x1);

        r0 = r0 + 1.0f;
        r1 = r1 + 1.0f;

        if constexpr (!is_fp32_dest_acc_en) {
            r0 = sfpi::as<sfpi::vFloat>(sfpi::convert<sfpi::vFloat16b>(r0, sfpi::RoundMode::Nearest));
            r1 = sfpi::as<sfpi::vFloat>(sfpi::convert<sfpi::vFloat16b>(r1, sfpi::RoundMode::Nearest));
        }

        sfpi::dst_reg[0] = r0;
        sfpi::dst_reg[1] = r1;
        sfpi::dst_reg += 2;
    }

    if constexpr (ITERATIONS % 2 != 0) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vFloat a = sfpi::abs(x);
        v_if (a > limit_f) {
            a = limit_f;
        }
        v_endif;
        sfpi::vFloat r = sfpi::copysgn(a, x);
        r = r + 1.0f;
        if constexpr (!is_fp32_dest_acc_en) {
            r = sfpi::as<sfpi::vFloat>(sfpi::convert<sfpi::vFloat16b>(r, sfpi::RoundMode::Nearest));
        }
        sfpi::dst_reg[0] = r;
        sfpi::dst_reg++;
    }
}

// Clamp-only activation: clamp(x, -limit, limit).
template <bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_clamped(std::uint32_t limit_bits) {
    sfpi::vFloat limit_f = sfpi::as<sfpi::vFloat>(sfpi::vInt(limit_bits));
#pragma GCC unroll 4
    for (int d = 0; d < (ITERATIONS / 2) * 2; d += 2) {
        sfpi::vFloat x0 = sfpi::dst_reg[0];
        sfpi::vFloat x1 = sfpi::dst_reg[1];

        sfpi::vFloat a0 = sfpi::abs(x0);
        sfpi::vFloat a1 = sfpi::abs(x1);

        v_if (a0 > limit_f) {
            a0 = limit_f;
        }
        v_endif;

        v_if (a1 > limit_f) {
            a1 = limit_f;
        }
        v_endif;

        sfpi::vFloat r0 = sfpi::copysgn(a0, x0);
        sfpi::vFloat r1 = sfpi::copysgn(a1, x1);

        if constexpr (!is_fp32_dest_acc_en) {
            r0 = sfpi::as<sfpi::vFloat>(sfpi::convert<sfpi::vFloat16b>(r0, sfpi::RoundMode::Nearest));
            r1 = sfpi::as<sfpi::vFloat>(sfpi::convert<sfpi::vFloat16b>(r1, sfpi::RoundMode::Nearest));
        }

        sfpi::dst_reg[0] = r0;
        sfpi::dst_reg[1] = r1;
        sfpi::dst_reg += 2;
    }

    if constexpr (ITERATIONS % 2 != 0) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vFloat a = sfpi::abs(x);
        v_if (a > limit_f) {
            a = limit_f;
        }
        v_endif;
        sfpi::vFloat r = sfpi::copysgn(a, x);
        if constexpr (!is_fp32_dest_acc_en) {
            r = sfpi::as<sfpi::vFloat>(sfpi::convert<sfpi::vFloat16b>(r, sfpi::RoundMode::Nearest));
        }
        sfpi::dst_reg[0] = r;
        sfpi::dst_reg++;
    }
}

// Kimi K3 SiTU gate: beta * tanh(x / beta) * sigmoid(x).
template <bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_situ_gate(std::uint32_t beta_bits, std::uint32_t beta_reciprocal_bits) {
    sfpi::vFloat beta = sfpi::as<sfpi::vFloat>(sfpi::vInt(beta_bits));
    sfpi::vFloat beta_reciprocal = sfpi::as<sfpi::vFloat>(sfpi::vInt(beta_reciprocal_bits));
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vFloat tanh_x = 2.0f * _sfpu_sigmoid_<is_fp32_dest_acc_en>(2.0f * x * beta_reciprocal) - 1.0f;
        sfpi::vFloat result = beta * tanh_x;
        result *= _sfpu_sigmoid_<is_fp32_dest_acc_en>(x);

        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::as<sfpi::vFloat>(sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest));
        }

        sfpi::dst_reg[0] = result;
        sfpi::dst_reg++;
    }
}

// Optional Kimi K3 SiTU up transform: beta * tanh(x / beta).
template <bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_scaled_tanh(std::uint32_t beta_bits, std::uint32_t beta_reciprocal_bits) {
    sfpi::vFloat beta = sfpi::as<sfpi::vFloat>(sfpi::vInt(beta_bits));
    sfpi::vFloat beta_reciprocal = sfpi::as<sfpi::vFloat>(sfpi::vInt(beta_reciprocal_bits));
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vFloat result = 2.0f * _sfpu_sigmoid_<is_fp32_dest_acc_en>(2.0f * x * beta_reciprocal) - 1.0f;
        result *= beta;

        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::as<sfpi::vFloat>(sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest));
        }

        sfpi::dst_reg[0] = result;
        sfpi::dst_reg++;
    }
}

}  // namespace sfpu
}  // namespace ckernel
#endif  // TRISC_PACK || TRISC_MATH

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
#include "ckernel_sfpu_exp.h"
#include "ckernel_sfpu_silu.h"
#include "sfpu/ckernel_sfpu_load_config.h"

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

// Schedule for FP32 clamped silu gate: explicit TTI zero-stall mid-body schedule,
// 1-cycle FP16A/BF16 Horner constants, 1-insn SFPCAST INT32_TO_SM32,
// and software-pipelined preload of row d+1 limit and x.
// Contract: assumes vConstFloatPrgm0 = 2.0f (LREG12) and vConstFloatPrgm1 = 1/ln2 (LREG13) programmed by sigmoid_init<false>().
template <bool ALPHA_NEG, bool LIMIT_BF16_EXACT, int ITERATIONS>
sfpi_inline void _calculate_clamped_silu_gate_fp32_tti(std::uint32_t limit_bits, std::uint32_t alpha_bits) {
    _sfpu_load_imm32_(p_sfpu::LREG4, alpha_bits);
    _sfpu_load_imm32_(p_sfpu::LREG3, Converter::as_uint(EXP_FP32_NEG_LN2_HI));
    _sfpu_load_imm32_(p_sfpu::LREG2, Converter::as_uint(EXP_FP32_NEG_LN2_LO));

    auto load_limit = [limit_bits]() {
        if constexpr (LIMIT_BF16_EXACT) {
            TTI_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_FLOATB, (limit_bits >> 16) & 0xFFFF);
        } else {
            TTI_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_LOWER, limit_bits & 0xFFFF);
            TTI_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_UPPER, (limit_bits >> 16) & 0xFFFF);
        }
    };

    // Preload row 0: x into L1, limit into L5
    TTI_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
    load_limit();

    auto head = []() {
        TTI_SFPSWAP(0, p_sfpu::LREG5, p_sfpu::LREG1, 1);
        TTI_SFPMOV(0, p_sfpu::LREG1, p_sfpu::LREG7, 2);
        TTI_SFPMUL(p_sfpu::LREG4, p_sfpu::LREG1, p_sfpu::LCONST_0, p_sfpu::LREG5, 0);
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_FLOATB, 0xc2f4);
        TTI_SFPSETSGN(0x001, p_sfpu::LREG5, p_sfpu::LREG5, 1);
        TTI_SFPSWAP(0, p_sfpu::LREG5, p_sfpu::LREG0, 1);
        TTI_SFPMUL(p_sfpu::LREG13, p_sfpu::LREG5, p_sfpu::LCONST_0, p_sfpu::LREG6, 0);
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_FLOATA, 0x15a5);
        TTI_SFP_STOCH_RND(
            sfpi::SFPSTOCHRND_RND_NEAREST,
            0,
            p_sfpu::LCONST_0,
            p_sfpu::LREG6,
            p_sfpu::LREG6,
            sfpi::SFPSTOCHRND_MOD1_FP32_TO_SMAG16);
        TTI_SFPCAST(p_sfpu::LREG6, p_sfpu::LREG1, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);
        TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LREG3, p_sfpu::LREG5, p_sfpu::LREG5, 0);
        TTI_SFPCAST(p_sfpu::LREG6, p_sfpu::LREG6, sfpi::SFPCAST_MOD1_INT32_TO_SM32);
        TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LREG2, p_sfpu::LREG5, p_sfpu::LREG5, 0);
        TTI_SFPIADD(176, p_sfpu::LREG6, p_sfpu::LREG1, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_FLOATA, 0x2049);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG5, p_sfpu::LREG6, p_sfpu::LREG0, 0);
        TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_FLOATA, 0x2955);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG5, p_sfpu::LREG6, p_sfpu::LREG0, 0);
        TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_FLOATA, 0x3155);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG5, p_sfpu::LREG6, p_sfpu::LREG0, 0);
        TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_FLOATB, 0x3f00);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG5, p_sfpu::LREG6, p_sfpu::LREG0, 0);
        TTI_SFPSETEXP(0, p_sfpu::LCONST_1, p_sfpu::LREG1, 0);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG5, p_sfpu::LCONST_1, p_sfpu::LREG0, 0);
        TTI_SFPMOV(0, p_sfpu::LREG1, p_sfpu::LREG6, 2);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG5, p_sfpu::LCONST_1, p_sfpu::LREG0, 0);
        TTI_SFPMULI(9984, p_sfpu::LREG6, 0);
        TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LCONST_0, p_sfpu::LREG5, 0);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG6, p_sfpu::LCONST_1, p_sfpu::LREG0, 0);
        TTI_SFPMUL(p_sfpu::LREG7, p_sfpu::LREG5, p_sfpu::LCONST_0, p_sfpu::LREG5, 0);
        TTI_SFPARECIP(0, p_sfpu::LREG0, p_sfpu::LREG6, 0);
    };

    constexpr std::uint32_t HEAD_LEN = 31;

    auto tail = [&load_limit](int d) {
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG6, p_sfpu::LREG12, p_sfpu::LREG1, 1);
        TTI_SFPMULI(9984, p_sfpu::LREG5, 0);
        TTI_SFPMUL(p_sfpu::LREG6, p_sfpu::LREG1, p_sfpu::LCONST_0, p_sfpu::LREG6, 0);
        if constexpr (ALPHA_NEG) {
            TTI_SFPGT(0, p_sfpu::LCONST_0, p_sfpu::LREG7, 1);
        } else {
            TTI_SFPGT(0, p_sfpu::LREG7, p_sfpu::LCONST_0, 1);
        }
        TTI_SFPMOV(0, p_sfpu::LREG7, p_sfpu::LREG1, 2);
        TTI_SFPMOV(0, p_sfpu::LREG5, p_sfpu::LREG1, 0);
        TTI_SFPENCC(0x003, 0, 0, 10);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG6, p_sfpu::LREG12, p_sfpu::LREG0, 1);
        TTI_SFPMUL(p_sfpu::LREG1, p_sfpu::LREG6, p_sfpu::LCONST_0, p_sfpu::LREG1, 0);
        if (d + 1 < ITERATIONS) {
            load_limit();
        }
        TTI_SFPMUL(p_sfpu::LREG1, p_sfpu::LREG0, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
        if (d + 1 < ITERATIONS) {
            TTI_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 2);
        }
        TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
    };

#ifdef DISABLE_SFPLOADMACRO
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        head();
        tail(d);
    }
#else
    load_replay_buf<Exec>(0, HEAD_LEN, head);
    tail(0);
#pragma GCC unroll 8
    for (int d = 1; d < ITERATIONS; d++) {
        TTI_REPLAY(0, HEAD_LEN, 0, 0);
        tail(d);
    }
#endif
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
        const bool alpha_neg = (alpha_bits & 0x80000000u) != 0;
        const bool limit_bf16_exact = (limit_bits & 0xFFFFu) == 0;
        if (alpha_neg) {
            if (limit_bf16_exact) {
                _calculate_clamped_silu_gate_fp32_tti<true, true, ITERATIONS>(limit_bits, alpha_bits);
            } else {
                _calculate_clamped_silu_gate_fp32_tti<true, false, ITERATIONS>(limit_bits, alpha_bits);
            }
        } else {
            if (limit_bf16_exact) {
                _calculate_clamped_silu_gate_fp32_tti<false, true, ITERATIONS>(limit_bits, alpha_bits);
            } else {
                _calculate_clamped_silu_gate_fp32_tti<false, false, ITERATIONS>(limit_bits, alpha_bits);
            }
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

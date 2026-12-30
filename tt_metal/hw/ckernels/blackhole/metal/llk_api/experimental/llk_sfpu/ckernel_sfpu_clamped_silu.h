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

// xc * sigmoid(alpha * xc) from t = e^-|alpha * xc|, which is in (0, 1]: xc / (1 + t) where alpha * xc >= 0 and
// xc * t / (1 + t) elsewhere. The numerator carries no scale factor, so it is finite for every finite xc.
template <bool ALPHA_NEG, typename C0, typename C1, typename C2>
sfpi_inline sfpi::vFloat _sfpu_clamped_silu_gate_bf16_(
    sfpi::vFloat xc, sfpi::vFloat neg_abs_alpha_over_ln2, C0 c0, C1 c1f, C2 c2f) {
    sfpi::vFloat xlog2 = sfpi::abs(xc) * neg_abs_alpha_over_ln2 + 127.0f;
    xlog2 = sfpi::max(xlog2, 0.0f);
    sfpi::vFloat t = _silu_exp2_(xlog2, c0, c1f, c2f);
    sfpi::vFloat d = t + 1.0f;
    sfpi::vFloat xc_t = xc * t;
    sfpi::vFloat y = sfpi::approx_recip(d);
    sfpi::vFloat nr = sfpi::vConstFloatPrgm0 - d * y;
    if constexpr (ALPHA_NEG) {
        v_if(xc > 0.0f) { xc = xc_t; }
        v_endif;
    } else {
        v_if(xc < 0.0f) { xc = xc_t; }
        v_endif;
    }
    return (xc * y) * nr;
}

// -|alpha * x| is clamped here. Its exponent field, round(-88 / ln2) + 127, is 0, so e^-|alpha * x| flushes to 0.
constexpr std::uint16_t CLAMPED_SILU_EXP_CLAMP_FP16B = 0xC2B0;  // -88.0

// The fp32 gate, with the algebra of _sfpu_clamped_silu_gate_bf16_ and the exp of _sfpu_exp_fp32_accurate_ on the
// EXP_FP32_SHORT coefficients (7.8e-8 relative error, about one fp32 ulp). Two Newton steps refine the reciprocal.
// Each multiply-add is followed by an instruction that does not read its result where one is available, and the limit
// and x of row d + 1 are loaded in the latency slots of row d.
// Reads vConstFloatPrgm0 = 2.0f (LREG12) and vConstFloatPrgm1 = 1/ln2 (LREG13): run sigmoid_init<false>() first.
template <bool ALPHA_NEG, bool LIMIT_BF16_EXACT, int ITERATIONS>
sfpi_inline void _calculate_clamped_silu_gate_fp32_tti_(std::uint32_t limit_bits, std::uint32_t alpha_bits) {
    _sfpu_load_imm32_(p_sfpu::LREG4, alpha_bits);
    _sfpu_load_imm32_(p_sfpu::LREG3, Converter::as_uint(EXP_FP32_NEG_LN2_HI));
    _sfpu_load_imm32_(p_sfpu::LREG2, Converter::as_uint(EXP_FP32_NEG_LN2_LO));

    // SFPSWAP overwrites the limit, so it is reloaded for every row. TT_: the limit may be a runtime value.
    auto load_limit = [limit_bits]() {
        if constexpr (LIMIT_BF16_EXACT) {
            TT_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_FLOATB, (limit_bits >> 16) & 0xFFFF);
        } else {
            _sfpu_load_imm32_(p_sfpu::LREG5, limit_bits);
        }
    };

    TTI_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
    load_limit();

    // Row entry: LREG1 = x, LREG5 = limit. Exit: LREG0 = P0, LREG1 = C2, LREG5 = f, LREG6 = j, LREG7 = xc.
    constexpr std::uint32_t HEAD_LEN = 16;
    static_assert(
        HEAD_LEN <= ckernel::math::replay_buf_offset, "the recorded head must stay inside the SFPU's replay slots");
    auto head = []() {
        // xc = min(x, limit)
        TTI_SFPSWAP(0, p_sfpu::LREG5, p_sfpu::LREG1, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
        TTI_SFPMOV(0, p_sfpu::LREG1, p_sfpu::LREG7, 2);
        // a = max(-|alpha * xc|, -88)
        TTI_SFPMUL(p_sfpu::LREG4, p_sfpu::LREG1, p_sfpu::LCONST_0, p_sfpu::LREG5, 0);
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_FLOATB, CLAMPED_SILU_EXP_CLAMP_FP16B);
        TTI_SFPSETSGN(1, p_sfpu::LREG5, p_sfpu::LREG5, 1);
        TTI_SFPSWAP(0, p_sfpu::LREG5, p_sfpu::LREG0, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
        // j = round(a / ln2), f = a - j * ln2
        TTI_SFPMUL(p_sfpu::LREG13, p_sfpu::LREG5, p_sfpu::LCONST_0, p_sfpu::LREG6, 0);
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_FLOATA, EXP_FP32_SHORT_P0_FP16A);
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
        // r = e^f, Horner form
        TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_FLOATA, EXP_FP32_SHORT_P1_FP16A);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG5, p_sfpu::LREG1, p_sfpu::LREG0, 0);
        TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_FLOATA, EXP_FP32_SHORT_C2_FP16A);
    };

    auto tail = [&load_limit](int d) {
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG5, p_sfpu::LREG1, p_sfpu::LREG0, 0);
        _sfpu_exp_fp32_load_imm32_<p_sfpu::LREG1, Converter::as_uint(EXP_FP32_SHORT_C3)>();
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG5, p_sfpu::LREG1, p_sfpu::LREG0, 0);
        TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_FLOATB, EXP_FP32_SHORT_C4_FP16B);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG5, p_sfpu::LREG1, p_sfpu::LREG0, 0);
        TTI_SFPIADD(127, p_sfpu::LREG6, p_sfpu::LREG6, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG5, p_sfpu::LCONST_1, p_sfpu::LREG0, 0);
        TTI_SFPSETEXP(0, p_sfpu::LCONST_1, p_sfpu::LREG6, 0);  // 2^j
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG5, p_sfpu::LCONST_1, p_sfpu::LREG0, 0);
        // t = r * 2^j, d = 1 + t, xc_t = xc * t, y = approx_recip(d)
        TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG6, p_sfpu::LCONST_0, p_sfpu::LREG5, 0);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG6, p_sfpu::LCONST_1, p_sfpu::LREG0, 0);
        TTI_SFPMUL(p_sfpu::LREG7, p_sfpu::LREG5, p_sfpu::LCONST_0, p_sfpu::LREG5, 0);
        TTI_SFPARECIP(0, p_sfpu::LREG0, p_sfpu::LREG6, sfpi::SFPARECIP_MOD1_RECIP);
        // y = y * (2 - d * y)
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG6, p_sfpu::LREG12, p_sfpu::LREG1, 1);
        TTI_SFPMUL(p_sfpu::LREG6, p_sfpu::LREG1, p_sfpu::LCONST_0, p_sfpu::LREG6, 0);
        // xc = xc_t where alpha * xc < 0
        if constexpr (ALPHA_NEG) {
            TTI_SFPGT(0, p_sfpu::LCONST_0, p_sfpu::LREG7, 1);
        } else {
            TTI_SFPGT(0, p_sfpu::LREG7, p_sfpu::LCONST_0, 1);
        }
        TTI_SFPMOV(0, p_sfpu::LREG5, p_sfpu::LREG7, 0);
        TTI_SFPENCC(sfpi::SFPENCC_IMM12_BOTH, 0, 0, sfpi::SFPENCC_MOD1_EI_RI);
        // result = (xc * y) * (2 - d * y)
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG6, p_sfpu::LREG12, p_sfpu::LREG0, 1);
        TTI_SFPMUL(p_sfpu::LREG7, p_sfpu::LREG6, p_sfpu::LCONST_0, p_sfpu::LREG1, 0);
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
                _calculate_clamped_silu_gate_fp32_tti_<true, true, ITERATIONS>(limit_bits, alpha_bits);
            } else {
                _calculate_clamped_silu_gate_fp32_tti_<true, false, ITERATIONS>(limit_bits, alpha_bits);
            }
        } else {
            if (limit_bf16_exact) {
                _calculate_clamped_silu_gate_fp32_tti_<false, true, ITERATIONS>(limit_bits, alpha_bits);
            } else {
                _calculate_clamped_silu_gate_fp32_tti_<false, false, ITERATIONS>(limit_bits, alpha_bits);
            }
        }
    }
}

// clamp(x, -limit, limit) for limit >= 0: only the lanes past the limit are written, with the limit and their own sign.
sfpi_inline sfpi::vFloat _sfpu_clamp_magnitude_(sfpi::vFloat x, sfpi::vFloat limit) {
    v_if(sfpi::abs(x) > limit) { x = sfpi::copysgn(limit, x); }
    v_endif;
    return x;
}

// Up activation: clamp(x, -limit, limit) + 1.0
template <bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_clamped_up(std::uint32_t limit_bits) {
    sfpi::vFloat limit_f = sfpi::as<sfpi::vFloat>(sfpi::vInt(limit_bits));
    auto store = [](sfpi::vFloat r) {
        if constexpr (!is_fp32_dest_acc_en) {
            r = sfpi::as<sfpi::vFloat>(sfpi::convert<sfpi::vFloat16b>(r, sfpi::RoundMode::Nearest));
        }
        sfpi::dst_reg[0].mode(ADDR_MOD_6) = r;
    };

    // Two rows at a time, so that each addition fills the other's latency slot.
#pragma GCC unroll 4
    for (int d = 0; d < ITERATIONS / 2; d++) {
        sfpi::vFloat r0 = _sfpu_clamp_magnitude_(sfpi::dst_reg[0], limit_f);
        sfpi::vFloat r1 = _sfpu_clamp_magnitude_(sfpi::dst_reg[1], limit_f);
        r0 = r0 + 1.0f;
        r1 = r1 + 1.0f;
        store(r0);
        store(r1);
    }
    if constexpr (ITERATIONS % 2 != 0) {
        store(_sfpu_clamp_magnitude_(sfpi::dst_reg[0], limit_f) + 1.0f);
    }
}

// Clamp-only activation: clamp(x, -limit, limit).
template <bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_clamped(std::uint32_t limit_bits) {
    sfpi::vFloat limit_f = sfpi::as<sfpi::vFloat>(sfpi::vInt(limit_bits));
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat result = _sfpu_clamp_magnitude_(sfpi::dst_reg[0], limit_f);
        if constexpr (!is_fp32_dest_acc_en) {
            result = sfpi::as<sfpi::vFloat>(sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest));
        }
        sfpi::dst_reg[0].mode(ADDR_MOD_6) = result;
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

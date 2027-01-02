// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
// SPDX-FileCopyrightText: © 2026 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <limits>
#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_polyval.h"
#include "ckernel_sfpu_sigmoid.h"
#include "sfpu/ckernel_sfpu_load_config.h"
#include "ckernel_sfpu_recip.h"
#include "ckernel_sfpu_expm1.h"
#include "ckernel_sfpu_trigonometry.h"
#include "cmath_common.h"

namespace ckernel::sfpu {

// tanh(x): t = 0.5*expm1(abs(2*x)); sgn(x) * t / (t + 1)
// calculate_tanh carries its own copy of this function; change both together.
sfpi_inline sfpi::vFloat _sfpu_tanh_fp32_accurate_(sfpi::vFloat x) {
    sfpi::vFloat a, r, s, f, w, y, scale, bias0;
    sfpi::vFloat j, t, rcp, x0, x1, y0;
    sfpi::vInt i, magic_seed, e, x_exp;
    sfpi::vMag m;

    // Calculate j = x * (2 * log2(e)), interleaved with a = abs(2*x), and i = round(abs(j)), clamped to [0, 255].

    j = x * sfpi::vConstFloatPrgm0;  // j = x * 2 * log2(e)
    a = x + x;
    // i = round(abs(j)), clamped to [0, 255].
    m = sfpi::convert<sfpi::vUInt8>(j, sfpi::RoundMode::Nearest);
    i = m;
    j = sfpi::convert<sfpi::vFloat>(m, sfpi::RoundMode::Nearest);

    a = sfpi::setsgn(a, 0);
    f = j * sfpi::vConstFloatPrgm1 + a;  // f = a - j * ln(2)

    // expm1(f)
    r = 1.974105835e-04f;
    r = r * f + 1.393318176e-3f;
    r = r * f + 8.331298828e-3f;
    r = r * f + 4.166680202e-2f;
    s = f * f;  // hide SFPMAD latency
    r = r * f + sfpi::vConstFloatPrgm2;
    w = 0.5f;
    r = __builtin_rvtt_sfpmad(r.get(), f.get(), w.get(), sfpi::SFPMAD_MOD1_OFFSET_NONE);

    e = i + 126;
    r = r * s + f;
    scale = sfpi::setexp(0.0f, e);
    bias0 = scale - w;

    // If a=±inf, converts to a finite value, otherwise if a=±NaN, converts to ±inf or ±NaN.
    // This gives y = <finite value> * 0.0 + 1.0 = 1.0 for non-NaN x, otherwise y = NaN.
    a = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(a) - 1);
    x0 = r * scale + bias0;
    y = a * 0.0f + 1.0f;
    x1 = x0 + 1.0f;

    // computes x0/x1 via reciprocal and residual correction
    magic_seed = 0xfef30000;
    rcp = sfpi::as<sfpi::vFloat>(magic_seed - sfpi::as<sfpi::vInt>(x1));
    t = x1 * rcp + 1.0f;

    // `i` is round(abs(2*x/log(2))). For i >= 61, |x| is about 21 or larger,
    // so x0/(x0 + 1) is far within 0.5 ulp of 1.0f. Keep the preinitialized
    // saturated result; below that, refine the negative reciprocal estimate.
    v_if(i < 61) {
        t = t * t + t;
        y = x;
        rcp = rcp * t + rcp;
        x_exp = sfpi::exexp(x, sfpi::ExponentMode::Biased);
        y0 = x0 * rcp;
        t = x1 * y0 + x0;

        // For tiny inputs, tanh(x) rounds to x in fp32. `x_exp` is biased, so
        // 115 is 127 - 12; keep y=x for |x| < 2^-12 and use the corrected
        // ratio otherwise.
        v_if(x_exp >= 115) { y = t * rcp + y0; }
        v_endif;
    }
    v_endif;

    return sfpi::copysgn(y, x);
}

// Sollya coefficients. tanh_init has programmable CRegs for the top three only, so these three
// cost an SFPLOADI pair per use unless the caller keeps them in an LReg.
// val * (0.999004364013671875 + val * (3.0897438526153564453125e-2 + val * (-0.4890659749507904052734375 + val *
// (0.281917631626129150390625 + val * (-6.6649019718170166015625e-2 + val *
// (5.876733921468257904052734375e-3))))));
constexpr float TANH_POLY_C1 = 0.999004364013671875f;
constexpr float TANH_POLY_C2 = 3.0897438526153564453125e-2f;
constexpr float TANH_POLY_C3 = -0.4890659749507904052734375f;

sfpi_inline sfpi::vFloat _sfpu_tanh_polynomial_(sfpi::vFloat x) {
    // For negative numbers, we compute tanh(-x) = -tanh(x)
    sfpi::vFloat val = sfpi::abs(x);  // set positive

    sfpi::vFloat result = PolynomialEvaluator::eval(
        val,
        0.0f,
        TANH_POLY_C1,
        TANH_POLY_C2,
        TANH_POLY_C3,
        sfpi::vConstFloatPrgm2,
        sfpi::vConstFloatPrgm1,
        sfpi::vConstFloatPrgm0);

    // For larger x, the polynomial approximation may exceed 1.0.
    // Since tanh(x) is bounded by [-1, 1], we clamp output to 1.0.
    result = sfpi::min(result, 1.0f);

    result = sfpi::copysgn(result, x);  // restore sign (i.e. tanh(-x) = -tanh(x))

    return result;
}

// Two datums through the polynomial in lockstep, so each fills the other's SFPMAD stall slots.
// Only WH stalls; BH comes out even either way, so both arches run this shape. Only c1 can be
// hoisted on top of it: six vectors are already live for the data, and an eighth spills.
sfpi_inline void _sfpu_tanh_polynomial_x2_(
    sfpi::vFloat& y0, sfpi::vFloat& y1, sfpi::vFloat x0, sfpi::vFloat x1, sfpi::vFloat c1) {
    sfpi::vFloat a0 = sfpi::abs(x0);
    sfpi::vFloat a1 = sfpi::abs(x1);

    sfpi::vFloat r0 = sfpi::vConstFloatPrgm0;
    sfpi::vFloat r1 = sfpi::vConstFloatPrgm0;
    r0 = r0 * a0 + sfpi::vConstFloatPrgm1;
    r1 = r1 * a1 + sfpi::vConstFloatPrgm1;
    r0 = r0 * a0 + sfpi::vConstFloatPrgm2;
    r1 = r1 * a1 + sfpi::vConstFloatPrgm2;
    // One local each, else sfpi emits the SFPLOADI pair per MAD. Both die after their second use.
    // See tenstorrent/tt-metal#67158.
    sfpi::vFloat c3 = TANH_POLY_C3;
    r0 = r0 * a0 + c3;
    r1 = r1 * a1 + c3;
    sfpi::vFloat c2 = TANH_POLY_C2;
    r0 = r0 * a0 + c2;
    r1 = r1 * a1 + c2;
    r0 = r0 * a0 + c1;
    r1 = r1 * a1 + c1;
    r0 = r0 * a0;
    r1 = r1 * a1;

    y0 = sfpi::copysgn(sfpi::min(r0, 1.0f), x0);
    y1 = sfpi::copysgn(sfpi::min(r1, 1.0f), x1);
}

#ifndef DISABLE_SFPLOADMACRO
template <int P, int N>
sfpi_inline void _tanh_bf16_lm_pairs_() {
    if constexpr (P < N) {
        TTI_SFPLOADMACRO((0 << 2) | 0, InstrModLoadStore::DEFAULT, ADDR_MOD_3, 4 * P);
        TTI_SFPLOADMACRO((0 << 2) | 1, InstrModLoadStore::DEFAULT, ADDR_MOD_3, 4 * P + 2);
        if constexpr (P == 0) {
            TTI_REPLAY(0, 14, 1, 1);
            TTI_SFPMAD(p_sfpu::LREG12, p_sfpu::LREG0, p_sfpu::LREG13, p_sfpu::LREG4, 0);
            TTI_SFPMAD(p_sfpu::LREG12, p_sfpu::LREG1, p_sfpu::LREG13, p_sfpu::LREG5, 0);
            TTI_SFPMAD(p_sfpu::LREG4, p_sfpu::LREG0, p_sfpu::LREG14, p_sfpu::LREG4, 0);
            TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LREG1, p_sfpu::LREG14, p_sfpu::LREG5, 0);
            TTI_SFPMAD(p_sfpu::LREG4, p_sfpu::LREG0, p_sfpu::LREG2, p_sfpu::LREG4, 0);
            TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LREG1, p_sfpu::LREG2, p_sfpu::LREG5, 0);
            TTI_SFPMAD(p_sfpu::LREG4, p_sfpu::LREG0, p_sfpu::LREG7, p_sfpu::LREG4, 0);
            TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LREG1, p_sfpu::LREG7, p_sfpu::LREG5, 0);
            TTI_SFPMAD(p_sfpu::LREG4, p_sfpu::LREG0, p_sfpu::LREG6, p_sfpu::LREG4, 0);
            TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LREG1, p_sfpu::LREG6, p_sfpu::LREG5, 0);
            TTI_SFPMUL(p_sfpu::LREG4, p_sfpu::LREG0, p_sfpu::LCONST_0, p_sfpu::LREG4, 0);
            TTI_SFPMUL(p_sfpu::LREG5, p_sfpu::LREG1, p_sfpu::LCONST_0, p_sfpu::LREG5, 0);
            TTI_SFPSWAP(0, p_sfpu::LCONST_1, p_sfpu::LREG4, 1);
            TTI_SFPSWAP(0, p_sfpu::LCONST_1, p_sfpu::LREG5, 1);
        } else {
            TTI_REPLAY(0, 14, 0, 0);
        }
        TTI_SFPLOADMACRO((1 << 2) | 0, InstrModLoadStore::DEFAULT, ADDR_MOD_3, 4 * P);
        TTI_SFPLOADMACRO((2 << 2) | 1, InstrModLoadStore::DEFAULT, ADDR_MOD_3, 4 * P + 2);
        _tanh_bf16_lm_pairs_<P + 1, N>();
    }
}
#endif

sfpi_inline void _tanh_fp32_row_head_() {
    TTI_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::DEFAULT, ADDR_MOD_3, 0);
    TTI_SFPMUL(p_sfpu::LREG3, p_sfpu::LREG12, p_sfpu::LCONST_0, p_sfpu::LREG4, 0);
    TTI_SFPADD(p_sfpu::LCONST_1, p_sfpu::LREG3, p_sfpu::LREG3, p_sfpu::LREG1, 0);
    TTI_SFP_STOCH_RND(0, 0, p_sfpu::LCONST_0, p_sfpu::LREG4, p_sfpu::LREG4, sfpi::SFPSTOCHRND_MOD1_FP32_TO_UINT8);
    TTI_SFPCAST(p_sfpu::LREG4, p_sfpu::LREG2, 0);
    TTI_SFPSETSGN(0, p_sfpu::LREG1, p_sfpu::LREG1, 1);
    TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG13, p_sfpu::LREG1, p_sfpu::LREG2, 0);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_FLOATB, 0x394F);
    TTI_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_FLOATA, 0x15B5);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG2, p_sfpu::LREG5, p_sfpu::LREG0, 0);
    TTI_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_FLOATA, 0x2044);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG2, p_sfpu::LREG5, p_sfpu::LREG0, 0);
    TTI_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_USHORT, 0xAACF);
    TTI_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_UPPER, 0x3D2A);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG2, p_sfpu::LREG5, p_sfpu::LREG0, 0);
    TTI_SFPMUL(p_sfpu::LREG2, p_sfpu::LREG2, p_sfpu::LCONST_0, p_sfpu::LREG7, 0);
}

sfpi_inline void _tanh_fp32_row_tail_() {
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG2, p_sfpu::LREG14, p_sfpu::LREG0, 0);
    TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_FLOATB, 0x3F00);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG2, p_sfpu::LREG6, p_sfpu::LREG0, 0);
    TTI_SFPIADD(0x07E, p_sfpu::LREG4, p_sfpu::LREG5, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG7, p_sfpu::LREG2, p_sfpu::LREG0, 0);
    TTI_SFPSETEXP(0, p_sfpu::LCONST_0, p_sfpu::LREG5, 0);
    TTI_SFPMAD(p_sfpu::LREG6, p_sfpu::LCONST_neg1, p_sfpu::LREG5, p_sfpu::LREG6, 0);
    TTI_SFPIADD(0xFFF, p_sfpu::LREG1, p_sfpu::LREG1, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG5, p_sfpu::LREG6, p_sfpu::LREG0, 0);
    TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LCONST_0, p_sfpu::LCONST_1, p_sfpu::LREG1, 0);
    TTI_SFPADD(p_sfpu::LCONST_1, p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG6, 0);
    TTI_SFPLOADI(p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_FLOATB, 0xFEF3);
    TTI_SFPMOV(0, p_sfpu::LREG6, p_sfpu::LREG5, 2);
    TTI_SFPIADD(
        0x000, p_sfpu::LREG2, p_sfpu::LREG5, sfpi::SFPIADD_MOD1_ARG_2SCOMP_LREG_DST | sfpi::SFPIADD_MOD1_CC_NONE);
    TTI_SFPMAD(p_sfpu::LREG6, p_sfpu::LREG5, p_sfpu::LCONST_1, p_sfpu::LREG2, 0);
    TTI_SFPIADD(0xFC3, p_sfpu::LREG4, p_sfpu::LREG4, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_LT0);
    TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG2, p_sfpu::LREG2, p_sfpu::LREG2, 0);
    TTI_SFPMOV(0, p_sfpu::LREG3, p_sfpu::LREG1, 0);
    TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LREG2, p_sfpu::LREG5, p_sfpu::LREG5, 0);
    TTI_SFPEXEXP(0, p_sfpu::LREG3, p_sfpu::LREG7, 1);
    TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG5, p_sfpu::LCONST_0, p_sfpu::LREG4, 0);
    TTI_SFPNOP;
    TTI_SFPMAD(p_sfpu::LREG6, p_sfpu::LREG4, p_sfpu::LREG0, p_sfpu::LREG2, 0);
    TTI_SFPIADD(0xF8D, p_sfpu::LREG7, p_sfpu::LREG7, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_GTE0);
    TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG5, p_sfpu::LREG4, p_sfpu::LREG1, 0);
    TTI_SFPENCC(3, 0, 0, 10);
    TTI_SFPSETSGN(0, p_sfpu::LREG1, p_sfpu::LREG3, 0);
    TTI_SFPSTORE(p_sfpu::LREG3, InstrModLoadStore::DEFAULT, ADDR_MOD_3, 0);
    TTI_INCRWC(0, 2, 0, 0);
}

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS>
inline void calculate_tanh() {
    if constexpr (APPROXIMATION_MODE) {
        // Slopes in LReg0/1/2 packed hi/lo, intercepts in LReg4/5/6 -- where WH and BH keep a
        // 6-entry SFPLUTFP32 table. gelu_appx uses the same six registers the same way.
        sfpi::vLut16ss s01 = l_reg[sfpi::LRegs::LReg0];
        sfpi::vLut16ss s23 = l_reg[sfpi::LRegs::LReg1];
        sfpi::vLut16ss s45 = l_reg[sfpi::LRegs::LReg2];
        sfpi::vLut16ii i01 = l_reg[sfpi::LRegs::LReg4];
        sfpi::vLut16ii i23 = l_reg[sfpi::LRegs::LReg5];
        sfpi::vLut16ii i45 = l_reg[sfpi::LRegs::LReg6];

#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            sfpi::vFloat val = sfpi::dst_reg[0];
            val = sfpi::lut(val, s01, i01, s23, i23, s45, i45, sfpi::LutSign::Retain);
            sfpi::dst_reg[0] = val;

            sfpi::dst_reg++;
        }

        l_reg[sfpi::LRegs::LReg0] = s01;
        l_reg[sfpi::LRegs::LReg1] = s23;
        l_reg[sfpi::LRegs::LReg2] = s45;
        l_reg[sfpi::LRegs::LReg4] = i01;
        l_reg[sfpi::LRegs::LReg5] = i23;
        l_reg[sfpi::LRegs::LReg6] = i45;
    } else if constexpr (is_fp32_dest_acc_en) {  // APPROXIMATION_MODE is false
        TTI_REPLAY(0, 16, 1, 1);
        _tanh_fp32_row_head_();
        _tanh_fp32_row_tail_();
#pragma GCC unroll 2
        for (int d = 1; d < ITERATIONS; d++) {
            TTI_REPLAY(0, 16, 0, 0);
            _tanh_fp32_row_tail_();
        }
    } else {
#ifdef DISABLE_SFPLOADMACRO
        sfpi::vFloat c1 = TANH_POLY_C1;  // inline it and every datum pays an SFPLOADI pair

        // Walk dst_reg rather than index by d: a uniform body is what the replay buffer records
        // once, and a runtime index makes sfpi build each SFPLOAD/SFPSTORE in scalar registers.
#pragma GCC unroll 4
        for (int d = 0; d < ITERATIONS / 2; d++) {
            sfpi::vFloat r0, r1;
            _sfpu_tanh_polynomial_x2_(r0, r1, sfpi::dst_reg[0], sfpi::dst_reg[1], c1);
            // Round into a vFloat; storing the vFloat16b expression pins SFPSTORE to FP16B.
            r0 = sfpi::convert<sfpi::vFloat16b>(r0, sfpi::RoundMode::Nearest);
            r1 = sfpi::convert<sfpi::vFloat16b>(r1, sfpi::RoundMode::Nearest);

            sfpi::dst_reg[0] = r0;
            sfpi::dst_reg[1] = r1;
            sfpi::dst_reg += 2;
        }

#else
        constexpr std::uint32_t c3 = __builtin_bit_cast(std::uint32_t, TANH_POLY_C3);
        constexpr std::uint32_t c2 = __builtin_bit_cast(std::uint32_t, TANH_POLY_C2);
        constexpr std::uint32_t c1 = __builtin_bit_cast(std::uint32_t, TANH_POLY_C1);
        TTI_SFPLOADI(p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_USHORT, c3 & 0xFFFF);
        TTI_SFPLOADI(p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_UPPER, c3 >> 16);
        TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_USHORT, c2 & 0xFFFF);
        TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_UPPER, c2 >> 16);
        TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_USHORT, c1 & 0xFFFF);
        TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_UPPER, c1 >> 16);
        static_assert(ITERATIONS % 2 == 0, "tanh: ITERATIONS must be even");
        _tanh_bf16_lm_pairs_<0, ITERATIONS / 2>();
        TTI_SFPNOP;
        TTI_SFPNOP;
        TTI_SFPNOP;
#endif

        if constexpr (ITERATIONS % 2 != 0) {
            sfpi::vFloat result = _sfpu_tanh_polynomial_(sfpi::dst_reg[0]);
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);

            sfpi::dst_reg[0] = result;
            sfpi::dst_reg++;
        }
    }
}

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, bool full_init = true>
inline void tanh_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    if constexpr (APPROXIMATION_MODE) {
        // 6-entry SFPLUTFP32 FP16 table, TABLE1 breakpoints |x| = 0.5, 1.0, 1.5, 2.0, 3.0.
        // SGN_RETAIN, so the result is sign(x) * (A*|x| + B) and the kernel stays odd.
        // Reached only by callers passing fast_and_approx; gelu, softcap and situ_glu call
        // tanh_init with APPROXIMATION_MODE=false and never load these registers.
        //
        // Fitted to minimise max bfloat16 ULP error, not max absolute error. To retune, keep:
        //  - segment 0's intercept at 0, else SGN_RETAIN puts a jump across the origin;
        //  - the last segment at exactly (0, 1.0), so *finite* inputs saturate to 1.0. It says
        //    nothing about the infinities: the hardware evaluates A*|x| + B, so 0 * inf + 1 is
        //    NaN rather than 1.0. That predates this table; test_tanh_specials records it;
        //  - every segment <= 1.0 over its own range -- unlike the polynomial path below, this
        //    one has no min(result, 1.0f) to fall back on;
        //  - no step down where two segments meet. A bfloat16 sweep tolerates a step under the
        //    ~2e-3 ulp there, but this kernel has no convert<vFloat16b> and also serves the
        //    fp32-dest path, where a 1.2e-4 dip is ~2048 fp32 ulp of non-monotonicity. So the
        //    intercept of segment 1 and the slope of segment 3 are held one fp16 ulp below
        //    their minimax values, which lands the joins at |x| = 0.5, 1.0 and 2.0 exactly and
        //    leaves a single upward step of +1.2e-4 at |x| = 1.5. It is free: the bfloat16
        //    sweep is identical either way -- 10.00 max ULP, 0.018352 max absolute error, same
        //    percentiles -- while fp32 max absolute error improves 0.018962 -> 0.018840.
        //
        // test_tanh_lut_consistency.py checks all four against the header, and holds the two
        // arch copies of this table together.
        sfpi::l_reg[sfpi::LRegs::LReg0] = sfpi::vLut16ss(0.96191406f, 0.57617188f);
        sfpi::l_reg[sfpi::LRegs::LReg4] = sfpi::vLut16ii(0.0f, 0.192871094f);

        sfpi::l_reg[sfpi::LRegs::LReg1] = sfpi::vLut16ss(0.28710938f, 0.0964355469f);
        sfpi::l_reg[sfpi::LRegs::LReg5] = sfpi::vLut16ii(0.48193359f, 0.76806641f);

        // 0.0390625 == 1.25 * 2^-5, fp16-exact, and chosen so A*3 + B is exactly 1.0: the
        // minimax slope 0.039123535 crosses 1.0 at |x| = 2.99532 and peaks at 1.000183.
        sfpi::l_reg[sfpi::LRegs::LReg2] = sfpi::vLut16ss(0.0390625f, 0.0f);
        sfpi::l_reg[sfpi::LRegs::LReg6] = sfpi::vLut16ii(0.8828125f, 1.0f);
    } else {
        if constexpr (is_fp32_dest_acc_en) {
            sfpi::vConstFloatPrgm0 = 2.0f * 1.442695f;      // 2 * log2(e) == 2 / ln(2)
            sfpi::vConstFloatPrgm1 = -0.6931471805599453f;  // ln(2)
            sfpi::vConstFloatPrgm2 = 1.666667163e-1f;       // c1
        } else {
            // Polynomial approximation
            // Store some polynomial coefficients in programmable registers
            sfpi::vConstFloatPrgm0 = 5.876733921468257904052734375e-3;
            sfpi::vConstFloatPrgm1 = -6.6649019718170166015625e-2;
            sfpi::vConstFloatPrgm2 = 0.281917631626129150390625;
#ifndef DISABLE_SFPLOADMACRO
            if constexpr (full_init) {
                TTI_SFPABS(0, 0, 12, 1);
                TTI_SFPSETSGN(0, p_sfpu::LREG4, 13, 0);
                TTI_SFPSETSGN(0, p_sfpu::LREG5, 14, 0);
                TTI_SFP_STOCH_RND(0, 0, p_sfpu::LCONST_0, 0, 15, sfpi::SFPSTOCHRND_MOD1_FP32_TO_FP16B);
                TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, 0x00 | (0 << 3) | 4);
                TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, 0);
                TTI_SFPCONFIG(0, 4 + 0, 0);
                TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, 0x80 | (0 << 3) | 5);
                TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, ((0x40 | (2 << 3) | 3) << 8) | (0x40 | (1 << 3) | 7));
                TTI_SFPCONFIG(0, 4 + 1, 0);
                TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, 0x80 | (0 << 3) | 6);
                TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, ((0x40 | (2 << 3) | 3) << 8) | (0x40 | (1 << 3) | 7));
                TTI_SFPCONFIG(0, 4 + 2, 0);
                TTI_SFPCONFIG(0, 8, 1);
            }
#endif
        }
    }
}

}  // namespace ckernel::sfpu

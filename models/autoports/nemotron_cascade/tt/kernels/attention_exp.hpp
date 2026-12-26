// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-FileCopyrightText: © 2026 Jason Davies <jason@jasondavies.com>
// SPDX-License-Identifier: Apache-2.0
#pragma once

/*
 * The _sfpu_exp_fp32_accurate_ code is derived from code by Norbert Juffa.
 *
 * Copyright (c) 2015-2021, Norbert Juffa
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *
 * 1. Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 * "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 * LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
 * A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
 * HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
 * SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
 * LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
 * DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
 * THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#ifdef TRISC_PACK
namespace ckernel::sfpu {
// Blackhole's accurate FP32 exp from ckernel_sfpu_exp.h, specialized
// for four adjacent tiles on the PACK thread. Standard, non-tilizing
// packs leave all 32 replay slots available here. The four QK tiles
// occupy exactly one contiguous half of FP32 DEST.
//
// All centered scores are nonpositive. For i = round(score/ln(2))
// strictly negative, adding i to the polynomial exponent must give
// less than 255. For i = 0 the polynomial is bounded on [-ln(2)/2,0].
// Drop the positive-overflow arm only. Retain the exact Horner
// sequence, exponent arithmetic and underflow guard.
inline void pack_exp_four() {
    _sfpu_exp_fp32_load_imm32_<p_sfpu::LREG4, Converter::as_uint(EXP_FP32_P1)>();
    _sfpu_exp_fp32_load_imm32_<p_sfpu::LREG5, Converter::as_uint(EXP_FP32_C2)>();
    _sfpu_exp_fp32_load_imm32_<p_sfpu::LREG6, Converter::as_uint(EXP_FP32_C3)>();
    _sfpu_exp_fp32_load_imm32_<p_sfpu::LREG7, Converter::as_uint(EXP_FP32_C4)>();

    constexpr std::uint32_t body = 22;  // 14 range reduction and polynomial + 8 exponent and store
    auto vector = [] {
        // LREG1 = a; LREG3 = j = a / ln2; LREG0 = r0
        TTI_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
        TTI_SFPMUL(p_sfpu::LREG1, p_sfpu::LREG12, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_FLOATA, EXP_FP32_R0_FP16A);
        // LREG3 = sm = round(j) as a sign-magnitude int16; LREG2 = j = float(sm)
        TTI_SFP_STOCH_RND(
            sfpi::SFPSTOCHRND_RND_NEAREST,
            0,
            p_sfpu::LCONST_0,
            p_sfpu::LREG3,
            p_sfpu::LREG3,
            sfpi::SFPSTOCHRND_MOD1_FP32_TO_SMAG16);
        TTI_SFPCAST(p_sfpu::LREG3, p_sfpu::LREG2, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);
        // LREG1 = f = a - j ln2, two parts
        TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG13, p_sfpu::LREG1, p_sfpu::LREG1, 0);
        TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG14, p_sfpu::LREG1, p_sfpu::LREG1, 0);
        // LREG0 = r = (((r0 f + c1) f + c2) f + c3) f + c4;
        // LREG3 = i = two's complement of sm, in the chain's shadow
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG4, p_sfpu::LREG0, 0);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG5, p_sfpu::LREG0, 0);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG6, p_sfpu::LREG0, 0);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG7, p_sfpu::LREG0, 0);
        // INT32_TO_SM32 is its own inverse on sign-magnitude values, so on sm it gives the two's complement the
        // sfpi form builds with abs and copysgn. Exact because FP32_TO_SMAG16 never produces SM -0, the one input
        // where the two would differ.
        TTI_SFPCAST(p_sfpu::LREG3, p_sfpu::LREG3, sfpi::SFPCAST_MOD1_INT32_TO_SM32);
        // LREG0 = y = r f + 1; LREG1 = r = y f + 1
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG0, 0);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG1, 0);
        TTI_SFPEXEXP(0, p_sfpu::LREG1, p_sfpu::LREG2, sfpi::SFPEXEXP_MOD1_NODEBIAS);
        TTI_SFPIADD(0, p_sfpu::LREG3, p_sfpu::LREG2, sfpi::SFPIADD_MOD1_ARG_LREG_DST | sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPMOV(0, p_sfpu::LREG2, p_sfpu::LREG0, 0);
        TTI_SFPSETEXP(0, p_sfpu::LREG1, p_sfpu::LREG0, 0);
        TTI_SFPIADD(
            0xFFF /* -1 */, p_sfpu::LREG2, p_sfpu::LREG2, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_LT0);
        TTI_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
        TTI_SFPENCC(sfpi::SFPENCC_IMM12_BOTH, 0, 0, sfpi::SFPENCC_MOD1_EI_RI);
        TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
    };

    load_replay_buf<Exec>(0, body, vector);
    for (uint32_t i = 1; i < 128; ++i) {
        TTI_REPLAY(0, body, 0, 0);
    }
}
}  // namespace ckernel::sfpu
#endif

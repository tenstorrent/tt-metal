// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#ifdef TRISC_PACK
namespace ckernel::sfpu {
// For finite x in [-87,0], adding 1.5*2^23 in a single FMA
// rounds x/ln(2) to an integer j. The low nine mantissa bits
// contain j mod 512. Shift them left by 23 and add to the
// bit pattern of the reduced exponential. The resulting biased
// exponent is in [1,127]. Discard x < -87 before the final store,
// including any lanes outside the integer conversion range.
inline void pack_exp_four() {
    constexpr bool degree5 = CASCADE_EXP_DEGREE == 5;
    static_assert(CASCADE_EXP_DEGREE == 4 || degree5);
    constexpr uint32_t ops = degree5 ? 18 : 16;
    // Minimax coefficients over [-0.34661,0.34661] for relative error.
    // The constant and linear terms are both fixed to 1.
    _sfpu_exp_fp32_load_imm32_<p_sfpu::LREG4, degree5 ? 0x3d2b9504u : 0x3d2912c6u>();
    _sfpu_exp_fp32_load_imm32_<p_sfpu::LREG5, degree5 ? 0x3e2aabd7u : 0x3e2b8e61u>();
    _sfpu_exp_fp32_load_imm32_<p_sfpu::LREG6, degree5 ? 0x3efffefeu : 0x3f00035bu>();
    _sfpu_exp_fp32_load_imm32_<p_sfpu::LREG7, 0x4b400000u>();
    auto vector = [] {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG12, p_sfpu::LREG7, p_sfpu::LREG1, 0);
        TTI_SFPMAD(p_sfpu::LREG7, p_sfpu::LCONST_neg1, p_sfpu::LREG1, p_sfpu::LREG2, 0);
        TTI_SFPSHFT(23, 0, p_sfpu::LREG1, 1);
        TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG13, p_sfpu::LREG0, p_sfpu::LREG3, 0);
        TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG14, p_sfpu::LREG3, p_sfpu::LREG3, 0);
        if constexpr (degree5) {
            TTI_SFPLOADI(p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_FLOATA, 0x2042);
            TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG3, p_sfpu::LREG4, p_sfpu::LREG2, 0);
            TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG3, p_sfpu::LREG5, p_sfpu::LREG2, 0);
        } else {
            TTI_SFPMAD(p_sfpu::LREG4, p_sfpu::LREG3, p_sfpu::LREG5, p_sfpu::LREG2, 0);
        }
        TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG3, p_sfpu::LREG6, p_sfpu::LREG2, 0);
        TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG3, p_sfpu::LCONST_1, p_sfpu::LREG2, 0);
        TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG3, p_sfpu::LCONST_1, p_sfpu::LREG2, 0);
        // The integer adder needs the rounded result of the final
        // multiply-add. Issue the lower-bound test's bias in between.
        TTI_SFPADDI(0x42ae, p_sfpu::LREG0, 0);
        TTI_SFPIADD(0, p_sfpu::LREG1, p_sfpu::LREG2, sfpi::SFPIADD_MOD1_ARG_LREG_DST | sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPSETCC(0, p_sfpu::LREG0, 0, sfpi::SFPSETCC_MOD1_LREG_LT0);
        TTI_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG2, 0);
        TTI_SFPENCC(sfpi::SFPENCC_IMM12_BOTH, 0, 0, sfpi::SFPENCC_MOD1_EI_RI);
        TTI_SFPSTORE(p_sfpu::LREG2, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
    };
    load_replay_buf<Exec>(0, ops, vector);
    for (uint32_t i = 1; i < 128; ++i) {
        TTI_REPLAY(0, ops, 0, 0);
    }
}
}  // namespace ckernel::sfpu
#endif

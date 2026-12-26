// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Pieces of the attention on 8-row tiles (a row per head) in fp32 DEST, where an 8 x 32 tile fills rows 0-7 of the two upper faces.
//
// Products in halves: an MVMUL that adds to the 8 DEST rows of the one before waits about 6 cycles (tests/probe/mm.py: 8 rows
// cost as much as 16). LLK's order for 8-row tiles meets the same rows every second instruction. Here the products with
// dims 16-31 go to rows 8-15 of the faces instead, so only every fourth meets the same rows; the two halves are added later
// (exp_halves, fold). Same instructions otherwise: only ADDR_MOD_4 and the place in the replay buffer differ from LLK's.
#pragma once
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_macros.h"
namespace attn {
constexpr uint32_t MM_SLOT = 28;  // replay slots 28-31: the exp has 0-27
inline void mm_math_init(const bool transpose) {
    static_assert(MATH_FIDELITY != ckernel::MathFidelity::LoFi);
    addr_mod_t{
        .srca = {.incr = static_cast<uint8_t>(transpose ? 32 : 16)}, .srcb = {.incr = 0}, .dest = {.incr = 16}}.set(ADDR_MOD_2);
    addr_mod_t{
        .srca = {.incr = 16, .clr = 0, .cr = static_cast<uint8_t>(transpose)}, .srcb = {.incr = 16}, .dest = {.incr = 8, .clr = 0, .cr = 1}}
        .set(ADDR_MOD_4);
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 1}, .srcb = {.incr = 0, .clr = 1, .cr = 1}, .dest = {.incr = 0, .clr = 1, .cr = 1},
        .fidelity = {.incr = 1, .clr = 0}}.set(ADDR_MOD_5);
    load_replay_buf(MM_SLOT, 4, [] {
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_2, 0);  // left columns, dims 0-15 -> rows 0-7
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_4, 0);  // right columns
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_2, 0);  // dims 16-31 -> rows 8-15
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_5, 0);
    });
    ckernel_template t(1, to_underlying(MATH_FIDELITY), TT_OP_REPLAY(MM_SLOT, 4, 0, 0));
    t.set_end_op(TT_OP_SETRWC(p_setrwc::CLR_A, 0, 0, 0, 0, p_setrwc::SET_ABD_F));
    t.program();
    math::reset_counters(p_setrwc::SET_ABD_F);
    math::_configure_default_zero_flag_state_();
}
// 2^f = 1 + C1 f + C2 f^2 + C3 f^3 + C4 f^4 on [-1/2, 1/2], relative error 2.8e-6
constexpr uint32_t EXP_C1 = 0x3f317096, EXP_C2 = 0x3e7601bc, EXP_C3 = 0x3d64fe23, EXP_C4 = 0x3c1d0166;
constexpr uint32_t EXP_M = 0x4b40007f;  // 1.5 * 2^23 + 127
// exp(a + b), |a + b| < 87, rounded to bf16, a in rows 0-7 and b in rows 8-15; the result replaces a. t = (a + b) / ln2 + M has the
// rounded exponent i + 127 in its low bits: shifted into the exponent field they are 2^i, and t - M = i leaves f = (a + b) / ln2 - i.
// Two vectors interleaved, 14 instructions each and no stalls. All constant registers are in use, LCONST_neg1 too: exp_done() after it.
inline void exp_math_init() {
    sfpu::_init_sfpu_config_reg();
    sfpu::_sfpu_load_config32_(p_sfpu::LREG11, EXP_C4 >> 16, EXP_C4 & 0xFFFF);
    sfpu::_sfpu_load_config32_(p_sfpu::LREG12, 0x3fb8, 0xaa3b);  // 1 / ln2
    sfpu::_sfpu_load_config32_(p_sfpu::LREG13, EXP_M >> 16, EXP_M & 0xFFFF);
    sfpu::_sfpu_load_config32_(p_sfpu::LREG14, EXP_C3 >> 16, EXP_C3 & 0xFFFF);
    TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_UPPER, EXP_C2 >> 16);
    TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_LOWER, EXP_C2 & 0xFFFF);
    TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_UPPER, EXP_C1 >> 16);
    TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_LOWER, EXP_C1 & 0xFFFF);
    load_replay_buf<NoExec>(0, 28, [] {
        constexpr uint32_t A = p_sfpu::LREG0, AI = p_sfpu::LREG1, AY = p_sfpu::LREG2;
        constexpr uint32_t B = p_sfpu::LREG3, BI = p_sfpu::LREG4, BY = p_sfpu::LREG5;
        constexpr uint32_t NEGATE_VC = 2;  // SFPMAD: a * b - c
        TTI_SFPLOAD(A, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
        TTI_SFPLOAD(B, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 2);
        TTI_SFPLOAD(AI, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 8);
        TTI_SFPLOAD(BI, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 10);
        TTI_SFPADD(p_sfpu::LCONST_1, A, AI, A, 0);
        TTI_SFPADD(p_sfpu::LCONST_1, B, BI, B, 0);
        TTI_SFPMAD(A, p_sfpu::LREG12, p_sfpu::LREG13, AI, 0);  // t
        TTI_SFPMAD(B, p_sfpu::LREG12, p_sfpu::LREG13, BI, 0);
        TTI_SFPMAD(AI, p_sfpu::LCONST_1, p_sfpu::LREG13, AY, NEGATE_VC);  // i
        TTI_SFPMAD(BI, p_sfpu::LCONST_1, p_sfpu::LREG13, BY, NEGATE_VC);
        TTI_SFPSHFT(23, 0, AI, 1);  // 2^i
        TTI_SFPSHFT(23, 0, BI, 1);
        TTI_SFPMAD(A, p_sfpu::LREG12, AY, A, NEGATE_VC);  // f
        TTI_SFPMAD(B, p_sfpu::LREG12, BY, B, NEGATE_VC);
        TTI_SFPMAD(A, p_sfpu::LREG11, p_sfpu::LREG14, AY, 0);
        TTI_SFPMAD(B, p_sfpu::LREG11, p_sfpu::LREG14, BY, 0);
        TTI_SFPMAD(AY, A, p_sfpu::LREG6, AY, 0);
        TTI_SFPMAD(BY, B, p_sfpu::LREG6, BY, 0);
        TTI_SFPMAD(AY, A, p_sfpu::LREG7, AY, 0);
        TTI_SFPMAD(BY, B, p_sfpu::LREG7, BY, 0);
        TTI_SFPMAD(AY, A, p_sfpu::LCONST_1, AY, 0);
        TTI_SFPMAD(BY, B, p_sfpu::LCONST_1, BY, 0);
        TTI_SFPMAD(AY, AI, p_sfpu::LCONST_0, AY, 0);
        TTI_SFPMAD(BY, BI, p_sfpu::LCONST_0, BY, 0);
        TTI_SFP_STOCH_RND(sfpi::SFPSTOCHRND_RND_EVEN, 0, p_sfpu::LCONST_0, AY, AY, sfpi::SFPSTOCHRND_MOD1_FP32_TO_FP16B);
        TTI_SFP_STOCH_RND(sfpi::SFPSTOCHRND_RND_EVEN, 0, p_sfpu::LCONST_0, BY, BY, sfpi::SFPSTOCHRND_MOD1_FP32_TO_FP16B);
        TTI_SFPSTORE(AY, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
        TTI_SFPSTORE(BY, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
    });
}
inline void exp_halves_face() {
    TTI_REPLAY(0, 28, 0, 0);
    TTI_REPLAY(0, 28, 0, 0);
}
#if EXPV == 3
// 2^f = 1 + C1 f + C2 f^2 + C3 f^3 on [-1/2, 1/2], relative error 1.0e-4
constexpr uint32_t EXP3_C1 = 0x3f317afe, EXP3_C2 = 0x3e780629, EXP3_C3 = 0x3d615102;
// exp(a + b), |a + b| < 87, rounded to bf16, a in rows 0-7 and b in rows 8-15; the result replaces a. As exact as the exact exp rounded
// to bf16 but for 1 % of the values (the prefill's cubic exp, tt/kernels/prefill/compute.cpp). t = (a + b) / ln2 + 127 = i + f; the
// integer i shifted into the exponent is 2^(i - 127). Two vectors interleaved, 14 instructions each and no stalls.
inline void exp3_math_init() {
    sfpu::_init_sfpu_config_reg();
    sfpu::_sfpu_load_config32_(p_sfpu::LREG12, 0x3fb8, 0xaa3b);  // 1 / ln2
    sfpu::_sfpu_load_config32_(p_sfpu::LREG13, 0x42fe, 0x0000);  // 127
    sfpu::_sfpu_load_config32_(p_sfpu::LREG14, EXP3_C3 >> 16, EXP3_C3 & 0xFFFF);
    TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_UPPER, EXP3_C2 >> 16);
    TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_LOWER, EXP3_C2 & 0xFFFF);
    TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_UPPER, EXP3_C1 >> 16);
    TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_LOWER, EXP3_C1 & 0xFFFF);
    load_replay_buf<NoExec>(0, 28, [] {
        constexpr uint32_t A = p_sfpu::LREG0, AI = p_sfpu::LREG1, AY = p_sfpu::LREG2;
        constexpr uint32_t B = p_sfpu::LREG3, BI = p_sfpu::LREG4, BY = p_sfpu::LREG5;
        TTI_SFPLOAD(A, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
        TTI_SFPLOAD(B, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 2);
        TTI_SFPLOAD(AI, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 8);
        TTI_SFPLOAD(BI, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 10);
        TTI_SFPMAD(A, p_sfpu::LREG12, p_sfpu::LREG13, A, 0);
        TTI_SFPMAD(B, p_sfpu::LREG12, p_sfpu::LREG13, B, 0);
        TTI_SFPMAD(AI, p_sfpu::LREG12, A, A, 0);  // t
        TTI_SFPMAD(BI, p_sfpu::LREG12, B, B, 0);
        TTI_SFP_STOCH_RND(0, 0, p_sfpu::LCONST_0, A, AI, sfpi::SFPSTOCHRND_MOD1_FP32_TO_UINT16);  // i
        TTI_SFP_STOCH_RND(0, 0, p_sfpu::LCONST_0, B, BI, sfpi::SFPSTOCHRND_MOD1_FP32_TO_UINT16);
        TTI_SFPCAST(AI, AY, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);
        TTI_SFPCAST(BI, BY, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);
        TTI_SFPMAD(AY, p_sfpu::LCONST_neg1, A, A, 0);  // f
        TTI_SFPMAD(BY, p_sfpu::LCONST_neg1, B, B, 0);
        TTI_SFPSHFT(23, 0, AI, 1);  // 2^(i - 127)
        TTI_SFPSHFT(23, 0, BI, 1);
        TTI_SFPMAD(A, p_sfpu::LREG14, p_sfpu::LREG6, AY, 0);
        TTI_SFPMAD(B, p_sfpu::LREG14, p_sfpu::LREG6, BY, 0);
        TTI_SFPMAD(AY, A, p_sfpu::LREG7, AY, 0);
        TTI_SFPMAD(BY, B, p_sfpu::LREG7, BY, 0);
        TTI_SFPMAD(AY, A, p_sfpu::LCONST_1, AY, 0);
        TTI_SFPMAD(BY, B, p_sfpu::LCONST_1, BY, 0);
        TTI_SFPMAD(AY, AI, p_sfpu::LCONST_0, AY, 0);
        TTI_SFPMAD(BY, BI, p_sfpu::LCONST_0, BY, 0);
        TTI_SFP_STOCH_RND(sfpi::SFPSTOCHRND_RND_EVEN, 0, p_sfpu::LCONST_0, AY, AY, sfpi::SFPSTOCHRND_MOD1_FP32_TO_FP16B);
        TTI_SFP_STOCH_RND(sfpi::SFPSTOCHRND_RND_EVEN, 0, p_sfpu::LCONST_0, BY, BY, sfpi::SFPSTOCHRND_MOD1_FP32_TO_FP16B);
        TTI_SFPSTORE(AY, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
        TTI_SFPSTORE(BY, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
    });
}
inline void exp3_halves_face() {
    TTI_REPLAY(0, 28, 0, 0);
    TTI_REPLAY(0, 28, 0, 0);
}
#endif
// adds the halves of products: rows 8-15 to rows 0-7
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en>
inline void calculate_fold() {
    for (int v = 0; v < 4; ++v) {
        sfpi::dst_reg[0] = sfpi::vFloat(sfpi::dst_reg[0]) + sfpi::vFloat(sfpi::dst_reg[4]);
        sfpi::dst_reg++;
    }
}
// zeroes columns from .. to - 1 of rows 0-7. Lanes: ckernel_sfpu_row_sum.h (lane 8 j + k = row j of the band, column 2 k of the even
// vector, 2 k + 1 of the odd one; vectors 2 b, 2 b + 1 hold band b of the left face, + 8 of the right one)
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en>
inline void calculate_drop_columns(const int from, const int to) {
    for (int f = 0; f < 2; ++f) {
        for (int odd = 0; odd < 2; ++odd) {
            const int base = 16 * f + odd, v = 8 * f + odd;
            sfpi::vInt c = sfpi::vConstTileId & 15;
            v_if(c >= from - base && c < to - base) {
                sfpi::dst_reg[v] = 0.0f;
                sfpi::dst_reg[v + 2] = 0.0f;
            }
            v_endif;
        }
    }
}
}  // namespace attn
#endif
namespace attn {
// in0: 8-row tiles, in1: 32 x 32 tiles, 1 x 4 output tiles, 4 K tiles; the source formats are set
ALWI void mm_init(uint32_t in0, uint32_t in1, bool transpose) {
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, transpose, 4, 1, 4)));
    MATH((mm_math_init(transpose)));
}
// unpacker's half of one K step: tile i0 of in0 with the 4 tiles from i1 on of in1
ALWI void mm_unpack(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1) { UNPACK((llk_unpack_AB_matmul(in0, in1, i0, i1, 4, 1, 4))); }
ALWI void mm_math(uint32_t dst, uint32_t steps) { MATH((llk_math_matmul<MATH_FIDELITY, 0>(dst, 4, 1, steps))); }
#if EXPV == 3
#define exp_math_init exp3_math_init
#define exp_halves_face exp3_halves_face
#endif
ALWI void exp_init() { MATH((exp_math_init())); }
ALWI void exp_halves(uint32_t t) { MATH((_llk_math_eltwise_unary_sfpu_params_(exp_halves_face, t, VectorMode::R))); }
ALWI void exp_done() { MATH((sfpu::_restore_lconst_neg1_())); }  // before other SFPU code
ALWI void sfpi_init() {  // before fold, drop_columns; both undo exp_init
    exp_done();
    MATH(SFPU_UNARY_INIT(unused));
}
ALWI void fold(uint32_t t) {
    MATH((_llk_math_eltwise_unary_sfpu_params_(calculate_fold<false, DST_ACCUM_MODE>, t, VectorMode::R)));
}
ALWI void drop_columns(uint32_t t, int from, int to) {
    MATH((_llk_math_eltwise_unary_sfpu_params_(calculate_drop_columns<false, DST_ACCUM_MODE>, t, VectorMode::None, from, to)));
}
}  // namespace attn

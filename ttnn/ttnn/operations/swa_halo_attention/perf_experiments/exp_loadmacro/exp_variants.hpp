// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// swa_halo_attention perf experiment `exp_loadmacro`: P = exp(scale * x), x <= 0 or -inf, fp32 DEST, at the op's fixed
// precision -- instruction-level pipelining of the op's one-pass exp (kernels/swa_exp_nonpos.hpp, "j6").
//
// Variants (EXP_VARIANT):
//   6  J6   : the op's current exp, verbatim (baseline). 18 instr / row, one row at a time: every dependent SFPMAD
//             stalls a cycle (2-cycle MAD latency, BH auto-stall), ~27 cycles / row.
//   20 SP   : software-pipelined: one body = front(row k) interleaved with back(row k-1) so no MAD result is read on
//             the next cycle; 20 instr + 1 SFPSWAP bubble / row. Same polynomial (Juffa deg 6) and same reduction
//             as J6, except j = rne(a * bf16(scale log2e)) by SFPMULI (frees the LREG that held fl(scale log2e); j only
//             picks the reduction point, |f| <= 0.38 on |x| <= 30, the polynomial error there is < 1e-9) and
//             2^j = bits((int(j) + 127) << 23) by SFPCAST/SFPIADD/SFPSHFT (frees the 2^23+127 bias LREG).
//   21 SPLM : SP with SFPLOADMACRO: one macro loads a into T and schedules MULI (MAD unit), STOCHRND (round unit),
//             CAST SM->INT32 (simple unit) on it; a second loads a into X and schedules X *= scale (MAD unit).
//             Bit-identical arithmetic to SP; 16 issued instr + 1 bubble / row.
// Register plan (SP / SPLM): front X=LREG0 (x, a), T=LREG1 (t, j), P=LREG2 (float j); back Xb=LREG3 (f), Tb=LREG4
// (2^j), Pb=LREG5 (polynomial). Constants: LREG14 = scale (fp32), LREG13 = -ln2, LREG6 = p1, LREG7 = c2 (init),
// LREG12 = c3 (init), LREG11 = c4 (set per tile, restored to -1.0 = vConstNeg1 at its end). R0 = fp16 immediate.

#pragma once
// SFPU frame macro sequences: clang-format does not reach a fixed point on them.
// clang-format off

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"

#define EXPV_J6 6
#define EXPV_SP 20
#define EXPV_SPLM 21

#ifdef TRISC_MATH
#include "ckernel_sfpu_exp.h"
#include "sfpu/ckernel_sfpu_load_config.h"

namespace swa_exp {
using namespace ckernel;

constexpr uint32_t NEG_LN2_BITS = 0xBF317218u;  // -0.693147182f
constexpr uint32_t NEG_ONE_BITS = 0xBF800000u;  // LREG11 default (vConstNeg1)
constexpr uint32_t BIAS_BITS = 0x4B00007Fu;     // 2^23 + 127
// Juffa p1..c4
constexpr uint32_t J6_C[4] = {0x3C092F6Eu /*8.37312452e-3*/, 0x3D2AADADu, 0x3E2AAA28u, 0x3EFFFFFBu};
constexpr uint16_t L_BF16 = 0x3DD5;  // bf16(scale log2 e) for scale = 192^-0.5 (round down: 0.10400391)

constexpr uint32_t scale_log2e_bits(uint32_t scale_bits) {
    return __builtin_bit_cast(
        uint32_t, static_cast<float>(static_cast<double>(__builtin_bit_cast(float, scale_bits)) * 1.4426950408889634));
}
// bf16 of scale * log2(e), truncated (the SFPMULI immediate)
constexpr uint16_t scale_log2e_bf16(uint32_t scale_bits) { return scale_log2e_bits(scale_bits) >> 16; }

template <uint32_t LREG, uint32_t BITS>
inline void load_imm32() {
    TTI_SFPLOADI(LREG, sfpi::SFPLOADI_MOD0_LOWER, BITS & 0xFFFFu);
    TTI_SFPLOADI(LREG, sfpi::SFPLOADI_MOD0_UPPER, BITS >> 16);
}

template <uint32_t CREG, uint32_t BITS>
inline void load_const32() {
    sfpu::_sfpu_load_config32_(CREG, BITS >> 16, BITS & 0xFFFFu);
}

// ------------------------------------------------------------------------------------------------ J6 (the op today)
namespace j6 {
template <uint32_t SCALE_BITS>
inline void init() {
    sfpu::_init_sfpu_config_reg();
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_7);
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
    math::reset_counters(p_setrwc::SET_ABD_F);
    load_const32<p_sfpu::LREG12, scale_log2e_bits(SCALE_BITS)>();
    load_const32<p_sfpu::LREG13, NEG_LN2_BITS>();
    load_const32<p_sfpu::LREG14, SCALE_BITS>();
    load_imm32<p_sfpu::LREG4, J6_C[0]>();
    load_imm32<p_sfpu::LREG5, J6_C[1]>();
    load_imm32<p_sfpu::LREG6, J6_C[2]>();
    load_imm32<p_sfpu::LREG7, J6_C[3]>();
}

inline void head() {
    TTI_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
    TTI_SFPMUL(p_sfpu::LREG1, p_sfpu::LREG12, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
    TTI_SFPMUL(p_sfpu::LREG1, p_sfpu::LREG14, p_sfpu::LCONST_0, p_sfpu::LREG1, 0);
    TTI_SFP_STOCH_RND(
        sfpi::SFPSTOCHRND_RND_NEAREST,
        0,
        p_sfpu::LCONST_0,
        p_sfpu::LREG3,
        p_sfpu::LREG3,
        sfpi::SFPSTOCHRND_MOD1_FP32_TO_SMAG8);
    TTI_SFPCAST(p_sfpu::LREG3, p_sfpu::LREG2, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);
    TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG13, p_sfpu::LREG1, p_sfpu::LREG1, 0);
    TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LCONST_1, p_sfpu::LREG11, p_sfpu::LREG3, 0);
    TTI_SFPSWAP(0, p_sfpu::LREG13, p_sfpu::LREG1, sfpi::SFPSWAP_MOD1_VEC_MAX_MIN);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_FLOATA, sfpu::EXP_FP32_R0_FP16A);
    TTI_SFPSHFT(23, 0, p_sfpu::LREG3, 1);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG4, p_sfpu::LREG0, 0);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG5, p_sfpu::LREG0, 0);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG6, p_sfpu::LREG0, 0);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG7, p_sfpu::LREG0, 0);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG0, 0);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG1, 0);
}
inline void tail() {
    TTI_SFPMUL(p_sfpu::LREG1, p_sfpu::LREG3, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
    TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
}

template <uint32_t SCALE_BITS>
inline void tile(uint32_t idst) {
    _llk_math_eltwise_sfpu_start_(idst);
    load_const32<p_sfpu::LREG11, BIAS_BITS>();
    load_replay_buf<Exec>(0, 16, [] { head(); });
    tail();
#pragma GCC unroll 8
    for (int d = 1; d < 8; d++) {
        TTI_REPLAY(0, 16, 0, 0);
        tail();
    }
    for (int face = 1; face < 4; face++) {
        _llk_math_eltwise_sfpu_inc_dst_face_addr_();
#pragma GCC unroll 8
        for (int d = 0; d < 8; d++) {
            TTI_REPLAY(0, 16, 0, 0);
            tail();
        }
    }
    load_const32<p_sfpu::LREG11, NEG_ONE_BITS>();
    _llk_math_eltwise_sfpu_done_();
}
}  // namespace j6

// ------------------------------------------------------------------------------------------------ SP / SPLM
namespace sp {
// front registers (row k) and back registers (row k-1)
constexpr uint32_t X = p_sfpu::LREG0, T = p_sfpu::LREG1, P = p_sfpu::LREG2;
constexpr uint32_t XB = p_sfpu::LREG3, TB = p_sfpu::LREG4, PB = p_sfpu::LREG5;
constexpr uint32_t C_P1 = p_sfpu::LREG6, C_C2 = p_sfpu::LREG7, C_C3 = p_sfpu::LREG12, C_C4 = p_sfpu::LREG11;
constexpr uint32_t C_NLN2 = p_sfpu::LREG13, C_SCALE = p_sfpu::LREG14;
constexpr uint32_t SHFT_IMM_FROM_VC = 1 | 4;  // SFPSHFT_MOD1_ARG_IMM | SFPSHFT_MOD1_ARG_IMM_USE_VC: VD = VC << imm
constexpr uint32_t IADD_IMM = sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE;
constexpr uint32_t CAST_SM_INT = 3;  // SFPCAST_MOD1_INT32_SM32 (sign-magnitude <-> two's complement; -0 -> -2^31)

template <uint32_t SCALE_BITS>
inline void init_common() {
    sfpu::_init_sfpu_config_reg();
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_7);
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
    math::reset_counters(p_setrwc::SET_ABD_F);
    load_const32<C_C3, J6_C[2]>();
    load_const32<C_NLN2, NEG_LN2_BITS>();
    load_const32<C_SCALE, SCALE_BITS>();
    load_imm32<C_P1, J6_C[0]>();
    load_imm32<C_C2, J6_C[1]>();
}

// ---- back(k-1): polynomial on (XB = f, TB = 2^j) -> PB, store
#define SP_B1() TTI_SFPLOADI(PB, sfpi::SFPLOADI_MOD0_FLOATA, sfpu::EXP_FP32_R0_FP16A);
#define SP_B2() TTI_SFPMAD(PB, XB, C_P1, PB, 0);
#define SP_B3() TTI_SFPMAD(PB, XB, C_C2, PB, 0);
#define SP_B4() TTI_SFPMAD(PB, XB, C_C3, PB, 0);
#define SP_B5() TTI_SFPMAD(PB, XB, C_C4, PB, 0);
#define SP_B6() TTI_SFPMAD(PB, XB, p_sfpu::LCONST_1, PB, 0);
#define SP_B7() TTI_SFPMAD(PB, XB, p_sfpu::LCONST_1, PB, 0);
#define SP_B8() TTI_SFPMUL(PB, TB, p_sfpu::LCONST_0, PB, 0);
#define SP_B9() TTI_SFPSTORE(PB, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
// ---- front(k): a -> (XB = clamp(f), TB = 2^j). F9/F10/F11 write the back registers (after back(k-1) read them)
#define SP_F1(off) TTI_SFPLOAD(T, InstrModLoadStore::DEFAULT, ADDR_MOD_7, off);
#define SP_F2(off) TTI_SFPLOAD(X, InstrModLoadStore::DEFAULT, ADDR_MOD_7, off);
#define SP_F3(lbf) TTI_SFPMULI(lbf, T, 0);
#define SP_F4() TTI_SFPMUL(X, C_SCALE, p_sfpu::LCONST_0, X, 0);
#define SP_F5() \
    TTI_SFP_STOCH_RND(sfpi::SFPSTOCHRND_RND_NEAREST, 0, p_sfpu::LCONST_0, T, T, sfpi::SFPSTOCHRND_MOD1_FP32_TO_SMAG8);
#define SP_F6() TTI_SFPCAST(T, P, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);
#define SP_F7() TTI_SFPCAST(T, T, CAST_SM_INT);
#define SP_F8() TTI_SFPIADD(127, T, T, IADD_IMM);
#define SP_F9() TTI_SFPMAD(P, C_NLN2, X, XB, 0);
#define SP_F10() TTI_SFPSWAP(0, C_NLN2, XB, sfpi::SFPSWAP_MOD1_VEC_MAX_MIN);
#define SP_F11() TTI_SFPSHFT(23, T, TB, SHFT_IMM_FROM_VC);

// the replayed middle of the SP body (15 instructions); the body is
//   B1 F1 B2 F2 | B3 F3 B4 F4 B5 F5 B6 F6 B7 F7 B8 F9 F8 F11 F10 | (SWAP bubble) B9
template <uint16_t LBF>
inline void sp_mid() {
    SP_B3()
    SP_F3(LBF) SP_B4() SP_F4() SP_B5() SP_F5() SP_B6() SP_F6() SP_B7() SP_F7() SP_B8() SP_F9() SP_F8() SP_F11() SP_F10()
}

template <uint16_t LBF>
inline void sp_prologue() {  // front(0) alone
    SP_F1(0) SP_F2(0) SP_F3(LBF) SP_F4() SP_F5() SP_F6() SP_F7() SP_F9() SP_F8() SP_F11() SP_F10()
}
inline void sp_epilogue() {  // back(31) alone
    SP_B1() SP_B2() SP_B3() SP_B4() SP_B5() SP_B6() SP_B7() SP_B8() SP_B9()
}

template <uint32_t SCALE_BITS>
inline void sp_tile(uint32_t idst) {
    constexpr uint16_t LBF = scale_log2e_bf16(SCALE_BITS);
    _llk_math_eltwise_sfpu_start_(idst);
    load_const32<C_C4, J6_C[3]>();
    sp_prologue<LBF>();
    // k = 1: record the middle
    SP_B1() SP_F1(2) SP_B2() SP_F2(2) load_replay_buf<Exec>(0, 15, [] { sp_mid<LBF>(); });
    SP_B9()
    // The SFPU's DEST rows of a tile are contiguous: 8 rows x 2 per face, and the usual per-face SETRWC (CR + 16) lands
    // exactly where the store increments already are, so the row loop runs straight across the face boundaries.
#pragma GCC unroll 30
    for (int k = 2; k < 32; k++) {
        SP_B1() SP_F1(2) SP_B2() SP_F2(2) TTI_REPLAY(0, 15, 0, 0);
        SP_B9()
    }
    sp_epilogue();
    load_const32<p_sfpu::LREG11, NEG_ONE_BITS>();
    _llk_math_eltwise_sfpu_done_();
}
// ---------------------------------------------------------------------------------------------------- SPLM
// Same arithmetic as SP; T/P roles: CASTi (issued) T -> P = int(j), CASTf (scheduled) T = float(j) in place.
// Frame of 17 issue slots per row (front(k) || back(k-1)); "@n" = a SFPLOADMACRO-scheduled op executing on slot n:
//    0 B9(k-2) STORE  1 B1 LOADI PB   2 B2 MAD   3 LM1(T, row k)   4 B3 MAD   5 SHFT TB=P<<23 (k-1) @MULI T
//    6 B4 MAD   7 LM2(X, row k)   8 B5 MAD @RND T   9 CASTi P=int T @MUL X*=scale   10 B6 MAD @CASTf T=float T
//   11 IADD P+=127   12 B7 MAD   13 F9 XB=T*(-ln2)+X   14 B8 MUL PB*TB   15 SWAP XB   16 NOP (free after SWAP)
// Scheduled ops never share a sub-unit with the slot's issued op (MULI/MUL -> non-MAD slots, RND -> MAD slot, CASTf ->
// MAD slot), every MAD-column result (scheduled or not) is read >= 2 slots later, and all delays count issued
// instructions (Misc.UnitDelayKind = 0xF): delay d executes with the (d+1)-th instruction issued after the macro.
constexpr uint32_t LM_T = 0, LM_X = 1;  // macro indices
// sequence bytes: [7] VB<-VD  [6] VD=16  [5:3] delay  [2:0] template (4..7)
constexpr uint32_t SEQ_T = (0x00u << 24) | (((4u << 3) | 5u) << 16) | (((1u << 3) | 4u) << 8) | ((6u << 3) | 6u);
constexpr uint32_t SEQ_X = (0x80u | (1u << 3) | 7u) << 8;

template <uint32_t SCALE_BITS>
inline void splm_init() {
    init_common<SCALE_BITS>();
    constexpr uint16_t LBF = scale_log2e_bf16(SCALE_BITS);
    // instruction templates by backdoor load (VD = 12 + template index)
    TTI_SFPMULI(LBF, 12, 0);  // tmpl 0 (sel 4): VD *= bf16(scale log2e)
    TTI_SFP_STOCH_RND(
        sfpi::SFPSTOCHRND_RND_NEAREST, 0, 0, 0, 13, sfpi::SFPSTOCHRND_MOD1_FP32_TO_SMAG8);  // tmpl 1 (sel 5)
    TTI_SFPCAST(0, 14, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);                                // tmpl 2 (sel 6)
    TTI_SFPMAD(C_SCALE, 0, p_sfpu::LCONST_0, 15, 0);  // tmpl 3 (sel 7): VD = scale * VB(=VD) + 0
    TTI_SFPNOP;
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, SEQ_T & 0xFFFFu);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, SEQ_T >> 16);
    TTI_SFPCONFIG(0, 4 + LM_T, 0);
    TTI_SFPNOP;
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, SEQ_X & 0xFFFFu);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, SEQ_X >> 16);
    TTI_SFPCONFIG(0, 4 + LM_X, 0);
    TTI_SFPNOP;
    TTI_SFPCONFIG(0xF00, 8, 1);  // Misc: StoreMod0 0, UsesLoadMod0ForStore 0, UnitDelayKind = all count instructions
    TTI_SFPNOP;
}

#define LM_F_CASTI() TTI_SFPCAST(T, P, CAST_SM_INT);
#define LM_F_CASTF() TTI_SFPCAST(T, T, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);
#define LM_F_IADD() TTI_SFPIADD(127, P, P, IADD_IMM);
#define LM_F_SHFT() TTI_SFPSHFT(23, P, TB, SHFT_IMM_FROM_VC);
#define LM_F9() TTI_SFPMAD(T, C_NLN2, X, XB, 0);
#define LM_1() TTI_SFPLOADMACRO((LM_T << 2) | T, 0, ADDR_MOD_7, 2);
#define LM_2() TTI_SFPLOADMACRO((LM_X << 2) | X, 0, ADDR_MOD_7, 2);

inline void splm_mid() {  // slots 2..16
    SP_B2()
    LM_1()
    SP_B3() LM_F_SHFT() SP_B4() LM_2() SP_B5() LM_F_CASTI() SP_B6() LM_F_IADD() SP_B7() LM_F9() SP_B8() SP_F10()
        TTI_SFPNOP;
}

template <uint32_t SCALE_BITS>
inline void splm_tile(uint32_t idst) {
    constexpr uint16_t LBF = scale_log2e_bf16(SCALE_BITS);
    _llk_math_eltwise_sfpu_start_(idst);
    load_const32<C_C4, J6_C[3]>();
    // prologue: front(0), plain instructions
    SP_F1(0)
    SP_F2(0)
    SP_F3(LBF) SP_F4() SP_F5() LM_F_CASTI() LM_F_CASTF() LM_F9() LM_F_IADD() SP_F10()
        // frame k = 1 (no store yet): record the replayed slots 2..16
        TTI_SFPNOP;
    SP_B1() load_replay_buf<Exec>(0, 15, [] { splm_mid(); });
#pragma GCC unroll 30
    for (int k = 2; k < 32; k++) {
        SP_B9() SP_B1() TTI_REPLAY(0, 15, 0, 0);
    }
    // epilogue: store row 30, back(31)
    SP_B9()
    SP_B1()
    SP_B2() LM_F_SHFT() SP_B3() SP_B4() SP_B5() SP_B6() SP_B7() SP_B8()
        TTI_SFPSTORE(PB, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
    load_const32<p_sfpu::LREG11, NEG_ONE_BITS>();
    _llk_math_eltwise_sfpu_done_();
}
}  // namespace sp

template <int VAR, uint32_t SCALE_BITS>
inline void init() {
    if constexpr (VAR == EXPV_J6) {
        j6::init<SCALE_BITS>();
    } else if constexpr (VAR == EXPV_SPLM) {
        sp::splm_init<SCALE_BITS>();
    } else {
        sp::init_common<SCALE_BITS>();
    }
}

template <int VAR, uint32_t SCALE_BITS>
inline void tile(uint32_t idst) {
    if constexpr (VAR == EXPV_J6) {
        j6::tile<SCALE_BITS>(idst);
    } else if constexpr (VAR == EXPV_SPLM) {
        sp::splm_tile<SCALE_BITS>(idst);
    } else {
        sp::sp_tile<SCALE_BITS>(idst);
    }
}

}  // namespace swa_exp
#endif  // TRISC_MATH

namespace compute_kernel_lib {
// Chain element: DEST slot <- exp(scale * DEST slot), argument <= 0 or -inf.
template <int VAR, uint32_t SCALE_BITS, Dst Slot = Dst::D0>
struct ScaledExpNonPosV : UnaryOp<ScaledExpNonPosV<VAR, SCALE_BITS, Slot>, Slot> {
    static ALWI void init() { MATH((swa_exp::init<VAR, SCALE_BITS>())); }
    static ALWI void exec_impl(uint32_t slot_offset) {
        MATH((swa_exp::tile<VAR, SCALE_BITS>(to_u32(Slot) + slot_offset)));
    }
};
}  // namespace compute_kernel_lib
// clang-format on

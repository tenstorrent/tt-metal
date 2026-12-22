// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// swa_halo_attention: P = exp(scale * x) in ONE SFPU pass, for the softmax exp of the window attention, at the op's
// fixed precision (fp32 DEST, math_approx_mode = False, scale fp32-exact). Perf 1 graduated the one-pass math ("j6",
// perf_experiments/exp_fast_accurate/); Perf 2 (perf_experiments/exp_loadmacro/, variant SPLM) schedules the same
// math as a software pipeline with SFPLOADMACRO: 17 SFPU cycles per DEST row instead of ~27.
//
// RAW LLK JUSTIFICATION (bypassed helpers: compute_kernel_lib::MulUnary + compute_kernel_lib::Exp<Approx::Exact>, i.e.
// mul_unary_tile + exp_tile<false> -> _sfpu_exp_fp32_accurate_tti_). Do not "fix" this back to the helpers:
//   * exp_tile's SCALE_EN multiplies by an fp16b immediate (SFPMULI), i.e. a bf16-truncated scale; the op needs the
//     fp32 scale (192^-0.5), so with the helpers it runs a separate MulUnary SFPU pass, and the chain's two different
//     SFPU inits (mul + exp) are re-run on every tile. No helper/LLK takes an fp32 scale inside the exp.
//   * The op guarantees the argument is scale * (s - rowmax) <= 0 (the sink is in the max) or -inf (masked), so the
//     general exp's overflow guard is dead and the underflow / -inf handling is branch-free: j saturates (FP32 -> SMAG8
//     rounding, |j| <= 127), 2^j = bits((int(j) + 127) << 23) is exactly +0.0 at the saturation point, and the reduced
//     argument is clamped (f >= -ln2) so -inf yields a finite polynomial value times +0.0 = exactly 0. No helper / LLK
//     exposes an exp restricted to x <= 0.
//   * Instruction-level pipelining no LLK offers for an fp32 exp: every SFPMAD has a 2-cycle latency, so the one-row
//     j6 body (18 instr) stalls on each of its ~9 dependent MADs (~27 cycles / row). Here one 17-slot frame runs the
//     FRONT of row k (load, j, f, 2^j) interleaved with the BACK of row k-1 (Horner polynomial, * 2^j, store), so no
//     MAD result is read on the next cycle, and two SFPLOADMACROs fold 6 front instructions into 2 issue slots:
//       LM_T: load a -> T, then (scheduled) T *= bf16(scale log2 e) [MAD unit], T = sat_smag8(rne(T)) [round unit],
//             T = float(T) [simple unit];  LM_X: load a -> X, then (scheduled) X *= scale [MAD unit].
//     The macro instruction templates, sequences and delay kind are SFPLOADMACRO state no helper programs for this op.
//   * Same polynomial as j6 / the stock fp32 exp (Juffa degree 6) and the same one-part Cody-Waite reduction; the only
//     arithmetic change is j = rne(a * bf16(scale log2 e)) by SFPMULI (it frees the LREG that held fl(scale log2 e)):
//     j only picks the reduction point, |f| stays <= 0.38 on results > 1e-6 where the polynomial error is < 1e-9.
//     Measured (Blackhole p150, single core, 49152 inputs incl. -inf, deep negatives, x > 0): max relative error vs
//     the fp32 argument 9.09e-8 on results > 1e-6 (= j6 to the last digit), -inf -> exactly 0, op PCC 0.99999788 on
//     LOOSE_CASES[0] and the regression chunk sequence (= j6 to 8 digits).
//   * Measured win (Blackhole p150b LoudBox, LOOSE_CASES[0]): single-core chain Sub(bcast col) -> exp -> fp32 pack,
//     ns per fp32 tile: j6 660.7, this 452.5. In the op, math-thread C-EXP zone per [4 x 5] block: 13.14 -> 9.07 us;
//     whole op (max over chips, median of 3 calls) 150.4 -> 139.8 us.
//
// Frame (one DEST row pair of the SFPU view, 17 issue slots; @n = an SFPLOADMACRO-scheduled op executing on slot n):
//    0 STORE PB(k-2)   1 LOADI PB = R0   2 MAD PB   3 LM_T(row k)   4 MAD PB   5 SHFT TB = P << 23  @MULI T
//    6 MAD PB   7 LM_X(row k)   8 MAD PB  @RND T   9 CAST P = int(T)  @MUL X   10 MAD PB  @CAST T = float(T)
//   11 IADD P += 127   12 MAD PB   13 MAD XB = T * -ln2 + X   14 MUL PB *= TB   15 SWAP XB = max(XB, -ln2)   16 NOP
// Scheduled ops never share a sub-unit with the slot's issued op (MAD-unit ops on non-MAD slots, the round op on a MAD
// slot), every MAD-column result is read >= 2 slots later, and all macro delays count issued instructions
// (Misc.UnitDelayKind = 0xF, set at the start of every tile, reset to 0 at its end for the other LOADMACRO users):
// delay d executes with the (d+1)-th instruction issued after the macro.
// Registers: front X=LREG0 (a, x), T=LREG1 (t, j, float j), P=LREG2 (int j); back XB=LREG3 (f), TB=LREG4 (2^j),
// PB=LREG5 (polynomial). Constants: LREG14 = scale (fp32), LREG13 = -ln2, LREG12 = c3, LREG6 = p1, LREG7 = c2 (init();
// the chain hoists the init of a single-SFPU-op chain to its start, and between tiles only the FPU (sub) and the
// packer run, which never write LREGs; if the init is not hoisted it runs per tile, equally correct), LREG11 = c4 (set
// at the start of every tile, restored to -1.0 = vConstNeg1 at its end). R0 = the fp16 immediate of the stock exp.
// Replay: slots 2..16 are recorded into the SFPU half of the replay buffer (0..15) and replayed per row.

#pragma once
// SFPU frame macro sequences: clang-format does not reach a fixed point on them.
// clang-format off

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"

#ifdef TRISC_MATH
#include "ckernel_sfpu_exp.h"
#include "sfpu/ckernel_sfpu_load_config.h"

namespace swa_exp {
using namespace ckernel;

constexpr uint32_t NEG_LN2_BITS = 0xBF317218u;  // -0.693147182f
constexpr uint32_t NEG_ONE_BITS = 0xBF800000u;  // LREG11 default (vConstNeg1)
// Juffa p1, c2, c3, c4 (the stock fp32 exp's EXP_FP32_P1, _C2, _C3, _C4); c6 = R0 is the fp16 immediate
constexpr uint32_t J6_C[4] = {0x3C092F6Eu /*8.37312452e-3*/, 0x3D2AADADu, 0x3E2AAA28u, 0x3EFFFFFBu};

// bf16 (round to nearest) of fl(scale * log2 e): the SFPMULI immediate that picks j
constexpr uint16_t scale_log2e_bf16(uint32_t scale_bits) {
    const uint32_t b = __builtin_bit_cast(
        uint32_t, static_cast<float>(static_cast<double>(__builtin_bit_cast(float, scale_bits)) * 1.4426950408889634));
    return static_cast<uint16_t>((b + 0x8000u) >> 16);
}

template <uint32_t LREG, uint32_t BITS>
inline void load_imm32() {
    TTI_SFPLOADI(LREG, sfpi::SFPLOADI_MOD0_LOWER, BITS & 0xFFFFu);
    TTI_SFPLOADI(LREG, sfpi::SFPLOADI_MOD0_UPPER, BITS >> 16);
}

template <uint32_t CREG, uint32_t BITS>
inline void load_const32() {
    sfpu::_sfpu_load_config32_(CREG, BITS >> 16, BITS & 0xFFFFu);
}

constexpr uint32_t X = p_sfpu::LREG0, T = p_sfpu::LREG1, P = p_sfpu::LREG2;
constexpr uint32_t XB = p_sfpu::LREG3, TB = p_sfpu::LREG4, PB = p_sfpu::LREG5;
constexpr uint32_t C_P1 = p_sfpu::LREG6, C_C2 = p_sfpu::LREG7, C_C3 = p_sfpu::LREG12, C_C4 = p_sfpu::LREG11;
constexpr uint32_t C_NLN2 = p_sfpu::LREG13, C_SCALE = p_sfpu::LREG14;
constexpr uint32_t SHFT_IMM_FROM_VC = 1 | 4;  // SFPSHFT_MOD1_ARG_IMM | SFPSHFT_MOD1_ARG_IMM_USE_VC: VD = VC << imm
constexpr uint32_t IADD_IMM = sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE;
constexpr uint32_t CAST_SM_INT = 3;     // SFPCAST_MOD1_INT32_SM32 (sign-magnitude -> two's complement; -0 -> -2^31,
                                        // which + 127 << 23 is still 2^0)
constexpr uint32_t LM_T = 0, LM_X = 1;  // macro indices
// sequence bytes (simple | MAD << 8 | round << 16 | store << 24): [7] VB <- VD  [5:3] delay  [2:0] template 4..7
constexpr uint32_t SEQ_T = (((4u << 3) | 5u) << 16) | (((1u << 3) | 4u) << 8) | ((6u << 3) | 6u);  // 0x00250C36
constexpr uint32_t SEQ_X = (0x80u | (1u << 3) | 7u) << 8;                                          // 0x00008F00
constexpr uint32_t MISC_COUNT_INSTR = 0xF00;  // UnitDelayKind: all four sub-units count issued instructions

template <uint32_t SCALE_BITS>
inline void init() {
    sfpu::_init_sfpu_config_reg();
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_7);
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
    math::reset_counters(p_setrwc::SET_ABD_F);
    load_const32<C_C3, J6_C[2]>();
    load_const32<C_NLN2, NEG_LN2_BITS>();
    load_const32<C_SCALE, SCALE_BITS>();
    load_imm32<C_P1, J6_C[0]>();
    load_imm32<C_C2, J6_C[1]>();
    // SFPLOADMACRO instruction templates by backdoor load (VD = 12 + template index)
    TTI_SFPMULI(scale_log2e_bf16(SCALE_BITS), 12, 0);  // tmpl 0 (sel 4): VD *= bf16(scale log2 e)
    TTI_SFP_STOCH_RND(sfpi::SFPSTOCHRND_RND_NEAREST, 0, 0, 0, 13, sfpi::SFPSTOCHRND_MOD1_FP32_TO_SMAG8);  // tmpl 1
    TTI_SFPCAST(0, 14, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);                                              // tmpl 2
    TTI_SFPMAD(C_SCALE, 0, p_sfpu::LCONST_0, 15, 0);  // tmpl 3 (sel 7): VD = scale * VB(= VD) + 0
    TTI_SFPNOP;
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, SEQ_T & 0xFFFFu);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, SEQ_T >> 16);
    TTI_SFPCONFIG(0, 4 + LM_T, 0);
    TTI_SFPNOP;
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, SEQ_X & 0xFFFFu);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, SEQ_X >> 16);
    TTI_SFPCONFIG(0, 4 + LM_X, 0);
    TTI_SFPNOP;
}

// back(k-1): Horner on (XB = f, TB = 2^j) -> PB, store
#define SWA_B1() TTI_SFPLOADI(PB, sfpi::SFPLOADI_MOD0_FLOATA, sfpu::EXP_FP32_R0_FP16A);
#define SWA_B2() TTI_SFPMAD(PB, XB, C_P1, PB, 0);
#define SWA_B3() TTI_SFPMAD(PB, XB, C_C2, PB, 0);
#define SWA_B4() TTI_SFPMAD(PB, XB, C_C3, PB, 0);
#define SWA_B5() TTI_SFPMAD(PB, XB, C_C4, PB, 0);
#define SWA_B6() TTI_SFPMAD(PB, XB, p_sfpu::LCONST_1, PB, 0);
#define SWA_B7() TTI_SFPMAD(PB, XB, p_sfpu::LCONST_1, PB, 0);
#define SWA_B8() TTI_SFPMUL(PB, TB, p_sfpu::LCONST_0, PB, 0);
#define SWA_B9(ADDR_MOD) TTI_SFPSTORE(PB, InstrModLoadStore::DEFAULT, ADDR_MOD, 0);
// front(k): a -> (XB = max(f, -ln2), P = int(j) + 127; TB = P << 23 one frame later)
#define SWA_F_CASTI() TTI_SFPCAST(T, P, CAST_SM_INT);
#define SWA_F_IADD() TTI_SFPIADD(127, P, P, IADD_IMM);
#define SWA_F_SHFT() TTI_SFPSHFT(23, P, TB, SHFT_IMM_FROM_VC);
#define SWA_F_F() TTI_SFPMAD(T, C_NLN2, X, XB, 0);
#define SWA_F_CLAMP() TTI_SFPSWAP(0, C_NLN2, XB, sfpi::SFPSWAP_MOD1_VEC_MAX_MIN);
#define SWA_LM_T() TTI_SFPLOADMACRO((LM_T << 2) | T, 0, ADDR_MOD_7, 2);
#define SWA_LM_X() TTI_SFPLOADMACRO((LM_X << 2) | X, 0, ADDR_MOD_7, 2);

inline void frame_mid() {  // slots 2..16 (15 instructions, replayed)
    SWA_B2()
    SWA_LM_T()
    SWA_B3() SWA_F_SHFT() SWA_B4() SWA_LM_X() SWA_B5() SWA_F_CASTI() SWA_B6() SWA_F_IADD() SWA_B7() SWA_F_F() SWA_B8()
        SWA_F_CLAMP() TTI_SFPNOP;
}

template <uint32_t SCALE_BITS>
inline void tile(uint32_t idst) {
    _llk_math_eltwise_sfpu_start_(idst);
    load_const32<C_C4, J6_C[3]>();
    TTI_SFPCONFIG(MISC_COUNT_INSTR, 8, 1);
    // prologue: front(0) with plain instructions (RWC at row 0)
    TTI_SFPLOAD(T, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
    TTI_SFPLOAD(X, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
    TTI_SFPMULI(scale_log2e_bf16(SCALE_BITS), T, 0);
    TTI_SFPMUL(X, C_SCALE, p_sfpu::LCONST_0, X, 0);
    TTI_SFP_STOCH_RND(sfpi::SFPSTOCHRND_RND_NEAREST, 0, p_sfpu::LCONST_0, T, T, sfpi::SFPSTOCHRND_MOD1_FP32_TO_SMAG8);
    SWA_F_CASTI()
    TTI_SFPCAST(T, T, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);
    SWA_F_F()
    SWA_F_IADD()
    SWA_F_CLAMP()
        // frame k = 1: no store yet (the RWC stays at row 0 = row k - 1); record slots 2..16
        TTI_SFPNOP;
    SWA_B1() load_replay_buf<Exec>(0, 15, [] { frame_mid(); });
    // frames k = 2..31. The SFPU's DEST rows of a tile are contiguous (8 rows x 2 per face; the usual per-face SETRWC
    // CR + 16 lands where the store increments already are), so the frames run straight across the face boundaries.
#pragma GCC unroll 30
    for (int k = 2; k < 32; k++) {
        SWA_B9(ADDR_MOD_6) SWA_B1() TTI_REPLAY(0, 15, 0, 0);
    }
    // epilogue: store row 30, back(31)
    SWA_B9(ADDR_MOD_6)
    SWA_B1()
    SWA_B2() SWA_F_SHFT() SWA_B3() SWA_B4() SWA_B5() SWA_B6() SWA_B7() SWA_B8() SWA_B9(ADDR_MOD_7)
        TTI_SFPCONFIG(0, 8, 1);                    // Misc back to 0 for the other LOADMACRO users
    load_const32<p_sfpu::LREG11, NEG_ONE_BITS>();  // restore vConstNeg1 for every other SFPU op
    _llk_math_eltwise_sfpu_done_();
}

#undef SWA_B1
#undef SWA_B2
#undef SWA_B3
#undef SWA_B4
#undef SWA_B5
#undef SWA_B6
#undef SWA_B7
#undef SWA_B8
#undef SWA_B9
#undef SWA_F_CASTI
#undef SWA_F_IADD
#undef SWA_F_SHFT
#undef SWA_F_F
#undef SWA_F_CLAMP
#undef SWA_LM_T
#undef SWA_LM_X
}  // namespace swa_exp
#endif  // TRISC_MATH

namespace compute_kernel_lib {
// Chain element: DEST slot <- exp(scale * DEST slot), argument <= 0 or -inf (see the file head).
template <uint32_t SCALE_BITS, Dst Slot = Dst::D0>
struct ScaledExpNonPos : UnaryOp<ScaledExpNonPos<SCALE_BITS, Slot>, Slot> {
    static ALWI void init() { MATH((swa_exp::init<SCALE_BITS>())); }
    static ALWI void exec_impl(uint32_t slot_offset) { MATH((swa_exp::tile<SCALE_BITS>(to_u32(Slot) + slot_offset))); }
};
}  // namespace compute_kernel_lib
// clang-format on

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// trunc_fast bake-off: float32 (fp32 DEST value) -> int32, truncation toward zero (torch x.to(int32)), as DEST-only
// eltwise-chain elements. Blackhole only (SFPLOADMACRO / SFPSHFT2 / SFPCAST mode 3 encodings below are BH).
//
// RAW LLK — helper bypassed: compute_kernel_lib::Typecast<Float32 | Float16_b, Int32> (-> typecast_tile ->
// calculate_typecast_fp32_to_int32: 16 SFPU instructions per row, CC-predicated, saturating). Mechanisms exploited
// here that no helper / LLK API reaches:
//   * a shorter CC sequence without the saturation tail (plain_cc, 10 instructions per row);
//   * SFPLOADMACRO scheduling onto the Simple / MAD / Round / Store sub-units (lm6: 6 issue slots per row), which needs
//     a CC-free algorithm (lane flags are global, so predication cannot be pipelined across rows):
//       x' = x & ~1                       (Simple)   LSB cleared: removes the one RNE tie in the flush below
//       y  = x' * 2^-126 + 0              (MAD)      |x| < 1 -> denormal -> flushed to 0 (SFPMAD flushes denormals)
//       k  = exexp(y)                     (Simple)   e - 126 for |x| >= 1, -127 below
//       T  = exman(x) << 7                (Simple x2) hidden one at bit 30
//       m  = T shifted by k               (Round, SFPSHFT2: amount & 31) = T >> (30 - e) for e in [0, 30], T >> 31 = 0
//       u  = 2^-126 * K + x = x + (1 - 2^-24)   (MAD)  negative iff x <= -1 (exact zero -> +0)
//       r  = SFPCAST_sm->2s( {u.sign, m[30:0]} )  (Simple x2) -2^31: m = 0 with sign -> sign-magnitude -0 -> INT_MIN
//     Exact for every finite fp32 whose truncation fits int32: checked over all 2^32 inputs with the bit-exact BH
//     SFPMAD model (host_model/check_trunc.c). Out of range it does not saturate (see the report).
//   * one 32-row pipeline per tile (VectorMode::None) instead of one per 8-row face: the macro pipeline fills once.
//
// Variant ids (TRUNC_VARIANT define):
//   0 baseline   Typecast<in_df, Int32> helper (the op today)
//   1 plain_cc   10-instruction CC sequence, per face (VectorMode::RC)
//   2 lm6        SFPLOADMACRO period-6 schedule, per face (VectorMode::RC, 8 rows per call)
//   3 lm6t       lm6 as one 32-row pipeline per tile (VectorMode::None)
//   4 plain_cct  plain_cc as one 32-row loop per tile (VectorMode::None)

#include <cstdint>

#include "api/compute/common_globals.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#ifdef TRISC_MATH
#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_ops.h"
#include "ckernel_addrmod.h"
#include "cmath_common.h"
#include "sfpi.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif

#define TRUNC_V_BASELINE 0
#define TRUNC_V_PLAIN_CC 1
#define TRUNC_V_LM6 2
#define TRUNC_V_LM6T 3
#define TRUNC_V_PLAIN_CCT 4

#ifdef TRISC_MATH
namespace ckernel::sfpu {

inline void trunc_addr_mod_init() {
    // ADDR_MOD_6: dest += 2 after the access (one SFPU row); ADDR_MOD_7 (dest += 0) is set by the common SFPU init.
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
    math::reset_counters(p_setrwc::SET_ABD_F);
}

// =====================================================================================================================
// 1 / 4. plain_cc — 10 instructions per row:
//   r = 0; [lanes e >= 0]: r = exman(x) << (e - 23); [and x < 0]: r = -r; all lanes; store.
// e <= 30 for |x| < 2^31 so the shift never wraps in range (e = 31 only for -2^31: 2^23 << 8 = 0x80000000, negated
// = itself). Lanes with e < 0 keep r = 0 (they are disabled for the negate too).
// =====================================================================================================================
template <bool APPROXIMATION_MODE>
inline void trunc_plain_cc_init() {
    trunc_addr_mod_init();
}

template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void trunc_plain_cc() {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
        TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_USHORT, 0);  // r = 0
        // e = exp(x) (lanes enabled: e >= 0)
        TTI_SFPEXEXP(
            0, p_sfpu::LREG0, p_sfpu::LREG2, sfpi::SFPEXEXP_MOD1_SET_CC_SGN_EXP | sfpi::SFPEXEXP_MOD1_SET_CC_COMP_EXP);
        TTI_SFPIADD(-23 & 0xfff, p_sfpu::LREG2, p_sfpu::LREG2, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPEXMAN(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);                 // r = 2^23 | mant
        TTI_SFPSHFT(0, p_sfpu::LREG2, p_sfpu::LREG1, 0);                  // r <<= e - 23 (negative: right)
        TTI_SFPSETCC(0, p_sfpu::LREG0, 0, sfpi::SFPSETCC_MOD1_LREG_LT0);  // lanes: e >= 0 && x < 0
        TTI_SFPIADD(
            0, p_sfpu::LCONST_0, p_sfpu::LREG1, sfpi::SFPIADD_MOD1_ARG_2SCOMP_LREG_DST | sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPENCC(0, 0, 0, 0);
        TTI_SFPSTORE(p_sfpu::LREG1, InstrModLoadStore::INT32, ADDR_MOD_6, 0);
    }
}

// =====================================================================================================================
// 2 / 3. lm6 — SFPLOADMACRO schedule, period 6 (6 issued instructions per row), every sub-unit delay counted in issued
// instructions (robust to stalls of the issuing thread).
//
// Row d starts at slot 6d. a = L(d & 1), b = L(2 + (d & 1)); R_T = L4; constants L12 = 2^-126, L13 = K, L14 = ~1.
//
//   slot  | issue                         | scheduled (macro, sub-unit)
//   6d+0  | A: LOADMACRO 0  [a] = x       |
//   6d+1  | EXMAN   R_T = exman(a)        |
//   6d+2  | AND     a &= ~1               |
//   6d+3  | SHFT    R_T <<= 7             | MAD   [a] = L12 * a + 0         (A, delay 2)      y
//   6d+4  | SETSGN  b' = {b'.sgn, a'}     |                                                     (row d-1)
//   6d+5  | B: LOADMACRO 1  [b] = x (+2)  | Simple [a] = exexp(a)          (A, delay 4)      k
//   6d+6  | (A of row d+1)                | Round [a] = R_T >> a          (A, delay 5)      m
//         |                               | MAD   [b] = L12 * L13 + b     (B, delay 0)      u
//   6d+10 | SETSGN  b = {b.sgn, a}        |                                                     (in period d+1)
//   6d+12 |                               | Simple L16 = cast(b)          (B, delay 6)      sm -> two's complement
//   6d+13 |                               | Store  row d <- L16           (B, delay 7)
//
// Residues mod 6 — Load: 0 (A), 5 (B). Simple: EXMAN 1, AND 2, SHFT 3, SETSGN 4, EXEXP 5, CAST 0 (all six).
// Round: SFPSHFT2 at 0, together with CAST, which is allowed because CAST writes L16 and SFPSHFT2 does not.
// MAD: y at 3, u at 0. Store: 1. a is live 6d..6d+10 and reloaded at 6d+12; b 6d+5..6d+12, reloaded at 6d+17; R_T
// 6d+1..6d+6, rewritten at 6d+7; L16 written at 6d+12, stored at 6d+13.
// Templates: 0 SFPMAD (L12 * VB + VC; A sets VB <- a, B sets VC <- b), 1 SFPEXEXP, 2 SFPSHFT2 (VB = R_T, VC <- a),
// 3 SFPCAST (mode 3, VC <- b).
// =====================================================================================================================
namespace trunc_lm {
constexpr uint32_t kRT = p_sfpu::LREG4;
constexpr uint32_t kFp32 = sfpi::SFPLOAD_MOD0_FMT_FP32;

template <int D>
struct Regs {
    static constexpr uint32_t a = D & 1;
    static constexpr uint32_t b = 2 + (D & 1);
};

// One period: row D's issues (D < N) and row D-1's SETSGN.
template <int D, int N>
ALWI void period() {
    constexpr uint32_t a = Regs<D>::a, b = Regs<D>::b;
    if constexpr (D < N) {
        TTI_SFPLOADMACRO((0 << 2) | (a & 3), kFp32, ADDR_MOD_7, (a >> 2));  // A
        TTI_SFPEXMAN(0, a, kRT, 0);                                         // R_T = 2^23 | mant(x)
        TTI_SFPAND(0, p_sfpu::LREG14, a, 0);                                // a &= ~1
        TTI_SFPSHFT(7, 0, kRT, 1);  // R_T <<= 7 (Mod1 = ARG_IMM: shift VD in place by Imm12)
    } else {
        TTI_SFPNOP;
        TTI_SFPNOP;
        TTI_SFPNOP;
        TTI_SFPNOP;
    }
    if constexpr (D >= 1 && D - 1 < N) {
        TTI_SFPSETSGN(0, Regs<D - 1>::a, Regs<D - 1>::b, 0);  // b' = {u.sign, m[30:0]}
    } else {
        TTI_SFPNOP;
    }
    if constexpr (D < N) {
        TTI_SFPLOADMACRO((1 << 2) | (b & 3), kFp32, ADDR_MOD_6, (b >> 2));  // B (dest += 2 after)
    } else {
        TTI_SFPNOP;
    }
}

template <int D, int N>
ALWI void periods() {
    if constexpr (D <= N) {
        period<D, N>();
        periods<D + 1, N>();
    }
}

// N rows, contiguous in DEST (8 per face call, 32 per tile call), then drain: the last row's CAST / store execute
// with the 7th / 8th instruction after the drain period; two more before anything else touches this half of DEST.
template <int N>
ALWI void rows() {
    periods<0, N>();
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
}

inline void write_sequence(uint32_t macro, uint32_t simple, uint32_t mad, uint32_t round, uint32_t store) {
    TT_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad << 8) | simple);
    TT_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store << 8) | round);
    TT_SFPCONFIG(0, 4 + macro, 0);
    TTI_SFPNOP;
}
}  // namespace trunc_lm

template <bool APPROXIMATION_MODE>
inline void trunc_lm6_init() {
    using namespace trunc_lm;
    trunc_addr_mod_init();
    sfpi::vConstIntPrgm0 = 0x00800000;                    // L12 = 2^-126
    sfpi::vConstIntPrgm1 = 0x7E7FFFFF;                    // L13 = (1 - 2^-24) * 2^126   (L12 * L13 = 1 - 2^-24 exactly)
    sfpi::vConstIntPrgm2 = static_cast<int>(0xFFFFFFFE);  // L14 = ~1
    TTI_SFPNOP;

    // Instruction templates (VD = 12 + i writes InstructionTemplate[i]).
    TTI_SFPMAD(p_sfpu::LREG12, p_sfpu::LREG13, p_sfpu::LCONST_0, 12, 0);  // [0] VD = L12 * VB + VC
    TTI_SFPEXEXP(0, 0, 13, 0);                                            // [1] VD = exexp(VC) (debiased, no CC)
    TTI_SFPSHFT2(kRT, 0, 14, sfpi::SFPSHFT2_MOD1_SHFT_LREG);              // [2] VD = R_T shifted by VC
    TTI_SFPCAST(0, 15, 3);                                                // [3] VD = sign-mag <-> two's comp (VC)
    TTI_SFPNOP;

    constexpr uint32_t T0 = 4, T1 = 5, T2 = 6, T3 = 7, STORE = 3, VB_IS_VD = 0x80, TO_L16 = 0x40;
    // Disabled sub-unit: delay 7 with no instruction, landing where that sub-unit has nothing pending (A: store at
    // 6d+8, residue 2; B: round at 6d+13, residue 1).
    constexpr uint32_t off = 7 << 3;
    // Macro 0 (A, at 6d): MAD y d2 (VB <- a); Simple exexp d4 (VC <- a); Round shift d5 (VC <- a).
    write_sequence(0, (4 << 3) | T1, VB_IS_VD | (2 << 3) | T0, (5 << 3) | T2, off);
    // Macro 1 (B, at 6d+5): MAD u d0 (VC <- b); Simple cast d6 (VC <- b) -> L16; Store L16 d7.
    write_sequence(1, TO_L16 | (6 << 3) | T3, (0 << 3) | T0, off, TO_L16 | (7 << 3) | STORE);
    // Misc: StoreMod0 = INT32, UsesLoadMod0ForStore = 0, UnitDelayKind = every sub-unit counts issued instructions.
    TTI_SFPCONFIG(0xF00 | InstrModLoadStore::INT32, 8, 1);
    TTI_SFPNOP;
}

template <bool APPROXIMATION_MODE, int ROWS>
inline void trunc_lm6() {
    trunc_lm::rows<ROWS>();
}

}  // namespace ckernel::sfpu
#endif  // TRISC_MATH

namespace trunc_bench {

using compute_kernel_lib::Dst;
using compute_kernel_lib::to_u32;
using compute_kernel_lib::UnaryOp;

// Float32 / Float16_b DEST value (fp32 DEST) -> Int32, toward zero. VARIANT selects the implementation (not baseline:
// the baseline is compute_kernel_lib::Typecast itself).
template <int VARIANT, Dst Slot = Dst::D0>
struct Trunc : UnaryOp<Trunc<VARIANT, Slot>, Slot> {
    static ALWI void init() {
        if constexpr (VARIANT == TRUNC_V_PLAIN_CC || VARIANT == TRUNC_V_PLAIN_CCT) {
            MATH(SFPU_UNARY_INIT_FN(typecast, ::ckernel::sfpu::trunc_plain_cc_init, (APPROX)));
        } else {
            MATH(SFPU_UNARY_INIT_FN(typecast, ::ckernel::sfpu::trunc_lm6_init, (APPROX)));
        }
    }
    static ALWI void exec_impl(uint32_t slot_offset) {
        if constexpr (VARIANT == TRUNC_V_PLAIN_CC) {
            MATH(SFPU_UNARY_CALL(
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                trunc_plain_cc,
                (APPROX, 8),
                to_u32(Slot) + slot_offset,
                VectorMode::RC));
        } else if constexpr (VARIANT == TRUNC_V_PLAIN_CCT) {
            MATH(SFPU_UNARY_CALL(
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                trunc_plain_cc,
                (APPROX, 32),
                to_u32(Slot) + slot_offset,
                VectorMode::None));
        } else if constexpr (VARIANT == TRUNC_V_LM6) {
            MATH(SFPU_UNARY_CALL(
                DST_SYNC_MODE, DST_ACCUM_MODE, trunc_lm6, (APPROX, 8), to_u32(Slot) + slot_offset, VectorMode::RC));
        } else {
            MATH(SFPU_UNARY_CALL(
                DST_SYNC_MODE, DST_ACCUM_MODE, trunc_lm6, (APPROX, 32), to_u32(Slot) + slot_offset, VectorMode::None));
        }
    }
};

}  // namespace trunc_bench

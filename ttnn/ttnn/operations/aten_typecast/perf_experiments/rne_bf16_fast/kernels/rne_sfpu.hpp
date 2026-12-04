// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// rne_bf16_fast bake-off: implementations of float32 -> bfloat16 round-to-nearest-even (torch x.to(bfloat16)) on the
// fp32 DEST value, as DEST-only eltwise-chain elements. Blackhole only (SFPMUL24, SFPSTOCHRND round-to-zero mode,
// SFPLOADMACRO encodings below are BH).
//
// RAW LLK — helper bypassed: compute_kernel_lib::Typecast<Float32, Float16_b> (-> typecast_tile ->
// calculate_typecast_fp32_to_fp16b, a plain `#pragma GCC unroll 0` loop of 7 SFPU instructions per row). The
// mechanisms exploited here are not reachable through any helper / LLK API:
//   * SFPLOADMACRO scheduling of the round sequence onto the MAD / Simple / Round / Store sub-units (3 or 4 issue
//     slots per row instead of 7 + loop overhead);
//   * SFPMUL24 (MAD sub-unit) to extract the bf16 mantissa field, freeing the Simple sub-unit;
//   * SFPSTOCHRND round-to-zero (Round sub-unit) as the masking step;
//   * the packer's raw (truncating) DEST read (PCK_DEST_RD_CTRL_Read_int8) instead of an SFPU mask.
//
// Variant ids (RNE_VARIANT define, see rne_compute.cpp):
//   0 baseline     Typecast<Float32, Float16_b> helper (the op today)
//   1 packer       no SFPU; the packer's own Float32 -> Float16_b rounding (BH: ties AWAY from zero)
//   2 unroll       the baseline's 7-instruction sequence, `#pragma GCC unroll 8`
//   3 raw6         y = x + 0x7FFF + lsb (6 instructions, unrolled), packer truncates (Read_raw)
//   4 stoch_near   SFPSTOCHRND FP32->FP16B round-to-nearest (ties AWAY from zero), 3 instructions
//   5 m3_rz        SFPLOADMACRO, 3 issue slots / row: MUL24 + AND + IADD + IADD + STOCHRND(RZ), masked fp32 in DEST
//   6 m4_and       SFPLOADMACRO, 4 issue slots / row: MUL24 + AND + IADD + IADD + AND(mask), masked fp32 in DEST
//   7 m3_raw       SFPLOADMACRO, 3 issue slots / row: MUL24 + AND + IADD + IADD, packer truncates (Read_raw)
//   8 m3t_rz       m3_rz as one 32-row pipeline per tile (VectorMode::None) instead of one per 8-row face
//   9 m3t_raw      m3_raw as one 32-row pipeline per tile (packer truncates, Read_raw)

#include <cstdint>

#include "api/compute/common_globals.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#ifdef TRISC_MATH
#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "sfpi.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif

#define RNE_V_BASELINE 0
#define RNE_V_PACKER 1
#define RNE_V_UNROLL 2
#define RNE_V_RAW6 3
#define RNE_V_STOCH_NEAR 4
#define RNE_V_M3_RZ 5
#define RNE_V_M4_AND 6
#define RNE_V_M3_RAW 7
#define RNE_V_M3T_RZ 8   // m3_rz scheduled over the whole tile (one 32-row pipeline instead of four 8-row ones)
#define RNE_V_M3T_RAW 9  // m3_raw scheduled over the whole tile

// Variants whose DEST value is only correct under a truncating packer read.
#define RNE_VARIANT_USES_RAW_PACK(v) ((v) == RNE_V_RAW6 || (v) == RNE_V_M3_RAW || (v) == RNE_V_M3T_RAW)

#ifdef TRISC_MATH
namespace ckernel::sfpu {

// ---- shared init: ADDR_MOD_6 = dest += 2 (the SFPSTORE / LOADMACRO-B advance), counters reset ----------------------
inline void rne_addr_mod_init() {
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
    math::reset_counters(p_setrwc::SET_ABD_F);
}

// ---- 2 unroll: the baseline sequence (calculate_typecast_fp32_to_fp16b) without the loop ---------------------------
template <bool APPROXIMATION_MODE>
inline void rne_unroll_init() {
    rne_addr_mod_init();
    sfpi::vConstIntPrgm0 = 1;
    sfpi::vConstIntPrgm1 = 0x7fff;
    sfpi::vConstIntPrgm2 = 0xffff0000;
}
template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void rne_unroll() {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        TTI_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
        TTI_SFPSHFT((-16) & 0xFFF, p_sfpu::LREG1, p_sfpu::LREG0, 5);                // lreg[0] = lreg[1] >> 16
        TTI_SFPAND(0, p_sfpu::LREG12, p_sfpu::LREG0, 0);                            // lreg[0] &= 1
        TTI_SFPIADD(0, p_sfpu::LREG13, p_sfpu::LREG1, sfpi::SFPIADD_MOD1_CC_NONE);  // lreg[1] += 0x7FFF
        TTI_SFPIADD(0, p_sfpu::LREG0, p_sfpu::LREG1, sfpi::SFPIADD_MOD1_CC_NONE);   // lreg[1] += lreg[0]
        TTI_SFPAND(0, p_sfpu::LREG14, p_sfpu::LREG1, 0);                            // lreg[1] &= 0xFFFF0000
        TTI_SFPSTORE(p_sfpu::LREG1, InstrModLoadStore::FP32, ADDR_MOD_6, 0);
    }
}

// ---- 3 raw6: no mask; the packer's raw read truncates y = x + 0x7FFF + lsb to its high 16 bits ---------------------
template <bool APPROXIMATION_MODE>
inline void rne_raw6_init() {
    rne_addr_mod_init();
    sfpi::vConstIntPrgm0 = 1;
    sfpi::vConstIntPrgm1 = 0x7fff;
}
template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void rne_raw6() {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        TTI_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
        TTI_SFPSHFT((-16) & 0xFFF, p_sfpu::LREG1, p_sfpu::LREG0, 5);                // lreg[0] = lreg[1] >> 16
        TTI_SFPAND(0, p_sfpu::LREG12, p_sfpu::LREG0, 0);                            // lreg[0] &= 1
        TTI_SFPIADD(0, p_sfpu::LREG13, p_sfpu::LREG1, sfpi::SFPIADD_MOD1_CC_NONE);  // lreg[1] += 0x7FFF
        TTI_SFPIADD(0, p_sfpu::LREG0, p_sfpu::LREG1, sfpi::SFPIADD_MOD1_CC_NONE);   // lreg[1] += lreg[0]
        TTI_SFPSTORE(p_sfpu::LREG1, InstrModLoadStore::FP32, ADDR_MOD_6, 0);
    }
}

// ---- 4 stoch_near: SFPSTOCHRND round-to-nearest = ties AWAY from zero (precision-cost option) ----------------------
template <bool APPROXIMATION_MODE>
inline void rne_stoch_near_init() {
    rne_addr_mod_init();
}
template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void rne_stoch_near() {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
        TTI_SFP_STOCH_RND(0, 0, 9, p_sfpu::LREG0, p_sfpu::LREG0, sfpi::SFPSTOCHRND_MOD1_FP32_TO_FP16B);
        TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::FP32, ADDR_MOD_6, 0);
    }
}

// =====================================================================================================================
// SFPLOADMACRO variants. Every DEST row is loaded twice (same address: macro A with ADDR_MOD_7, then macro B with
// ADDR_MOD_6 which advances), into two register streams that alternate per row: a in {L0, L1}, b in {L2, L3}.
//   a: x -> MUL24 upper(x, 0x80) = bits 16..22 of x (the bf16 mantissa field) -> & 1 = lsb      (MAD, Simple)
//   b: x -> + C (Simple, scheduled) -> + a (Simple, explicit SFPIADD) -> [mask] -> store          (Simple, ..., Store)
// All sub-units count delays in issued SFPU instructions (Misc.UnitDelayKind = 0xF), so the schedule below holds
// whatever bubbles the issuing thread leaves. Notation: issue index i; a scheduled op with delay d from the macro at i
// runs after the d-th following issue (concurrently with issue i+d+1).
//
// m3 (3 issues / row): [A(k), B(k), E(k-1)], E(k) = SFPIADD b_k += a_k.
//   i     A(k): load a_k; MUL24 d0 runs at 3k+1 (MAD, 2-cycle latency); AND d2 runs at 3k+3
//   3k+1  B(k): load b_k; IADD C d2 runs at 3k+4; [m3_rz: RZ d4 at 3k+6 -> L16; store L16 d5 at 3k+7]
//                                                  [m3_raw: store b_k d4 at 3k+6]
//   3k+5  E(k): b_k += a_k (explicit; no scheduled Simple op lands on an E slot)
//   Simple sub-unit busy every cycle (AND / IADD C / E). The only Round op (RZ) writes L16, so it may share a cycle
//   with a Simple op (BH rule: one of the two must have VD == 16, the other not). a_k / b_k are reloaded at 3k+6 /
//   3k+7, after their last reads.
// m4 (4 issues / row): [A(k), B(k), E1(k-1), E2(k-1)], E1 = b += a, E2 = b &= 0xFFFF0000;
//   AND d3 at 4k+4, IADD C d3 at 4k+5, E1 4k+6, E2 4k+7, store b_k d6 at 4k+8.
// =====================================================================================================================

#define RNE_LM_A(a) TTI_SFPLOADMACRO((0 << 2) | (a), InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0)
#define RNE_LM_B(b) TTI_SFPLOADMACRO((1 << 2) | (b), InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0)
#define RNE_E_ADD(a, b) TTI_SFPIADD(0, a, b, sfpi::SFPIADD_MOD1_CC_NONE)  // b += a
#define RNE_E_MASK(b) TTI_SFPAND(0, p_sfpu::LREG14, b, 0)                 // b &= 0xFFFF0000

// Sequence byte: bit7 = VB <- macro VD (else VC <- macro VD), bit6 = VD <- L16, [5:3] delay, [2:0] 4 + template / 3
// store
inline void rne_write_sequence(uint32_t macro, uint32_t simple, uint32_t mad, uint32_t round, uint32_t store) {
    TT_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad << 8) | simple);
    TT_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store << 8) | round);
    TT_SFPCONFIG(0, 4 + macro, 0);
}

// MUL24 multiplier register: m3 keeps it in L14, m4 needs L14 for the mask and uses L7 (reloaded per call).
template <int VARIANT>
inline void rne_macro_init() {
    static_assert(VARIANT == RNE_V_M3_RZ || VARIANT == RNE_V_M4_AND || VARIANT == RNE_V_M3_RAW);
    constexpr bool m4 = VARIANT == RNE_V_M4_AND;
    constexpr uint32_t mul_reg = m4 ? p_sfpu::LREG7 : p_sfpu::LREG14;
    rne_addr_mod_init();
    sfpi::vConstIntPrgm0 = 1;
    // m3_rz rounds y' = x + 0x7FFE + lsb with SFPSTOCHRND round-to-zero, which on BH rounds UP when the discarded bits
    // are all ones (documented erratum, part of the functional model): RZ(y') = trunc(y' + 1) = trunc(x + 0x7FFF +
    // lsb).
    sfpi::vConstIntPrgm1 = VARIANT == RNE_V_M3_RZ ? 0x7ffe : 0x7fff;
    if constexpr (m4) {
        sfpi::vConstIntPrgm2 = 0xffff0000;
    } else {
        sfpi::vConstIntPrgm2 = 0x80;
    }
    TTI_SFPNOP;

    // Instruction templates (VD 12..15 captures the instruction as template VD-12).
    TTI_SFPMUL24(mul_reg, 0, 9, 12, 1);                                       // T0: VD = (mant(VB)*0x80)>>23
    TTI_SFPAND(0, p_sfpu::LREG12, 13, 0);                                     // T1: VD = VB & 1
    TTI_SFPIADD(0, p_sfpu::LREG13, 14, sfpi::SFPIADD_MOD1_CC_NONE);           // T2: VD = VB + C
    TTI_SFP_STOCH_RND(2, 0, 9, 0, 15, sfpi::SFPSTOCHRND_MOD1_FP32_TO_FP16B);  // T3: VD = RZ_bf16(VC)
    TTI_SFPNOP;

    constexpr uint32_t T0 = 4, T1 = 5, T2 = 6, T3 = 7, STORE = 3, VB_IS_VD = 0x80, TO_L16 = 0x40;
    if constexpr (VARIANT == RNE_V_M3_RZ) {
        // A: MUL24 d0, AND d2.   B: IADD d2, RZ d4 -> L16 (VC <- b), store L16 d5.
        rne_write_sequence(0, VB_IS_VD | (2 << 3) | T1, VB_IS_VD | (0 << 3) | T0, 0, 0);
        rne_write_sequence(1, VB_IS_VD | (2 << 3) | T2, 0, TO_L16 | (4 << 3) | T3, TO_L16 | (5 << 3) | STORE);
    } else if constexpr (VARIANT == RNE_V_M3_RAW) {
        // A: MUL24 d0, AND d2.   B: IADD d2, store b d4.
        rne_write_sequence(0, VB_IS_VD | (2 << 3) | T1, VB_IS_VD | (0 << 3) | T0, 0, 0);
        rne_write_sequence(1, VB_IS_VD | (2 << 3) | T2, 0, 0, (4 << 3) | STORE);
    } else {
        // A: MUL24 d0, AND d3.   B: IADD d3, store b d6.
        rne_write_sequence(0, VB_IS_VD | (3 << 3) | T1, VB_IS_VD | (0 << 3) | T0, 0, 0);
        rne_write_sequence(1, VB_IS_VD | (3 << 3) | T2, 0, 0, (6 << 3) | STORE);
    }
    // Misc: StoreMod0 = FP32, UsesLoadMod0ForStore = {0, 0}, UnitDelayKind = all sub-units count issued instructions.
    TTI_SFPCONFIG(0xF00 | InstrModLoadStore::FP32, 8, 1);
    TTI_SFPNOP;
}

template <int VARIANT>
inline void rne_macro_face() {
    if constexpr (VARIANT == RNE_V_M4_AND) {
        TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_USHORT, 0x80);
        // row 0
        RNE_LM_A(0);
        RNE_LM_B(2);
        TTI_SFPNOP;
        TTI_SFPNOP;
        RNE_LM_A(1);
        RNE_LM_B(3);
        RNE_E_ADD(0, 2);
        RNE_E_MASK(2);  // row 1, finish row 0
        RNE_LM_A(0);
        RNE_LM_B(2);
        RNE_E_ADD(1, 3);
        RNE_E_MASK(3);  // row 2, finish row 1
        RNE_LM_A(1);
        RNE_LM_B(3);
        RNE_E_ADD(0, 2);
        RNE_E_MASK(2);
        RNE_LM_A(0);
        RNE_LM_B(2);
        RNE_E_ADD(1, 3);
        RNE_E_MASK(3);
        RNE_LM_A(1);
        RNE_LM_B(3);
        RNE_E_ADD(0, 2);
        RNE_E_MASK(2);
        RNE_LM_A(0);
        RNE_LM_B(2);
        RNE_E_ADD(1, 3);
        RNE_E_MASK(3);
        RNE_LM_A(1);
        RNE_LM_B(3);
        RNE_E_ADD(0, 2);
        RNE_E_MASK(2);  // row 7, finish row 6
        TTI_SFPNOP;
        TTI_SFPNOP;
        RNE_E_ADD(1, 3);
        RNE_E_MASK(3);  // finish row 7
        TTI_SFPNOP;
        TTI_SFPNOP;  // drain: store(7)
    } else {
        RNE_LM_A(0);
        RNE_LM_B(2);
        TTI_SFPNOP;
        RNE_LM_A(1);
        RNE_LM_B(3);
        RNE_E_ADD(0, 2);
        RNE_LM_A(0);
        RNE_LM_B(2);
        RNE_E_ADD(1, 3);
        RNE_LM_A(1);
        RNE_LM_B(3);
        RNE_E_ADD(0, 2);
        RNE_LM_A(0);
        RNE_LM_B(2);
        RNE_E_ADD(1, 3);
        RNE_LM_A(1);
        RNE_LM_B(3);
        RNE_E_ADD(0, 2);
        RNE_LM_A(0);
        RNE_LM_B(2);
        RNE_E_ADD(1, 3);
        RNE_LM_A(1);
        RNE_LM_B(3);
        RNE_E_ADD(0, 2);
        TTI_SFPNOP;
        TTI_SFPNOP;
        RNE_E_ADD(1, 3);
        TTI_SFPNOP;
        TTI_SFPNOP;
        TTI_SFPNOP;  // drain: RZ(7) / store(7)
    }
}

// m3 over a whole tile (32 rows, VectorMode::None): one software pipeline, the 4-face DEST advance (two SETRWC +8
// after every 8 rows, as _llk_math_eltwise_sfpu_inc_dst_face_addr_) issued between rows. SETRWC is not an SFPU
// instruction, so it neither counts toward the instruction-counted delays nor disturbs the schedule; scheduled stores
// use the address captured at their SFPLOADMACRO. Saves 3 of the 4 per-face prologue / epilogue drains.
template <int R>
inline __attribute__((always_inline)) void rne_m3_tile_rows() {
    if constexpr (R < 32) {
        if constexpr (R > 0 && (R % 8) == 0) {
            TTI_SETRWC(p_setrwc::CLR_NONE, p_setrwc::CR_D, 8, 0, 0, p_setrwc::SET_D);
            TTI_SETRWC(p_setrwc::CLR_NONE, p_setrwc::CR_D, 8, 0, 0, p_setrwc::SET_D);
        }
        constexpr int a = R & 1, b = 2 + (R & 1);
        constexpr int pa = (R + 1) & 1, pb = 2 + ((R + 1) & 1);  // the previous row's registers
        RNE_LM_A(a);
        RNE_LM_B(b);
        if constexpr (R == 0) {
            TTI_SFPNOP;
        } else {
            RNE_E_ADD(pa, pb);
        }
        rne_m3_tile_rows<R + 1>();
    }
}

template <int VARIANT>
inline void rne_macro_tile() {
    static_assert(VARIANT == RNE_V_M3_RZ || VARIANT == RNE_V_M3_RAW);
    rne_m3_tile_rows<0>();
    TTI_SFPNOP;
    TTI_SFPNOP;
    RNE_E_ADD(1, 3);  // row 31
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;  // drain: RZ(31) / store(31)
}

template <bool APPROXIMATION_MODE, int VARIANT>
inline void rne_macro_init_t() {
    rne_macro_init<VARIANT>();
}
template <bool APPROXIMATION_MODE, int ITERATIONS, int VARIANT>
inline void rne_macro() {
    static_assert(ITERATIONS == 8, "the macro schedule is written for one 8-row face per call");
    rne_macro_face<VARIANT>();
}
template <bool APPROXIMATION_MODE, int VARIANT>
inline void rne_macro_tile_t() {
    rne_macro_tile<VARIANT>();
}

}  // namespace ckernel::sfpu
#endif  // TRISC_MATH

namespace rne_bench {

using compute_kernel_lib::Dst;
using compute_kernel_lib::to_u32;
using compute_kernel_lib::UnaryOp;

template <int VARIANT, Dst Slot = Dst::D0>
struct Rne : UnaryOp<Rne<VARIANT, Slot>, Slot> {
    static ALWI void init() {
        if constexpr (VARIANT == RNE_V_UNROLL) {
            MATH(SFPU_UNARY_INIT_FN(typecast, ::ckernel::sfpu::rne_unroll_init, (APPROX)));
        } else if constexpr (VARIANT == RNE_V_RAW6) {
            MATH(SFPU_UNARY_INIT_FN(typecast, ::ckernel::sfpu::rne_raw6_init, (APPROX)));
        } else if constexpr (VARIANT == RNE_V_STOCH_NEAR) {
            MATH(SFPU_UNARY_INIT_FN(typecast, ::ckernel::sfpu::rne_stoch_near_init, (APPROX)));
        } else if constexpr (VARIANT == RNE_V_M3T_RZ) {
            MATH(SFPU_UNARY_INIT_FN(typecast, ::ckernel::sfpu::rne_macro_init_t, (APPROX, RNE_V_M3_RZ)));
        } else if constexpr (VARIANT == RNE_V_M3T_RAW) {
            MATH(SFPU_UNARY_INIT_FN(typecast, ::ckernel::sfpu::rne_macro_init_t, (APPROX, RNE_V_M3_RAW)));
        } else {
            MATH(SFPU_UNARY_INIT_FN(typecast, ::ckernel::sfpu::rne_macro_init_t, (APPROX, VARIANT)));
        }
    }
    static ALWI void exec_impl(uint32_t slot_offset) {
        if constexpr (VARIANT == RNE_V_UNROLL) {
            MATH(SFPU_UNARY_CALL(
                DST_SYNC_MODE, DST_ACCUM_MODE, rne_unroll, (APPROX, 8), to_u32(Slot) + slot_offset, VectorMode::RC));
        } else if constexpr (VARIANT == RNE_V_RAW6) {
            MATH(SFPU_UNARY_CALL(
                DST_SYNC_MODE, DST_ACCUM_MODE, rne_raw6, (APPROX, 8), to_u32(Slot) + slot_offset, VectorMode::RC));
        } else if constexpr (VARIANT == RNE_V_STOCH_NEAR) {
            MATH(SFPU_UNARY_CALL(
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                rne_stoch_near,
                (APPROX, 8),
                to_u32(Slot) + slot_offset,
                VectorMode::RC));
        } else if constexpr (VARIANT == RNE_V_M3T_RZ) {
            MATH(SFPU_UNARY_CALL(
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                rne_macro_tile_t,
                (APPROX, RNE_V_M3_RZ),
                to_u32(Slot) + slot_offset,
                VectorMode::None));
        } else if constexpr (VARIANT == RNE_V_M3T_RAW) {
            MATH(SFPU_UNARY_CALL(
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                rne_macro_tile_t,
                (APPROX, RNE_V_M3_RAW),
                to_u32(Slot) + slot_offset,
                VectorMode::None));
        } else {
            MATH(SFPU_UNARY_CALL(
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                rne_macro,
                (APPROX, 8, VARIANT),
                to_u32(Slot) + slot_offset,
                VectorMode::RC));
        }
    }
};

}  // namespace rne_bench

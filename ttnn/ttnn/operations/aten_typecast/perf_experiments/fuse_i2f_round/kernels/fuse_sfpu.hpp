// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// fuse_i2f_round bake-off: int32 -> bfloat16 (torch's two roundings: int -> fp32 RNE, then fp32 -> bf16 RNE) as ONE
// DEST-only chain element: one load and one store per row, one init per core (a uniform SFPU cohort). Blackhole only.
//
// RAW LLK — helpers bypassed: compute_kernel_lib::Typecast<Int32, Float32> (calculate_typecast_int32_to_fp32, LLK
// SFPLOADMACRO, 4 issue slots / row) followed by the round's fp32 -> bf16 element (m3t_rz, 3 issue slots / row). Two
// elements = two inits per DEST group (both program LREG12 / the load-macro templates, so the chain cannot hoist them)
// and two DEST round trips. The fused element keeps the value in LRegs between the two roundings and schedules the
// whole per-row sequence on one SFPLOADMACRO configuration; no helper or LLK API composes two SFPU conversions in
// registers, nor exposes SFPLOADMACRO scheduling.
//
// The algorithm (per lane, v = the Int32 DEST value):
//   t  = |v|                       SFPABS (int)          (|INT_MIN| = 0x80000000: sign-magnitude -0)
//   f  = SignMag32ToFp32(t)        SFPCAST, RNE          first rounding (int -> fp32), magnitude
//   G  = RN(f * 65537 - 0)         SFPMAD                Veltkamp split, s = 16 (2^16 + 1)
//   D  = RN(G - f)                 SFPMAD
//   H  = RN(G - D)                 SFPMAD                second rounding: f to 8 significant bits, ties to even
//   o  = {sign(v), H}              SFPSETSGN
//   o  = L[H >> 31] + o            SFPSHFT2 + SFPMAD (INDIRECT_VA, L0 = 0.0, L1 = -2^31): INT_MIN -> -2^31
// Exactness: H == RNE_bf16(f) for every f = fp32(|v|), |v| < 2^31 (host_model/check_algos.py, exhaustive; the MADs
// here only multiply / add with one rounding each, which the SFPMAD does exactly as IEEE for normal operands).
// INT_MIN: t = -0 -> f = -0.0 -> G = -0*C + -0 = -0 -> D = -0 - -0 = +0 -> H = -0 - +0 = -0: H's sign bit is the
// INT_MIN flag (v = 0 gives H = +0). Every other v gives H >= 1 (sign bit 0).
//
// Variants (FUSE_VARIANT, see fuse_compute.cpp):
//   2 fused_plain : the algorithm as plain SFPU instructions, one row at a time, VectorMode::RC (one call per face).
//   3 fused_lm6   : SFPLOADMACRO-scheduled, period 6 issue slots / row, one 32-row pipeline per tile
//                   (VectorMode::None). 2 macros, 4 templates (cast, G - x, setsgn, indirect fix); ABS, G, H, SHFT2
//                   explicit. 6 is the floor for this op set: 8 ops, at most 4 templates, each macro 1 load slot.

#include <cstdint>
#include <utility>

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

namespace ckernel::sfpu {
namespace fi2b {

constexpr uint32_t kMadNegC = 2;             // SFPMAD_MOD1_NEGATE_VC
constexpr uint32_t kMadIndirectA = 4;        // SFPMAD_MOD1_INDIRECT_VA
constexpr uint32_t kShift = p_sfpu::LREG12;  // -31 (int): SFPSHFT2 by register -> logical right shift by 31
constexpr uint32_t kSplit = p_sfpu::LREG13;  // 65537.0f

inline void common_init() {
    // ADDR_MOD_6: dest += 2 after the access (one SFPU row); ADDR_MOD_7 (dest += 0) is set by the SFPU init.
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
    math::reset_counters(p_setrwc::SET_ABD_F);
    sfpi::vConstIntPrgm0 = -31;
    sfpi::vConstFloatPrgm1 = 65537.0f;
    TTI_SFPNOP;
}

// L0 = 0.0, L1 = -2^31: the INT_MIN fix-up addends, picked by L7 (= H >> 31) through SFPMAD's indirect VA.
inline void load_fix_constants() {
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_USHORT, 0);
    TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_FLOATB, 0xcf00);
}

}  // namespace fi2b

// ---- 2 fused_plain --------------------------------------------------------------------------------------------------
template <bool APPROXIMATION_MODE>
inline void fi2b_plain_init() {
    fi2b::common_init();
}

template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void fi2b_plain() {
    using namespace fi2b;
    constexpr uint32_t a = p_sfpu::LREG2, b = p_sfpu::LREG3, G = p_sfpu::LREG4;
    load_fix_constants();
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        TTI_SFPLOAD(a, InstrModLoadStore::INT32, ADDR_MOD_7, 0);  // v
        TTI_SFPABS(0, a, b, 0);                                   // t = |v| (int)
        TTI_SFPCAST(b, b, 0);                                     // f = fp32(t), RNE
        TTI_SFPMAD(b, kSplit, p_sfpu::LCONST_0, G, kMadNegC);     // G = f * 65537 - 0
        TTI_SFPMAD(G, p_sfpu::LCONST_1, b, b, kMadNegC);          // D = G - f
        TTI_SFPMAD(G, p_sfpu::LCONST_1, b, b, kMadNegC);          // H = G - D
        TTI_SFPNOP;                                               // SFPSHFT2 reads H: not covered by auto-stall
        TTI_SFPSHFT2(b, kShift, p_sfpu::LREG7, sfpi::SFPSHFT2_MOD1_SHFT_LREG);  // L7 = H >> 31 (INT_MIN flag)
        TTI_SFPSETSGN(0, b, a, 0);                                              // o = {sign(v), H}
        TTI_SFPMAD(0, p_sfpu::LCONST_1, a, a, kMadIndirectA);                   // o = L[L7] + o
        TTI_SFPSTORE(a, InstrModLoadStore::FP32, ADDR_MOD_6, 0);
    }
}

// ---- 3 fused_lm6 ----------------------------------------------------------------------------------------------------
// Period P = 6 issue slots per row; row k's ops at slot 6k + offset (scheduled ops run concurrently with the issue at
// that slot; all sub-units count delays in issued SFPU instructions, so the schedule survives issue stalls):
//
//   off | issue (explicit)              | scheduled                          | unit
//    0  | LMB: [b] = v   (dest += 2)    |                                    | load
//    1  | ABS  b = |b|                  |                                    | Simple
//    2  |                               | cast  [b] = fp32(b)     (LMB, d1)  | Simple
//    3  | MAD  G = b * 65537 - 0        |                                    | MAD
//    5  |                               | D     [b] = G - b       (LMB, d4)  | MAD
//    8  | MAD  H = G - b                |                                    | MAD
//   10  | SHFT2 L7 = H >> 31            |                                    | Round
//   11  | LMA: [a] = v   (offset -4)    |                                    | load
//   12  |                               | setsgn [a] = {sign a, H} (LMA, d0) | Simple
//   13  |                               | fix   [a] = L[L7] + a   (LMA, d1)  | MAD
//   15  |                               | store [a] -> row k      (LMA, d3)  | Store
//
// Residues mod 6: issue {0,1,3,2,4,5} (one instruction per slot); Simple {1,2,0}; Round {4} (never with a Simple op:
// neither writes L16); MAD {3,5,2,1}. Registers: b alternates L2 / L3 (live 0..8), a = L4 (live 11..15), G = L5
// (3..8), H = L6 (8..12), L7 (10..13): each fixed register is rewritten by the next row only after its last read.
// MAD results are read >= 2 slots later. LMB advances the Dst RWC by 2 per row; LMA addresses row k relative to it:
// at slot 6k + 11, rows 0..min(k+1, N-1) have advanced the RWC, so the offset is 2k - 2 * min(k + 2, N).
namespace fi2b {
constexpr uint32_t kA = p_sfpu::LREG4;
constexpr uint32_t kG = p_sfpu::LREG5;
constexpr uint32_t kH = p_sfpu::LREG6;
constexpr uint32_t kB(int k) { return (k & 1) ? p_sfpu::LREG3 : p_sfpu::LREG2; }

template <int S, int N>
ALWI void lm6_slot() {
    constexpr int r = S % 6;
    if constexpr (r == 0) {
        constexpr int k = S / 6;
        if constexpr (k < N) {
            constexpr uint32_t b = kB(k);
            TTI_SFPLOADMACRO((0 << 2) | (b & 3), InstrModLoadStore::INT32, ADDR_MOD_6, (b >> 2));
        } else {
            TTI_SFPNOP;
        }
    } else if constexpr (r == 1) {
        constexpr int k = (S - 1) / 6;
        if constexpr (k < N) {
            TTI_SFPABS(0, kB(k), kB(k), 0);
        } else {
            TTI_SFPNOP;
        }
    } else if constexpr (r == 2) {
        if constexpr (S >= 8 && (S - 8) / 6 < N) {
            constexpr int k = (S - 8) / 6;
            TTI_SFPMAD(kG, p_sfpu::LCONST_1, kB(k), kH, kMadNegC);  // H = G - D
        } else {
            TTI_SFPNOP;
        }
    } else if constexpr (r == 3) {
        constexpr int k = (S - 3) / 6;
        if constexpr (k < N) {
            TTI_SFPMAD(kB(k), kSplit, p_sfpu::LCONST_0, kG, kMadNegC);  // G = f * 65537 - 0
        } else {
            TTI_SFPNOP;
        }
    } else if constexpr (r == 4) {
        if constexpr (S >= 10 && (S - 10) / 6 < N) {
            TTI_SFPSHFT2(kH, kShift, p_sfpu::LREG7, sfpi::SFPSHFT2_MOD1_SHFT_LREG);  // L7 = H >> 31
        } else {
            TTI_SFPNOP;
        }
    } else {
        if constexpr (S >= 11 && (S - 11) / 6 < N) {
            constexpr int k = (S - 11) / 6;
            constexpr int advanced = (k + 2 < N) ? (k + 2) : N;
            constexpr int offset = 2 * k - 2 * advanced;
            TTI_SFPLOADMACRO(
                (1 << 2) | (kA & 3), InstrModLoadStore::INT32, ADDR_MOD_7, ((offset & 0x3FF) & ~1) | (kA >> 2));
        } else {
            TTI_SFPNOP;
        }
    }
}

template <int N, int... Ss>
ALWI void lm6_slots(std::integer_sequence<int, Ss...>) {
    (lm6_slot<Ss, N>(), ...);
}
}  // namespace fi2b

template <bool APPROXIMATION_MODE>
inline void fi2b_lm6_init() {
    using namespace fi2b;
    common_init();
    // Instruction templates (VD = 12 + i writes InstructionTemplate[i]).
    TTI_SFPCAST(0, 12, 0);                                  // T0: VD = fp32(VC)            (VC <- macro VD)
    TTI_SFPMAD(kG, p_sfpu::LCONST_1, 0, 13, kMadNegC);      // T1: VD = G * 1 - VC          (VC <- macro VD)
    TTI_SFPSETSGN(0, kH, 14, 0);                            // T2: VD = {sign VB, H}        (VB <- macro VD)
    TTI_SFPMAD(0, p_sfpu::LCONST_1, 0, 15, kMadIndirectA);  // T3: VD = L[L7] * 1 + VC      (VC <- macro VD)
    TTI_SFPNOP;

    // Sequence byte per sub-unit: bit7 = VB <- macro VD (else VC), bit6 = VD <- L16, [5:3] delay, [2:0] 4 + template
    // (3 = store). Unused sub-units: 0 (delay 0, nothing scheduled: cancels nothing).
    constexpr uint32_t T0 = 4, T1 = 5, T2 = 6, T3 = 7, STORE = 3, VB_IS_VD = 0x80;
    {
        // Macro 0 (LMB): cast at d1, D at d4.
        constexpr uint32_t simple_bits = (1 << 3) | T0;
        constexpr uint32_t mad_bits = (4 << 3) | T1;
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, 0);
        TTI_SFPCONFIG(0, 4 + 0, 0);
    }
    {
        // Macro 1 (LMA): setsgn at d0, fix at d1, store [a] at d3.
        constexpr uint32_t simple_bits = VB_IS_VD | (0 << 3) | T2;
        constexpr uint32_t mad_bits = (1 << 3) | T3;
        constexpr uint32_t store_bits = (3 << 3) | STORE;
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | 0);
        TTI_SFPCONFIG(0, 4 + 1, 0);
    }
    // Misc: StoreMod0 = FP32, UsesLoadMod0ForStore = 0, UnitDelayKind = all four sub-units count issued instructions.
    TTI_SFPCONFIG(0xF00 | InstrModLoadStore::FP32, 8, 1);
    TTI_SFPNOP;
}

template <bool APPROXIMATION_MODE>
inline void fi2b_lm6_tile() {
    using namespace fi2b;
    constexpr int N = 32;  // rows of 32 lanes in one 32x32 tile (fp32 Dst), contiguous at +2 each
    load_fix_constants();
    // Slots 0 .. 6(N-1) + 11 (the last LMA), then 3 issues for the last row's store delay and 2 of margin.
    lm6_slots<N>(std::make_integer_sequence<int, 6 * (N - 1) + 12>{});
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
}

}  // namespace ckernel::sfpu
#endif  // TRISC_MATH

namespace fuse_bench {

using compute_kernel_lib::Dst;
using compute_kernel_lib::to_u32;
using compute_kernel_lib::UnaryOp;

// Int32 DEST -> fp32 DEST holding torch's int32 -> bfloat16 value (exact in the Float16_b pack).
template <int IMPL, Dst Slot = Dst::D0>
struct I2fRneBf16 : UnaryOp<I2fRneBf16<IMPL, Slot>, Slot> {
    // IMPL 2 = fused_plain, anything else = fused_lm6 (kernel_main is not a template: every branch is instantiated).
    static ALWI void init() {
        if constexpr (IMPL == 2) {
            MATH(SFPU_UNARY_INIT_FN(typecast, ::ckernel::sfpu::fi2b_plain_init, (APPROX)));
        } else {
            MATH(SFPU_UNARY_INIT_FN(typecast, ::ckernel::sfpu::fi2b_lm6_init, (APPROX)));
        }
    }
    static ALWI void exec_impl(uint32_t slot_offset) {
        if constexpr (IMPL == 2) {
            MATH(SFPU_UNARY_CALL(
                DST_SYNC_MODE, DST_ACCUM_MODE, fi2b_plain, (APPROX, 8), to_u32(Slot) + slot_offset, VectorMode::RC));
        } else {
            MATH(SFPU_UNARY_CALL(
                DST_SYNC_MODE, DST_ACCUM_MODE, fi2b_lm6_tile, (APPROX), to_u32(Slot) + slot_offset, VectorMode::None));
        }
    }
};

}  // namespace fuse_bench

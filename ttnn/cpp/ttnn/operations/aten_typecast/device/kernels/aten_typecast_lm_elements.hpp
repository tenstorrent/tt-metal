// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// aten_typecast — the SFPLOADMACRO chain elements of the rounding recipes (Perf 1). Blackhole only.
//
// Each element derives compute_kernel_lib::UnaryOp<Derived, Slot> (chain.inl, "CRTP bases"), so it composes inside one
// eltwise_chain between CopyTile and PackTile: the chain owns the DEST groups, the CB lifecycle, the unpack / pack
// reconfig and the init emission (hoisted once per core when the element is the chain's only SFPU element; re-emitted
// per DEST group when it shares the chain with another SFPU element, as TruncInt32 does before WrapInt).
//
//   RneBf16     f32 -> bf16 RNE                    (recipe rne_bf16)              replaces Typecast<Float32, Float16_b>
//   TruncInt32  f32 / bf16 -> int32, toward zero   (trunc, trunc_wrap16/8/u8)    replaces Typecast<F, Int32>
//   I2fRneBf16  int32 -> f32 -> bf16, two RNEs     (i2f_rne_bf16)                replaces Typecast<I32,F32> + rne
//   E4m3        f32 / bf16 -> float8_e4m3fn        (e4m3)                        replaces the R4 sfpi element
//   I2fE4m3     int32 -> f32 -> float8_e4m3fn      (i2f_e4m3)                    replaces Typecast<I32,F32> + e4m3
//
// RAW LLK — helper bypass justification (measured, BH p150b, Tracy DEVICE KERNEL DURATION; changelog "Perf 1"):
// compute_kernel_lib::Typecast<Float32, Float16_b> / <Float32|Float16_b, Int32> / <Int32, Float32> run the LLK
// typecast loops (calculate_typecast_fp32_to_fp16b: 7 SFPU instructions per row, no load macro since #46751;
// calculate_typecast_fp32_to_int32: 16 CC-predicated instructions per row), and a two-element chain re-emits both
// inits every DEST group and makes two DEST round trips. None of that can reach what these elements use:
//   * SFPLOADMACRO scheduling: the SFPU's load / Simple / MAD / Round / Store sub-units run in parallel across rows
//     (3-7 issue slots per row instead of 7-25 serial instructions), one 32-row pipeline per tile (VectorMode::None);
//   * CC-free algorithms (lane predication cannot be pipelined across rows): SFPMAD magic-number rounding (BH SFPMAD
//     rounds to nearest even exactly — every float32 |x| <= 464 checked on device for e4m3), a Veltkamp split for the
//     second rounding of int -> bf16, a denormal-flush multiply for truncation, SFPMUL24 for the bf16 lsb, and the BH
//     SFP_STOCH_RND round-to-zero mode, which rounds UP when the discarded 16 bits are all ones (documented erratum,
//     part of the BH functional model) as the bf16 mask;
//   * two conversions fused in registers under one init (int -> f32 -> bf16 / e4m3).
// SFPU ns per tile, helper / previous element -> this element (single-core compute benches):
//   rne_bf16 241 -> 85; trunc 401 -> 155; i2f + rne_bf16 248 -> 156; e4m3 893 -> 164; i2f + e4m3 327 -> 182.
// Whole op: (2,3,64,512) bf16 -> f8 3.86 -> 2.57 us, f32 -> f8 4.78 -> 3.71, int32 -> f8 5.02 -> 3.69; (1,128,1024)
// f32 -> bf16 2.82 -> 2.58; (2,3,64,512) bf16 -> int32 3.70 -> 3.47; (3,50,200) int32 -> bf16 2.46 -> 2.15.
// Every algorithm was checked exhaustively on a bit-exact host model of the BH SFPU (perf_experiments/*/host_model)
// and on device against torch (every bf16 pattern, ties, boundaries, random fp32 / int32): exact inside the op's
// contract. Out of contract: TruncInt32 does not saturate (torch leaves out-of-range float -> int undefined);
// E4m3 / I2fE4m3 give NaN above 464 (the Float16_b packer writes it as inf), as before.
// Code and its proofs: ttnn/ttnn/operations/aten_typecast/perf_experiments/{rne_bf16_fast, trunc_fast,
// fuse_i2f_round, e4m3_loadmacro}/.
//
// Load-macro conventions shared by every element below:
//   * init() programs ADDR_MOD_6 (dest += 2 per SFPU row), the programmable constants L12..L14, the instruction
//     templates (an instruction with VD = 12 + i is captured as template i), the macro sequences (SFPCONFIG 4 + m)
//     and the Misc word (SFPCONFIG 8: store format, every sub-unit delay counted in issued SFPU instructions, so a
//     schedule holds whatever bubbles the issuing thread leaves);
//   * exec runs one tile (32 rows) per call; the tail NOPs drain the last row's scheduled store before anything else
//     touches this half of DEST.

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
namespace aten_typecast_lm {

constexpr uint32_t kTileRows = 32;  // SFPU rows of one 32x32 fp32 / int32 tile in DEST, contiguous at +2 each
constexpr uint32_t kFp32 = sfpi::SFPLOAD_MOD0_FMT_FP32;
constexpr uint32_t kMadNegA = 1;       // SFPMAD_MOD1_NEGATE_VA
constexpr uint32_t kMadNegC = 2;       // SFPMAD_MOD1_NEGATE_VC
constexpr uint32_t kMadIndirectA = 4;  // SFPMAD_MOD1_INDIRECT_VA
constexpr uint32_t kAndUseVB = 1;      // SFPAND_MOD1_USE_VB (BH: 3-operand AND)
// Macro sequence byte: bit7 = VB <- macro VD (else VC), bit6 = VD <- L16, [5:3] delay, [2:0] 4 + template / 3 = store.
constexpr uint32_t T0 = 4, T1 = 5, T2 = 6, T3 = 7, STORE = 3, VB_IS_VD = 0x80, TO_L16 = 0x40;
constexpr uint32_t kOff = 7 << 3;  // a disabled sub-unit: delay 7, landing where that sub-unit has nothing pending

inline void addr_mod_init() {
    // ADDR_MOD_6: dest += 2 after the access (one SFPU row); ADDR_MOD_7 (dest += 0) is set by the common SFPU init.
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
    math::reset_counters(p_setrwc::SET_ABD_F);
}

inline void write_sequence(uint32_t macro, uint32_t simple, uint32_t mad, uint32_t round, uint32_t store) {
    TT_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad << 8) | simple);
    TT_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store << 8) | round);
    TT_SFPCONFIG(0, 4 + macro, 0);
    TTI_SFPNOP;
}

}  // namespace aten_typecast_lm

// =====================================================================================================================
// RneBf16 — f32 -> bf16, round to nearest even, held as masked fp32 (the Float16_b pack is then exact).
//   y = x + 0x7FFE + lsb (lsb = bit 16 of x), then SFP_STOCH_RND round-to-zero to bf16, which on BH rounds UP when the
//   discarded 16 bits are all ones: RZ(y) = trunc(x + 0x7FFF + lsb) = RNE_bf16(x) for every finite x.
// Two register streams per row, alternating per row: a in {L0, L1}, b in {L2, L3}; every DEST row loaded twice.
//   A(k): load a_k; MUL24 (MAD) at d0: a = bits 16..22 of x (the bf16 mantissa field); AND 1 (Simple) at d2 -> lsb
//   B(k): load b_k (dest += 2); IADD C (Simple) at d2; RZ (Round) at d4 -> L16; store L16 at d5
//   E(k): explicit SFPIADD b_k += a_k, issued in row k+1's slot.
// 3 issue slots per row [A(k), B(k), E(k-1)]; the Simple sub-unit is busy every slot (AND / IADD C / E). RZ writes L16
// so it may share a cycle with a Simple op. Proof + menu: perf_experiments/rne_bf16_fast (variant m3t_rz).
// =====================================================================================================================
template <bool APPROXIMATION_MODE>
inline void aten_typecast_rne_bf16_init() {
    using namespace aten_typecast_lm;
    addr_mod_init();
    sfpi::vConstIntPrgm0 = 1;       // L12: the lsb mask
    sfpi::vConstIntPrgm1 = 0x7ffe;  // L13: 0x7FFF - 1, the RZ erratum supplies the + 1
    sfpi::vConstIntPrgm2 = 0x80;    // L14: MUL24 multiplier (mantissa << 7 -> bits 16..22 land at 23..29)
    TTI_SFPNOP;
    TTI_SFPMUL24(p_sfpu::LREG14, 0, 9, 12, 1);                                // T0: VD = (mant(VB)*0x80)>>23
    TTI_SFPAND(0, p_sfpu::LREG12, 13, 0);                                     // T1: VD = VB & 1
    TTI_SFPIADD(0, p_sfpu::LREG13, 14, sfpi::SFPIADD_MOD1_CC_NONE);           // T2: VD = VB + C
    TTI_SFP_STOCH_RND(2, 0, 9, 0, 15, sfpi::SFPSTOCHRND_MOD1_FP32_TO_FP16B);  // T3: VD = RZ_bf16(VC)
    TTI_SFPNOP;
    // A: MUL24 d0, AND d2.   B: IADD d2, RZ d4 -> L16 (VC <- b), store L16 d5.
    TT_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, ((VB_IS_VD | (0 << 3) | T0) << 8) | (VB_IS_VD | (2 << 3) | T1));
    TT_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, 0);
    TT_SFPCONFIG(0, 4 + 0, 0);
    TT_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (0 << 8) | (VB_IS_VD | (2 << 3) | T2));
    TT_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, ((TO_L16 | (5 << 3) | STORE) << 8) | (TO_L16 | (4 << 3) | T3));
    TT_SFPCONFIG(0, 4 + 1, 0);
    // Misc: StoreMod0 = FP32, UsesLoadMod0ForStore = 0, UnitDelayKind = every sub-unit counts issued instructions.
    TTI_SFPCONFIG(0xF00 | InstrModLoadStore::FP32, 8, 1);
    TTI_SFPNOP;
}

#define ATEN_TYPECAST_RNE_A(a) TTI_SFPLOADMACRO((0 << 2) | (a), InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0)
#define ATEN_TYPECAST_RNE_B(b) TTI_SFPLOADMACRO((1 << 2) | (b), InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0)
#define ATEN_TYPECAST_RNE_E(a, b) TTI_SFPIADD(0, a, b, sfpi::SFPIADD_MOD1_CC_NONE)  // b += a

// One 32-row pipeline: the 4-face DEST advance (two SETRWC +8 after every 8 rows, as
// _llk_math_eltwise_sfpu_inc_dst_face_addr_) is issued between rows; SETRWC is not an SFPU instruction, so it neither
// counts toward the delays nor disturbs the schedule, and scheduled stores use the address captured at their macro.
template <int R>
inline __attribute__((always_inline)) void aten_typecast_rne_bf16_rows() {
    if constexpr (R < 32) {
        if constexpr (R > 0 && (R % 8) == 0) {
            TTI_SETRWC(p_setrwc::CLR_NONE, p_setrwc::CR_D, 8, 0, 0, p_setrwc::SET_D);
            TTI_SETRWC(p_setrwc::CLR_NONE, p_setrwc::CR_D, 8, 0, 0, p_setrwc::SET_D);
        }
        constexpr int a = R & 1, b = 2 + (R & 1);
        constexpr int pa = (R + 1) & 1, pb = 2 + ((R + 1) & 1);  // the previous row's registers
        ATEN_TYPECAST_RNE_A(a);
        ATEN_TYPECAST_RNE_B(b);
        if constexpr (R == 0) {
            TTI_SFPNOP;
        } else {
            ATEN_TYPECAST_RNE_E(pa, pb);
        }
        aten_typecast_rne_bf16_rows<R + 1>();
    }
}

template <bool APPROXIMATION_MODE>
inline void aten_typecast_rne_bf16_tile() {
    aten_typecast_rne_bf16_rows<0>();
    TTI_SFPNOP;
    TTI_SFPNOP;
    ATEN_TYPECAST_RNE_E(1, 3);  // row 31
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;  // drain: RZ(31) / store(31)
}

#undef ATEN_TYPECAST_RNE_A
#undef ATEN_TYPECAST_RNE_B
#undef ATEN_TYPECAST_RNE_E

// =====================================================================================================================
// TruncInt32 — f32 (fp32 DEST value) -> int32 toward zero. CC-free:
//   x' = x & ~1                       (Simple)   lsb cleared: removes the one RNE tie in the flush below
//   y  = x' * 2^-126 + 0              (MAD)      |x| < 1 -> denormal -> flushed to 0 (SFPMAD flushes denormals)
//   k  = exexp(y)                     (Simple)   e - 126 for |x| >= 1, -127 below
//   T  = exman(x) << 7                (Simple x2) hidden one at bit 30
//   m  = T shifted by k               (Round, SFPSHFT2: amount & 31) = T >> (30 - e) for e in [0, 30], T >> 31 = 0
//   u  = 2^-126 * K + x = x + (1 - 2^-24)   (MAD)  negative iff x <= -1 (exact zero -> +0)
//   r  = SFPCAST sign-magnitude -> two's complement of {u.sign, m[30:0]}  (-2^31: m = 0 with sign -> INT_MIN)
// Exact for every finite fp32 whose truncation fits int32 (all 2^32 inputs on the BH SFPMAD model). Out of range it
// does not saturate: (-2^32, -2^31] -> INT_MIN, [2^31, 2^32) -> 0, beyond / inf / NaN arbitrary (undefined in torch).
// Period-6 schedule (row d at slot 6d; a = L(d & 1), b = L(2 + (d & 1)); R_T = L4; L12 = 2^-126, L13 = K, L14 = ~1):
//   6d+0 A: LOADMACRO 0 [a] = x | 6d+1 EXMAN R_T | 6d+2 AND a &= ~1 | 6d+3 SHFT R_T <<= 7 (MAD y, A d2)
//   6d+4 SETSGN of row d-1 | 6d+5 B: LOADMACRO 1 [b] = x (dest += 2) (Simple exexp, A d4)
//   6d+6 (Round shift, A d5; MAD u, B d0) ... 6d+12 Simple cast -> L16 (B d6), 6d+13 store L16 (B d7).
// Proof + menu: perf_experiments/trunc_fast (variant lm6t).
// =====================================================================================================================
namespace aten_typecast_lm::trunc {
constexpr uint32_t kRT = p_sfpu::LREG4;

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
}  // namespace aten_typecast_lm::trunc

template <bool APPROXIMATION_MODE>
inline void aten_typecast_trunc_init() {
    using namespace aten_typecast_lm;
    addr_mod_init();
    sfpi::vConstIntPrgm0 = 0x00800000;                    // L12 = 2^-126
    sfpi::vConstIntPrgm1 = 0x7E7FFFFF;                    // L13 = (1 - 2^-24) * 2^126 (L12 * L13 = 1 - 2^-24 exactly)
    sfpi::vConstIntPrgm2 = static_cast<int>(0xFFFFFFFE);  // L14 = ~1
    TTI_SFPNOP;
    TTI_SFPMAD(p_sfpu::LREG12, p_sfpu::LREG13, p_sfpu::LCONST_0, 12, 0);  // T0: VD = L12 * VB + VC
    TTI_SFPEXEXP(0, 0, 13, 0);                                            // T1: VD = exexp(VC) (debiased, no CC)
    TTI_SFPSHFT2(trunc::kRT, 0, 14, sfpi::SFPSHFT2_MOD1_SHFT_LREG);       // T2: VD = R_T shifted by VC
    TTI_SFPCAST(0, 15, 3);                                                // T3: VD = sign-mag -> two's comp (VC)
    TTI_SFPNOP;
    // Macro 0 (A, at 6d): MAD y d2 (VB <- a); Simple exexp d4 (VC <- a); Round shift d5 (VC <- a); store off.
    write_sequence(0, (4 << 3) | T1, VB_IS_VD | (2 << 3) | T0, (5 << 3) | T2, kOff);
    // Macro 1 (B, at 6d+5): MAD u d0 (VC <- b); Simple cast d6 (VC <- b) -> L16; Store L16 d7; round off.
    write_sequence(1, TO_L16 | (6 << 3) | T3, (0 << 3) | T0, kOff, TO_L16 | (7 << 3) | STORE);
    // Misc: StoreMod0 = INT32, UsesLoadMod0ForStore = 0, UnitDelayKind = every sub-unit counts issued instructions.
    TTI_SFPCONFIG(0xF00 | InstrModLoadStore::INT32, 8, 1);
    TTI_SFPNOP;
}

template <bool APPROXIMATION_MODE>
inline void aten_typecast_trunc_tile() {
    aten_typecast_lm::trunc::periods<0, aten_typecast_lm::kTileRows>();
    // The last row's CAST / store run with the 7th / 8th instruction after the drain period; two more of margin.
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
}

// =====================================================================================================================
// I2fRneBf16 — int32 -> f32 (RNE) -> bf16 (RNE), torch's two roundings, in registers:
//   t = |v| (SFPABS; |INT_MIN| = sign-magnitude -0) ; f = SFPCAST(t) (RNE, first rounding)
//   G = f * 65537 - 0 ; D = G - f ; H = G - D      (Veltkamp split, s = 16: H = RNE_bf16(f), exhaustive host check)
//   o = {sign(v), H} ; o = L[H >> 31] + o          (SFPSHFT2 + indirect SFPMAD, L0 = 0.0, L1 = -2^31: INT_MIN fix;
//                                                   H's sign bit is set only for INT_MIN, whose split yields -0)
// Period-6 schedule, one 32-row pipeline (row k's ops at slot 6k + offset):
//    0 LMB [b] = v (dest += 2) | 1 ABS b | 2 cast [b] (LMB d1) | 3 MAD G | 5 D [b] (LMB d4) | 8 MAD H
//   10 SHFT2 L7 = H >> 31 | 11 LMA [a] = v (row k, offset back) | 12 setsgn [a] (LMA d0) | 13 fix (LMA d1)
//   15 store [a] -> row k (LMA d3)
// Registers: b alternates L2 / L3, a = L4, G = L5, H = L6, L7 flag. Proof + menu: perf_experiments/fuse_i2f_round.
// =====================================================================================================================
namespace aten_typecast_lm::i2f_bf16 {
constexpr uint32_t kShift = p_sfpu::LREG12;  // -31 (int): SFPSHFT2 by register -> logical right shift by 31
constexpr uint32_t kSplit = p_sfpu::LREG13;  // 65537.0f
constexpr uint32_t kA = p_sfpu::LREG4;
constexpr uint32_t kG = p_sfpu::LREG5;
constexpr uint32_t kH = p_sfpu::LREG6;
constexpr uint32_t kB(int k) { return (k & 1) ? p_sfpu::LREG3 : p_sfpu::LREG2; }

template <int S, int N>
ALWI void slot() {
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
            constexpr int advanced = (k + 2 < N) ? (k + 2) : N;  // rows whose LMB has advanced the RWC
            constexpr int offset = 2 * k - 2 * advanced;
            TTI_SFPLOADMACRO(
                (1 << 2) | (kA & 3), InstrModLoadStore::INT32, ADDR_MOD_7, ((offset & 0x3FF) & ~1) | (kA >> 2));
        } else {
            TTI_SFPNOP;
        }
    }
}

template <int N, int... Ss>
ALWI void slots(std::integer_sequence<int, Ss...>) {
    (slot<Ss, N>(), ...);
}
}  // namespace aten_typecast_lm::i2f_bf16

template <bool APPROXIMATION_MODE>
inline void aten_typecast_i2f_rne_bf16_init() {
    using namespace aten_typecast_lm;
    using namespace aten_typecast_lm::i2f_bf16;
    addr_mod_init();
    sfpi::vConstIntPrgm0 = -31;
    sfpi::vConstFloatPrgm1 = 65537.0f;
    TTI_SFPNOP;
    TTI_SFPCAST(0, 12, 0);                                  // T0: VD = fp32(VC)            (VC <- macro VD)
    TTI_SFPMAD(kG, p_sfpu::LCONST_1, 0, 13, kMadNegC);      // T1: VD = G * 1 - VC          (VC <- macro VD)
    TTI_SFPSETSGN(0, kH, 14, 0);                            // T2: VD = {sign VB, H}        (VB <- macro VD)
    TTI_SFPMAD(0, p_sfpu::LCONST_1, 0, 15, kMadIndirectA);  // T3: VD = L[L7] * 1 + VC      (VC <- macro VD)
    TTI_SFPNOP;
    // Macro 0 (LMB): cast at d1, D at d4.
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (((4 << 3) | T1) << 8) | ((1 << 3) | T0));
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, 0);
    TTI_SFPCONFIG(0, 4 + 0, 0);
    // Macro 1 (LMA): setsgn at d0, fix at d1, store [a] at d3.
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (((1 << 3) | T3) << 8) | (VB_IS_VD | (0 << 3) | T2));
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (((3 << 3) | STORE) << 8) | 0);
    TTI_SFPCONFIG(0, 4 + 1, 0);
    // Misc: StoreMod0 = FP32, UsesLoadMod0ForStore = 0, UnitDelayKind = every sub-unit counts issued instructions.
    TTI_SFPCONFIG(0xF00 | InstrModLoadStore::FP32, 8, 1);
    TTI_SFPNOP;
}

template <bool APPROXIMATION_MODE>
inline void aten_typecast_i2f_rne_bf16_tile() {
    using namespace aten_typecast_lm::i2f_bf16;
    constexpr int N = aten_typecast_lm::kTileRows;
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_USHORT, 0);       // L0 = 0.0     (INT_MIN fix addends,
    TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_FLOATB, 0xcf00);  // L1 = -2^31    picked by L7)
    // Slots 0 .. 6(N-1) + 11 (the last LMA), then 3 issues for the last row's store delay and 2 of margin.
    slots<N>(std::make_integer_sequence<int, 6 * (N - 1) + 12>{});
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
}

// =====================================================================================================================
// E4m3 — f32 (fp32 DEST value) -> the float8_e4m3fn grid, RNE, held as fp32 (<= 4 significant bits: the Float16_b
// pack is exact). Magic-number rounding on the SFPMAD:
//   t = x & 0x7F800000          2^E, the binade of x
//   M = t * (2^20 - 32) + 2^14  = 2^(E+20) + 2^14 - 2^(E+5): ulp(M) = the float8 grid step at x's binade (2^(E-3)
//                               for E >= -6, the subnormal step 2^-9 below), M even in that ulp
//   s = x * 1 + M               ONE RNE rounding onto the grid (ties to even)
//   r = s - M                   exact (Sterbenz)
//   u = r * c, v = u * 0 + r    NaN tail: c ~ 1.1 * 2^119, u = inf iff |r| >= 480, 0 * inf = NaN
// Exact for every finite |x| <= 464 (all 2^32 inputs on the BH SFPMAD model; every float32 |x| <= 464 on device);
// 2^-10 is a tie to 0, 464 -> 448; |x| > 464, inf, NaN -> NaN as torch. Negative underflow gives +0.0 (equal as
// values). Period-6 schedule (row d at slot 6d; b = L(d & 1), a = L(2 + d % 4), uu = L6, c = L7):
//   T+0 A: [b] = x | T+1 B: [a] = x (dest += 2), Simple [b] &= mask (A d0) | T+2 store r of row d-3 (MAD M, A d1)
//   T+3 r of row d-1 | T+4 v of row d-2 | T+5 u of row d-1 | T+6 MAD s (B d4) | T+9 r | T+11 u | T+16 v | T+20 store
// Proof + menu: perf_experiments/e4m3_loadmacro (variant mad3nan_lm_tile) and e4m3_lean_sfpu (the adder proof).
// =====================================================================================================================
namespace aten_typecast_lm::e4m3 {
constexpr uint32_t kLMask = p_sfpu::LREG12;     // 0x7F800000 (exponent mask)
constexpr uint32_t kLK = p_sfpu::LREG13;        // 2^20 - 32 = 1048544.0
constexpr uint32_t kLC = p_sfpu::LREG14;        // 2^14 = 16384.0
constexpr uint32_t kLNanScale = p_sfpu::LREG7;  // ~1.1 * 2^119
constexpr uint32_t kLU = p_sfpu::LREG6;

template <int D>
struct Rows {
    static constexpr uint32_t b = D & 1;
    static constexpr uint32_t a = 2 + (D % 4);
};

template <int D, int N>
ALWI void slot_group() {
    // slot 6D+0, 6D+1
    if constexpr (D < N) {
        constexpr uint32_t b = Rows<D>::b, a = Rows<D>::a;
        TTI_SFPLOADMACRO((0 << 2) | (b & 3), kFp32, ADDR_MOD_7, (b >> 2));
        TTI_SFPLOADMACRO(((1 + b) << 2) | (a & 3), kFp32, ADDR_MOD_6, (a >> 2));
    } else {
        TTI_SFPNOP;
        TTI_SFPNOP;
    }
    // slot 6D+2: store row D-3 (the RWC points at row min(D + 1, N): offset back to row D-3)
    if constexpr (D >= 3 && D - 3 < N) {
        constexpr int loaded = D < N ? D + 1 : N;  // rows whose B has advanced the RWC
        constexpr int back = 2 * (loaded - (D - 3));
        TTI_SFPSTORE(Rows<D - 3>::a, kFp32, ADDR_MOD_7, (-back) & 0x3ff);
    } else {
        TTI_SFPNOP;
    }
    // slot 6D+3: r of row D-1
    if constexpr (D >= 1 && D - 1 < N) {
        TTI_SFPMAD(Rows<D - 1>::b, p_sfpu::LCONST_1, Rows<D - 1>::a, Rows<D - 1>::a, kMadNegA);
    } else {
        TTI_SFPNOP;
    }
    // slot 6D+4: v of row D-2
    if constexpr (D >= 2 && D - 2 < N) {
        TTI_SFPMAD(kLU, p_sfpu::LCONST_0, Rows<D - 2>::a, Rows<D - 2>::a, 0);
    } else {
        TTI_SFPNOP;
    }
    // slot 6D+5: u of row D-1
    if constexpr (D >= 1 && D - 1 < N) {
        TTI_SFPMAD(Rows<D - 1>::a, kLNanScale, p_sfpu::LCONST_0, kLU, 0);
    } else {
        TTI_SFPNOP;
    }
}

template <int N, int... Ds>
ALWI void rows(std::integer_sequence<int, Ds...>) {
    (slot_group<Ds, N>(), ...);
    TTI_SFPNOP;
    TTI_SFPNOP;
}
}  // namespace aten_typecast_lm::e4m3

template <bool APPROXIMATION_MODE>
inline void aten_typecast_e4m3_init() {
    using namespace aten_typecast_lm;
    using namespace aten_typecast_lm::e4m3;
    addr_mod_init();
    sfpi::vConstIntPrgm0 = static_cast<int>(0x7F800000);
    sfpi::vConstFloatPrgm1 = 1048544.0f;
    sfpi::vConstFloatPrgm2 = 16384.0f;
    TTI_SFPLOADI(kLNanScale, sfpi::SFPLOADI_MOD0_UPPER, 0x7B0C);
    TTI_SFPLOADI(kLNanScale, sfpi::SFPLOADI_MOD0_LOWER, 0xCCCD);
    TTI_SFPAND(0, kLMask, 12, 0);                           // T0: VD = VB(=macro VD) & L12
    TTI_SFPMAD(kLK, 0, kLC, 13, 0);                         // T1: VD = L13 * VB(=macro VD) + L14
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LCONST_1, 0, 14, 0);  // T2: VD = L0 * 1 + VC(=macro VD)
    TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LCONST_1, 0, 15, 0);  // T3: VD = L1 * 1 + VC(=macro VD)
    // A: AND at +0 (slot T+1), M at +1 (slot T+2).
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, ((0x80 | (1 << 3) | (4 + 1)) << 8) | (0x80 | (0 << 3) | (4 + 0)));
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (kOff << 8) | kOff);
    TTI_SFPCONFIG(0, 4 + 0, 0);
    // B (b = L0 / L1 -> template 2 / 3): s at +4 (slot T+6); no store (explicit).
    for (uint32_t m = 1; m <= 2; m++) {
        const uint32_t mad_bits = (4 << 3) | (4 + 1 + m);
        TT_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | 0);
        TT_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (kOff << 8) | 0);
        TT_SFPCONFIG(0, 4 + m, 0);
    }
    TTI_SFPCONFIG(0xF00 | kFp32, 8, 1);
    TTI_SFPNOP;
}

template <bool APPROXIMATION_MODE>
inline void aten_typecast_e4m3_tile() {
    constexpr int N = aten_typecast_lm::kTileRows;
    aten_typecast_lm::e4m3::rows<N>(std::make_integer_sequence<int, N + 3>{});
}

// =====================================================================================================================
// I2fE4m3 — int32 -> f32 (RNE) -> float8_e4m3fn (RNE), in registers. The only finite e4m3 results come from
// |v| <= 464, which fp32 holds exactly, so int -> f32 only has to be exact there and land above 464 elsewhere:
//   s1 = v + 0x4B400000 (SFPIADD, wraps) ; x = F(s1) - 1.5 * 2^23 (SFPMAD)   exact for |v| <= 2^22; every other int32
//   (INT_MIN included) gives |x| > 464 or inf / NaN (all 2^32 inputs checked) -> NaN below, as torch.
// then E4m3's mad3 + NaN tail on x. Period-7 schedule (6 MADs per row), one 32-row pipeline:
//    0 LMA [a] = v (dest += 2) | 1 IADD (LMA d0) | 2 x (LMA d1) | 4 AND T | 6 MAD M | 8 MAD s
//    9 LMZ [z] = 0 (row k's address) | 10 MAD r | 12 MAD u | 14 o -> L16 (LMZ d4) | 16 store L16 (LMZ d6)
// Registers: a alternates L0 / L1, z = L2, T = L3, R = L4, U = L5, L6 = 0x4B400000, L7 = c.
// Proof + menu: perf_experiments/fuse_i2f_round (variant fused_lm7).
// =====================================================================================================================
namespace aten_typecast_lm::i2f_e4m3 {
constexpr uint32_t kMask = p_sfpu::LREG12;     // 0x7F800000
constexpr uint32_t kK = p_sfpu::LREG13;        // 2^20 - 32
constexpr uint32_t kC = p_sfpu::LREG14;        // 2^14
constexpr uint32_t kNanScale = p_sfpu::LREG7;  // ~1.1 * 2^119
constexpr uint32_t kZ = p_sfpu::LREG2;
constexpr uint32_t kT = p_sfpu::LREG3;
constexpr uint32_t kR = p_sfpu::LREG4;
constexpr uint32_t kU = p_sfpu::LREG5;
constexpr uint32_t kMagic = p_sfpu::LREG6;  // 0x4B400000 = 1.5 * 2^23 (int add / float subtract)
constexpr uint32_t kFmtZero = 11;           // SFPLOAD MOD0_FMT_ZERO (BH): the load writes 0, reads no Dst data
constexpr uint32_t kA(int k) { return (k & 1) ? p_sfpu::LREG1 : p_sfpu::LREG0; }

template <int S, int N>
ALWI void slot() {
    constexpr int r = S % 7;
    if constexpr (r == 0) {
        constexpr int k = S / 7;
        if constexpr (k < N) {
            TTI_SFPLOADMACRO((0 << 2) | (kA(k) & 3), InstrModLoadStore::INT32, ADDR_MOD_6, (kA(k) >> 2));
        } else {
            TTI_SFPNOP;
        }
    } else if constexpr (r == 4) {
        constexpr int k = (S - 4) / 7;
        if constexpr (k < N) {
            TTI_SFPAND(kA(k), kMask, kT, kAndUseVB);  // T = x & 0x7F800000
        } else {
            TTI_SFPNOP;
        }
    } else if constexpr (r == 6) {
        constexpr int k = (S - 6) / 7;
        if constexpr (k < N) {
            TTI_SFPMAD(kK, kT, kC, kT, 0);  // M = K * t + C
        } else {
            TTI_SFPNOP;
        }
    } else if constexpr (r == 1) {
        if constexpr (S >= 8 && (S - 8) / 7 < N) {
            constexpr int k = (S - 8) / 7;
            TTI_SFPMAD(kT, p_sfpu::LCONST_1, kA(k), kA(k), 0);  // s = M + x
        } else {
            TTI_SFPNOP;
        }
    } else if constexpr (r == 2) {
        if constexpr (S >= 9 && (S - 9) / 7 < N) {
            constexpr int k = (S - 9) / 7;
            constexpr int advanced = (k + 2 < N) ? (k + 2) : N;
            constexpr int offset = 2 * k - 2 * advanced;
            TTI_SFPLOADMACRO((1 << 2) | (kZ & 3), kFmtZero, ADDR_MOD_7, ((offset & 0x3FF) & ~1) | (kZ >> 2));
        } else {
            TTI_SFPNOP;
        }
    } else if constexpr (r == 3) {
        if constexpr (S >= 10 && (S - 10) / 7 < N) {
            constexpr int k = (S - 10) / 7;
            TTI_SFPMAD(kT, p_sfpu::LCONST_1, kA(k), kR, kMadNegA);  // r = s - M
        } else {
            TTI_SFPNOP;
        }
    } else {
        if constexpr (S >= 12 && (S - 12) / 7 < N) {
            TTI_SFPMAD(kR, kNanScale, p_sfpu::LCONST_0, kU, 0);  // u = r * c
        } else {
            TTI_SFPNOP;
        }
    }
}

template <int N, int... Ss>
ALWI void slots(std::integer_sequence<int, Ss...>) {
    (slot<Ss, N>(), ...);
}
}  // namespace aten_typecast_lm::i2f_e4m3

template <bool APPROXIMATION_MODE>
inline void aten_typecast_i2f_e4m3_init() {
    using namespace aten_typecast_lm;
    using namespace aten_typecast_lm::i2f_e4m3;
    addr_mod_init();
    sfpi::vConstIntPrgm0 = static_cast<int>(0x7F800000);
    sfpi::vConstFloatPrgm1 = 1048544.0f;
    sfpi::vConstFloatPrgm2 = 16384.0f;
    TTI_SFPNOP;
    TTI_SFPIADD(0, kMagic, 12, sfpi::SFPIADD_MOD1_CC_NONE);  // T0: VD = L6 + VB      (VB <- macro VD)
    TTI_SFPMAD(p_sfpu::LCONST_1, 0, kMagic, 13, kMadNegC);   // T1: VD = 1 * VB - L6  (VB <- macro VD)
    TTI_SFPMAD(kU, 0, kR, 14, 0);                            // T2: VD = U * VB + R   (VB <- macro VD)
    TTI_SFPNOP;
    // Macro 0 (LMA): IADD at d0, x at d1.
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, ((VB_IS_VD | (1 << 3) | T1) << 8) | (VB_IS_VD | (0 << 3) | T0));
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, 0);
    TTI_SFPCONFIG(0, 4 + 0, 0);
    // Macro 1 (LMZ): o -> L16 at d4, store L16 at d6.
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, ((VB_IS_VD | TO_L16 | (4 << 3) | T2) << 8) | 0);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, ((TO_L16 | (6 << 3) | STORE) << 8) | 0);
    TTI_SFPCONFIG(0, 4 + 1, 0);
    TTI_SFPCONFIG(0xF00 | InstrModLoadStore::FP32, 8, 1);
    TTI_SFPNOP;
}

template <bool APPROXIMATION_MODE>
inline void aten_typecast_i2f_e4m3_tile() {
    using namespace aten_typecast_lm::i2f_e4m3;
    constexpr int N = aten_typecast_lm::kTileRows;
    TTI_SFPLOADI(kMagic, sfpi::SFPLOADI_MOD0_UPPER, 0x4B40);
    TTI_SFPLOADI(kMagic, sfpi::SFPLOADI_MOD0_LOWER, 0x0000);
    TTI_SFPLOADI(kNanScale, sfpi::SFPLOADI_MOD0_UPPER, 0x7B0C);
    TTI_SFPLOADI(kNanScale, sfpi::SFPLOADI_MOD0_LOWER, 0xCCCD);
    // Slots 0 .. 7(N-1) + 12 (the last u), then 4 issues for the last row's o / store and 1 of margin.
    slots<N>(std::make_integer_sequence<int, 7 * (N - 1) + 13>{});
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
}

}  // namespace ckernel::sfpu
#endif  // TRISC_MATH

namespace aten_typecast {

using compute_kernel_lib::Dst;
using compute_kernel_lib::to_u32;
using compute_kernel_lib::UnaryOp;

// One whole tile per call (VectorMode::None: the element walks all 32 rows itself, one macro pipeline per tile).
#define ATEN_TYPECAST_LM_ELEMENT(NAME, FN)                                                                          \
    template <Dst Slot = Dst::D0>                                                                                   \
    struct NAME : UnaryOp<NAME<Slot>, Slot> {                                                                       \
        static ALWI void init() { MATH(SFPU_UNARY_INIT_FN(typecast, ::ckernel::sfpu::FN##_init, (APPROX))); }       \
        static ALWI void exec_impl(uint32_t slot_offset) {                                                          \
            MATH(SFPU_UNARY_CALL(                                                                                   \
                DST_SYNC_MODE, DST_ACCUM_MODE, FN##_tile, (APPROX), to_u32(Slot) + slot_offset, VectorMode::None)); \
        }                                                                                                           \
    };

// fp32 DEST -> fp32 holding torch's float32 -> bfloat16 value (rne_bf16).
ATEN_TYPECAST_LM_ELEMENT(RneBf16, aten_typecast_rne_bf16)
// fp32 DEST -> Int32 DEST, toward zero (trunc; first element of trunc_wrap*).
ATEN_TYPECAST_LM_ELEMENT(TruncInt32, aten_typecast_trunc)
// Int32 DEST -> fp32 holding torch's int32 -> bfloat16 value (i2f_rne_bf16).
ATEN_TYPECAST_LM_ELEMENT(I2fRneBf16, aten_typecast_i2f_rne_bf16)
// fp32 DEST -> fp32 on the float8_e4m3fn grid (e4m3).
ATEN_TYPECAST_LM_ELEMENT(E4m3, aten_typecast_e4m3)
// Int32 DEST -> fp32 holding torch's int32 -> float8_e4m3fn value (i2f_e4m3).
ATEN_TYPECAST_LM_ELEMENT(I2fE4m3, aten_typecast_i2f_e4m3)

#undef ATEN_TYPECAST_LM_ELEMENT

}  // namespace aten_typecast

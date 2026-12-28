// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-FileCopyrightText: © 2025 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_quant.h"  // for INT8_SIGN_MASK
#include "llk_math_eltwise_unary_sfpu.h"
#include "sfpi.h"

using namespace sfpi;

namespace ckernel {
namespace sfpu {
// Mask that keeps the low 16 bits (the UInt16 value) of a 32-bit dest word and clears the garbage high bits.
constexpr std::uint16_t UINT16_LOW_MASK = 0xFFFF;

// Largest UInt16 value: what an out-of-range unsigned input saturates to.
constexpr std::uint16_t UINT16_SATURATE_VALUE = 0xFFFF;

// Bit width of UInt16: a uint32 fits in it exactly when it has at least this many leading zeros.
constexpr std::uint32_t UINT16_BIT_WIDTH = 16;

// SFPSTORE mode that swaps the high and low 16 bits before writing, so a value computed in the low 16 bits
// lands in the high 16 bits where the packer reads UInt16 out of a 32-bit dest word.
constexpr std::uint32_t SFPSTORE_MODE_SWAP_HI_LO16 = 9;

// -128.0f as the upper 16 bits
constexpr std::uint32_t TYPECAST_INT8_MINUS_128_IMM16 = 0xC300;

// -128 as SFPIADD's 12-bit signed immediate
constexpr std::int32_t TYPECAST_INT8_MINUS_128_IMM12 = -128 & 0xfff;

// Disarms the SFPLOADMACRO "Misc" / Load-Macro-Control config that the typecast init functions program
// unconditionally (the init dispatch passes only APPROX, so it cannot see is_fp32_dest_acc_en and always arms
// the macro). The 32-bit Dest (is_fp32_dest_acc_en) typecast paths fall back to a plain TTI_ loop that never
// issues an SFPLOADMACRO. On Wormhole, leaving the Misc word armed with UnitDelayKind=WaitForElapsedInstructions
// and then running plain SFP instructions hard-hangs the SFPU (all three Tensix threads enter but never
// complete) -- see #46751. Blackhole tolerates the un-consumed macro state, so this is a WH-specific quirk.
// A full overwrite of the Load-Macro-Control register (config_dest=8) with imm16=0 zeroes StoreMod0 and
// clears UnitDelayKind, removing the hazard. The plain loop sets its own per-instruction store mode, so this
// is correctness-neutral. The two SFPNOPs let the SFPCONFIG settle (matching the topk restore idiom).
inline void disarm_sfploadmacro_misc() {
#ifndef DISABLE_SFPLOADMACRO
    TTI_SFPCONFIG(0x000, 8, 1);  // imm16=0, config_dest=8 (Load Macro Control / Misc), mod=1 (immediate overwrite)
    TTI_SFPNOP;
    TTI_SFPNOP;
#endif
}

// float -> uint16 truncates toward zero like the other integer destinations. SFP_STOCH_RND
// rounds to nearest (ties away from zero), and max(0, x - 0.5) rounds to trunc(x) for every
// finite x. The uint16 mode drops the sign, so the clamp is needed, and it must follow the
// subtraction (max(0, x) - 0.5 rounds 0 to 1). Values from 65535 up saturate to 65535.
// The plain loops need an SFPNOP after SFPADDI: SFPSWAP reads its operands before the SFPADDI
// result is visible, and the hardware does not stall for it.
template <bool APPROXIMATION_MODE, int ITERATIONS, bool is_fp32_dest_acc_en>
inline void calculate_typecast_fp32_to_uint16() {
#ifdef DISABLE_SFPLOADMACRO
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_3, 0);
        TTI_SFPADDI(0xBF00, p_sfpu::LREG0, 0);  // -0.5
        TTI_SFPNOP;
        TTI_SFPSWAP(0, p_sfpu::LCONST_0, p_sfpu::LREG0, 9);
        TTI_SFPNOP;  // SFPSWAP's second write can collide with the SFP_STOCH_RND write
        TTI_SFP_STOCH_RND(0, 0, p_sfpu::LCONST_0, p_sfpu::LREG0, p_sfpu::LREG0, sfpi::SFPSTOCHRND_MOD1_FP32_TO_UINT16);
        if (is_fp32_dest_acc_en) {
            TTI_SFPSTORE(p_sfpu::LREG0, SFPSTORE_MODE_SWAP_HI_LO16, ADDR_MOD_2, 0);
        } else {
            TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::UINT16, ADDR_MOD_2, 0);
        }
    }
#else
    if constexpr (!is_fp32_dest_acc_en) {
        // 16-bit Dest: SFPLOADMACRO fast path, throughput of 2 cycles per input row.
        //
        // Notation: [x] means scheduled by SFPLOADMACRO with VD=x.
        //
        // t | Load | Simple            | MAD            | Round            | Store   |
        // - | ---- | ----------------- | -------------- | ---------------- | ------- |
        // 0 | [v]  |                   |                |                  |         |
        // 1 | nop  |                   | [v] = v - 0.5  |                  |         |
        // 4 | ...  | [v] = max(v, 0.0) | (must be idle) |                  |         |
        // 5 | ...  | (must be idle)    |                | (must be idle)   |         |
        // 6 | ...  |                   |                | [v] L16 = rnd(v) |         |
        // 7 | ...  |                   |                |                  | [v] L16 |

        // SFPLOADMACRO operand encoding: operand0 = (macro_select << 2) | (VD & 3) and the
        // trailing operand = VD >> 2, so the hardware reconstructs the value-register index
        // VD = (trailing << 2) | (operand0 & 3) -- a 3-bit index spanning LREG0..LREG7 -- while
        // operand0[3:2] selects which armed macro fires. Here VD is 0..3 and macro_select 0, so
        // the mask/shift are no-ops, but the same idiom addresses VD >= 4 elsewhere (e.g.
        // calculate_typecast_uint32_to_fp32 fires macro 2 with VD = LREG7).
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            int v = d & 3;  // rotate over p_sfpu::LREG0..LREG3
            TT_SFPLOADMACRO((0 << 2) | (v & 3), InstrModLoadStore::DEFAULT, ADDR_MOD_2, v >> 2);
            TTI_SFPNOP;
        }
        TTI_SFPNOP;
        TTI_SFPNOP;
        TTI_SFPNOP;
        TTI_SFPNOP;
        TTI_SFPNOP;
        TTI_SFPNOP;
    } else {
        // 32-bit Dest: the swap-hi-lo16 store cannot be expressed by the init-time macro store
        // mode, so this case uses the plain loop. The init still armed the macro Misc word, so
        // disarm the leftover state first (WH hangs otherwise running a plain loop with it, #46751).
        disarm_sfploadmacro_misc();
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_3, 0);
            TTI_SFPADDI(0xBF00, p_sfpu::LREG0, 0);  // -0.5
            TTI_SFPNOP;
            TTI_SFPSWAP(0, p_sfpu::LCONST_0, p_sfpu::LREG0, 9);
            TTI_SFPNOP;  // SFPSWAP's second write can collide with the SFP_STOCH_RND write
            TTI_SFP_STOCH_RND(
                0, 0, p_sfpu::LCONST_0, p_sfpu::LREG0, p_sfpu::LREG0, sfpi::SFPSTOCHRND_MOD1_FP32_TO_UINT16);
            TTI_SFPSTORE(p_sfpu::LREG0, SFPSTORE_MODE_SWAP_HI_LO16, ADDR_MOD_2, 0);
        }
    }
#endif
}

// BFloat16 needs ties to even, and SFPSTOCHRND rounds a tie away from zero on Wormhole and Blackhole.
// The integer to BFloat16 conversions below round with two fused multiply-adds instead. Both steps are exact.
// Step 1: x is the FP32 value of the integer.
// Step 2: c = x * -65535.0, rounded to FP32. One FP32 ulp of c is one bf16 step of x.
// Step 3: hi = x * 65536.0 + c. This is exact and gives x rounded to 8 significant bits with ties to even.
// Step 4: store hi. Its low 16 bits are zero. The store and the packer do not round it again.
// LREG12 holds -65535.0 and LREG13 holds 65536.0. The init functions set them with preload_bf16_rne_constants.

template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void calculate_typecast_uint16_to_fp16b() {
#ifdef DISABLE_SFPLOADMACRO
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::UINT16, ADDR_MOD_3, 0);
        TTI_SFPCAST(p_sfpu::LREG0, p_sfpu::LREG0, 0);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG12, p_sfpu::LCONST_0, p_sfpu::LREG1, 0);  // c = x * -65535.0
        TTI_SFPNOP;
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG13, p_sfpu::LREG1, p_sfpu::LREG0, 0);  // hi = x * 65536.0 + c
        TTI_SFPNOP;
        TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_2, 0);
    }
#else
    // This uses SFPLOADMACRO to achieve a throughput of 2 cycles per input row.
    //
    // Notation: [x] means scheduled by SFPLOADMACRO with VD=x. Rows a and b form a group of 4 slots.
    // The slots of a group are: load a, load b, MAD a, MAD b. Row b trails row a by one slot.
    // The rows rotate through LREG0-LREG3. c is LREG4 and is written one row per slot.
    //
    // t | Load | Simple        | MAD                    | Store |
    // - | ---- | ------------- | ---------------------- | ----- |
    // 0 | [v]  |               |                        |       |
    // 1 |      | [v] = cast(v) |                        |       |
    // 2 |      |               | c = v * -65535.0       |       |
    // 4 |      |               | [v] = v * 65536.0 + c  |       |
    // 6 |      |               |                        | [v]   |

    constexpr int kGroups = (ITERATIONS + 1) / 2;
#pragma GCC unroll 16
    for (int g = 0; g < kGroups; g++) {
        const int va = (2 * g) & 3;
        const int vb = (2 * g + 1) & 3;
        const bool has_b = 2 * g + 1 < ITERATIONS;
        TT_SFPLOADMACRO((0 << 2) | (va & 3), InstrModLoadStore::UINT16, ADDR_MOD_2, va >> 2);
        if (has_b) {
            TT_SFPLOADMACRO((0 << 2) | (vb & 3), InstrModLoadStore::UINT16, ADDR_MOD_2, vb >> 2);
        } else {
            TTI_SFPNOP;
        }
        TT_SFPMAD(va, p_sfpu::LREG12, p_sfpu::LCONST_0, p_sfpu::LREG4, 0);  // c = v * -65535.0
        if (has_b) {
            TT_SFPMAD(vb, p_sfpu::LREG12, p_sfpu::LCONST_0, p_sfpu::LREG4, 0);
        } else {
            TTI_SFPNOP;
        }
    }
    // Wait for the last store.
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
    if constexpr (ITERATIONS % 2 == 0) {
        TTI_SFPNOP;
    }
#endif
}

template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void calculate_typecast_int32_to_fp16b() {
#ifdef DISABLE_SFPLOADMACRO
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_3, 0);
        TTI_SFPABS(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);                   // lreg[1] = iabs(lreg[0])
        TTI_SFPCAST(p_sfpu::LREG1, p_sfpu::LREG2, 0);                     // lreg[2] = cast(lreg[1])
        TTI_SFPSETSGN(0, p_sfpu::LREG2, p_sfpu::LREG0, 0);                // lreg[0] = sign(lreg[0]) | exp_man(lreg[2])
        TTI_SFPSETCC(0, p_sfpu::LREG1, 0, sfpi::SFPSETCC_MOD1_LREG_LT0);  // cc = lreg[1] < 0
        TTI_SFPADDI(0xcf00, p_sfpu::LREG0, 0);                            // lreg[0] += -2**31
        TTI_SFPENCC(0, 0, 0, 0);                                          // restore cc
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG12, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);  // c = x * -65535.0
        TTI_SFPNOP;
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG13, p_sfpu::LREG3, p_sfpu::LREG0, 0);  // hi = x * 65536.0 + c
        TTI_SFPNOP;
        TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_2, 0);
    }
#else
    // This uses SFPLOADMACRO for the SETSGN and the fix-up. The rest is plain instructions.
    // It takes 7 instruction slots per input row. Rows start 7 slots apart and overlap.
    // Every slot holds one plain instruction. The slots that no row uses are filled with SFPNOP.
    //
    // Notation: [x] means scheduled by SFPLOADMACRO with VD=x. t is the slot after the load of the row.
    //
    // Note: L0=0.0 and L1=-2**31. The sign bit of abs(v) is stored in L7 and
    // used to pick L0 or L1 for SFPMAD's VA:
    //
    // - if sign bit is 0, then compute L0*1.0 + v = v
    // - if sign bit is 1, then compute L1*1.0 + v = -2**31 + 0.0 = -2**31
    //
    // t  | Load | Simple             | MAD                  | Round        | Store |
    // -- | ---- | ------------------ | -------------------- | ------------ | ----- |
    //  0 | [v]  |                    |                      |              |       |
    //  1 |      | t = abs(v)         |                      |              |       |
    //  3 |      |                    |                      | L7 = t >> 31 |       |
    //  5 |      | t = cast(t)        |                      |              |       |
    //  6 |      | [v] = setsgn(t, v) |                      |              |       |
    //  7 |      |                    | [v] = L[L7]*1.0 + v  |              |       |
    //  9 |      |                    | c = v * -65535.0     |              |       |
    // 11 |      |                    | v = v * 65536.0 + c  |              |       |
    // 13 |      |                    |                      |              | v     |
    //
    // The 2 rows in flight use LREG2 and LREG3. t is LREG4 and c is LREG5.

    constexpr int t = p_sfpu::LREG4;
    constexpr int c = p_sfpu::LREG5;

    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_USHORT, 0);
    TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_FLOATB, 0xcf00);  // -2**31

    // Pass g issues 7 instructions. They belong to row g (load, abs, shift, cast) and to row g-1 (the two
    // multiply-adds and the store). The store of row g-1 also advances the Dest address by one row. The load
    // of row g is ahead at offset 2. Pass 0 has no store and loads at offset 0. The rows use the 2 registers
    // in turn. Passes 1 and 2 are recorded in the replay buffer
    static_assert(ITERATIONS >= 4 && ITERATIONS % 2 == 0, "the replayed passes must be whole pairs");

    // Pass 0: row 0 is in LREG2.
    TTI_SFPLOADMACRO((0 << 2) | 2, InstrModLoadStore::INT32, ADDR_MOD_3, 0);
    TTI_SFPABS(0, p_sfpu::LREG2, t, 0);
    TTI_SFPNOP;
    TTI_SFPSHFT2(t, p_sfpu::LREG14, p_sfpu::LREG7, sfpi::SFPSHFT2_MOD1_SHFT_LREG);
    TTI_SFPNOP;
    TTI_SFPCAST(t, t, 0);
    TTI_SFPNOP;

    // Passes 1 and 2 run while they are recorded
    TTI_REPLAY(0, 14, 1, 1);
#pragma GCC unroll 2
    for (int g = 1; g < 3; g++) {
        const int v = 2 + (g & 1);             // row g
        const int v_prev = 2 + ((g + 1) & 1);  // row g-1
        TT_SFPLOADMACRO((0 << 2) | (v & 3), InstrModLoadStore::INT32, ADDR_MOD_3, 2 | (v >> 2));
        TT_SFPABS(0, v, t, 0);
        TT_SFPMAD(v_prev, p_sfpu::LREG12, p_sfpu::LCONST_0, c, 0);
        TTI_SFPSHFT2(t, p_sfpu::LREG14, p_sfpu::LREG7, sfpi::SFPSHFT2_MOD1_SHFT_LREG);
        TT_SFPMAD(v_prev, p_sfpu::LREG13, c, v_prev, 0);
        TTI_SFPCAST(t, t, 0);
        TT_SFPSTORE(v_prev, InstrModLoadStore::DEFAULT, ADDR_MOD_2, 0);
    }

    // Passes 3 to ITERATIONS - 2, then pass ITERATIONS - 1, which is the first recorded pass again
#pragma GCC unroll 16
    for (int r = 0; r < (ITERATIONS - 4) / 2; r++) {
        TTI_REPLAY(0, 14, 0, 0);
    }
    TTI_REPLAY(0, 7, 0, 0);

    // Pass ITERATIONS: the last row is in LREG3.
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG12, p_sfpu::LCONST_0, c, 0);
    TTI_SFPNOP;
    TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG13, c, p_sfpu::LREG3, 0);
    TTI_SFPNOP;
    TTI_SFPSTORE(p_sfpu::LREG3, InstrModLoadStore::DEFAULT, ADDR_MOD_3, 0);
#endif
}

template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void calculate_typecast_fp32_to_int32() {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_3, 0);
        // result = 0
        TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_USHORT, 0);

        // exp = in.Exp (LaneEnabled = exp >= 0)
        TTI_SFPEXEXP(
            0, p_sfpu::LREG0, p_sfpu::LREG2, sfpi::SFPEXEXP_MOD1_SET_CC_SGN_EXP | sfpi::SFPEXEXP_MOD1_SET_CC_COMP_EXP);
        // result = INT_MIN
        TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_FLOATB, 0x8000);
        // exp -= 31 (LaneEnabled = exp < 31)
        TTI_SFPIADD(-31 & 0xfff, p_sfpu::LREG2, p_sfpu::LREG2, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_LT0);
        // exp += 8
        TTI_SFPIADD(8, p_sfpu::LREG2, p_sfpu::LREG2, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
        // result = exman(in, sfpi::MantissaMode::ImplicitOne) << (exp - 23)
        TTI_SFPEXMAN(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);
        TTI_SFPSHFT(0, p_sfpu::LREG2, p_sfpu::LREG1, 0);
        // LaneEnabled = true
        TTI_SFPENCC(0, 0, 0, 0);

        // LaneEnabled = in < 0
        TTI_SFPSETCC(0, p_sfpu::LREG0, 0, sfpi::SFPSETCC_MOD1_LREG_LT0);
        // result = -result (two's complement)
        TTI_SFPIADD(
            0, p_sfpu::LCONST_0, p_sfpu::LREG1, sfpi::SFPIADD_MOD1_ARG_2SCOMP_LREG_DST | sfpi::SFPIADD_MOD1_CC_NONE);
        // A positive input cannot legitimately produce a negative int32, so the only lanes this
        // matches are the positive overflows that the INT_MIN constant above saturated the wrong
        // way: the same constant serves both signs and the negate only fires for in < 0.
        // Decrementing wraps INT_MIN to INT_MAX.
        // LaneEnabled = in >= 0, the complement of the negate's in < 0. SFPSETCC compares the
        // register as a signed int32, so LT0 and GTE0 partition every bit pattern and one
        // SFPCOMPC is exactly equivalent to re-enabling all lanes and re-testing the sign.
        TTI_SFPCOMPC(0, 0, 0, 0);
        // LaneEnabled &= result < 0
        TTI_SFPSETCC(0, p_sfpu::LREG1, 0, sfpi::SFPSETCC_MOD1_LREG_LT0);
        // result -= 1
        TTI_SFPIADD(-1 & 0xfff, p_sfpu::LREG1, p_sfpu::LREG1, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
        // LaneEnabled = true
        TTI_SFPENCC(0, 0, 0, 0);
        TTI_SFPSTORE(p_sfpu::LREG1, InstrModLoadStore::INT32, ADDR_MOD_2, 0);
    }
}

template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void calculate_typecast_fp32_to_uint32() {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_3, 0);
        // result = 0
        TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_USHORT, 0);

        // LaneEnabled = in >= 0
        TTI_SFPSETCC(0, p_sfpu::LREG0, 0, sfpi::SFPSETCC_MOD1_LREG_GTE0);
        // exp = in.Exp (LaneEnabled = exp >= 0)
        TTI_SFPEXEXP(
            0, p_sfpu::LREG0, p_sfpu::LREG2, sfpi::SFPEXEXP_MOD1_SET_CC_SGN_EXP | sfpi::SFPEXEXP_MOD1_SET_CC_COMP_EXP);
        // result = 0xffffffff
        TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_SHORT, 0xffff);
        // exp -= 32 (LaneEnabled = exp < 32)
        TTI_SFPIADD(-32 & 0xfff, p_sfpu::LREG2, p_sfpu::LREG2, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_LT0);
        // exp += 9
        TTI_SFPIADD(9, p_sfpu::LREG2, p_sfpu::LREG2, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
        // result = exman(in, sfpi::MantissaMode::ImplicitOne) << (exp - 23)
        TTI_SFPEXMAN(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);
        TTI_SFPSHFT(0, p_sfpu::LREG2, p_sfpu::LREG1, 0);
        // LaneEnabled = true
        TTI_SFPENCC(0, 0, 0, 0);

        TTI_SFPSTORE(p_sfpu::LREG1, InstrModLoadStore::INT32, ADDR_MOD_2, 0);
    }
}

template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void calculate_typecast_fp32_to_fp16b() {
    // Kept as a plain loop (no SFPLOADMACRO): #46231 rewrote this to round, mask off the
    // low 16 bits (&0xFFFF0000), and store FP32 for 32-bit-Dest correctness. The historical
    // macro relied on a FP16B store to truncate and does not reproduce the masked-FP32 result,
    // so it is not equivalent and is not restored here. See #46751.
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_3, 0);
        TTI_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_3, 0);
        TTI_SFPSHFT((-16) & 0xFFF, 0, p_sfpu::LREG0, 1);                            // lreg[0] >>= 16
        TTI_SFPAND(0, p_sfpu::LREG12, p_sfpu::LREG0, 0);                            // lreg[0] &= 1
        TTI_SFPIADD(0, p_sfpu::LREG13, p_sfpu::LREG1, sfpi::SFPIADD_MOD1_CC_NONE);  // lreg[1] += 0x7FFF
        TTI_SFPIADD(0, p_sfpu::LREG0, p_sfpu::LREG1, sfpi::SFPIADD_MOD1_CC_NONE);   // lreg[1] += lreg[0]
        TTI_SFPAND(0, p_sfpu::LREG14, p_sfpu::LREG1, 0);                            // lreg[1] &= 0xFFFF0000
        TTI_SFPSTORE(p_sfpu::LREG1, InstrModLoadStore::FP32, ADDR_MOD_2, 0);
    }
}

template <bool APPROXIMATION_MODE, int ITERATIONS, bool is_fp32_dest_acc_en>
inline void calculate_typecast_uint16_to_fp32() {
#ifdef DISABLE_SFPLOADMACRO
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_3, 0);
        TTI_SFPAND(0, p_sfpu::LREG1, p_sfpu::LREG0, 0);
        TTI_SFPCAST(p_sfpu::LREG0, p_sfpu::LREG0, 0);
        TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::FP32, ADDR_MOD_2, 0);
    }
#else
    if constexpr (!is_fp32_dest_acc_en) {
        // 16-bit Dest: SFPLOADMACRO fast path, throughput of 1 cycle per input row. The UINT16 load
        // keeps only the low 16 bits (the UInt16 value), so casting it matches the plain loop's
        // INT32 load + 0xFFFF mask + cast.
        //
        // Notation: [x] means scheduled by SFPLOADMACRO with VD=x.
        //
        // t | Load | Simple            | MAD | Round | Store   |
        // - | ---- | ----------------- | --- | ----- | ------- |
        // 0 | [v]  |                   |     |       |         |
        // 0 | ...  | [v] L16 = cast(v) |     |       |         |
        // 0 | ...  |                   |     |       | [v] L16 |

        constexpr int v = p_sfpu::LREG0;

#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            TTI_SFPLOADMACRO((0 << 2) | (v & 3), InstrModLoadStore::UINT16, ADDR_MOD_2, v >> 2);
        }
        TTI_SFPNOP;
        TTI_SFPNOP;
    } else {
        // 32-bit Dest: the macro's UINT16 load cannot reproduce the INT32 + 0xFFFF mask path, so
        // this case uses the plain loop. The init still armed the macro Misc word, so disarm the
        // leftover state first (WH hangs otherwise running a plain loop with it, #46751).
        disarm_sfploadmacro_misc();
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_3, 0);
            TTI_SFPAND(0, p_sfpu::LREG1, p_sfpu::LREG0, 0);
            TTI_SFPCAST(p_sfpu::LREG0, p_sfpu::LREG0, 0);
            TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::FP32, ADDR_MOD_2, 0);
        }
    }
#endif
}

template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void calculate_typecast_int32_to_fp32() {
#ifdef DISABLE_SFPLOADMACRO
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_3, 0);
        TTI_SFPABS(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);                   // lreg[1] = iabs(lreg[0])
        TTI_SFPCAST(p_sfpu::LREG1, p_sfpu::LREG2, 0);                     // lreg[2] = cast(lreg[1])
        TTI_SFPSETSGN(0, p_sfpu::LREG2, p_sfpu::LREG0, 0);                // lreg[0] = sign(lreg[0]) | exp_man(lreg[2])
        TTI_SFPSETCC(0, p_sfpu::LREG1, 0, sfpi::SFPSETCC_MOD1_LREG_LT0);  // cc = lreg[1] < 0
        TTI_SFPADDI(0xcf00, p_sfpu::LREG0, 0);                            // lreg[0] += -2**31
        TTI_SFPENCC(0, 0, 0, 0);                                          // restore cc
        TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_2, 0);
    }
#else
    // This uses SFPLOADMACRO to achieve a throughput of 4 cycles per input row.
    //
    // Notation: [x] means scheduled by SFPLOADMACRO with VD=x.
    //
    // Note: L0=0.0 and L1=-2**31.  The sign bit of abs(v) is stored in L7 and
    // used to pick L0 or L1 for SFPMAD's VA:
    //
    // - if sign bit is 0, then compute L0*1.0 + v = v
    // - if sign bit is 1, then compute L1*1.0 + v = -2**31 + 0.0 = -2**31
    //
    // t | Load | Simple             | MAD                     | Round        | Store   |
    // - | ---- | ------------------ | ----------------------- | ------------ | ------- |
    // 0 | [v]  |                    |                         |              |         |
    // 1 |      | t = abs(v)         |                         |              |         |
    // 2 |      |                    |                         | L7 = t >> 31 |         |
    // 3 |      | t = cast(t)        |                         |              |         |
    // 0 | ...  | [v] = setsgn(t, v) |                         |              |         |
    // 1 | ...  |                    | [v] L16 = L[L7]*1.0 + v |              |         |
    // 2 | ...  |                    |                         |              |         |
    // 3 | ...  |                    |                         |              | [v] L16 |

    constexpr int t = p_sfpu::LREG4;

    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_USHORT, 0);
    TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_FLOATB, 0xcf00);  // -2**31

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        int v = 2 + (d & 1);  // alternate between p_sfpu::LREG2 and p_sfpu::LREG3
        TT_SFPLOADMACRO((0 << 2) | (v & 3), InstrModLoadStore::INT32, ADDR_MOD_2, v >> 2);
        TT_SFPABS(0, v, t, 0);
        TTI_SFPSHFT2(t, p_sfpu::LREG12, p_sfpu::LREG7, sfpi::SFPSHFT2_MOD1_SHFT_LREG);
        TTI_SFPCAST(t, t, 0);
    }
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
#endif
}

template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void calculate_typecast_uint32_to_fp16b() {
#ifdef DISABLE_SFPLOADMACRO
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_3, 0);
        TTI_SFPSETSGN(0, p_sfpu::LREG0, p_sfpu::LREG1, 1);
        TTI_SFPCAST(p_sfpu::LREG1, p_sfpu::LREG1, 0);
        TTI_SFPSETCC(0, p_sfpu::LREG0, 0, sfpi::SFPSETCC_MOD1_LREG_LT0);
        TTI_SFPADDI(0x4f00, p_sfpu::LREG1, 0);  // 2^31
        TTI_SFPENCC(0, 0, 0, 0);
        TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LREG12, p_sfpu::LCONST_0, p_sfpu::LREG2, 0);  // c = x * -65535.0
        TTI_SFPNOP;
        TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LREG13, p_sfpu::LREG2, p_sfpu::LREG1, 0);  // hi = x * 65536.0 + c
        TTI_SFPNOP;
        TTI_SFPSTORE(p_sfpu::LREG1, InstrModLoadStore::FP32, ADDR_MOD_2, 0);
    }
#else
    // This uses two SFPLOADMACRO loads of the same row into the same register. The rest is plain instructions.
    // It takes 5 instruction slots per input row. Rows start 5 slots apart and overlap.
    //
    // Notation: [x] means scheduled by SFPLOADMACRO with VD=x.
    //
    // Note: L0=0.0 and L1=2**31. The sign bit is stored in L7 and used to pick L0 or L1
    // for SFPMAD's VA:
    //
    // - if sign bit is 0, then compute L0*1.0 + v = v
    // - if sign bit is 1, then compute L1*1.0 + v = 2**31 + v
    //
    // The second load comes before any scheduled instruction has changed v. It loads the same value again.
    //
    // t  | Load | Simple             | MAD                   | Round        | Store |
    // -- | ---- | ------------------ | --------------------- | ------------ | ----- |
    //  0 | [v]  |                    |                       |              |       |
    //  1 |      |                    |                       | L7 = v >> 31 |       |
    //  2 | [v]  |                    |                       |              |       |
    //  4 |      | [v] = setsgn(v, 0) |                       |              |       |
    //  5 |      | [v] = cast(v)      |                       |              |       |
    //  6 |      |                    | [v] = L[L7]*1.0 + v   |              |       |
    //  8 |      |                    | c = v * -65535.0      |              |       |
    // 10 |      |                    | [v] = v * 65536.0 + c |              |       |
    // 14 |      |                    |                       |              | v     |
    //
    // The 3 rows in flight use LREG2, LREG3 and LREG4. c is LREG5.

    constexpr int c = p_sfpu::LREG5;

    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_USHORT, 0);
    TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_FLOATB, 0x4f00);  // 2**31

    // Pass g issues 5 instructions (row g: two loads and the shift; row g-1: the multiply-add that makes c;
    // row g-2:the store). From pass 2 on, the store of row g-2 also advances the Dest address by one row.
    // The loads of row g are at offset 4. Passes 0 and 1 have no store and load at offsets 0 and 2.
    // The rows use the 3 registers in turn. Passes 2, 3 and 4 are recorded in the replay buffer.
    static_assert(ITERATIONS >= 5 && (ITERATIONS - 2) % 3 == 0, "the replayed passes must be whole groups of 3");

    // Pass 0: row 0 is in LREG2
    TTI_SFPLOADMACRO((0 << 2) | 2, InstrModLoadStore::INT32, ADDR_MOD_3, 0);
    TTI_SFPSHFT2(p_sfpu::LREG2, p_sfpu::LREG14, p_sfpu::LREG7, sfpi::SFPSHFT2_MOD1_SHFT_LREG);
    TTI_SFPLOADMACRO((1 << 2) | 2, InstrModLoadStore::INT32, ADDR_MOD_3, 0);
    TTI_SFPNOP;
    TTI_SFPNOP;

    // Pass 1: row 1 is in LREG3, row 0 in LREG2
    TTI_SFPLOADMACRO((0 << 2) | 3, InstrModLoadStore::INT32, ADDR_MOD_3, 2);
    TTI_SFPSHFT2(p_sfpu::LREG3, p_sfpu::LREG14, p_sfpu::LREG7, sfpi::SFPSHFT2_MOD1_SHFT_LREG);
    TTI_SFPLOADMACRO((1 << 2) | 3, InstrModLoadStore::INT32, ADDR_MOD_3, 2);
    TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG12, p_sfpu::LCONST_0, c, 0);
    TTI_SFPNOP;

    // Passes 2, 3 and 4 run while they are recorded
    TTI_REPLAY(0, 15, 1, 1);
#pragma GCC unroll 3
    for (int g = 2; g < 5; g++) {
        const int v = 2 + (g % 3);              // row g
        const int v_prev = 2 + ((g + 2) % 3);   // row g-1
        const int v_prev2 = 2 + ((g + 1) % 3);  // row g-2
        TT_SFPLOADMACRO((0 << 2) | (v & 3), InstrModLoadStore::INT32, ADDR_MOD_3, 4 | (v >> 2));
        TT_SFPSHFT2(v, p_sfpu::LREG14, p_sfpu::LREG7, sfpi::SFPSHFT2_MOD1_SHFT_LREG);
        TT_SFPLOADMACRO((1 << 2) | (v & 3), InstrModLoadStore::INT32, ADDR_MOD_3, 4 | (v >> 2));
        TT_SFPMAD(v_prev, p_sfpu::LREG12, p_sfpu::LCONST_0, c, 0);
        TT_SFPSTORE(v_prev2, InstrModLoadStore::FP32, ADDR_MOD_2, 0);
    }

    // Passes 5 to ITERATIONS - 1
#pragma GCC unroll 16
    for (int r = 1; r < (ITERATIONS - 2) / 3; r++) {
        TTI_REPLAY(0, 15, 0, 0);
    }

    // Pass ITERATIONS: the last row is in LREG3, the row before it in LREG2
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG12, p_sfpu::LCONST_0, c, 0);
    TTI_SFPSTORE(p_sfpu::LREG2, InstrModLoadStore::FP32, ADDR_MOD_2, 0);
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPSTORE(p_sfpu::LREG3, InstrModLoadStore::FP32, ADDR_MOD_3, 0);
#endif
}

template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void calculate_typecast_uint32_to_fp32() {
    // Split x = high * 2^23 + low. Both high - 1 and 2^23 + low are exact FP32
    // values, so (high - 1) * 2^23 + (2^23 + low) rounds only once.
    // L12 = -23; L13 = 2^23. SFPSETMAN constructs 2^23 + low directly.
#ifdef DISABLE_SFPLOADMACRO
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_3, 0);
        TTI_SFPSHFT2(p_sfpu::LREG0, p_sfpu::LREG12, p_sfpu::LREG0, sfpi::SFPSHFT2_MOD1_SHFT_LREG);
        TTI_SFPCAST(p_sfpu::LREG0, p_sfpu::LREG0, 0);
        TTI_SFPADDI(0xbf80, p_sfpu::LREG0, 0);  // -1.0
        TTI_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::INT32, ADDR_MOD_3, 0);
        TTI_SFPSETMAN(0, p_sfpu::LREG13, p_sfpu::LREG1, 0);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG13, p_sfpu::LREG1, p_sfpu::LREG1, 0);
        TTI_SFPNOP;
        TTI_SFPSTORE(p_sfpu::LREG1, InstrModLoadStore::FP32, ADDR_MOD_2, 0);
    }
#else
    // Three issued instructions per row. Alternate register pairs so the next
    // row can start before the previous row's MAD and store finish.
    //
    // t | Load | Simple             | MAD                | Round    | Store |
    // 0 | h    |                    |                    |          |       |
    // 1 | l    |                    |                    | h >>= 23 |       |
    // 2 |      | h = cast(h)        |                    |          |       |
    // 3 | next | l = setman(L13, l) | h += -1.0          |          |       |
    // 5 |      |                    | l = h * L13 + l    |          |       |
    // 7 |      |                    |                    |          | l     |
    // The final MAD is issued explicitly; the remaining operations are macros.
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        const int h = d & 1;
        const int l = 2 + (d & 1);
        TT_SFPLOADMACRO((0 << 2) | (h & 3), InstrModLoadStore::INT32, ADDR_MOD_3, h >> 2);
        TT_SFPLOADMACRO((1 << 2) | (l & 3), InstrModLoadStore::INT32, ADDR_MOD_2, l >> 2);
        if (d == 0) {
            TTI_SFPNOP;
        } else {
            const int prev_h = (d - 1) & 1;
            const int prev_l = 2 + ((d - 1) & 1);
            TT_SFPMAD(prev_h, p_sfpu::LREG13, prev_l, prev_l, 0);
        }
    }
    if constexpr (ITERATIONS > 0) {
        TTI_SFPNOP;
        TTI_SFPNOP;
        constexpr int h = (ITERATIONS - 1) & 1;
        constexpr int l = 2 + ((ITERATIONS - 1) & 1);
        TTI_SFPMAD(h, p_sfpu::LREG13, l, l, 0);
        TTI_SFPNOP;
        TTI_SFPNOP;
    }
#endif
}

template <bool APPROXIMATION_MODE, int ITERATIONS, bool is_fp32_dest_acc_en>
inline void calculate_typecast_uint16_to_uint32() {
#ifdef DISABLE_SFPLOADMACRO
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_3, 0);
        TTI_SFPAND(0, p_sfpu::LREG1, p_sfpu::LREG0, 0);
        TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_2, 0);
    }
#else
    if constexpr (!is_fp32_dest_acc_en) {
        // 16-bit Dest: SFPLOADMACRO fast path, throughput of 1 cycle per input row. The UINT16 load
        // keeps only the low 16 bits (the UInt16 value) and zero-extends them, so the INT32 store
        // matches the plain loop's INT32 load + 0xFFFF mask.
        //
        // Notation: [x] means scheduled by SFPLOADMACRO with VD=x.
        //
        // t | Load | Simple | MAD | Round | Store |
        // - | ---- | ------ | --- | ----- | ----- |
        // 0 | [v]  |        |     |       |       |
        // 0 | ...  |        |     |       | [v]   |

        constexpr int v = p_sfpu::LREG0;

#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            TTI_SFPLOADMACRO((0 << 2) | (v & 3), InstrModLoadStore::UINT16, ADDR_MOD_2, v >> 2);
        }
        TTI_SFPNOP;
    } else {
        // 32-bit Dest: the macro's UINT16 load cannot reproduce the INT32 + 0xFFFF mask path, so
        // this case uses the plain loop. The init still armed the macro Misc word, so disarm the
        // leftover state first (WH hangs otherwise running a plain loop with it, #46751).
        disarm_sfploadmacro_misc();
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_3, 0);
            TTI_SFPAND(0, p_sfpu::LREG1, p_sfpu::LREG0, 0);
            TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_2, 0);
        }
    }
#endif
}

template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void calculate_typecast_uint32_to_uint16() {
    // Saturation: x >= 2^16 exactly when clz(x) < 16 (SFPLZ returns 32 for x == 0, and reads
    // bit 31 as data), so those lanes are overwritten with 0xFFFF and the rest keep x, whose
    // high half is already zero. The LO16 store (SFPSTORE mode 9) swaps the 16-bit halves, so
    // the UInt16 result lands in the high half of the Dest word, where the packer reads it.
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vUInt x = sfpi::dst_reg[0].template mode<sfpi::DataLayout::U32>(ADDR_MOD_3);
        v_if(sfpi::lz(x) < UINT16_BIT_WIDTH) { x = sfpi::vUInt(UINT16_SATURATE_VALUE); }
        v_endif;
        // No dst_reg++: the ADDR_MOD_2 store (hardware slot 6, dest.incr = 2 from
        // init_typecast_uint32_to_uint16) advances Dest to the next row.
        sfpi::dst_reg[0].template mode<sfpi::DataLayout::LO16>(ADDR_MOD_2) = x;
    }
}

template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void calculate_typecast_int32_to_uint16() {
#ifdef DISABLE_SFPLOADMACRO
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_3, 0);
        TTI_SFPCAST(p_sfpu::LREG0, p_sfpu::LREG0, 0);
        TTI_SFPSWAP(0, p_sfpu::LCONST_0, p_sfpu::LREG0, 9);
        TTI_SFPNOP;  // SFPSWAP's second write can collide with the SFP_STOCH_RND write
        TTI_SFP_STOCH_RND(0, 0, p_sfpu::LCONST_0, p_sfpu::LREG0, p_sfpu::LREG0, sfpi::SFPSTOCHRND_MOD1_FP32_TO_UINT16);
        TTI_SFPSTORE(p_sfpu::LREG0, SFPSTORE_MODE_SWAP_HI_LO16, ADDR_MOD_2, 0);
    }
#else
    // This uses SFPLOADMACRO to achieve a throughput of 3 cycles per input row.
    //
    // Notation: [x] means scheduled by SFPLOADMACRO with VD=x.
    //
    // t | Load | Simple            | MAD | Round            | Store   |
    // - | ---- | ----------------- | --- | ---------------- | ------- |
    // 0 | [a]  |                   |     |                  |         |
    // 1 |      | a = cast_fp32(a)  |     |                  |         |
    // 2 | nop  | [a] = max(0.0, a) |     |                  |         |
    // 0 | ...  | (must be idle)    |     |                  |         |
    // 1 | ...  |                   |     | [a] L16 = rnd(a) |         |
    // 2 | ...  |                   |     |                  | [a] swap|
    //
    // Simple/Round sub-units can be used simultaneously if one has VD=16 and
    // the other VD!=16.  The following steps clamp the input value to 0-65535:
    //
    // a = cast_fp32(a); this allows us to use SFPSTOCHRND later to convert to uint16, clamping to 65535.
    // swap_minmax(0.0, a); since SFPSTOCHRND takes the absolute value before clamping, we use SFPSWAP to clamp negative
    // values to 0.0. L16 = rnd(a); finally, we use SFPSTOCHRND to clamp large values to 65535, using VD=16. The macro
    // Store uses SFPSTORE_MODE_SWAP_HI_LO16, matching the plain-loop store that lands the uint16 in the high 16 bits.

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        int a = d & 1;  // alternate between p_sfpu::LREG0 and p_sfpu::LREG1
        TT_SFPLOADMACRO((0 << 2) | (a & 3), InstrModLoadStore::INT32, ADDR_MOD_2, a >> 2);
        TT_SFPCAST(a, a, 0);
        TTI_SFPNOP;
    }
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
#endif
}

template <bool APPROXIMATION_MODE>
inline void init_typecast_fp32_to_fp16b() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    sfpi::vConstIntPrgm0 = 1;
    sfpi::vConstIntPrgm1 = 0x7fff;
    sfpi::vConstIntPrgm2 = 0xffff0000;
}

template <bool APPROXIMATION_MODE>
inline void init_typecast_uint16_to_uint32() {
    math::reset_counters(p_setrwc::SET_ABD_F);
#ifdef DISABLE_SFPLOADMACRO
    TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_USHORT, UINT16_LOW_MASK);
#else
    // The 32-bit Dest (is_fp32_dest_acc_en) path of calculate_typecast_uint16_to_uint32 falls
    // back to the plain loop, which masks the loaded word with LREG1. Load the mask here
    // so that path is correct; the macro-programming below only targets LREG0, so LREG1
    // survives. The 16-bit Dest macro path does not read LREG1. The init cannot see
    // is_fp32_dest_acc_en (the dispatch passes only APPROX), so the 32-bit Dest calc disarms the
    // macro before its plain loop (see disarm_sfploadmacro_misc / #46751).
    TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_USHORT, UINT16_LOW_MASK);

    // Macro 0: store only (the UINT16 load already zero-extends the UInt16 value).
    {
        constexpr std::uint32_t simple_bits = 0;
        constexpr std::uint32_t mad_bits = 0;
        constexpr std::uint32_t round_bits = 0;
        constexpr std::uint32_t store_bits = 0x00 | 0x00 | (0 << 3) | 3;

        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 0, 0);
    }

    // Misc: {
    //   StoreMod0: INT32,
    //   UsesLoadMod0ForStore: {0},
    //   UnitDelayKind: {1}, (WaitForElapsedInstructions=1)
    // }
    TTI_SFPCONFIG(0x100 | InstrModLoadStore::INT32, 8, 1);
#endif
}

// SFPCAST interprets its input as sign-magnitude, so bit 31 of the source flags the case
// that needs a post-cast fixup. vConstIntPrgm0 (LREG12) is preloaded with -31 -- the shift
// amount used by init_typecast_int32_to_fp32 to extract that bit.
inline void preload_sign_magnitude_cast_fixup() { sfpi::vConstIntPrgm0 = -31; }

// The uint16, int32 and uint32 to BFloat16 inits call this. It puts -65535.0 in LREG12 and 65536.0 in LREG13
// for the two multiply-adds of the rounding.
inline void preload_bf16_rne_constants() {
    sfpi::vConstFloatPrgm0 = -65535.0f;
    sfpi::vConstFloatPrgm1 = 65536.0f;
}

template <bool APPROXIMATION_MODE>
inline void init_typecast_uint32_to_fp32() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    sfpi::vConstIntPrgm0 = -23;
    sfpi::vConstFloatPrgm1 = 8388608.0f;  // 2^23
#ifndef DISABLE_SFPLOADMACRO
    // Instruction templates: shift, cast, subtract 1.0, construct 2^23 + low.
    TTI_SFPSHFT2(0, p_sfpu::LREG12, 12, sfpi::SFPSHFT2_MOD1_SHFT_LREG);
    TTI_SFPCAST(0, 13, 0);
    TTI_SFPADDI(0xbf80, 14, 0);
    TTI_SFPSETMAN(0, p_sfpu::LREG13, 15, 0);

    // A disabled unit must also use delay 7, otherwise it can cancel a pending
    // instruction from an earlier load macro at the same delay.
    constexpr std::uint32_t disabled = 7 << 3;
    // Macro 0: high = fp32(x >> 23) - 1.0.
    {
        constexpr std::uint32_t simple_bits = (1 << 3) | (4 + 1);
        constexpr std::uint32_t mad_bits = (2 << 3) | (4 + 2);
        constexpr std::uint32_t round_bits = 0x80 | (0 << 3) | (4 + 0);
        constexpr std::uint32_t store_bits = disabled;
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 0, 0);
    }
    // Macro 1: low = 2^23 + (x & 0x7fffff); store after the explicit MAD.
    {
        constexpr std::uint32_t simple_bits = 0x80 | (1 << 3) | (4 + 3);
        constexpr std::uint32_t mad_bits = disabled;
        constexpr std::uint32_t round_bits = disabled;
        constexpr std::uint32_t store_bits = (5 << 3) | 3;
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 1, 0);
    }
    // FP32 stores; all units wait for issued SFPU instructions, so a stalled
    // instruction stream cannot let the store overtake the explicit MAD.
    TTI_SFPCONFIG(0xf00 | InstrModLoadStore::FP32, 8, 1);
#endif
}

template <bool APPROXIMATION_MODE>
inline void init_typecast_int32_to_fp32() {
    math::reset_counters(p_setrwc::SET_ABD_F);
#ifndef DISABLE_SFPLOADMACRO
    constexpr int t = p_sfpu::LREG4;

    preload_sign_magnitude_cast_fixup();

    // InstructionTemplate[0]
    TTI_SFPSETSGN(0, t, 12, 0);

    // InstructionTemplate[1]
    TTI_SFPMAD(0, p_sfpu::LCONST_1, 0, 13, 4);  // SFPMAD_MOD1_INDIRECT_VA

    // Macro 0: [v]
    {
        constexpr std::uint32_t simple_bits = 0x80 | 0x00 | (3 << 3) | (4 + 0);
        constexpr std::uint32_t mad_bits = 0x00 | 0x40 | (4 << 3) | (4 + 1);
        constexpr std::uint32_t round_bits = 0;
        constexpr std::uint32_t store_bits = 0x00 | 0x40 | (6 << 3) | 3;

        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 0, 0);
    }

    // Misc: {
    //   StoreMod0: FP32,
    //   UsesLoadMod0ForStore: {0},
    //   UnitDelayKind: {1}, (WaitForElapsedInstructions=1)
    // }
    TTI_SFPCONFIG(0x100 | InstrModLoadStore::FP32, 8, 1);
#endif
}

template <bool APPROXIMATION_MODE>
inline void init_typecast_int32_to_fp16b() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    preload_bf16_rne_constants();
    sfpi::vConstIntPrgm2 = -31;  // LREG14, the shift that extracts the sign bit
#ifndef DISABLE_SFPLOADMACRO
    constexpr int t = p_sfpu::LREG4;

    // InstructionTemplate[0]
    TTI_SFPSETSGN(0, t, 12, 0);

    // InstructionTemplate[1]
    TTI_SFPMAD(0, p_sfpu::LCONST_1, 0, 13, 4);  // SFPMAD_MOD1_INDIRECT_VA

    // Macro 0: [v]
    {
        constexpr std::uint32_t simple_bits = 0x80 | 0x00 | (5 << 3) | (4 + 0);
        constexpr std::uint32_t mad_bits = 0x00 | 0x00 | (6 << 3) | (4 + 1);
        constexpr std::uint32_t round_bits = 7 << 3;  // not used
        constexpr std::uint32_t store_bits = 7 << 3;  // not used, the kernel stores with SFPSTORE

        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 0, 0);
    }

    // Misc: {
    //   StoreMod0: DEFAULT,
    //   UsesLoadMod0ForStore: {0},
    //   UnitDelayKind: {1,1,1,1}, (WaitForElapsedInstructions=1 for all units)
    // }
    TTI_SFPCONFIG(0xf00 | InstrModLoadStore::DEFAULT, 8, 1);
#endif
}

template <bool APPROXIMATION_MODE>
inline void init_typecast_uint16_to_fp32() {
    math::reset_counters(p_setrwc::SET_ABD_F);
#ifdef DISABLE_SFPLOADMACRO
    TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_USHORT, UINT16_LOW_MASK);
#else
    // The 32-bit Dest (is_fp32_dest_acc_en) path of calculate_typecast_uint16_to_fp32 falls
    // back to the plain loop, which masks the loaded word with LREG1. Load the mask here
    // so that path is correct; the macro-programming below only targets LREG0, so LREG1
    // survives. The 16-bit Dest macro path does not read LREG1. The init cannot see
    // is_fp32_dest_acc_en (the dispatch passes only APPROX), so the 32-bit Dest calc disarms the
    // macro before its plain loop (see disarm_sfploadmacro_misc / #46751).
    TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_USHORT, UINT16_LOW_MASK);

    // InstructionTemplate[0]
    TTI_SFPCAST(0, 12, 0);

    // Macro 0
    {
        constexpr std::uint32_t simple_bits = 0x00 | 0x40 | (0 << 3) | (4 + 0);
        constexpr std::uint32_t mad_bits = 0;
        constexpr std::uint32_t round_bits = 0;
        constexpr std::uint32_t store_bits = 0x00 | 0x40 | (1 << 3) | 3;

        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 0, 0);
    }

    // Misc: {
    //   StoreMod0: FP32,
    //   UsesLoadMod0ForStore: {0},
    //   UnitDelayKind: {1}, (WaitForElapsedInstructions=1)
    // }
    TTI_SFPCONFIG(0x100 | InstrModLoadStore::FP32, 8, 1);
#endif
}

template <bool APPROXIMATION_MODE>
inline void init_typecast_uint16_to_fp16b() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    preload_bf16_rne_constants();
#ifndef DISABLE_SFPLOADMACRO
    // InstructionTemplate[0]
    TTI_SFPCAST(0, 12, 0);

    // InstructionTemplate[1]: VA = 65536.0, VB = the row (bit 7 of the MAD byte), VC = c
    TTI_SFPMAD(p_sfpu::LREG13, 0, p_sfpu::LREG4, 13, 0);

    // Macro 0
    {
        constexpr std::uint32_t simple_bits = 0x00 | 0x00 | (0 << 3) | (4 + 0);
        constexpr std::uint32_t mad_bits = 0x80 | 0x00 | (3 << 3) | (4 + 1);
        constexpr std::uint32_t round_bits = 7 << 3;  // not used
        constexpr std::uint32_t store_bits = 0x00 | 0x00 | (5 << 3) | 3;

        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 0, 0);
    }

    // Misc: {
    //   StoreMod0: DEFAULT,
    //   UsesLoadMod0ForStore: {0},
    //   UnitDelayKind: {1}, (WaitForElapsedInstructions=1)
    // }
    TTI_SFPCONFIG(0x100 | InstrModLoadStore::DEFAULT, 8, 1);
#endif
}

template <bool APPROXIMATION_MODE>
inline void init_typecast_uint32_to_fp16b() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    preload_bf16_rne_constants();
    sfpi::vConstIntPrgm2 = -31;  // LREG14, the shift that extracts the sign bit
#ifndef DISABLE_SFPLOADMACRO
    // InstructionTemplate[0]
    TTI_SFPSETSGN(0, 0, 12, 1);  // clear the sign bit

    // InstructionTemplate[1]
    TTI_SFPCAST(0, 13, 0);

    // InstructionTemplate[2]
    TTI_SFPMAD(0, p_sfpu::LCONST_1, 0, 14, 4);  // SFPMAD_MOD1_INDIRECT_VA

    // InstructionTemplate[3]: VA = 65536.0, VB = the row (bit 7 of the MAD byte), VC = c (LREG5)
    TTI_SFPMAD(p_sfpu::LREG13, 0, p_sfpu::LREG5, 15, 0);

    // A disabled unit must also use delay 7, otherwise it can cancel a pending
    // instruction from an earlier load macro at the same delay.
    constexpr std::uint32_t disabled = 7 << 3;

    // Macro 0: set sign at delay 3 (slot 4), fix-up at delay 5 (slot 6).
    {
        constexpr std::uint32_t simple_bits = 0x00 | 0x00 | (3 << 3) | (4 + 0);
        constexpr std::uint32_t mad_bits = 0x00 | 0x00 | (5 << 3) | (4 + 2);
        constexpr std::uint32_t round_bits = disabled;
        constexpr std::uint32_t store_bits = disabled;

        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 0, 0);
    }

    // Macro 1: the second load of the row. Cast at delay 2 (slot 5), second multiply-add at delay 7 (slot 10).
    {
        constexpr std::uint32_t simple_bits = 0x00 | 0x00 | (2 << 3) | (4 + 1);
        constexpr std::uint32_t mad_bits = 0x80 | 0x00 | (7 << 3) | (4 + 3);
        constexpr std::uint32_t round_bits = disabled;
        constexpr std::uint32_t store_bits = disabled;

        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 1, 0);
    }

    // Misc: {
    //   StoreMod0: FP32,
    //   UsesLoadMod0ForStore: {0},
    //   UnitDelayKind: {1,1,1,1}, (WaitForElapsedInstructions=1 for all units)
    // }
    TTI_SFPCONFIG(0xf00 | InstrModLoadStore::FP32, 8, 1);
#endif
}

template <bool APPROXIMATION_MODE>
inline void init_typecast_fp32_to_uint16() {
    math::reset_counters(p_setrwc::SET_ABD_F);
#ifndef DISABLE_SFPLOADMACRO
    // Programs the macro used by the 16-bit Dest (UINT16 store) path of
    // calculate_typecast_fp32_to_uint16. The 32-bit Dest path uses the plain loop and
    // disarms this macro first (the init cannot see is_fp32_dest_acc_en; see #46751).

    // InstructionTemplate[0]
    TTI_SFPSWAP(0, p_sfpu::LCONST_0, 12, sfpi::SFPSWAP_MOD1_VEC_MAX_MIN);  // L[VD] = max(0, L[VD])
    TTI_SFPNOP;  // The instruction after a template SFPSWAP executes twice

    // InstructionTemplate[1]
    TTI_SFP_STOCH_RND(0, 0, 0, 0, 13, sfpi::SFPSTOCHRND_MOD1_FP32_TO_UINT16);

    // InstructionTemplate[2]
    TTI_SFPADDI(0xBF00, 14, 0);  // L[VD] += -0.5

    // Macro 0, one load every 2 cycles: MAD x - 0.5 at delay 0, Simple max(0, .) at 3, Round at
    // 5, Store at 6. The swap lands on a cycle with no MAD and is followed by one with no Simple
    // or Round. [v] is live for 7 cycles, so VD rotates over four LRegs and the loop ends with
    // six SFPNOPs to drain the last macro.
    {
        constexpr std::uint32_t simple_bits = 0x80 | 0x00 | (3 << 3) | (4 + 0);
        constexpr std::uint32_t mad_bits = 0x00 | 0x00 | (0 << 3) | (4 + 2);
        constexpr std::uint32_t round_bits = 0x00 | 0x40 | (5 << 3) | (4 + 1);
        constexpr std::uint32_t store_bits = 0x00 | 0x40 | (6 << 3) | 3;

        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 0, 0);
    }

    // Misc: {
    //   StoreMod0: UINT16,
    //   UsesLoadMod0ForStore: {0},
    //   UnitDelayKind: {1}, (WaitForElapsedInstructions=1)
    // }
    TTI_SFPCONFIG(0x100 | InstrModLoadStore::UINT16, 8, 1);
#endif
}

template <bool APPROXIMATION_MODE>
inline void init_typecast_uint32_to_uint16() {
    math::reset_counters(p_setrwc::SET_ABD_F);
}

template <bool APPROXIMATION_MODE>
inline void init_typecast_int32_to_uint16() {
    math::reset_counters(p_setrwc::SET_ABD_F);
#ifndef DISABLE_SFPLOADMACRO
    // InstructionTemplate[0]
    TTI_SFPSWAP(0, p_sfpu::LCONST_0, 12, sfpi::SFPSWAP_MOD1_VEC_MAX_MIN);  // L[VD] = max(0, L[VD])
    TTI_SFPNOP;  // The instruction after a template SFPSWAP executes twice

    // InstructionTemplate[1]
    TTI_SFP_STOCH_RND(0, 0, 0, 0, 13, sfpi::SFPSTOCHRND_MOD1_FP32_TO_UINT16);

    // Macro 0
    {
        constexpr std::uint32_t simple_bits = 0x80 | 0x00 | (1 << 3) | (4 + 0);
        constexpr std::uint32_t mad_bits = 0;
        constexpr std::uint32_t round_bits = 0x00 | 0x40 | (3 << 3) | (4 + 1);
        constexpr std::uint32_t store_bits = 0x00 | 0x40 | (4 << 3) | 3;

        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 0, 0);
    }

    // Misc: {
    //   StoreMod0: SFPSTORE_MODE_SWAP_HI_LO16 (swap hi/lo 16 before write),
    //   UsesLoadMod0ForStore: {0},
    //   UnitDelayKind: {1}, (WaitForElapsedInstructions=1)
    // }
    TTI_SFPCONFIG(0x100 | SFPSTORE_MODE_SWAP_HI_LO16, 8, 1);
#endif
}

template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void calculate_typecast_fp32_to_uint8() {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; ++d) {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_3, 0);
        // result = 0 (default for zero, subnormals, and |in| < 1.0)
        TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_USHORT, 0);
        // exponent = exexp(in); LaneEnabled = |in| >= 1.0
        // (CC flags avoid SFPEXEXP quirk: zero/subnormal biased_exp=0 returns wrong value)
        TTI_SFPEXEXP(
            0, p_sfpu::LREG0, p_sfpu::LREG2, sfpi::SFPEXEXP_MOD1_SET_CC_SGN_EXP | sfpi::SFPEXEXP_MOD1_SET_CC_COMP_EXP);
        // exponent -= 31; LaneEnabled &= exponent < 31. SFPSHFT shifts by (amount & 31), so an
        // unbounded exponent - 23 wraps for exponents 55..62, 87..94 and 119..126 and leaves
        // mantissa bits in the low byte. Every finite |in| >= 2^31 is a multiple of 256, so its
        // uint8 wrap is 0; inf/NaN (exponent 128) are masked off the same way and also give 0.
        // Masked lanes keep the result of 0.
        TTI_SFPIADD(-31 & 0xfff, p_sfpu::LREG2, p_sfpu::LREG2, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_LT0);
        // mantissa = exman(in, sfpi::MantissaMode::ImplicitOne)
        TTI_SFPEXMAN(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);
        // exponent += 8 (shift_amount = original exponent - 23)
        TTI_SFPIADD(8, p_sfpu::LREG2, p_sfpu::LREG2, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
        // result = floor(|in|)
        TTI_SFPSHFT(0, p_sfpu::LREG2, p_sfpu::LREG1, 0);
        // LaneEnabled = in < 0
        TTI_SFPSETCC(0, p_sfpu::LREG0, 0, sfpi::SFPSETCC_MOD1_LREG_LT0);
        // result = -result  (two's complement negate)
        TTI_SFPIADD(
            0, p_sfpu::LCONST_0, p_sfpu::LREG1, sfpi::SFPIADD_MOD1_ARG_2SCOMP_LREG_DST | sfpi::SFPIADD_MOD1_CC_NONE);
        // LaneEnabled = true
        TTI_SFPENCC(0, 0, 0, 0);
        // result &= 0xFF (the low byte of the two's-complement -|v| is already the uint8 wrap;
        // adding 256 first cannot change it)
        TTI_SFPAND(0, p_sfpu::LREG12, p_sfpu::LREG1, 0);
        TTI_SFPSTORE(p_sfpu::LREG1, InstrModLoadStore::INT32, ADDR_MOD_2, 0);
    }
}

// The uint8 wrap of any 32-bit input is its low byte: (x + 256) & 0xFF == x & 0xFF (adding 256
// never touches bits 7:0, mod-2^32 wrap included) and (x & 0xFFFF) & 0xFF == x & 0xFF, so neither a
// bias nor a UInt16 pre-mask is needed; `u16` is kept for the dispatchers but selects nothing.
template <bool APPROXIMATION_MODE, int ITERATIONS, bool u16 = false>
inline void calculate_typecast_uint_to_uint8() {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; ++d) {
        sfpi::vInt x = sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>(ADDR_MOD_3);
        sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>(ADDR_MOD_2) = x & sfpi::vConstIntPrgm0;
    }
}

template <bool APPROXIMATION_MODE, int ITERATIONS, bool CLAMP_TO_UINT16 = false>
inline void calculate_typecast_int8_to_int32() {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; ++d) {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_3, 0);
        TTI_SFPXOR(0, p_sfpu::LREG12, p_sfpu::LREG0, 0);  // e = b ^ 0x80 to get excess 128
        if constexpr (CLAMP_TO_UINT16) {
            TTI_SFPIADD(
                TYPECAST_INT8_MINUS_128_IMM12,
                p_sfpu::LREG0,
                p_sfpu::LREG0,
                sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_LT0);
            TTI_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);  // negatives clamp to 0
            TTI_SFPENCC(0, 0, 0, 0);
            TTI_SFPSTORE(p_sfpu::LREG0, SFPSTORE_MODE_SWAP_HI_LO16, ADDR_MOD_2, 0);
        } else {
            TTI_SFPIADD(
                TYPECAST_INT8_MINUS_128_IMM12,
                p_sfpu::LREG0,
                p_sfpu::LREG0,
                sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
            TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_2, 0);
        }
    }
}

// Also serves the Float16_b/Bfp8_b/Bfp4_b outputs. Those need no FP32_TO_FP16B round before the
// store the way the uint path does, because every value here is in [-128, 127] and so is exact in
// bfloat16's 8-bit significand.
template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void calculate_typecast_int8_to_fp32() {
#ifdef DISABLE_SFPLOADMACRO
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; ++d) {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_3, 0);
        TTI_SFPXOR(0, p_sfpu::LREG12, p_sfpu::LREG0, 0);  // e = b ^ 0x80 in [0, 255]
        TTI_SFPCAST(p_sfpu::LREG0, p_sfpu::LREG0, 0);
        TTI_SFPADDI(TYPECAST_INT8_MINUS_128_IMM16, p_sfpu::LREG0, 0);
        TTI_SFPNOP;  // SFPADDI result is not readable next cycle
        TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::FP32, ADDR_MOD_2, 0);
    }
#else
    // This uses SFPLOADMACRO to achieve a throughput of 3 issue slots per input row. The XOR -> CAST
    // order is forced (SFPCAST reads sign-magnitude), so only the scheduling changes: the macros
    // below hold the same XOR, CAST and subtract, spread across the Simple, MAD and Store sub-units
    // so consecutive rows overlap.
    //
    // Three macros is not a requirement: macro 2 carries only the Store, and its load is dead,
    // unlike in init_typecast_uint32_to_fp32 where the MAD reads the loaded value back through an
    // indirect VA. Folding the Store onto macro 1 would cut this to 2 slots per row, at the cost of
    // leaning on the minimum MAD-to-Store delay. Left alone because the gain would not show up:
    // even moving from the plain loop to macros only helped at 32x32, with larger shapes
    // bandwidth-bound.
    //
    // Notation: [x] means scheduled by SFPLOADMACRO with VD=x.
    //
    // Note: L0=-128.0, added by MAD to undo the excess 128 bias the XOR applied to a.
    //
    // t | Load | Simple         | MAD              | Round | Store    |
    // - | ---- | -------------- | ---------------- | ----- | -------- |
    // 0 | [a]  |                |                  |       |          |
    // 1 | [b]  | [a] = a ^ 0x80 |                  |       |          |
    // 2 | [L7] | [b] = cast(a)  |                  |       |          |
    // 0 | ...  |                |                  |       |          |
    // 1 | ...  |                | [b] L16 = L0 + b |       |          |
    // 2 | ...  |                |                  |       |          |
    // 0 | ...  |                |                  |       | [L7] L16 |

    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_FLOATB, TYPECAST_INT8_MINUS_128_IMM16);

    constexpr int a = p_sfpu::LREG2;
    constexpr int b = p_sfpu::LREG3;
    constexpr int L7 = p_sfpu::LREG7;

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        TTI_SFPLOADMACRO((0 << 2) | (a & 3), InstrModLoadStore::INT32, ADDR_MOD_3, a >> 2);
        TTI_SFPLOADMACRO((1 << 2) | (b & 3), InstrModLoadStore::INT32, ADDR_MOD_3, b >> 2);
        TTI_SFPLOADMACRO((2 << 2) | (L7 & 3), InstrModLoadStore::INT32, ADDR_MOD_2, L7 >> 2);
    }
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
#endif
}

template <bool APPROXIMATION_MODE>
inline void init_typecast_fp32_to_uint8() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    sfpi::vConstIntPrgm0 = 0xFF;
}

template <bool APPROXIMATION_MODE>
inline void init_typecast_uint_to_uint8() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    sfpi::vConstIntPrgm0 = 0xFF;
}

template <bool APPROXIMATION_MODE>
inline void init_typecast_int8_input() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    sfpi::vConstIntPrgm0 = INT8_SIGN_MASK;
}

template <bool APPROXIMATION_MODE>
inline void init_typecast_int8_to_fp32() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    sfpi::vConstIntPrgm0 = INT8_SIGN_MASK;
#ifndef DISABLE_SFPLOADMACRO
    constexpr int a = p_sfpu::LREG2;

    // InstructionTemplate[0]
    TTI_SFPXOR(0, p_sfpu::LREG12, 12, 0);

    // InstructionTemplate[1]
    TTI_SFPCAST(a, 13, 0);

    // InstructionTemplate[2]
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LCONST_1, 0, 14, 0);

    // Macro 0: [a]
    {
        constexpr std::uint32_t simple_bits = 0x80 | 0x00 | (0 << 3) | (4 + 0);
        constexpr std::uint32_t mad_bits = 0;

        TTI_SFPCONFIG((mad_bits << 8) | simple_bits, 4 + 0, 1);
    }
    // Macro 1: [b]
    {
        constexpr std::uint32_t simple_bits = 0x80 | 0x00 | (0 << 3) | (4 + 1);
        constexpr std::uint32_t mad_bits = 0x00 | 0x40 | (2 << 3) | (4 + 2);

        TTI_SFPCONFIG((mad_bits << 8) | simple_bits, 4 + 1, 1);
    }
    // Macro 2: [L7]
    {
        constexpr std::uint32_t simple_bits = 0;
        constexpr std::uint32_t mad_bits = 0;
        constexpr std::uint32_t round_bits = 0;
        constexpr std::uint32_t store_bits = 0x00 | 0x40 | (3 << 3) | 3;

        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 2, 0);
    }

    // Misc: {
    //   StoreMod0: FP32,
    //   UsesLoadMod0ForStore: {0,0,0},
    //   UnitDelayKind: {1,1,1}, (WaitForElapsedInstructions=1)
    // }
    TTI_SFPCONFIG(0x700 | InstrModLoadStore::FP32, 8, 1);
#endif
}

}  // namespace sfpu
}  // namespace ckernel

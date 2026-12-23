// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
// SPDX-FileCopyrightText: © 2026 Jason Davies <jason@jasondavies.com>
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"

using namespace sfpi;

namespace ckernel {
namespace sfpu {

template <bool IS_MAX_OP = true, int ITERATIONS = 8>
inline void calculate_binary_max_min(const uint dst_index_in0, const uint dst_index_in1, const uint dst_index_out) {
    uint offset0 = (dst_index_in0 * 32) << 1;
    uint offset1 = (dst_index_in1 * 32) << 1;
    uint offset2 = (dst_index_out * 32) << 1;

#ifdef DISABLE_SFPLOADMACRO
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        // Swap and store maximum in lreg1, minimum in lreg0
        TT_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, offset0);
        TT_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_7, offset1);
        TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG0, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
        TT_SFPSTORE(IS_MAX_OP ? p_sfpu::LREG1 : p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_6, offset2);
    }
#else
    constexpr int b = p_sfpu::LREG2;
    constexpr int c = p_sfpu::LREG3;

    if (dst_index_out == dst_index_in0 || dst_index_out == dst_index_in1) {
        // The output tile is one of the inputs: the SFPLOADMACRO that loads that input also carries the store, so
        // the third word of the general form is not needed. This uses macros 2 and 3 to achieve a throughput of
        // 2 cycles per input row.
        //
        // Notation: [x] means scheduled by SFPLOADMACRO with VD=x. a is the input that is overwritten, b the other.
        //
        // t | Load | Simple              | MAD | Round | Store |
        // - | ---- | ------------------- | --- | ----- | ----- |
        // 0 |  b   |                     |     |       |       |
        // 1 | [a]  |                     |     |       |       |
        // 0 | ...  | swap_minmax([a], b) |     |       |       |
        // 1 | ...  |                     |     |       |       |
        // 0 | ...  |                     |     |       | [a]   |
        //
        // SFPSWAP writes both of its registers one cycle late, so the register that holds b is still being written
        // when the next row loads its b. Rows therefore alternate between (a, b) = (LREG0, LREG2) and (LREG1, LREG3).
        // SFPSWAP orders the two 32-bit patterns as sign-magnitude numbers, which is a strict total order, so the
        // result does not depend on which of the two inputs is loaded by the SFPLOADMACRO.
        const uint offset_a = offset2;
        const uint offset_b = dst_index_out == dst_index_in0 ? offset1 : offset0;

#pragma GCC unroll 16
        for (int i = 0; i < ITERATIONS / 2; ++i) {
            TT_SFPLOAD(p_sfpu::LREG2, InstrModLoadStore::DEFAULT, ADDR_MOD_7, offset_b);
            TT_SFPLOADMACRO((2 << 2) | p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_6, offset_a);
            TT_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::DEFAULT, ADDR_MOD_7, offset_b);
            TT_SFPLOADMACRO((3 << 2) | p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_6, offset_a);
        }
        if constexpr (ITERATIONS & 1) {
            TT_SFPLOAD(p_sfpu::LREG2, InstrModLoadStore::DEFAULT, ADDR_MOD_7, offset_b);
            TT_SFPLOADMACRO((2 << 2) | p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_6, offset_a);
        }
    } else {
        // The output is a third tile. This uses macros 0 and 1 to achieve a throughput of 3 cycles per input row.
        //
        // Notation: [x] means scheduled by SFPLOADMACRO with VD=x.
        //
        // t | Load | Simple              | MAD | Round     | Store   |
        // - | ---- | ------------------- | --- | --------- | ------- |
        // 0 | [a]  |                     |     |           |         |
        // 1 |  b   |                     |     |           |         |
        // 2 | [c]  | swap_minmax([a], b) |     |           |         |
        // 0 | ...  |                     |     |           |         |
        // 1 | ...  |                     |     | L16 = [a] |         |
        // 2 | ...  |                     |     |           | [c] L16 |
#pragma GCC unroll 8
        for (int i = 0; i < ITERATIONS; ++i) {
            int a = i & 1;  // alternate between p_sfpu::LREG0 and p_sfpu::LREG1
            TT_SFPLOADMACRO((0 << 2) | (a & 3), InstrModLoadStore::DEFAULT, ADDR_MOD_7, offset0 | (a >> 2));
            TT_SFPLOAD(b, InstrModLoadStore::DEFAULT, ADDR_MOD_7, offset1);
            TT_SFPLOADMACRO((1 << 2) | (c & 3), InstrModLoadStore::DEFAULT, ADDR_MOD_6, offset2 | (c >> 2));
        }
    }

    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
#endif
}

template <bool IS_MAX_OP = true, bool IS_UNSIGNED = false, int ITERATIONS = 8>
inline void calculate_binary_max_min_int32(
    const uint dst_index_in0, const uint dst_index_in1, const uint dst_index_out) {
    uint offset0 = (dst_index_in0 * 32) << 1;
    uint offset1 = (dst_index_in1 * 32) << 1;
    uint offset2 = (dst_index_out * 32) << 1;

#ifdef DISABLE_SFPLOADMACRO
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        // Swap and store maximum in lreg1, minimum in lreg0 (or reversed if unsigned)
        TT_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, offset0);
        TT_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::INT32, ADDR_MOD_7, offset1);
        TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG0, IS_UNSIGNED ? 9 : sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);

        // Conditionally swap again to fix the cases where SFPSWAP got the result backwards
        TTI_SFPSETCC(0, p_sfpu::LREG0, 0, IS_UNSIGNED ? sfpi::SFPSETCC_MOD1_LREG_GTE0 : sfpi::SFPSETCC_MOD1_LREG_LT0);
        TTI_SFPSETCC(0, p_sfpu::LREG1, 0, IS_UNSIGNED ? sfpi::SFPSETCC_MOD1_LREG_GTE0 : sfpi::SFPSETCC_MOD1_LREG_LT0);
        TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG0, sfpi::SFPSWAP_MOD1_SWAP);
        TTI_SFPENCC(0, 0, 0, 0);

        TT_SFPSTORE(IS_MAX_OP ? p_sfpu::LREG1 : p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_6, offset2);
    }
#else
    // This uses SFPLOADMACRO to achieve a throughput of 4 cycles per input row.
    //
    // SFPSWAP orders its operands as sign-magnitude numbers. For two's complement int32 that is the numeric order
    // unless both operands are negative, where it is reversed; for uint32 it is the numeric order only if both
    // operands are below 2^31. The SFPSWAP is set up so that b receives the operand whose sign bit alone decides
    // whether the other one is the result: the sign-magnitude maximum for int32 (it is negative only if both are
    // negative), the sign-magnitude minimum for uint32 (it is below 2^31 only if both are). One scheduled SFPSETCC
    // on b then selects between the two SFPSWAP outputs: the default goes to L16 first, the other one overwrites
    // it in the lanes where the test holds, and the SFPENCC of the next row restores the flags.
    //
    // Notation: [x] means scheduled by SFPLOADMACRO with VD=x. x is b for max and a for min; y is the other one.
    //
    // t | Load | Simple                | MAD | Round          | Store   |
    // - | ---- | --------------------- | --- | -------------- | ------- |
    // 0 | [a]  |                       |     |                |         |
    // 1 | [b]  |                       |     |                |         |
    // 2 | [c]  |                       |     |                |         |
    // 3 |      | encc                  |     |                |         |
    // 0 | ...  | swap_minmax([a], b)   |     |                |         |
    // 1 | ...  |                       |     |                |         |
    // 2 | ...  | setcc [b] (<0 or >=0) |     | L16 = [x]      |         |
    // 3 |      | encc                  |     | L16 = [y] (cc) |         |
    // 0 | ...  |                       |     |                | [c] L16 |
    //
    // Every unit counts instructions, so each scheduled word keeps its place between the same two issued words
    // when the stream is not issued back to back. The only issued word that changes the flags is the SFPENCC.

    constexpr int a0 = p_sfpu::LREG0;
    constexpr int b0 = p_sfpu::LREG1;
    constexpr int a1 = p_sfpu::LREG2;
    constexpr int b1 = p_sfpu::LREG3;
    constexpr int c = p_sfpu::LREG7;

    // The replay buffer holds two rows of four words; an odd last row replays the first half.
    constexpr uint REPLAY_LEN = 8;

    load_replay_buf(0, REPLAY_LEN, [offset0, offset1, offset2] {
        // first iteration, with a0, b0, c
        TT_SFPLOADMACRO((0 << 2) | (a0 & 3), InstrModLoadStore::INT32, ADDR_MOD_7, offset0 | (a0 >> 2));
        TT_SFPLOADMACRO((2 << 2) | (b0 & 3), InstrModLoadStore::INT32, ADDR_MOD_7, offset1 | (b0 >> 2));
        TT_SFPLOADMACRO((3 << 2) | (c & 3), InstrModLoadStore::INT32, ADDR_MOD_6, offset2 | (c >> 2));
        TTI_SFPENCC(0, 0, 0, 0);

        // second iteration, with a1, b1, c
        TT_SFPLOADMACRO((1 << 2) | (a1 & 3), InstrModLoadStore::INT32, ADDR_MOD_7, offset0 | (a1 >> 2));
        TT_SFPLOADMACRO((2 << 2) | (b1 & 3), InstrModLoadStore::INT32, ADDR_MOD_7, offset1 | (b1 >> 2));
        TT_SFPLOADMACRO((3 << 2) | (c & 3), InstrModLoadStore::INT32, ADDR_MOD_6, offset2 | (c >> 2));
        TTI_SFPENCC(0, 0, 0, 0);
    });

#pragma GCC unroll 4
    for (int i = 0; i < ITERATIONS / 2; ++i) {
        TTI_REPLAY(0, REPLAY_LEN, 0, 0);
    }

    if constexpr (ITERATIONS & 1) {
        TTI_REPLAY(0, REPLAY_LEN / 2, 0, 0);
    }

    // The scheduled words of the last row are counted by the next four SFPU words: three SFPNOPs where the next
    // row's SFPLOADMACROs would be, and the SFPENCC that closes its flag window.
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPENCC(0, 0, 0, 0);

    // Keeps the slot of the last scheduled store free.
    TTI_SFPNOP;
#endif
}

template <bool IS_MAX_OP = true>
inline void binary_max_min_init() {
#ifndef DISABLE_SFPLOADMACRO
    constexpr int b = p_sfpu::LREG2;

    // InstructionTemplate[0]
    TTI_SFPSWAP(0, b, 12, IS_MAX_OP ? 9 : sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);  // mod1=9 means set VD=max and VC=min

    // InstructionTemplate[1]
    TTI_SFPSHFT2(0, 0, 13, 6);  // SFPSHFT2_MOD1_SHFT_IMM

    // InstructionTemplate[2]: as template 0, against LREG3
    TTI_SFPSWAP(
        0, p_sfpu::LREG3, 14, IS_MAX_OP ? 9 : sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);  // mod1=9 means set VD=max and VC=min

    // Macro 0
    {
        constexpr uint simple_bits = 0x80 | 0x00 | (1 << 3) | 4;
        constexpr uint mad_bits = 0;
        constexpr uint round_bits = 0x80 | 0x40 | (3 << 3) | 5;
        constexpr uint store_bits = 0;

        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 0, 0);
    }

    // Macro 1
    {
        constexpr uint simple_bits = 0;
        constexpr uint mad_bits = 0;
        constexpr uint round_bits = 0;
        constexpr uint store_bits = 0x00 | 0x40 | (2 << 3) | 3;

        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 1, 0);
    }

    // Macros 2 and 3 (output tile is one of the inputs): SFPSWAP of the loaded register against LREG2 (macro 2) or
    // LREG3 (macro 3) in the cycle after the load, then the store of the loaded register.
    {
        constexpr uint simple_bits2 = 0x80 | 0x00 | (0 << 3) | 4;
        constexpr uint simple_bits3 = 0x80 | 0x00 | (0 << 3) | 6;
        constexpr uint mad_bits = 0;
        constexpr uint round_bits = 0;
        constexpr uint store_bits = 0x00 | 0x00 | (2 << 3) | 3;

        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits2);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 2, 0);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits3);
        TTI_SFPCONFIG(0, 4 + 3, 0);
    }

    // Misc: {
    //   StoreMod0: DEFAULT,
    //   UsesLoadMod0ForStore: {1,1,1,1},
    //   UnitDelayKind: {1,1}, (WaitForElapsedInstructions=1)
    // }
    TTI_SFPCONFIG(0x3f0, 8, 1);
#endif
}

template <bool IS_MAX_OP = true, bool IS_UNSIGNED = false>
inline void binary_max_min_int32_init() {
#ifndef DISABLE_SFPLOADMACRO
    constexpr int b0 = p_sfpu::LREG1;
    constexpr int b1 = p_sfpu::LREG3;

    // The SFPSWAP leaves in b the operand that the SFPSETCC of macro 2 tests: the sign-magnitude maximum for int32
    // (mod1=1: VD=min, VC=max), the sign-magnitude minimum for uint32 (mod1=9: VD=max, VC=min).
    constexpr uint swap_mod1 = IS_UNSIGNED ? 9 : sfpi::SFPSWAP_MOD1_VEC_MIN_MAX;

    // InstructionTemplate[0]
    TTI_SFPSWAP(0, b0, 12, swap_mod1);

    // InstructionTemplate[1]
    TTI_SFPSWAP(0, b1, 13, swap_mod1);

    // InstructionTemplate[2]
    TTI_SFPSETCC(0, 0, 14, IS_UNSIGNED ? sfpi::SFPSETCC_MOD1_LREG_GTE0 : sfpi::SFPSETCC_MOD1_LREG_LT0);

    // InstructionTemplate[3]
    TTI_SFPSHFT2(0, 0, 15, 6);  // SFPSHFT2_MOD1_SHFT_IMM

    // The copy to L16 that is not under the flags runs two issued words after the next row's SFPLOADMACRO of a, in
    // the same cycle as the SFPSETCC; the copy under the flags runs one issued word later. For max the first copy
    // takes b and the second a; for min it is the other way round.
    constexpr uint round_delay_a = IS_MAX_OP ? 6 : 5;
    constexpr uint round_delay_b = IS_MAX_OP ? 4 : 5;

    // Macro 0
    {
        constexpr uint simple_bits = 0x80 | 0x00 | (3 << 3) | 4;
        constexpr uint mad_bits = 0;
        constexpr uint round_bits = 0x80 | 0x40 | (round_delay_a << 3) | 7;
        constexpr uint store_bits = 0;

        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 0, 0);
    }

    // Macro 1
    {
        constexpr uint simple_bits = 0x80 | 0x00 | (3 << 3) | 5;
        constexpr uint mad_bits = 0;
        constexpr uint round_bits = 0x80 | 0x40 | (round_delay_a << 3) | 7;
        constexpr uint store_bits = 0;

        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 1, 0);
    }

    // Macro 2:
    {
        constexpr uint simple_bits = 0x00 | 0x00 | (4 << 3) | 6;
        constexpr uint mad_bits = 0;
        constexpr uint round_bits = 0x80 | 0x40 | (round_delay_b << 3) | 7;
        constexpr uint store_bits = 0;

        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 2, 0);
    }

    // Macro 3:
    {
        constexpr uint simple_bits = 0;
        constexpr uint mad_bits = 0;
        constexpr uint round_bits = 0;
        constexpr uint store_bits = 0x00 | 0x40 | (5 << 3) | 3;

        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 3, 0);
    }

    // Misc: {
    //   StoreMod0: DEFAULT,
    //   UsesLoadMod0ForStore: {1,1,1,1},
    //   UnitDelayKind: {1,1,1,1}, (WaitForElapsedInstructions=1)
    // }
    TTI_SFPCONFIG(0xff0, 8, 1);
#endif
}

}  // namespace sfpu
}  // namespace ckernel

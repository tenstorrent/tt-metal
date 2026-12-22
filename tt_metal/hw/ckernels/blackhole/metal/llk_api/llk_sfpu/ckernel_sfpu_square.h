// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "sfpi.h"

namespace ckernel::sfpu {

// calculate_square runs the SFPLOADMACRO programs below; square_init must run on this thread before it, and any other
// SFPLOADMACRO kernel initialised afterwards replaces them.
inline void square_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);

#ifndef DISABLE_SFPLOADMACRO
    // Macro 0 (fp32 Dest): the MAD sub-unit runs template 0 on the loaded value one instruction slot after the load
    // and leaves the result in LReg[16]; the store sub-unit stores LReg[16] two slots after that, once the product is
    // written.
    {
        constexpr uint simple_bits = 0;
        constexpr uint mad_bits = 0x80 | 0x40 | (0 << 3) | 4;
        constexpr uint round_bits = 0;
        constexpr uint store_bits = 0x00 | 0x40 | (2 << 3) | 3;

        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 0, 0);
    }

    // Macros 1 and 2 (16-bit Dest, rows loaded into LREG0 and LREG1): the MAD sub-unit squares the loaded register in
    // place one slot after the load (template 0 or 1). Six instructions later the simple sub-unit runs template 2
    // (loaded register + LREG13) into LReg[16], and one instruction after that the store sub-unit stores LReg[16].
    {
        constexpr uint simple_bits = 0x80 | 0x40 | (6 << 3) | 6;
        constexpr uint mad0_bits = 0x80 | 0x00 | (0 << 3) | 4;
        constexpr uint mad1_bits = 0x80 | 0x00 | (0 << 3) | 5;
        constexpr uint round_bits = 0;
        constexpr uint store_bits = 0x00 | 0x40 | (7 << 3) | 3;

        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad0_bits << 8) | simple_bits);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 1, 0);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad1_bits << 8) | simple_bits);
        TTI_SFPCONFIG(0, 4 + 2, 0);
    }

    // Misc: {
    //   StoreMod0: DEFAULT,
    //   UsesLoadMod0ForStore: {1,1,1},
    //   UnitDelayKind: simple sub-unit counts instructions, the others count cycles
    // }
    // Macro 0 schedules nothing on the simple sub-unit, so it runs on cycle counts alone. While macro 1 or 2 has an
    // entry waiting on the simple sub-unit, every delay advances by one per SFPU instruction.
    TTI_SFPCONFIG(0x170, 8, 1);

    // InstructionTemplate[0]: LREG0 * (loaded value) + 0, x * x for a row loaded into LREG0.
    TTI_SFPMUL(p_sfpu::LREG0, 0, p_sfpu::LCONST_0, 12, 0);
    // InstructionTemplate[1]: LREG1 * (loaded value) + 0, x * x for a row loaded into LREG1.
    TTI_SFPMUL(p_sfpu::LREG1, 0, p_sfpu::LCONST_0, 13, 0);
    // InstructionTemplate[2]: (loaded value) + LREG13, integer, flags unchanged.
    TTI_SFPIADD(0, p_sfpu::LREG13, 14, 4);
#endif

    // Constants of the bf16 rounding (16-bit Dest). The templates and these instructions also separate the sequence
    // and Misc writes above from the first SFPLOADMACRO.
    sfpi::vConstIntPrgm0 = 1;
    sfpi::vConstIntPrgm1 = 0x7fff;
    sfpi::vConstIntPrgm2 = -16;
}

/**
 * @brief fp32 -> bf16 round-to-nearest-even ("bits + 0x7fff + lsb") for a value that goes straight
 * to a 16-bit (Float16_b) Dest store.
 *
 * The low 16 bits of the returned pattern are left unspecified rather than cleared: the 16-bit
 * SFPSTORE keeps only the high half, so the stored bf16 is the same as with a trailing
 * `& 0xffff0000`, one instruction per row cheaper. That is the whole contract: the returned value
 * is not a bf16 value in an fp32 register (1.0f^2 comes back as 0x3F807FFF, inf^2 as a NaN
 * pattern), so do not use it for a value that stays in fp32 Dest or that is read back before the
 * store. The Wormhole float32_to_bf16_rne_prgm keeps the mask and has no such restriction.
 * (SFPSTOCHRND FP32_TO_FP16B "nearest" is not a substitute: on Blackhole silicon it rounds ties
 * away from zero, maps NaN to +/-inf and flushes denormals.)
 *
 * @param in: fp32 value to round.
 * @note Call @ref square_init first; it programs vConstIntPrgm0 (1) and vConstIntPrgm1 (0x7fff).
 */
sfpi_inline sfpi::vFloat float32_to_bf16_rne_for_16b_store(sfpi::vFloat in) {
    sfpi::vUInt bits = sfpi::as<sfpi::vUInt>(in);
    sfpi::vUInt lsb = (bits >> 16) & sfpi::as<sfpi::vUInt>(sfpi::vConstIntPrgm0);
    bits = bits + sfpi::as<sfpi::vUInt>(sfpi::vConstIntPrgm1) + lsb;
    return sfpi::as<sfpi::vFloat>(bits);
}

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en = false, int ITERATIONS = 8>
inline void calculate_square() {
    static_assert(ITERATIONS % 2 == 0, "calculate_square() processes dest rows in pairs.");

#ifndef DISABLE_SFPLOADMACRO
    if constexpr (is_fp32_dest_acc_en) {
        // This uses SFPLOADMACRO to achieve a throughput of 1 cycle per input row.
        //
        // Notation: [x] means scheduled by SFPLOADMACRO with VD=x.
        //
        // t  | Load | Simple | MAD              | Round | Store   |
        // -- | ---- | ------ | ---------------- | ----- | ------- |
        //  0 | [a]  |        |                  |       |         |
        //    | ...  |        | [a] L16 = a * a  |       |         |
        //    | ...  |        |                  |       |         |
        //    | ...  |        |                  |       | [a] L16 |
        //
        // Every row loads LREG0: the scheduled SFPMUL reads it in the cycle the next load lands, and the store reads
        // LReg[16] in the cycle the next product lands. ADDR_MOD_6 (dest += 2) steps Dest like dst_reg++ on every
        // SFPLOADMACRO, so there is no counter instruction per row and ITERATIONS = 32 walks a whole tile.
        constexpr int a = p_sfpu::LREG0;
#pragma GCC unroll 32
        for (int d = 0; d < ITERATIONS; d++) {
            TTI_SFPLOADMACRO((0 << 2) | (a & 3), InstrModLoadStore::DEFAULT, ADDR_MOD_6, a >> 2);
        }
        // Keep the three slots behind the last SFPLOADMACRO free of MAD and store instructions: its SFPMUL and its
        // store execute there.
        TTI_SFPNOP;
        TTI_SFPNOP;
        TTI_SFPNOP;
        return;
    } else {
        // 16-bit Dest: bits(x * x) + 0x7fff + lsb, with lsb = (bits >> 16) & 1, as float32_to_bf16_rne_for_16b_store
        // computes it; the 16-bit store keeps the high half. Four issued instructions per row:
        //
        //   SFPLOADMACRO row r      load x into X (LREG0 / LREG1 alternating); schedules X = x * x one slot later,
        //                           LReg[16] = X + 0x7fff after six more instructions, the store after seven
        //   SFPAND                  T &= 1                (row r - 1)
        //   SFPIADD                 X' += T               (row r - 1; its scheduled + 0x7fff and store follow)
        //   SFPSHFT2                T = X >> 16           (row r; LREG14 holds -16; the product is written by now)
        //
        // The scheduled add of a row runs in the slot behind its SFPIADD, where the stream holds an SFPSHFT2 (round
        // sub-unit) or an SFPNOP, and the scheduled store in the slot behind that SFPSHFT2, where the stream holds
        // an SFPLOADMACRO or an SFPNOP. X is reloaded two rows later, after its scheduled add has read it. The first
        // row has no previous row to finish: two SFPNOP stand in, so that its SFPSHFT2 waits for the product and
        // the instruction counts are the same for every row.
        constexpr int t = p_sfpu::LREG2;

        TTI_SFPLOADMACRO((1 << 2) | p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
        TTI_SFPNOP;
        TTI_SFPNOP;
        TTI_SFPSHFT2(p_sfpu::LREG0, p_sfpu::LREG14, t, sfpi::SFPSHFT2_MOD1_SHFT_LREG);
#pragma GCC unroll 16
        for (int d = 1; d < ITERATIONS; d += 2) {
            TTI_SFPLOADMACRO((2 << 2) | p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
            TTI_SFPAND(t, p_sfpu::LREG12, t, 1);
            TTI_SFPIADD(0, t, p_sfpu::LREG0, 4);
            TTI_SFPSHFT2(p_sfpu::LREG1, p_sfpu::LREG14, t, sfpi::SFPSHFT2_MOD1_SHFT_LREG);
            if (d + 1 < ITERATIONS) {
                TTI_SFPLOADMACRO((1 << 2) | p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
                TTI_SFPAND(t, p_sfpu::LREG12, t, 1);
                TTI_SFPIADD(0, t, p_sfpu::LREG1, 4);
                TTI_SFPSHFT2(p_sfpu::LREG0, p_sfpu::LREG14, t, sfpi::SFPSHFT2_MOD1_SHFT_LREG);
            }
        }
        TTI_SFPAND(t, p_sfpu::LREG12, t, 1);
        TTI_SFPIADD(0, t, p_sfpu::LREG1, 4);
        // The first SFPNOP is the sixth instruction behind the last SFPLOADMACRO: its scheduled add runs behind it and
        // its store one slot later. The other two keep those two slots free of simple-unit and store instructions.
        TTI_SFPNOP;
        TTI_SFPNOP;
        TTI_SFPNOP;
        return;
    }
#endif

    // Two rows per pass. Each store advances dest by one row through ADDR_MOD_6 (dest += 2), so there is no counter
    // instruction and ADDR_MOD_6 is left as the hw configure set it.
#pragma GCC unroll 4
    for (int d = 0; d < ITERATIONS; d += 2) {
        sfpi::vFloat v0 = sfpi::dst_reg[0];
        sfpi::vFloat v1 = sfpi::dst_reg[1];
        sfpi::vFloat r0 = v0 * v0;
        sfpi::vFloat r1 = v1 * v1;
        if constexpr (!is_fp32_dest_acc_en) {
            r0 = float32_to_bf16_rne_for_16b_store(r0);
            r1 = float32_to_bf16_rne_for_16b_store(r1);
        }
        sfpi::dst_reg[0].mode(ADDR_MOD_6) = r0;
        sfpi::dst_reg[0].mode(ADDR_MOD_6) = r1;
    }
}

}  // namespace ckernel::sfpu

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "sfpi.h"

namespace ckernel::sfpu {

// With fp32 Dest calculate_square runs the SFPLOADMACRO program below; square_init must run on this thread before
// it, and any other SFPLOADMACRO kernel initialised afterwards replaces the program.
inline void square_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);

#ifndef DISABLE_SFPLOADMACRO
    // Macro 0: the MAD sub-unit runs template 0 on the loaded value one instruction slot after the load and leaves
    // the result in LReg[16]; the store sub-unit stores LReg[16] two slots after that, once the product is written.
    {
        constexpr uint simple_bits = 0;
        constexpr uint mad_bits = 0x80 | 0x40 | (0 << 3) | 4;
        constexpr uint round_bits = 0;
        constexpr uint store_bits = 0x00 | 0x40 | (2 << 3) | 3;

        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 0, 0);
    }

    // Misc: {
    //   StoreMod0: DEFAULT,
    //   UsesLoadMod0ForStore: {1},
    //   UnitDelayKind: {0}, (every unit counts cycles)
    // }
    TTI_SFPCONFIG(0x010, 8, 1);

    // InstructionTemplate[0]: LREG0 * (loaded value) + 0. Every row loads LREG0, so this is x * x.
    TTI_SFPMUL(p_sfpu::LREG0, 0, p_sfpu::LCONST_0, 12, 0);
#endif

    // Constants of the bf16 rounding (16-bit Dest). The template and these four instructions also separate the
    // sequence and Misc writes above from the first SFPLOADMACRO.
    sfpi::vConstIntPrgm0 = 1;
    sfpi::vConstIntPrgm1 = 0x7fff;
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
    }
#endif

    // Two rows per pass. Each store advances dest by one row through ADDR_MOD_6 (dest += 2), so there is no counter
    // instruction and ADDR_MOD_6 is left as the hw configure set it.
    static_assert(ITERATIONS % 2 == 0, "calculate_square() processes dest rows in pairs.");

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

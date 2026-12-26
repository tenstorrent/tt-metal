// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "sfpi.h"

using namespace sfpi;

namespace ckernel {
namespace sfpu {

// calculate_bitwise_not runs the SFPLOADMACRO program below; bitwise_not_init must run on this thread before it, and
// any other SFPLOADMACRO kernel initialised afterwards replaces the program.
inline void bitwise_not_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
#ifndef DISABLE_SFPLOADMACRO
    // Macro 0: the simple sub-unit runs template 0 on the loaded value one instruction slot after the load and
    // leaves the result in LReg[16]; the store sub-unit stores LReg[16] one slot later.
    {
        constexpr uint simple_bits = 0x00 | 0x40 | (0 << 3) | 4;
        constexpr uint mad_bits = 0;
        constexpr uint round_bits = 0;
        constexpr uint store_bits = 0x00 | 0x40 | (1 << 3) | 3;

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

    // InstructionTemplate[0]: bitwise NOT of the loaded value.
    TTI_SFPNOT(0, 0, 12, 0);

    // Four SFPU instructions have to follow the macro and Misc writes before the first SFPLOADMACRO that uses them:
    // the template write above and these three.
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
#endif
}

template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void calculate_bitwise_not() {
#ifndef DISABLE_SFPLOADMACRO
    // This uses SFPLOADMACRO to achieve a throughput of 1 cycle per input row.
    //
    // Notation: [x] means scheduled by SFPLOADMACRO with VD=x.
    //
    // t  | Load | Simple        | MAD | Round | Store   |
    // -- | ---- | ------------- | --- | ----- | ------- |
    //  0 | [a]  |               |     |       |         |
    //    | ...  | [a] L16 = ~a  |     |       |         |
    //    | ...  |               |     |       | [a] L16 |
    //
    // Load and store both use the INT32 format (raw 32 bits), as the sfpi form (DataLayout::I32) does: the scheduled
    // store takes the format of its SFPLOADMACRO. Every row loads LREG0: the scheduled SFPNOT reads it in the cycle
    // the next load lands. ADDR_MOD_6 advances Dest by one row pair per instruction, so there is no counter
    // instruction per row.
    constexpr int a = p_sfpu::LREG0;
#pragma GCC unroll 32
    for (int d = 0; d < ITERATIONS; d++) {
        TTI_SFPLOADMACRO((0 << 2) | (a & 3), InstrModLoadStore::INT32, ADDR_MOD_6, a >> 2);
    }
    // Keep the two slots behind the last SFPLOADMACRO free of simple-unit and store instructions: its SFPNOT and
    // its store execute there.
    TTI_SFPNOP;
    TTI_SFPNOP;
#else
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vInt v = sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();
        sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>() = ~v;
        dst_reg++;
    }
#endif
}

}  // namespace sfpu
}  // namespace ckernel

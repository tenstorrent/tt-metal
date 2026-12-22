// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <limits>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_recip.h"
#include "cmath_common.h"
#include "sfpi.h"

using namespace sfpi;

namespace ckernel {
namespace sfpu {

// calculate_identity and calculate_identity_uint run the SFPLOADMACRO program below; identity_init must run on this
// thread before them, and any other SFPLOADMACRO kernel initialised afterwards replaces the program.
inline void identity_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
#ifndef DISABLE_SFPLOADMACRO
    // Macro 0: only the store sub-unit is used. It stores the loaded register one instruction slot after the load.
    {
        constexpr uint simple_bits = 0;
        constexpr uint mad_bits = 0;
        constexpr uint round_bits = 0;
        constexpr uint store_bits = 0x00 | 0x00 | (0 << 3) | 3;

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

    // Four SFPU instructions behind the Misc write: the new sequence and Misc are then in effect at the first
    // SFPLOADMACRO, whatever the caller issues between this init and the kernel.
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
#endif
}

// This uses SFPLOADMACRO to achieve a throughput of 1 cycle per input row.
//
// Notation: [x] means scheduled by SFPLOADMACRO with VD=x.
//
// t  | Load | Simple | MAD | Round | Store |
// -- | ---- | ------ | --- | ----- | ----- |
//  0 | [a]  |        |     |       |       |
//    | ...  |        |     |       | [a]   |
//
// The store uses the format of its load, so the float and the integer copy share the program. Every row loads LREG0:
// the scheduled store reads it in the cycle the next load lands. ADDR_MOD_6 advances Dest by one row pair per
// instruction, so ITERATIONS = 32 walks a whole tile with no counter instruction.
template <InstrModLoadStore INSTRUCTION_MODE, int ITERATIONS>
inline void identity_loadmacro_rows() {
    constexpr int a = p_sfpu::LREG0;
#pragma GCC unroll 32
    for (int d = 0; d < ITERATIONS; d++) {
        TTI_SFPLOADMACRO((0 << 2) | (a & 3), INSTRUCTION_MODE, ADDR_MOD_6, a >> 2);
    }
    // Keep the slot behind the last SFPLOADMACRO free of store instructions: its scheduled store executes there.
    TTI_SFPNOP;
}

template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void calculate_identity() {
#ifndef DISABLE_SFPLOADMACRO
    // Load and store use the Dest default format, as the sfpi form (vFloat v = dst_reg[0]) does.
    identity_loadmacro_rows<InstrModLoadStore::DEFAULT, ITERATIONS>();
#else
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        vFloat v = dst_reg[0];
        dst_reg[0] = v;
        dst_reg++;
    }
#endif
}

template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void calculate_identity_uint() {
#ifndef DISABLE_SFPLOADMACRO
    // Load and store use the raw 32-bit format, as the sfpi form (vUInt v = dst_reg[0]) does.
    identity_loadmacro_rows<InstrModLoadStore::INT32, ITERATIONS>();
#else
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        vUInt v = dst_reg[0];
        dst_reg[0] = v;
        dst_reg++;
    }
#endif
}

}  // namespace sfpu
}  // namespace ckernel

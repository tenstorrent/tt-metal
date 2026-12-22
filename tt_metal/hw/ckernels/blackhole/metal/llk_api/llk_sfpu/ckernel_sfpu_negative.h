// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
// Declares negative_init. Included here so that the declaration precedes the definition below whatever order a
// source file includes the two headers in.
#include "llk_math_eltwise_unary_sfpu_init.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// _calculate_negative_ runs SFPLOADMACRO macro 0 and _calculate_negative_int_ runs macro 1, both programmed below.
// negative_init must run on this thread before either of them, and any other SFPLOADMACRO kernel initialised
// afterwards replaces the programs.
inline void negative_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
#ifndef DISABLE_SFPLOADMACRO
    // Macro 0 (float): the simple sub-unit runs template 0 on the loaded value one instruction slot after the load
    // and leaves the result in LReg[16]; the store sub-unit stores LReg[16] one slot later.
    {
        constexpr uint simple_bits = 0x00 | 0x40 | (0 << 3) | (4 + 0);
        constexpr uint mad_bits = 0;
        constexpr uint round_bits = 0;
        constexpr uint store_bits = 0x00 | 0x40 | (1 << 3) | 3;

        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 0, 0);
    }

    // Macro 1 (int32): the same schedule with template 1. Bit 7 of the simple byte puts the loaded value in the
    // VD operand of the template, so its VC operand stays the constant the template names.
    {
        constexpr uint simple_bits = 0x80 | 0x40 | (0 << 3) | (4 + 1);
        constexpr uint mad_bits = 0;
        constexpr uint round_bits = 0;
        constexpr uint store_bits = 0x00 | 0x40 | (1 << 3) | 3;

        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 1, 0);
    }

    // Misc: {
    //   StoreMod0: DEFAULT,
    //   UsesLoadMod0ForStore: {1, 1},
    //   UnitDelayKind: {0}, (every unit counts cycles)
    // }
    TTI_SFPCONFIG(0x030, 8, 1);

    // Four SFPU instructions follow the last sequence or Misc write before the first SFPLOADMACRO can be issued: the
    // two template writes and two SFPNOP.
    // InstructionTemplate[0]: floating-point negate (sign bit flip), the instruction the sfpi form -vFloat compiles to.
    TTI_SFPMOV(0, 0, 12, sfpi::SFPMOV_MOD1_COMPSIGN);
    // InstructionTemplate[1]: two's complement negate, 0 - VD with the lane flags left alone, the instruction the
    // sfpi form -vInt compiles to.
    TTI_SFPIADD(0, p_sfpu::LCONST_0, 13, sfpi::SFPIADD_MOD1_CC_NONE | sfpi::SFPIADD_MOD1_ARG_2SCOMP_LREG_DST);
    TTI_SFPNOP;
    TTI_SFPNOP;
#endif
}

template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void _calculate_negative_() {
#ifndef DISABLE_SFPLOADMACRO
    // This uses SFPLOADMACRO to achieve a throughput of 1 cycle per input row.
    //
    // Notation: [x] means scheduled by SFPLOADMACRO with VD=x.
    //
    // t  | Load | Simple            | MAD | Round | Store   |
    // -- | ---- | ----------------- | --- | ----- | ------- |
    //  0 | [a]  |                   |     |       |         |
    //    | ...  | [a] L16 = -a      |     |       |         |
    //    | ...  |                   |     |       | [a] L16 |
    //
    // Load and store use the Dest default format, as the sfpi form (vFloat v = dst_reg[0]) does. Every row loads
    // LREG0: the scheduled SFPMOV reads it in the cycle the next load lands. ADDR_MOD_6 advances Dest by one row
    // pair per instruction, so ITERATIONS = 32 walks a whole tile with no counter instruction.
    constexpr int a = p_sfpu::LREG0;
#pragma GCC unroll 32
    for (int d = 0; d < ITERATIONS; d++) {
        TTI_SFPLOADMACRO((0 << 2) | (a & 3), InstrModLoadStore::DEFAULT, ADDR_MOD_6, a >> 2);
    }
    // Keep the two slots behind the last SFPLOADMACRO free of simple-unit and store instructions: its SFPMOV and
    // its store execute there.
    TTI_SFPNOP;
    TTI_SFPNOP;
#else
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat val = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = -val;
        sfpi::dst_reg++;
    }
#endif
}

template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void _calculate_negative_int_() {
#ifndef DISABLE_SFPLOADMACRO
    // This uses SFPLOADMACRO to achieve a throughput of 1 cycle per input row.
    //
    // Notation: [x] means scheduled by SFPLOADMACRO with VD=x.
    //
    // t  | Load | Simple            | MAD | Round | Store   |
    // -- | ---- | ----------------- | --- | ----- | ------- |
    //  0 | [a]  |                   |     |       |         |
    //    | ...  | [a] L16 = 0 - a   |     |       |         |
    //    | ...  |                   |     |       | [a] L16 |
    //
    // Load and store use the INT32 format, as the sfpi form (vInt v = dst_reg[0]) does. The rest is as in
    // _calculate_negative_.
    constexpr int a = p_sfpu::LREG0;
#pragma GCC unroll 32
    for (int d = 0; d < ITERATIONS; d++) {
        TTI_SFPLOADMACRO((1 << 2) | (a & 3), InstrModLoadStore::INT32, ADDR_MOD_6, a >> 2);
    }
    // Keep the two slots behind the last SFPLOADMACRO free of simple-unit and store instructions: its SFPIADD and
    // its store execute there.
    TTI_SFPNOP;
    TTI_SFPNOP;
#else
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vInt val = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = -val;
        sfpi::dst_reg++;
    }
#endif
}

}  // namespace sfpu
}  // namespace ckernel

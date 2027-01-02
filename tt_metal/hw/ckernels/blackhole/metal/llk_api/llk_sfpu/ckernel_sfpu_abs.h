// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"

using namespace sfpi;

namespace ckernel {
namespace sfpu {

// calculate_abs runs the SFPLOADMACRO program below; abs_init must run on this thread before it, and any other
// SFPLOADMACRO kernel initialised afterwards replaces the program.
inline void abs_init() {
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

    // InstructionTemplate[0]: floating-point absolute value.
    TTI_SFPABS(0, 0, 12, 1);

    // Four SFPU instructions (the template write and these three) separate the sequence and Misc writes from the
    // first SFPLOADMACRO, whatever the caller issues in between.
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
#endif
}

}  // namespace sfpu
}  // namespace ckernel

#include "ckernel_sfpu_abs_bf16.h"

namespace ckernel {
namespace sfpu {

// Whether BF16 DEST runs the generated abs kernel as one call over the whole tile.
inline constexpr bool abs_bf16_whole_tile = true;
template <bool APPROXIMATION_MODE, int ITERATIONS = 8, bool is_fp32_dest_acc_en = true>
inline void calculate_abs() {
#ifndef DISABLE_SFPLOADMACRO
    // This uses SFPLOADMACRO to achieve a throughput of 1 cycle per input row.
    //
    // Notation: [x] means scheduled by SFPLOADMACRO with VD=x.
    //
    // t  | Load | Simple            | MAD | Round | Store   |
    // -- | ---- | ----------------- | --- | ----- | ------- |
    //  0 | [a]  |                   |     |       |         |
    //    | ...  | [a] L16 = abs(a)  |     |       |         |
    //    | ...  |                   |     |       | [a] L16 |
    //
    // Load and store use the Dest default format, as the sfpi form (vFloat v = dst_reg[0]) does. Every row loads
    // LREG0: the scheduled SFPABS reads it in the cycle the next load lands. ADDR_MOD_6 advances Dest by one row
    // pair per instruction, so ITERATIONS = 32 walks a whole tile with no counter instruction.
    constexpr int a = p_sfpu::LREG0;
#pragma GCC unroll 32
    for (int d = 0; d < ITERATIONS; d++) {
        TTI_SFPLOADMACRO((0 << 2) | (a & 3), InstrModLoadStore::DEFAULT, ADDR_MOD_6, a >> 2);
    }
    // Keep the two slots behind the last SFPLOADMACRO free of simple-unit and store instructions: its SFPABS and
    // its store execute there.
    TTI_SFPNOP;
    TTI_SFPNOP;
#else
    if constexpr (!is_fp32_dest_acc_en && ITERATIONS == 32) {
        if (bf16_dest_abs()) {
            calculate_abs_bf16<ITERATIONS>();
            return;
        }
    }
    // SFPU microcode
    for (int d = 0; d < ITERATIONS; d++) {
        vFloat v = dst_reg[0];
        dst_reg[0] = sfpi::abs(v);
        dst_reg++;
    }
#endif
}

template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void calculate_abs_int32() {
    // SFPU microcode
    for (int d = 0; d < ITERATIONS; d++) {
        // sfpi::abs(vInt) lowers to the dedicated SFPABS integer instruction (mod 0),
        // matching the raw TTI sequence (SFPLOAD + SFPABS + SFPSTORE = 3 SFPU ops).
        // On Blackhole INT32_2S_COMP load/store is a no-op vs INT32, so I32 access is
        // byte-for-byte equivalent to the previous mode-12 access. abs() yields a vMag,
        // which stores through the M32 layout.
        sfpi::vInt v = sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();
        sfpi::dst_reg[0].mode<sfpi::DataLayout::M32>() = sfpi::abs(v);
        sfpi::dst_reg++;
    }
}

}  // namespace sfpu
}  // namespace ckernel

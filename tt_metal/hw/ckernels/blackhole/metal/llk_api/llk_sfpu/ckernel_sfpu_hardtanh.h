// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "sfpi.h"
#include "sfpu/ckernel_sfpu_converter.h"

namespace ckernel::sfpu {

inline void hardtanh_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
#ifndef DISABLE_SFPLOADMACRO
    // Programs the two SFPLOADMACRO passes of calculate_hardtanh.

    // Macro 0 (lower bound) and Macro 1 (upper bound): the loaded register goes through an SFPSWAP against a
    // constant register on the simple sub-unit one slot after the load, and is stored two slots later.
    {
        constexpr uint mad_bits = 0;
        constexpr uint round_bits = 0;
        constexpr uint store_bits = 0x00 | 0x00 | (2 << 3) | 3;

        // Macro 0: InstructionTemplate[0]
        constexpr uint simple_bits_max = 0x80 | 0x00 | (0 << 3) | 4;
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits_max);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 0, 0);

        // Macro 1: InstructionTemplate[1]
        constexpr uint simple_bits_min = 0x80 | 0x00 | (0 << 3) | 5;
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits_min);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 1, 0);
    }

    // Misc: {
    //   StoreMod0: DEFAULT,
    //   UsesLoadMod0ForStore: {1,1},
    //   UnitDelayKind: simple sub-unit counts instructions (WaitForElapsedInstructions=1), as in unary_max_min_init
    // }
    TTI_SFPCONFIG(0x130, 8, 1);

    // InstructionTemplate[0]: L = max(L, LREG12); only L is written since LREG12 is a constant register.
    TTI_SFPSWAP(0, p_sfpu::LREG12, 12, 9);  // mod1=9 means set VD=max and VC=min
    // InstructionTemplate[1]: L = min(L, LREG13); only L is written since LREG13 is a constant register.
    TTI_SFPSWAP(0, p_sfpu::LREG13, 13, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
#endif
}

// Hardtanh(x) = max_val if x > max_val, min_val if x < min_val, else x
// Equivalent to: clamp(x, min_val, max_val) = min(max(x, min_val), max_val)
template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void calculate_hardtanh(uint param0, uint param1) {
#ifdef DISABLE_SFPLOADMACRO
    // Materialize both bounds outside the loop for better performance
    sfpi::vFloat min_val = Converter::as_float(param0);
    sfpi::vFloat max_val = Converter::as_float(param1);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat v = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = sfpi::clamp(v, min_val, max_val);
        sfpi::dst_reg++;
    }
#else
    // Two SFPLOADMACRO passes over the rows of this call, each with the schedule of calculate_unary_max_min
    // (2 cycles per row): the first writes max(x, min_val) back to Dest, the second reloads it and writes
    // min(., max_val). The store between the two passes does not change the result: a Dest store only truncates
    // (and saturates for a 5-bit exponent), which keeps the order SFPSWAP compares by, so the row that the second
    // store truncates is the same as when both SFPSWAPs run on the register.
    //
    // Notation: [x] means scheduled by SFPLOADMACRO with VD=x.
    //
    // t  | Load | Simple                | MAD | Round | Store |
    // -- | ---- | --------------------- | --- | ----- | ----- |
    //  0 | [a]  |                       |     |       |       |
    //  1 | nop  | swap_minmax([a], L12) |     |       |       |   (L13 in the second pass)
    //  0 | ...  |                       |     |       |       |
    //  1 | ...  |                       |     |       | [a]   |
    //
    // Requires hardtanh_init() (macros 0 and 1, templates 0 and 1). Writes LREG12 (min_val) and LREG13 (max_val).

    sfpi::vConstIntPrgm0 = param0;
    sfpi::vConstIntPrgm1 = param1;

    sfpi::l_reg[sfpi::LRegs::LReg0].in_use();
    sfpi::l_reg[sfpi::LRegs::LReg1].in_use();

    // First pass: max with LREG12. The rows are addressed by offset and the Dest counter stays where it is, so
    // the second pass starts from the same row.
#pragma GCC unroll 32
    for (int d = 0; d < ITERATIONS; d++) {
        int a = d & 1;  // alternate between p_sfpu::LREG0 and p_sfpu::LREG1
        TT_SFPLOADMACRO((0 << 2) | a, InstrModLoadStore::DEFAULT, ADDR_MOD_7, d * sfpi::SFP_DESTREG_STRIDE);
        TTI_SFPNOP;
    }
    if constexpr (ITERATIONS == 1) {
        // With one row the second pass reloads the row the first pass has just scheduled a store for: wait for it.
        TTI_SFPNOP;
        TTI_SFPNOP;
    }

    // Second pass: min with LREG13, stepping the Dest counter on the load. The register alternation continues
    // from the first pass, so the last store of the first pass still finds its register.
#pragma GCC unroll 32
    for (int d = 0; d < ITERATIONS; d++) {
        int a = (ITERATIONS + d) & 1;
        TT_SFPLOADMACRO((1 << 2) | a, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
        TTI_SFPNOP;
    }
    TTI_SFPNOP;
    TTI_SFPNOP;
#endif
}

}  // namespace ckernel::sfpu

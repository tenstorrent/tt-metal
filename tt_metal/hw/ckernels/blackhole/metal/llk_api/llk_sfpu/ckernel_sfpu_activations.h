// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel_defs.h"
#include "cmath_common.h"
#include "sfpi.h"
#include "ckernel_sfpu_relu.h"

namespace ckernel::sfpu {

// General template structure to implement activations
template <bool APPROXIMATION_MODE, ActivationType ACTIVATION_TYPE>
struct ActivationImpl;

// Specialization for HARDSIGMOID activation
template <bool APPROXIMATION_MODE>
struct ActivationImpl<APPROXIMATION_MODE, ActivationType::Hardsigmoid> {
    static inline void apply(sfpi::vFloat& v) {
        sfpi::vFloat tmp = (v * sfpi::vConstFloatPrgm0) + sfpi::vConstFloatPrgm1;
        // clamp(tmp, 0, 1) as two SFPSWAP folds against the constant registers (threshold first,
        // then the relu clamp, so a NaN lands on 1.0): 7 instructions per row, 10 as two v_if
        // blocks. Kept as the shared relu_max body rather than sfpi::clamp, which folds in the
        // other order and would change what a NaN or a -0.0 lane returns.
        v = _relu_max_body_(tmp, 1.0f);
    }
};

// Dispatch wrapper function
template <bool APPROXIMATION_MODE, ActivationType ACTIVATION_TYPE>
inline void apply_activation(sfpi::vFloat& v) {
    ActivationImpl<APPROXIMATION_MODE, ACTIVATION_TYPE>::apply(v);
}

#ifndef DISABLE_SFPLOADMACRO
// Hardsigmoid as three SFPLOADMACRO passes over the rows of the call. Each pass loads a row, runs one scheduled
// instruction on it and stores it back; the next pass reloads it.
//
// Notation: [x] means scheduled by SFPLOADMACRO with VD=x.
//
// Pass 1, macro 0, 1 cycle per row: t = x * LREG12 + LREG13 (slope and offset from hardsigmoid_init)
//
// t | Load | Simple | MAD                      | Round | Store   |
// - | ---- | ------ | ------------------------ | ----- | ------- |
// 0 | [a]  |        |                          |       |         |
// 1 | ...  |        | L16 = L12 * [a] + L13    |       |         |
// 2 | ...  |        |                          |       |         |
// 3 | ...  |        |                          |       | [a] L16 |
//
// Pass 2, macro 1 (min with 1.0 in LREG10), and pass 3, macro 2 (max with 0.0 in LREG9), 2 cycles per row each,
// the schedule of calculate_unary_max_min:
//
// t | Load | Simple              | MAD | Round | Store |
// - | ---- | ------------------- | --- | ----- | ----- |
// 0 | [a]  |                     |     |       |       |
// 1 | nop  | swap_minmax([a], c) |     |       |       |
// 0 | ...  |                     |     |       |       |
// 1 | ...  |                     |     |       | [a]   |
//
// The values are the ones of the DISABLE_SFPLOADMACRO body: the same multiply-add (its two factors exchanged),
// then min with 1.0, then max with 0.0, so a NaN still lands on 1.0. The two extra trips through Dest do not
// change the stored row: a Dest store only truncates, which keeps the order SFPSWAP compares by, and 1.0 and 0.0
// are stored exactly.
//
// Requires hardsigmoid_init() (LREG12, LREG13, macros 0 to 2, templates 0 to 2).
template <int ITERATIONS>
inline void _calculate_hardsigmoid_loadmacro_() {
    sfpi::l_reg[sfpi::LRegs::LReg0].in_use();
    sfpi::l_reg[sfpi::LRegs::LReg1].in_use();

    // Pass 1. The rows are addressed by offset and the Dest counter stays where it is.
#pragma GCC unroll 32
    for (int d = 0; d < ITERATIONS; d++) {
        TT_SFPLOADMACRO((0 << 2) | 0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, d * sfpi::SFP_DESTREG_STRIDE);
    }
    // The store of a row is scheduled three slots after its load: with fewer than four rows, wait until the first
    // row is in Dest before pass 2 reloads it.
#pragma GCC unroll 4
    for (int d = ITERATIONS; d < 4; d++) {
        TTI_SFPNOP;
    }

    // Pass 2.
#pragma GCC unroll 32
    for (int d = 0; d < ITERATIONS; d++) {
        int a = d & 1;  // alternate between p_sfpu::LREG0 and p_sfpu::LREG1
        TT_SFPLOADMACRO((1 << 2) | a, InstrModLoadStore::DEFAULT, ADDR_MOD_7, d * sfpi::SFP_DESTREG_STRIDE);
        TTI_SFPNOP;
    }
    if constexpr (ITERATIONS == 1) {
        // With one row pass 3 reloads the row pass 2 has just scheduled a store for: wait for it.
        TTI_SFPNOP;
        TTI_SFPNOP;
    }

    // Pass 3, stepping the Dest counter on the load. The register alternation continues from pass 2, so the last
    // store of pass 2 still finds its register.
#pragma GCC unroll 32
    for (int d = 0; d < ITERATIONS; d++) {
        int a = (ITERATIONS + d) & 1;
        TT_SFPLOADMACRO((2 << 2) | a, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
        TTI_SFPNOP;
    }
    TTI_SFPNOP;
    TTI_SFPNOP;
}
#endif

template <bool APPROXIMATION_MODE, ActivationType ACTIVATION_TYPE, int ITERATIONS>
inline void calculate_activation() {
#ifndef DISABLE_SFPLOADMACRO
    if constexpr (ACTIVATION_TYPE == ActivationType::Hardsigmoid) {
        _calculate_hardsigmoid_loadmacro_<ITERATIONS>();
        return;
    }
#endif
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat v = sfpi::dst_reg[0];
        apply_activation<APPROXIMATION_MODE, ACTIVATION_TYPE>(v);
        sfpi::dst_reg[0] = v;
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE>
void hardsigmoid_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
#ifndef DISABLE_SFPLOADMACRO
    // Macro 0: the multiply-add of InstructionTemplate[0] one slot after the load, result to LREG16, stored from
    // LREG16 two slots later.
    {
        constexpr uint simple_bits = 0;
        constexpr uint mad_bits = 0x80 | 0x40 | (0 << 3) | 4;
        constexpr uint round_bits = 0;
        constexpr uint store_bits = 0x00 | 0x40 | (2 << 3) | 3;

        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 0, 0);
    }
    // Macro 1 and Macro 2: the SFPSWAP of InstructionTemplate[1] / [2] one slot after the load, the loaded
    // register stored two slots later.
    {
        constexpr uint mad_bits = 0;
        constexpr uint round_bits = 0;
        constexpr uint store_bits = 0x00 | 0x00 | (2 << 3) | 3;

        constexpr uint simple_bits_min = 0x80 | 0x00 | (0 << 3) | 5;
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits_min);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 1, 0);

        constexpr uint simple_bits_max = 0x80 | 0x00 | (0 << 3) | 6;
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits_max);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 2, 0);
    }

    // Misc: {
    //   StoreMod0: DEFAULT,
    //   UsesLoadMod0ForStore: {1,1,1},
    //   UnitDelayKind: simple and MAD sub-units count instructions (WaitForElapsedInstructions=1), as in
    //   mul_int_init and unary_max_min_int32_init
    // }
    TTI_SFPCONFIG(0x370, 8, 1);

    // InstructionTemplate[0]: L16 = LREG12 * L + LREG13
    TTI_SFPMAD(p_sfpu::LREG12, 0, p_sfpu::LREG13, 12, 0);
    // InstructionTemplate[1]: L = min(L, 1.0); only L is written since LREG10 is a constant register.
    TTI_SFPSWAP(0, p_sfpu::LCONST_1, 13, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
    // InstructionTemplate[2]: L = max(L, 0.0); only L is written since LREG9 is a constant register.
    TTI_SFPSWAP(0, p_sfpu::LCONST_0, 14, 9);  // mod1=9 means set VD=max and VC=min
#endif
    // For hardsigmoid slope is 1/6, FP32 IEEE 754 representation.
    sfpi::vConstFloatPrgm0 = 0.1666666716337204f;
    sfpi::vConstFloatPrgm1 = 0.5f;
}

}  // namespace ckernel::sfpu

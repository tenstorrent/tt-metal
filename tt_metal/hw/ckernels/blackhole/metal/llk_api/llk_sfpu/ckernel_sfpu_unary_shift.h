// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

#ifndef DISABLE_SFPLOADMACRO
// Both unary shifts run the same SFPLOADMACRO program. Macro 0 schedules instruction template 0 on the simple
// sub-unit and then the store. Template 0 is the shift itself; it holds the shift amount, so every calculate call
// writes it (one instruction) and the inits write only the macro. left_shift_init or right_shift_init must run on
// this thread before the calculate call, and any other SFPLOADMACRO kernel initialised afterwards replaces the
// macro.
inline void unary_shift_program_macro_() {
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

    // Four SFPU instructions have to follow the macro and Misc writes before the first SFPLOADMACRO that uses them.
    // These are three; the template write at the start of every calculate call is the fourth.
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
}

// SFPSHFT with an immediate amount: the value comes from the VC field, which a scheduled instruction replaces
// with the loaded register. Positive amounts shift left; a right shift fills with zeros (logical) or with the
// sign bit (arithmetic).
inline constexpr uint unary_shift_mod1_logical = 5;
inline constexpr uint unary_shift_mod1_arithmetic = 7;

// The load/store format of each data format, the same one the sfpi form uses (DataLayout::U16 / DataLayout::I32).
template <DataFormat DATA_FORMAT>
inline constexpr InstrModLoadStore unary_shift_format =
    (DATA_FORMAT == DataFormat::UInt16) ? InstrModLoadStore::UINT16 : InstrModLoadStore::INT32;

// Shifts ITERATIONS Dest row pairs in place by the amount in the 12-bit signed immediate shift_imm12, with one
// SFPLOADMACRO per row pair.
//
// Notation: [x] means scheduled by SFPLOADMACRO with VD=x.
//
// t  | Load | Simple               | MAD | Round | Store   |
// -- | ---- | -------------------- | --- | ----- | ------- |
//  0 | [a]  |                      |     |       |         |
//    | ...  | [a] L16 = a << amt   |     |       |         |
//    | ...  |                      |     |       | [a] L16 |
//
// The scheduled store takes the format of its SFPLOADMACRO. Every row loads LREG0: the scheduled SFPSHFT reads it
// in the cycle the next load lands. ADDR_MOD_6 advances Dest by one row pair per instruction, so there is no
// counter instruction per row.
template <InstrModLoadStore FORMAT, uint MOD1, int ITERATIONS>
inline void unary_shift_rows_(const uint shift_imm12) {
    // InstructionTemplate[0]: the destination field 12 stores the instruction as template 0 instead of executing
    // it. The amount is a run-time value, so this is the one instruction of the call that is built at run time.
    TT_SFPSHFT(shift_imm12, 0, 12, MOD1);

    constexpr int a = p_sfpu::LREG0;
#pragma GCC unroll 32
    for (int d = 0; d < ITERATIONS; d++) {
        TTI_SFPLOADMACRO((0 << 2) | (a & 3), FORMAT, ADDR_MOD_6, a >> 2);
    }
    // Keep the two slots behind the last SFPLOADMACRO free of simple-unit and store instructions: its SFPSHFT and
    // its store execute there, and the template write of the next call has to come after that SFPSHFT.
    TTI_SFPNOP;
    TTI_SFPNOP;
}
#endif

inline void left_shift_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
#ifndef DISABLE_SFPLOADMACRO
    unary_shift_program_macro_();
#endif
}

// Left shift by an immediate scalar amount. If shift amount is >= 32, the result is 0.
template <bool APPROXIMATION_MODE, DataFormat DATA_FORMAT = DataFormat::Int32, int ITERATIONS = 8>
inline void calculate_left_shift(const uint shift_amt) {
    static_assert(
        DATA_FORMAT == DataFormat::Int32 || DATA_FORMAT == DataFormat::UInt32 || DATA_FORMAT == DataFormat::UInt16,
        "Unsupported data format for shift operation. Supported data formats are: Int32, UInt32, UInt16");
#ifndef DISABLE_SFPLOADMACRO
    constexpr InstrModLoadStore format = unary_shift_format<DATA_FORMAT>;
    if (shift_amt >= 32) {
        // Every element becomes 0: store the constant-zero register into each row pair. No load is needed.
#pragma GCC unroll 32
        for (int d = 0; d < ITERATIONS; d++) {
            TTI_SFPSTORE(p_sfpu::LCONST_0, format, ADDR_MOD_6, 0);
        }
        return;
    }
    // Same SFPSHFT mode as the sfpi form emits: `vUInt << amt` is the logical one, `vInt << amt` the arithmetic one
    // (a left shift gives the same bits in both).
    constexpr uint mod1 = (DATA_FORMAT == DataFormat::UInt16) ? unary_shift_mod1_logical : unary_shift_mod1_arithmetic;
    unary_shift_rows_<format, mod1, ITERATIONS>(shift_amt);
#else
    const bool out_of_range = shift_amt >= 32;
    // SFPI overloads both `vInt << unsigned` and `vUInt << unsigned`, so the shift amount's type is
    // independent of the element type being shifted. Cast to a 32-bit `unsigned` so shift is chosen exactly.
    const unsigned amt = static_cast<unsigned>(shift_amt);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        if constexpr (DATA_FORMAT == DataFormat::UInt16) {
            sfpi::vUInt v = sfpi::dst_reg[0].mode<sfpi::DataLayout::U16>();
            sfpi::dst_reg[0].mode<sfpi::DataLayout::U16>() = out_of_range ? sfpi::vUInt(0u) : (v << amt);
        } else {
            sfpi::vInt v = sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();
            sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>() = out_of_range ? sfpi::vInt(0) : (v << amt);
        }
        sfpi::dst_reg++;
    }
#endif
}

inline void right_shift_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
#ifndef DISABLE_SFPLOADMACRO
    unary_shift_program_macro_();
#endif
}

// Right shift by an immediate scalar amount. Signed data uses an arithmetic
// shift; unsigned data uses a logical shift.
// A shift amount >= 32 saturates to 31.
template <bool APPROXIMATION_MODE, DataFormat DATA_FORMAT = DataFormat::Int32, int ITERATIONS = 8>
inline void calculate_right_shift(const uint shift_amt) {
    static_assert(
        DATA_FORMAT == DataFormat::Int32 || DATA_FORMAT == DataFormat::UInt32 || DATA_FORMAT == DataFormat::UInt16,
        "Unsupported data format for shift operation. Supported data formats are: Int32, UInt32, UInt16");
    // SFPI overloads both `vInt << unsigned` and `vUInt << unsigned`, so the shift amount's type is
    // independent of the element type being shifted. Cast to a 32-bit `unsigned` so shift is chosen exactly.
    const unsigned eff = (shift_amt >= 32) ? 31u : static_cast<unsigned>(shift_amt);
#ifndef DISABLE_SFPLOADMACRO
    // Int32 fills the vacated high bits from the sign bit (arithmetic); UInt32 and UInt16 fill with zeros (logical).
    // A UInt16 row is loaded zero-extended, so the logical shift of the 32-bit lane is the 16-bit result.
    constexpr uint mod1 = (DATA_FORMAT == DataFormat::Int32) ? unary_shift_mod1_arithmetic : unary_shift_mod1_logical;
    // A negative amount shifts right; the immediate field is 12 bits, two's complement.
    unary_shift_rows_<unary_shift_format<DATA_FORMAT>, mod1, ITERATIONS>((0u - eff) & 0xfff);
#else
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        if constexpr (DATA_FORMAT == DataFormat::UInt16) {
            sfpi::vUInt v = sfpi::dst_reg[0].mode<sfpi::DataLayout::U16>();
            sfpi::dst_reg[0].mode<sfpi::DataLayout::U16>() = v >> eff;
        } else if constexpr (DATA_FORMAT == DataFormat::Int32) {
            // Blackhole SFPSHFT fills the vacated high bits from the sign bit in arithmetic mode, which is what
            // sfpi emits for `vInt >> unsigned` (mod1 0b111 = ARG_IMM | ARITHMETIC | IMM_USE_VC). For eff in [1, 31]
            // that equals the logical shift ORed with the top eff bits when the sign is set, and for eff == 0
            // both are the identity, so no sign-mask predicate is needed.
            sfpi::vInt v = sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();
            sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>() = v >> eff;
        } else {
            sfpi::vInt v = sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();
            sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>() = sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(v) >> eff);
        }
        sfpi::dst_reg++;
    }
#endif
}

}  // namespace sfpu
}  // namespace ckernel

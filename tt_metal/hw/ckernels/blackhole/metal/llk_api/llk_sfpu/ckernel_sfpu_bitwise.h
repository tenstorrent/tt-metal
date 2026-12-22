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

enum class UnaryBitwiseOp : std::uint8_t {
    AND = 0,
    OR = 1,
    XOR = 2,
};

template <UnaryBitwiseOp BITWISE_OP, typename Vec>
inline Vec compute_unary_bitwise(Vec v, Vec scalar) {
    if constexpr (BITWISE_OP == UnaryBitwiseOp::AND) {
        return v & scalar;
    } else if constexpr (BITWISE_OP == UnaryBitwiseOp::OR) {
        return v | scalar;
    } else {
        static_assert(BITWISE_OP == UnaryBitwiseOp::XOR, "Unsupported bitwise op");
        return v ^ scalar;
    }
}

// calculate_sfpu_unary_bitwise runs the SFPLOADMACRO program below. The init of the same operation must run on
// this thread before it, and any other SFPLOADMACRO kernel initialised afterwards replaces the program.
template <UnaryBitwiseOp BITWISE_OP>
inline void unary_bitwise_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
#ifndef DISABLE_SFPLOADMACRO
    // Macro 0: the simple sub-unit runs template 0 one instruction slot after the load, with the loaded value in
    // place of the template's VD operand, and leaves the result in LReg[16]; the store sub-unit stores LReg[16]
    // one slot later.
    {
        constexpr uint simple_bits = 0x80 | 0x40 | (0 << 3) | 4;
        constexpr uint mad_bits = 0;
        constexpr uint round_bits = 0;
        constexpr uint store_bits = 0x00 | 0x40 | (1 << 3) | 3;

        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 0, 0);
    }

    // Misc: {
    //   StoreMod0: DEFAULT,
    //   UsesLoadMod0ForStore: {1}, (the store uses the Int32 or UInt16 format of its SFPLOADMACRO)
    //   UnitDelayKind: {0}, (every unit counts cycles)
    // }
    TTI_SFPCONFIG(0x010, 8, 1);

    // InstructionTemplate[0]: L16 = LREG1 op loaded value, in the two-operand form (VD = VC op VD). LREG1 holds
    // the scalar.
    if constexpr (BITWISE_OP == UnaryBitwiseOp::AND) {
        TTI_SFPAND(0, p_sfpu::LREG1, 12, 0);
    } else if constexpr (BITWISE_OP == UnaryBitwiseOp::OR) {
        TTI_SFPOR(0, p_sfpu::LREG1, 12, 0);
    } else {
        static_assert(BITWISE_OP == UnaryBitwiseOp::XOR, "Unsupported bitwise op");
        TTI_SFPXOR(0, p_sfpu::LREG1, 12, 0);
    }

    // Four SFPU instructions (the template write and these three) separate the sequence and Misc writes from the
    // first SFPLOADMACRO, whatever the caller issues next.
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
#endif
}

inline void bitwise_and_init() { unary_bitwise_init<UnaryBitwiseOp::AND>(); }

inline void bitwise_or_init() { unary_bitwise_init<UnaryBitwiseOp::OR>(); }

inline void bitwise_xor_init() { unary_bitwise_init<UnaryBitwiseOp::XOR>(); }

template <
    bool APPROXIMATION_MODE,
    UnaryBitwiseOp BITWISE_OP,
    DataFormat DATA_FORMAT = DataFormat::Int32,
    int ITERATIONS = 8>
inline void calculate_sfpu_unary_bitwise(const uint value) {
    static_assert(
        DATA_FORMAT == DataFormat::Int32 || DATA_FORMAT == DataFormat::UInt32 || DATA_FORMAT == DataFormat::UInt16,
        "Unsupported data format for bitwise operation. Supported data formats are: Int32, UInt32, UInt16");
#ifndef DISABLE_SFPLOADMACRO
    // This uses SFPLOADMACRO to achieve a throughput of 1 cycle per input row.
    //
    // Notation: [x] means scheduled by SFPLOADMACRO with VD=x.
    //
    // t  | Load | Simple                 | MAD | Round | Store   |
    // -- | ---- | ---------------------- | --- | ----- | ------- |
    //  0 | [a]  |                        |     |       |         |
    //    | ...  | [a] L16 = scalar op a  |     |       |         |
    //    | ...  |                        |     |       | [a] L16 |
    //
    // The scalar is loaded into LREG1 once per call, as the full 32-bit value in both layouts; the instruction
    // template programmed by the init names LREG1 as its other operand. Load and store use the same format as the
    // sfpi form below: UINT16 for the U16 layout, INT32 (raw 32 bits) for Int32 and UInt32. Every row loads LREG0:
    // the scheduled op reads it in the cycle the next load lands. ADDR_MOD_6 advances Dest by one row pair per
    // instruction, so there is no counter instruction per row.
    constexpr int a = p_sfpu::LREG0;
    constexpr InstrModLoadStore mod0 =
        (DATA_FORMAT == DataFormat::UInt16) ? InstrModLoadStore::UINT16 : InstrModLoadStore::INT32;
    if constexpr (DATA_FORMAT == DataFormat::UInt16) {
        const sfpi::vUInt scalar = static_cast<unsigned>(value);
        sfpi::l_reg[sfpi::LRegs::LReg1] = scalar;
    } else {
        const sfpi::vInt scalar = static_cast<int>(value);
        sfpi::l_reg[sfpi::LRegs::LReg1] = scalar;
    }
#pragma GCC unroll 32
    for (int d = 0; d < ITERATIONS; d++) {
        TTI_SFPLOADMACRO((0 << 2) | (a & 3), mod0, ADDR_MOD_6, a >> 2);
    }
    // Keep the two slots behind the last SFPLOADMACRO free of simple-unit and store instructions: its bitwise op
    // and its store execute there.
    TTI_SFPNOP;
    TTI_SFPNOP;
#else
    if constexpr (DATA_FORMAT == DataFormat::UInt16) {
        // Bitwise op is per-lane (v & scalar), so `scalar` must be a vector broadcast of `value`
        // whose type matches the loaded `v` (vUInt for the U16 layout).
        const sfpi::vUInt scalar = static_cast<unsigned>(value);
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            sfpi::vUInt v = sfpi::dst_reg[0].mode<sfpi::DataLayout::U16>();
            sfpi::dst_reg[0].mode<sfpi::DataLayout::U16>() = compute_unary_bitwise<BITWISE_OP>(v, scalar);
            sfpi::dst_reg++;
        }
    } else {
        // I32 layout loads vInt, so `scalar` must be vInt to match `v`.
        const sfpi::vInt scalar = static_cast<int>(value);
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            sfpi::vInt v = sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();
            sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>() = compute_unary_bitwise<BITWISE_OP>(v, scalar);
            sfpi::dst_reg++;
        }
    }
#endif
}
}  // namespace sfpu
}  // namespace ckernel

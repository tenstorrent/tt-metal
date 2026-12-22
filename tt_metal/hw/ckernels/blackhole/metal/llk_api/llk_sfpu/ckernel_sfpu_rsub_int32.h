// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel_addrmod.h"
#include "ckernel_defs.h"
#include "ckernel_instr_params.h"
#include "ckernel_ops.h"
#include "sfpi.h"

namespace ckernel::sfpu {

template <bool APPROXIMATION_MODE, InstrModLoadStore INSTRUCTION_MODE, int ITERATIONS>
inline void calculate_rsub_int(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    static_assert(
        is_valid_instruction_mode(INSTRUCTION_MODE), "INSTRUCTION_MODE must be one of: INT32_2S_COMP, INT32, UINT16.");

    // Reverse subtract in 2's complement: out = in1 - in0 (B - A). `b - a` lowers to the same single
    // SFPIADD (2's-complement of A) the raw path used, but leaves the loads/store and dst walk to the
    // compiler. Pick the DataLayout whose load/store format byte matches the original
    // InstrModLoadStore (UINT16->U16, INT32/2S_COMP->I32; on Blackhole INT32_2S_COMP is raw int32).
    constexpr sfpi::DataLayout layout =
        (INSTRUCTION_MODE == InstrModLoadStore::UINT16) ? sfpi::DataLayout::U16 : sfpi::DataLayout::I32;
    using vType = std::conditional_t<layout == sfpi::DataLayout::U16, sfpi::vUInt, sfpi::vInt>;

    // size of each tile in Dest is 64/SFP_DESTREG_STRIDE = 32 rows when using sfpi to load/store
    constexpr std::uint32_t dst_tile_size_sfpi = 32;

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        vType a = sfpi::dst_reg[dst_index_in0 * dst_tile_size_sfpi].mode<layout>();
        vType b = sfpi::dst_reg[dst_index_in1 * dst_tile_size_sfpi].mode<layout>();
        sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi].mode<layout>() = b - a;
        sfpi::dst_reg++;
    }
}

// calculate_rsub_scalar_int32 runs the SFPLOADMACRO program below; rsub_scalar_int32_init must run on this thread
// before it, and any other SFPLOADMACRO kernel initialised afterwards replaces the program.
inline void rsub_scalar_int32_init() {
#ifndef DISABLE_SFPLOADMACRO
    // Macro 0: the simple sub-unit runs template 0 one instruction slot after the load, with the loaded value in
    // place of the template's VD operand, and leaves the result in LReg[16]; the store sub-unit stores LReg[16]
    // one slot later.
    {
        constexpr std::uint32_t simple_bits = 0x80 | 0x40 | (0 << 3) | 4;
        constexpr std::uint32_t mad_bits = 0;
        constexpr std::uint32_t round_bits = 0;
        constexpr std::uint32_t store_bits = 0x00 | 0x40 | (1 << 3) | 3;

        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 0, 0);
    }

    // Misc: {
    //   StoreMod0: DEFAULT,
    //   UsesLoadMod0ForStore: {1}, (the store uses the INT32 format of its SFPLOADMACRO)
    //   UnitDelayKind: {0}, (every unit counts cycles)
    // }
    TTI_SFPCONFIG(0x010, 8, 1);

    // InstructionTemplate[0]: L16 = LREG1 - loaded value (VD = VC - VD, 2's complement, lane flags unchanged): the
    // same SFPIADD mode `s - a` lowers to. LREG1 holds the scalar.
    TTI_SFPIADD(0, p_sfpu::LREG1, 12, sfpi::SFPIADD_MOD1_ARG_2SCOMP_LREG_DST | sfpi::SFPIADD_MOD1_CC_NONE);

    // Four SFPU instructions (the template write and these three) separate the sequence and Misc writes from the
    // first SFPLOADMACRO, whatever the caller issues next.
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
#endif
}

template <bool APPROXIMATION_MODE, int ITERATIONS>
void calculate_rsub_scalar_int32(std::uint32_t scalar) {
#ifndef DISABLE_SFPLOADMACRO
    // This uses SFPLOADMACRO to achieve a throughput of 1 cycle per input row.
    //
    // Notation: [x] means scheduled by SFPLOADMACRO with VD=x.
    //
    // t  | Load | Simple                | MAD | Round | Store   |
    // -- | ---- | --------------------- | --- | ----- | ------- |
    //  0 | [a]  |                       |     |       |         |
    //    | ...  | [a] L16 = scalar - a  |     |       |         |
    //    | ...  |                       |     |       | [a] L16 |
    //
    // out = scalar - dst. The scalar is loaded into LREG1 once per call; the instruction template programmed by
    // rsub_scalar_int32_init names LREG1 as the operand the loaded value is subtracted from. Load and store use the
    // INT32 format (raw 32 bits), as the sfpi form below does. Every row loads LREG0: the scheduled SFPIADD reads
    // it in the cycle the next load lands. ADDR_MOD_6 advances Dest by one row pair per instruction, so there is no
    // counter instruction per row.
    constexpr int a = p_sfpu::LREG0;
    const sfpi::vInt s = static_cast<int>(scalar);
    sfpi::l_reg[sfpi::LRegs::LReg1] = s;
#pragma GCC unroll 32
    for (int d = 0; d < ITERATIONS; d++) {
        TTI_SFPLOADMACRO((0 << 2) | (a & 3), InstrModLoadStore::INT32, ADDR_MOD_6, a >> 2);
    }
    // Keep the two slots behind the last SFPLOADMACRO free of simple-unit and store instructions: its SFPIADD and
    // its store execute there.
    TTI_SFPNOP;
    TTI_SFPNOP;
#else
    // out = scalar - dst. The scalar is materialized into a vInt once before the loop (as the raw
    // _sfpu_load_imm32_ path also did), and `s - a` lowers to the same single SFPIADD (2's-complement
    // of dst) per iteration, leaving the load/store and dst walk to the compiler.
    const sfpi::vInt s = static_cast<int>(scalar);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vInt a = sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();
        sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>() = s - a;
        sfpi::dst_reg++;
    }
#endif
}

}  // namespace ckernel::sfpu

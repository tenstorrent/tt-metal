// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel.h"
#include "ckernel_addrmod.h"
#include "ckernel_ops.h"
#include "llk_defs.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

enum class BinaryBitwiseOp : std::uint8_t {
    AND = 0,
    OR = 1,
    XOR = 2,
};

#ifndef DISABLE_SFPLOADMACRO
// Plays the recorded row ITERATIONS - 1 times: the record itself executed the first row.
template <int REPLAY_LEN, int ITERATIONS>
inline void _binary_bitwise_replay_rows_() {
#pragma GCC unroll 8
    for (int d = 1; d < ITERATIONS; d++) {
        TTI_REPLAY(0, REPLAY_LEN, 0, 0);
    }
}
#endif

template <
    bool APPROXIMATION_MODE,
    BinaryBitwiseOp BITWISE_OP,
    InstrModLoadStore INSTRUCTION_MODE = InstrModLoadStore::INT32,
    int ITERATIONS = 8>
inline void calculate_sfpu_binary_bitwise(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
#ifdef DISABLE_SFPLOADMACRO
    // Bitwise AND/OR/XOR of two integer operands. `a & b` / `a | b` / `a ^ b` lower to the same
    // single SFPAND/SFPOR/SFPXOR the raw path used (no constant materialization), while the loads,
    // store and dst walk are left to the compiler.
    constexpr sfpi::DataLayout layout =
        (INSTRUCTION_MODE == InstrModLoadStore::UINT16) ? sfpi::DataLayout::U16 : sfpi::DataLayout::I32;
    using vType = std::conditional_t<layout == sfpi::DataLayout::U16, sfpi::vUInt, sfpi::vInt>;

    // size of each tile in Dest is 64/SFP_DESTREG_STRIDE = 32 rows when using sfpi to load/store
    constexpr std::uint32_t dst_tile_size_sfpi = 32;

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        vType a = sfpi::dst_reg[dst_index_in0 * dst_tile_size_sfpi].mode<layout>();
        vType b = sfpi::dst_reg[dst_index_in1 * dst_tile_size_sfpi].mode<layout>();

        vType result;
        if constexpr (BITWISE_OP == BinaryBitwiseOp::AND) {
            result = a & b;
        } else if constexpr (BITWISE_OP == BinaryBitwiseOp::OR) {
            result = a | b;
        } else {
            result = a ^ b;
        }

        sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi].mode<layout>() = result;
        sfpi::dst_reg++;
    }
#else
    // Bitwise AND/OR/XOR of two integer operands with SFPLOADMACRO: 2 issued instructions per row when
    // the output tile is one of the input tiles, 3 otherwise. binary_bitwise_init programs the macros.
    //
    // Notation: [r] means loaded by SFPLOADMACRO into r, with the scheduled instructions of its macro.
    //
    // Output tile is the x tile:
    //
    // t | Load | Simple            | Store    |
    // - | ---- | ----------------- | -------- |
    // 0 | [x]  |                   |          |
    // 1 | [y]  |                   |          |
    // 0 | [x]  | L16 = x op [y]    |          |
    // 1 | ...  |                   | [x] L16  |
    //
    // Any other output tile: x is loaded with SFPLOAD, and an SFPLOADMACRO of the output row (macro 0,
    // into a register nothing reads) carries the store:
    //
    // t | Load  | Simple            | Store      |
    // - | ----- | ----------------- | ---------- |
    // 0 |  x    |                   |            |
    // 1 | [out] |                   |            |
    // 2 | [y]   |                   |            |
    // 0 |  x    | L16 = x op [y]    |            |
    // 1 | ...   |                   | [out] L16  |
    //
    // The operation runs in the slot after the SFPLOADMACRO of y, whatever is issued next, and reads x
    // before the load of the next row replaces it. The store sub-unit counts issued instructions, so
    // the store runs after the operation of its own row and before that of the next row for any
    // spacing of the issued instructions. The last load of the row steps Dest (ADDR_MOD_6). The first
    // of the two trailing SFPNOPs releases the store of the last row; the second keeps its slot free.
    //
    // The load/store format is the one the sfpi path used: UINT16 for UINT16, INT32 otherwise.
    constexpr InstrModLoadStore mod0 =
        (INSTRUCTION_MODE == InstrModLoadStore::UINT16) ? InstrModLoadStore::UINT16 : InstrModLoadStore::INT32;

    constexpr std::uint32_t x = p_sfpu::LREG0;  // VC of the instruction templates
    constexpr std::uint32_t y = p_sfpu::LREG1;
    constexpr std::uint32_t unused = p_sfpu::LREG2;

    constexpr std::uint32_t store_macro = 0;
    constexpr std::uint32_t op_macro = 1 + static_cast<std::uint32_t>(BITWISE_OP);

    // size of each tile in Dest is 64 rows
    constexpr std::uint32_t dst_tile_size = 64;
    const std::uint32_t offset0 = dst_index_in0 * dst_tile_size;
    const std::uint32_t offset1 = dst_index_in1 * dst_tile_size;

    // AND, OR and XOR commute, so the operand whose tile is the output tile is x.
    if (dst_index_out == dst_index_in1) {
        load_replay_buf<Exec>(0, 2, [offset0, offset1] {
            TT_SFPLOADMACRO((store_macro << 2) | x, mod0, ADDR_MOD_7, offset1);
            TT_SFPLOADMACRO((op_macro << 2) | y, mod0, ADDR_MOD_6, offset0);
        });
        _binary_bitwise_replay_rows_<2, ITERATIONS>();
    } else if (dst_index_out == dst_index_in0) {
        load_replay_buf<Exec>(0, 2, [offset0, offset1] {
            TT_SFPLOADMACRO((store_macro << 2) | x, mod0, ADDR_MOD_7, offset0);
            TT_SFPLOADMACRO((op_macro << 2) | y, mod0, ADDR_MOD_6, offset1);
        });
        _binary_bitwise_replay_rows_<2, ITERATIONS>();
    } else {
        const std::uint32_t offset_out = dst_index_out * dst_tile_size;
        load_replay_buf<Exec>(0, 3, [offset0, offset1, offset_out] {
            TT_SFPLOAD(x, mod0, ADDR_MOD_7, offset1);
            TT_SFPLOADMACRO((store_macro << 2) | unused, mod0, ADDR_MOD_7, offset_out);
            TT_SFPLOADMACRO((op_macro << 2) | y, mod0, ADDR_MOD_6, offset0);
        });
        _binary_bitwise_replay_rows_<3, ITERATIONS>();
    }

    TTI_SFPNOP;
    TTI_SFPNOP;
#endif
}

/**
 * Programs the load macros calculate_sfpu_binary_bitwise runs on, for AND, OR and XOR at once. Must run before
 * calculate_sfpu_binary_bitwise, on the same thread, with no init of another SFPLOADMACRO kernel in between.
 */
inline void binary_bitwise_init() {
#ifndef DISABLE_SFPLOADMACRO
    // Macro 0: store only. Its SFPLOADMACRO gives the address of the output row; the result is computed
    // by the macro 1, 2 or 3 that follows it.
    {
        constexpr std::uint32_t simple_bits = 0;
        constexpr std::uint32_t mad_bits = 0;
        constexpr std::uint32_t round_bits = 0;
        constexpr std::uint32_t store_bits = 0x00 | 0x40 | (2 << 3) | 3;  // store LReg[16], delay 2

        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 0, 0);
    }

    // Macros 1, 2, 3: InstructionTemplate[0], [1], [2] with VD = [macro register], delay 0, result to
    // LReg[16].
    {
        constexpr std::uint32_t mad_bits = 0;

        TTI_SFPCONFIG((mad_bits << 8) | (0x80 | 0x40 | (0 << 3) | 4), 4 + 1, 1);
        TTI_SFPCONFIG((mad_bits << 8) | (0x80 | 0x40 | (0 << 3) | 5), 4 + 2, 1);
        TTI_SFPCONFIG((mad_bits << 8) | (0x80 | 0x40 | (0 << 3) | 6), 4 + 3, 1);
    }

    // Misc: {
    //   UsesLoadMod0ForStore: {1} (macro 0 stores with the format of its SFPLOADMACRO),
    //   UnitDelayKind: store sub-unit = WaitForElapsedInstructions
    // }
    TTI_SFPCONFIG(0x810, 8, 1);

    // InstructionTemplate[0], [1], [2]: LReg[16] = LREG0 and / or / xor [macro register]
    TTI_SFPAND(0, p_sfpu::LREG0, 12, 0);
    TTI_SFPOR(0, p_sfpu::LREG0, 13, 0);
    TTI_SFPXOR(0, p_sfpu::LREG0, 14, 0);

    // Four SFPU instructions between the macro programming above and the first SFPLOADMACRO, so that the
    // kernel does not depend on what the caller issues in between.
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
#endif
}

}  // namespace sfpu
}  // namespace ckernel

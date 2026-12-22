// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_addrmod.h"
#include "ckernel_ops.h"
#include "sfpi.h"

// SFPLOADMACRO row loop shared by the two's complement paths of _add_int_, _sub_int_ and calculate_rsub_int.

namespace ckernel {
namespace sfpu {

#ifndef DISABLE_SFPLOADMACRO

// SFPIADD modifiers of the instruction template: the flags are left alone in both.
constexpr std::uint32_t INT_ADD_SUB_LOADMACRO_ADD = 4;  // LReg[16] = x + y
constexpr std::uint32_t INT_ADD_SUB_LOADMACRO_SUB = 6;  // LReg[16] = x - y

/**
 * Programs the load macros that _int_add_sub_loadmacro_rows_ uses. Run it before the row loop, on the same thread,
 * with no init of another SFPLOADMACRO kernel in between.
 *
 * InstructionTemplate[0] is SFPIADD with VC = LREG0. A macro schedules it with the register the macro loaded as VD
 * and with LReg[16] as the destination, so it computes LREG0 +/- [macro register].
 */
template <std::uint32_t IADD_MOD1>
inline void _init_int_add_sub_loadmacro_() {
    // InstructionTemplate[0], delay 0, VD = [macro register], result to LReg[16]
    constexpr std::uint32_t op_bits = 0x80 | 0x40 | (0 << 3) | 4;

    // Macro 0: add/subtract and store. Used when the output tile is the tile the macro loads.
    {
        constexpr std::uint32_t simple_bits = op_bits;
        constexpr std::uint32_t mad_bits = 0;
        constexpr std::uint32_t round_bits = 0;
        constexpr std::uint32_t store_bits = 0x00 | 0x40 | (1 << 3) | 3;  // store LReg[16], delay 1

        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 0, 0);
    }

    // Macro 1: store only. Its SFPLOADMACRO gives the address of the output row; the result is computed by the
    // macro 2 that follows it.
    {
        constexpr std::uint32_t simple_bits = 0;
        constexpr std::uint32_t mad_bits = 0;
        constexpr std::uint32_t round_bits = 0;
        constexpr std::uint32_t store_bits = 0x00 | 0x40 | (2 << 3) | 3;  // store LReg[16], delay 2

        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
        TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, 4 + 1, 0);
    }

    // Macro 2: add/subtract only.
    {
        constexpr std::uint32_t simple_bits = op_bits;
        constexpr std::uint32_t mad_bits = 0;

        TTI_SFPCONFIG((mad_bits << 8) | simple_bits, 4 + 2, 1);
    }

    // Misc: {
    //   UsesLoadMod0ForStore: {1,1} (macros 0 and 1 store with the format of their SFPLOADMACRO),
    //   UnitDelayKind: store sub-unit = WaitForElapsedInstructions
    // }
    TTI_SFPCONFIG(0x830, 8, 1);

    // InstructionTemplate[0]
    TTI_SFPIADD(0, p_sfpu::LREG0, 12, IADD_MOD1);

    // Four SFPU instructions between the macro programming above and the first SFPLOADMACRO, so that the kernel
    // does not depend on what the caller issues in between.
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
}

// Plays the recorded row ITERATIONS - 1 times: the record itself executed the first row.
template <int REPLAY_LEN, int ITERATIONS>
inline void _int_add_sub_loadmacro_replay_() {
#pragma GCC unroll 8
    for (int d = 1; d < ITERATIONS; d++) {
        TTI_REPLAY(0, REPLAY_LEN, 0, 0);
    }
}

/**
 * Row loop: out = x (+/-) y, where the instruction template names the operation and x is its VC operand.
 *
 * Notation: [r] means loaded by SFPLOADMACRO into r, with the scheduled instructions of its macro.
 *
 * Output tile is the y tile, 2 instructions per row:
 *
 * t | Load | Simple               | Store    |
 * - | ---- | -------------------- | -------- |
 * 0 |  x   |                      |          |
 * 1 | [y]  |                      |          |
 * 0 |  x   | L16 = x (+/-) [y]    |          |
 * 1 | ...  |                      | [y] L16  |
 *
 * Output tile is the x tile, 2 instructions per row:
 *
 * t | Load | Simple               | Store    |
 * - | ---- | -------------------- | -------- |
 * 0 | [x]  |                      |          |
 * 1 | [y]  |                      |          |
 * 0 | [x]  | L16 = x (+/-) [y]    |          |
 * 1 | ...  |                      | [x] L16  |
 *
 * Any other output tile, 3 instructions per row: x is loaded with SFPLOAD and an SFPLOADMACRO of the output row
 * (macro 1, into a register nothing reads) carries the store.
 *
 * The add/subtract runs in the slot after the SFPLOADMACRO of y, whatever is issued next, and reads x before the
 * load of the next row replaces it. The store sub-unit counts issued instructions, so the store runs after the
 * add/subtract of its own row and before that of the next row for any spacing of the issued instructions. The
 * first of the two trailing SFPNOPs releases the store of the last row; the second keeps its slot free.
 */
template <InstrModLoadStore INSTRUCTION_MODE, int ITERATIONS>
inline void _int_add_sub_loadmacro_rows_(
    const std::uint32_t dst_index_x, const std::uint32_t dst_index_y, const std::uint32_t dst_index_out) {
    constexpr std::uint32_t x = p_sfpu::LREG0;  // VC of InstructionTemplate[0]
    constexpr std::uint32_t y = p_sfpu::LREG1;
    constexpr std::uint32_t unused = p_sfpu::LREG2;

    // size of each tile in Dest is 64 rows
    constexpr std::uint32_t dst_tile_size = 64;
    const std::uint32_t offset_x = dst_index_x * dst_tile_size;
    const std::uint32_t offset_y = dst_index_y * dst_tile_size;

    if (dst_index_out == dst_index_y) {
        load_replay_buf<Exec>(0, 2, [offset_x, offset_y] {
            TT_SFPLOAD(x, INSTRUCTION_MODE, ADDR_MOD_7, offset_x);
            TT_SFPLOADMACRO((0 << 2) | y, INSTRUCTION_MODE, ADDR_MOD_6, offset_y);
        });
        _int_add_sub_loadmacro_replay_<2, ITERATIONS>();
    } else if (dst_index_out == dst_index_x) {
        load_replay_buf<Exec>(0, 2, [offset_x, offset_y] {
            TT_SFPLOADMACRO((1 << 2) | x, INSTRUCTION_MODE, ADDR_MOD_7, offset_x);
            TT_SFPLOADMACRO((2 << 2) | y, INSTRUCTION_MODE, ADDR_MOD_6, offset_y);
        });
        _int_add_sub_loadmacro_replay_<2, ITERATIONS>();
    } else {
        const std::uint32_t offset_out = dst_index_out * dst_tile_size;
        load_replay_buf<Exec>(0, 3, [offset_x, offset_y, offset_out] {
            TT_SFPLOAD(x, INSTRUCTION_MODE, ADDR_MOD_7, offset_x);
            TT_SFPLOADMACRO((1 << 2) | unused, INSTRUCTION_MODE, ADDR_MOD_7, offset_out);
            TT_SFPLOADMACRO((2 << 2) | y, INSTRUCTION_MODE, ADDR_MOD_6, offset_y);
        });
        _int_add_sub_loadmacro_replay_<3, ITERATIONS>();
    }

    TTI_SFPNOP;
    TTI_SFPNOP;
}

#endif  // DISABLE_SFPLOADMACRO

}  // namespace sfpu
}  // namespace ckernel

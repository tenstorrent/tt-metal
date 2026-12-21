// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_globals.h"
#include "ckernel_ops.h"
#include "ckernel_template.h"
#include "llk_assert.h"
#include "llk_defs.h"
#include "llk_pack_common.h"

// Pack rows programs its own address mods, MOP and counters outside the default pack program, so it opts out of the default only
// fast paths: pack_strides_writer<2> keeps the pack reconfigure's stride write, and pack_main_release<2> keeps main's release order
// at half sync because the math TRISC waits on each DEST release here.
namespace ckernel::packer
{
template <>
inline constexpr bool pack_strides_writer<2> = true;
template <>
inline constexpr bool pack_main_release<2> = true;
} // namespace ckernel::packer

/**
 * @brief Configures address modification modes for row packing.
 *
 * Address mods are applied automatically after each PACR instruction to update counters.
 * - ADDR_MOD_0: Increment Y by 4 (advance past the four rows one PACR reads)
 * - ADDR_MOD_1: Clear Y to 0 (reset for next tile)
 */
inline void _llk_pack_rows_configure_addrmod_()
{
    // Rows one PACR reads: four dest rows, one per read interface (interface k reads dest row Y + k).
    constexpr std::uint32_t ROWS_PER_PACR = 4;
    ckernel::addr_mod_pack_t {
        .y_src = {.incr = ROWS_PER_PACR},
    }
        .set(ADDR_MOD_0);

    ckernel::addr_mod_pack_t {
        .y_src = {.incr = 0, .clr = 1, .cr = 0},
    }
        .set(ADDR_MOD_1);
}

/**
 * @brief Configures the MOP template for packing rows.
 *
 * Each PACR packs four rows, read interface k reading dest row Y + k, and advances Y by 4 (ADDR_MOD_0).
 * The last PACR packs the remaining one to four rows with Last=1 and clears Y (ADDR_MOD_1).
 *
 * @param num_rows: Number of rows to pack from the destination register.
 */
inline void _llk_pack_rows_mop_config_(const std::uint32_t num_rows)
{
    constexpr std::uint32_t ZERO_OUTPUT_FLAG = p_pacr::P_ZERO_OUTPUT_DISABLED;
    constexpr std::uint32_t MOP_OUTER_LOOP   = 1;
    // Rows one PACR reads: four dest rows, one per read interface (interface k reads dest row Y + k).
    constexpr std::uint32_t ROWS_PER_PACR = 4;
    // The last PACR reads the remaining num_rows % ROWS_PER_PACR rows: interface mask 1, 3 or 7 for a remainder of 1 to 3, and 0
    // (all four interfaces) when the rows divide evenly.
    const std::uint32_t pack_groups          = (num_rows + ROWS_PER_PACR - 1) / ROWS_PER_PACR;
    const std::uint32_t last_intf_sel        = (1u << (num_rows % ROWS_PER_PACR)) - 1;

    const std::uint32_t pack_four_rows = TT_OP_PACR(
        p_pacr::CFG_CTXT_0,
        p_pacr::NO_ROW_PAD_ZERO,
        p_pacr::DST_ACCESS_NORMAL_MODE,
        ADDR_MOD_0,
        p_pacr::ADDR_CNT_CTXT_0,
        ZERO_OUTPUT_FLAG,
        p_pacr::ALL_INTF_ACTIVE,
        0, // OvrdThreadId
        0, // Concat
        p_pacr::NO_CTXT_CTRL,
        0, // Flush
        0 /*Last*/);

    const std::uint32_t pack_last_rows = TT_OP_PACR(
        p_pacr::CFG_CTXT_0,
        p_pacr::NO_ROW_PAD_ZERO,
        p_pacr::DST_ACCESS_NORMAL_MODE,
        ADDR_MOD_1,
        p_pacr::ADDR_CNT_CTXT_0,
        ZERO_OUTPUT_FLAG,
        last_intf_sel,
        0, // OvrdThreadId
        0, // Concat
        p_pacr::NO_CTXT_CTRL,
        0, // Flush
        1 /*Last*/);

    ckernel::ckernel_template tmp(MOP_OUTER_LOOP, pack_groups, pack_four_rows);
    tmp.set_last_outer_loop_instr(pack_last_rows);
    tmp.program();
}

/**
 * @brief Initializes the pack rows operation.
 *
 * This function prepares the packer hardware to pack a specified number of rows of
 * row-major data from the destination register to L1 memory. Each row contains 16 datums.
 *
 * Steps performed:
 * 1. Configures address modification modes (how to traverse data from destination register)
 * 2. Configures MOP template
 * 3. Sets up hardware counters:
 *    - X counter: Controls how many datums to pack per row
 *    - Z/W counters: Reset to zero
 *
 * @param num_rows: Total number of rows to pack from the destination register to L1.
 * @note Pair with @ref _llk_pack_rows_uninit_ after the matching @ref _llk_pack_rows_ execute calls.
 * @note Drops the tracked live reconfigure output (llk_pack_live_forget) and marks another pack program as present
 *       (LLK_PACK_OTHER_PROGRAM_SET), so default inits and block packs after it take their conservative paths.
 */
inline void _llk_pack_rows_init_(const std::uint32_t num_rows)
{
    ckernel::packer::llk_pack_live_forget();
    // In row-major layout, each row is FACE_C_DIM (16) datums.
    // A full tile has TILE_R_DIM * TILE_C_DIM / FACE_C_DIM = 32 * 32 / 16 = 64 rows.
    constexpr std::uint32_t MAX_ROWS = (TILE_R_DIM * TILE_C_DIM) / FACE_C_DIM;
    LLK_ASSERT(num_rows >= 1 && num_rows <= MAX_ROWS, "num_rows must be between 1 and 64");

    constexpr std::uint32_t row_num_datums      = FACE_C_DIM;
    constexpr std::uint32_t y_pos_counter_limit = 1;

    _llk_pack_rows_configure_addrmod_();
    _llk_pack_rows_mop_config_(num_rows);
    LLK_PACK_OTHER_PROGRAM_SET();

    // To ensure that Y_POS counter gets reset to 0 after the operation is completed,
    // we need to set pack_reads_per_xy_plane to 1. When Y_POS counter hits that value, it will reset.
    // Byte 1 of the register: one TTI_ word instead of the runtime built TT_ word of cfg_reg_rmw_tensix (which also pushes a single
    // RMWCIB1 for this mask). The static_assert pins the byte lane and mask the raw form hard codes.
    static_assert(
        PACK_COUNTERS_SEC0_pack_reads_per_xy_plane_SHAMT == 8 && PACK_COUNTERS_SEC0_pack_reads_per_xy_plane_MASK == 0xff00,
        "TTI_RMWCIB1 below writes byte 1 with mask 0xff");
    TTI_RMWCIB1(0xff, y_pos_counter_limit, PACK_COUNTERS_SEC0_pack_reads_per_xy_plane_ADDR32);

    // Set the packer X counter to pack the specified number of datums per row
    TTI_SETADCXX(p_setadc::PAC, row_num_datums - 1, 0x0);

    // Reset Z/W counters
    TTI_SETADCZW(p_setadc::PAC, 0, 0, 0, 0, 0b1111);
}

/**
 * @brief Packs the specified number of rows from a destination register tile to L1 memory.
 *
 * This function performs the actual row packing operation:
 * 1. Programs the packer destination address in L1 where data will be written (the byte wise write first, so its RMWCIBs issue
 *    while the pack sits in its SEMWAIT)
 * 2. Sets the W counter to the tile_index to select which dest tile to read from
 * 3. Executes the MOP template
 *
 * @param tile_index: Index of the tile in the destination register to read from.
 * @param address: L1 memory address where the packed rows will be written.
 * @note Call @ref _llk_pack_rows_init_ to program the row count and counters before this function, and
 *       @ref _llk_pack_rows_uninit_ once all row-pack calls are complete.
 */
inline void _llk_pack_rows_(const std::uint32_t tile_index, const std::uint32_t address)
{
    // The byte wise destination write first: its RMWCIBs issue while the pack sits in its SEMWAIT, and the SETADC of
    // set_dst_write_addr blocks there.
    ckernel::packer::program_packer_destination_t<false>(address);

    // Set the tile index in dest to read from
    set_dst_write_addr(tile_index);

    ckernel::ckernel_template::run();
}

/**
 * @brief Restore packer addrmods and counters to a safe default state.
 *
 * Resets the packer X counter to its default full-face value, undoing @ref _llk_pack_rows_init_.
 *
 * @note Pairs with @ref _llk_pack_rows_init_.
 */
inline void _llk_pack_rows_uninit_()
{
}

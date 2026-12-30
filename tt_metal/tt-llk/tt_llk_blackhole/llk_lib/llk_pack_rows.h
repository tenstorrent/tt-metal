// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_globals.h"
#include "ckernel_ops.h"
#include "hal/counters/adc.h"
#include "hal/mop.h"
#include "hal/pack.h"
#include "llk_assert.h"
#include "llk_defs.h"
#include "llk_pack_common.h"

/**
 * @brief Configures address modification modes for row packing.
 *
 * Address mods are applied automatically after each PACR instruction to update counters.
 * - hal::AddressModifier::AddrMod0: Increment Y by 1 (advance to next row in dest)
 * - hal::AddressModifier::AddrMod1: Clear Y to 0 (reset for next tile)
 */
inline void _llk_pack_rows_configure_addrmod_()
{
    constexpr hal_lib::addr_mod::Pack next_4_rows {.y_src = {.incr = 4}};
    constexpr hal_lib::addr_mod::Pack rewind_rows {.y_src = {.clr = 1}};
    hal_lib::addr_mod::set<hal::AddressModifier::AddrMod0, next_4_rows>();
    hal_lib::addr_mod::set<hal::AddressModifier::AddrMod1, rewind_rows>();
}

/**
 * @brief Configures the MOP template for packing rows.
 *
 * Packs up to 4 contiguous Dst rows per PACR instruction using all 4 packer read interfaces,
 * with a masked final PACR (1..4 active interfaces) when num_rows is not a multiple of 4:
 * - Each inner iteration packs 4 rows (64 datums) using hal::AddressModifier::AddrMod0 (Y += 4)
 * - The last outer loop iteration uses hal::AddressModifier::AddrMod1 with Last=1 to pack the
 *   remaining 1..4 rows and reset Y to 0.
 *
 * @param num_rows: Number of rows to pack from the destination register.
 */
inline void _llk_pack_rows_mop_config_(const std::uint32_t num_rows)
{
    constexpr auto packer = hal::pack::Packer0.operation();

    constexpr std::uint32_t MOP_OUTER_LOOP = 1;
    const std::uint32_t MOP_INNER_LOOP     = (num_rows + 3u) >> 2;

    // Pack 4 contiguous Dst rows per PACR with ADDR_MOD_0 (Y += 4), zero output disabled.
    constexpr std::uint32_t four_rows =
        packer.transfer(hal::pack::Transfer {.address_modifier = hal::AddressModifier::AddrMod0, .interfaces = hal::pack::ReadInterfaces::All});

    // Final PACR closes the tile (Last=1), resets Y (ADDR_MOD_1), and selects 1..4 rows per (num_rows & 3):
    // ReadInterfaces encodings are 0b0000 (All=4), 0b0001 (Row0=1), 0b0011 (Row0To1=2), 0b0111 (Row0To2=3),
    // which equals (1u << (num_rows & 3u)) - 1u with zero .rodata table load.
    const auto last_interfaces   = static_cast<hal::pack::ReadInterfaces>((1u << (num_rows & 3u)) - 1u);
    const std::uint32_t last_row = packer.transfer(
        hal::pack::Transfer {.address_modifier = hal::AddressModifier::AddrMod1, .interfaces = last_interfaces, .boundary = hal::pack::TileBoundary::Last});

    // Outer count is 1, so the last-inner op is never issued and is left equal to the loop op.
    hal::mop::program(hal::mop::loop(MOP_OUTER_LOOP, hal::mop::loop(MOP_INNER_LOOP, four_rows)).patch(hal::mop::last_outer, last_row));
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
 */
inline void _llk_pack_rows_init_(const std::uint32_t num_rows)
{
    // In row-major layout, each row is FACE_C_DIM (16) datums.
    // A full tile has TILE_R_DIM * TILE_C_DIM / FACE_C_DIM = 32 * 32 / 16 = 64 rows.
    constexpr std::uint32_t MAX_ROWS = (TILE_R_DIM * TILE_C_DIM) / FACE_C_DIM;
    LLK_ASSERT(num_rows >= 1 && num_rows <= MAX_ROWS, "num_rows must be between 1 and 64");

    constexpr std::uint32_t row_num_datums      = FACE_C_DIM;
    constexpr std::uint32_t y_pos_counter_limit = 1;

    _llk_pack_rows_configure_addrmod_();
    _llk_pack_rows_mop_config_(num_rows);

    // To ensure that Y_POS counter gets reset to 0 after the operation is completed,
    // we need to set pack_reads_per_xy_plane to 1. When Y_POS counter hits that value, it will reset.
    hal::cfg::write<hal::cfg::Access::TensixCfgUnit, hal::cfg::PackCounters::pack_reads_per_xy_plane, hal::cfg::Sec::S0, y_pos_counter_limit>();

    namespace adc = hal::counters::adc;
    // Set the packer X counter to pack the specified number of datums per row
    adc::set<adc::AddrCounter {.channel0 = {.x = 0}, .channel1 = {.x = row_num_datums - 1}}.for_clients<adc::Client::Packers>()>();

    // Reset Z/W counters
    adc::set<adc::AddrCounter {.channel0 = {.z = 0, .w = 0}, .channel1 = {.z = 0, .w = 0}}.for_clients<adc::Client::Packers>()>();
}

/**
 * @brief Packs the specified number of rows from a destination register tile to L1 memory.
 *
 * This function performs the actual row packing operation:
 * 1. Sets the W counter to the tile_index to select which dest tile to read from
 * 2. Programs the packer destination address in L1 where data will be written
 * 3. Executes the MOP template
 * 4. Reset Z counters after pack operation
 *
 * @param tile_index: Index of the tile in the destination register to read from.
 * @param address: L1 memory address where the packed rows will be written.
 * @note Call @ref _llk_pack_rows_init_ to program the row count and counters before this function, and
 *       @ref _llk_pack_rows_uninit_ once all row-pack calls are complete.
 */
inline void _llk_pack_rows_(const std::uint32_t tile_index, const std::uint32_t address)
{
    // Set the tile index in dest to read from
    set_dst_write_addr(tile_index);

    hal_lib::program_packer_destination(address);

    hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();

    // Reset Z counters after pack operation
    hal::counters::adc::set<hal::counters::adc::AddrCounter {.channel0 = {.z = 0}, .channel1 = {.z = 0}}.for_clients<hal::counters::adc::Client::Packers>()>();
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

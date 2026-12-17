// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_globals.h"
#include "ckernel_ops.h"
#include "ckernel_template.h" // not used here: kept so production-copy headers that include llk_pack.h still see it
#include "hal/mop.h"
#include "hal/pack.h"
#include "hal/replay.h"
#include "llk_assert.h"
#include "llk_defs.h"
#include "llk_pack_common.h"

using namespace ckernel;
using namespace ckernel::packer;

/**
 * @brief Configure the packer address-modification (ADDR_MOD) slots for the selected pack mode.
 *
 * Programs hal::AddressModifier::AddrMod0/1/2 (and AddrMod3 for the tilize layout) with the src Y and Z increment/clear patterns the pack MOP relies
 * on to traverse the destination register and step through faces for the given layout.
 * The dest (channel-1) counters are left alone: output placement comes from L1_Dest_addr and
 * the packer's own write pointer, and channel-1 strides are zero outside fast-untilize.
 *
 * @tparam pack_mode: Packing layout, values = <Default/Tilize/Untilize>
 */
template <PackMode pack_mode = PackMode::Default>
inline void _llk_pack_configure_addrmod_()
{
    if constexpr (pack_mode == PackMode::Untilize)
    {
        /*  Y src inc by 1 to give strided increments:
            Rows: 0, 16, 1, 17, 2, 18, ........ 15, 31
        */
        constexpr hal_lib::addr_mod::Pack next_row {.y_src = {.incr = 1}};
        /* Increment Faces by 2 to give next 2 faces:
            Rows: 32, 48, 33, 49, 34, 50........47, 63
        */
        constexpr hal_lib::addr_mod::Pack next_face_pair {.y_src = {.clr = 1}, .z_src = {.incr = 1}};
        constexpr hal_lib::addr_mod::Pack rewind_tile {.y_src = {.clr = 1}, .z_src = {.clr = 1}};
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod0, next_row>();
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod1, next_face_pair>();
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod2, rewind_tile>();
    }
    else if constexpr (pack_mode == PackMode::Tilize)
    {
        constexpr hal_lib::addr_mod::Pack next_4_rows {.y_src = {.incr = 4}};
        constexpr hal_lib::addr_mod::Pack rewind_rows {.y_src = {.clr = 1}};
        // Increment faces by 2 (jump 2 dest address 32)
        constexpr hal_lib::addr_mod::Pack next_face_pair {.y_src = {.clr = 1}, .z_src = {.incr = 1}};
        // The tile's last PACR: the per-tile byte-wise pack leaves Z to it.
        constexpr hal_lib::addr_mod::Pack rewind_tile {.y_src = {.clr = 1}, .z_src = {.clr = 1}};
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod0, next_4_rows>();
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod1, rewind_rows>();
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod2, next_face_pair>();
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod3, rewind_tile>();
    }
    else
    {
        constexpr hal_lib::addr_mod::Pack next_4_rows {.y_src = {.incr = 4}};
        constexpr hal_lib::addr_mod::Pack rewind_tile {.y_src = {.clr = 1}, .z_src = {.clr = 1}};
        constexpr hal_lib::addr_mod::Pack next_face {.y_src = {.clr = 1}, .z_src = {.incr = 1}};
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod0, next_4_rows>();
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod1, rewind_tile>();
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod2, next_face>();
    }
}

/**
 * @brief Build and program the packer MOP template for the selected pack mode.
 *
 * Programs the ckernel MOP (and, for tilize, a replay buffer) with the PACR instruction sequence
 * that packs one tile worth of data, selecting packer interfaces and ADDR_MODs per the layout.
 *
 * @tparam pack_mode: Packing layout, values = <Default/Tilize/Untilize>
 * @tparam zero_output: When true, packer emits zeros instead of dest data.
 * @param face_r_dim: Number of rows per face.
 * @param tile_c_dim: Tile column dimension (datums).
 * @param num_faces: Faces per tile, valid values = <1, 2, 4>
 * @param num_tiles: Number of tiles processed per MOP run.
 * @note Unlike Wormhole, no pack_dst_format, partial_face, or narrow_tile MOP arguments are needed.
 *       Blackhole has one packer: face_r_dim/tile_c_dim select its interfaces and loop counts, while
 *       configure_pack/set_packer_config handle BFP partial-face exponent sizing.
 * @note The Tilize MOP unswizzles rows across two face columns, so it assumes full-width
 *       (tile_c_dim == TILE_C_DIM) tiles.
 * @note @ref _llk_pack_configure_addrmod_ must have programmed the ADDR_MOD slots for the same pack_mode.
 */
template <PackMode pack_mode = PackMode::Default, bool zero_output = false>
inline void _llk_pack_mop_config_(
    const std::uint32_t face_r_dim                  = FACE_R_DIM,
    [[maybe_unused]] const std::uint32_t tile_c_dim = TILE_C_DIM,
    const std::uint32_t num_faces                   = 4,
    [[maybe_unused]] const std::uint32_t num_tiles  = 1)
{
    constexpr auto packer = hal::pack::Packer0.operation();

    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");

    constexpr hal::pack::DatumOverride ZERO_OUTPUT_FLAG = zero_output ? hal::pack::DatumOverride::Zero : hal::pack::DatumOverride::None;

    if constexpr (pack_mode == PackMode::Untilize)
    {
        const hal::pack::ReadInterfaces PACK_INTF_SEL = (tile_c_dim < TILE_C_DIM) ? hal::pack::ReadInterfaces::Row0 : hal::pack::ReadInterfaces::Row0To1;
        const std::uint32_t MOP_INNER_LOOP = face_r_dim;
        const std::uint32_t MOP_OUTER_LOOP = (tile_c_dim < TILE_C_DIM) ? num_faces : (num_faces >> 1);

        hal::pack::Transfer transfer {
            .address_modifier = hal::AddressModifier::AddrMod0,
            .interfaces       = PACK_INTF_SEL,
            .datum_override   = ZERO_OUTPUT_FLAG,
            .dest_access      = hal::pack::DestAccess::Strided,
            .concatenation    = hal::pack::Concatenation::Append, // MEGAROW
        };
        const std::uint32_t rows = packer.transfer(transfer);

        transfer.address_modifier    = hal::AddressModifier::AddrMod1;
        const std::uint32_t last_row = packer.transfer(transfer); // last inner iteration

        transfer.address_modifier     = hal::AddressModifier::AddrMod2;
        transfer.concatenation        = hal::pack::Concatenation::NewRow;
        transfer.boundary             = hal::pack::TileBoundary::Last;
        const std::uint32_t last_face = packer.transfer(transfer); // last outer iteration: close the tile

        const auto config = hal::mop::loop(MOP_OUTER_LOOP, hal::mop::loop(MOP_INNER_LOOP, rows)).patch(hal::mop::last_outer, last_face);
        // The last-inner op is never issued with an outer count of 1 (HAL requires the patch to be skipped then).
        hal::mop::program(MOP_OUTER_LOOP > 1 ? config.patch(hal::mop::last_inner, last_row) : config);
    }
    else if constexpr (pack_mode == PackMode::Tilize)
    {
        LLK_ASSERT(tile_c_dim == TILE_C_DIM, "Tilize pack MOP needs full-width tiles; narrow tiles pack with PackMode::Default");
        const std::uint32_t MOP_INNER_LOOP = 1;
        const std::uint32_t MOP_OUTER_LOOP = (num_faces > 1) ? (num_faces >> 1) : 1;

        if (face_r_dim == 1)
        {
            // Single-row faces (e.g. a 1x32 tile = two 1x16 faces). The tileize unpacker splits the
            // single source row into two consecutive DEST rows (row 0 -> face 0, row 1 -> face 1). With
            // one row per face the two faces are contiguous in L1 ([face 0 | face 1] == one 1x32 row), so
            // a single PACR with two active read interfaces (interface k reads DEST row base + k) packs
            // both faces at once - the row-interleave the replay buffer un-swizzles for face_r_dim >= 2
            // collapses to these two rows. The replay-buffer path cannot express this anyway
            // (replay_buf_len = face_r_dim - 1 = 0 is an invalid replay length, and num_instrs_per_face
            // underflows).
            LLK_ASSERT(num_faces == 2, "Tilize with face_r_dim == 1 supports num_faces == 2 only");
            // Interfaces 0 and 1 read DEST rows 0 and 1 (face 0 and face 1); ADDR_MOD_3, close the tile.
            constexpr std::uint32_t both_faces = packer.transfer(hal::pack::Transfer {
                .address_modifier = hal::AddressModifier::AddrMod3,
                .interfaces       = hal::pack::ReadInterfaces::Row0To1,
                .datum_override   = ZERO_OUTPUT_FLAG,
                .boundary         = hal::pack::TileBoundary::Last,
            });
            hal::mop::program(hal::mop::loop(MOP_OUTER_LOOP, hal::mop::loop(MOP_INNER_LOOP, both_faces)));
            return;
        }

        // Last row of half-tile (face_r_dim rows) is different between halves, so can't be replayed.
        LLK_ASSERT(face_r_dim == 2 || face_r_dim == 4 || face_r_dim == 8 || face_r_dim == 16, "face_r_dim must be 2, 4, 8, or 16 for tilize");
        const std::uint32_t replay_buf_len = face_r_dim - 1;

        // Face 0 rows (mask rows 1010), face 1 rows (mask rows 0101): MEGAROW, ADDR_MOD_0; the last face-0 row uses ADDR_MOD_1.
        constexpr hal::pack::Transfer face0_row {
            .address_modifier = hal::AddressModifier::AddrMod0,
            .interfaces       = hal::pack::ReadInterfaces::Row0And2,
            .datum_override   = ZERO_OUTPUT_FLAG,
            .concatenation    = hal::pack::Concatenation::Append,
        };
        constexpr hal::pack::Transfer face0_last_row {
            .address_modifier = hal::AddressModifier::AddrMod1,
            .interfaces       = hal::pack::ReadInterfaces::Row0And2,
            .datum_override   = ZERO_OUTPUT_FLAG,
            .concatenation    = hal::pack::Concatenation::Append,
        };
        constexpr hal::pack::Transfer face1_row {
            .address_modifier = hal::AddressModifier::AddrMod0,
            .interfaces       = hal::pack::ReadInterfaces::Row1And3,
            .datum_override   = ZERO_OUTPUT_FLAG,
            .concatenation    = hal::pack::Concatenation::Append,
        };

        // This replay buffer finishes 2 faces
        hal::replay::record(
            hal::replay::BufferRange {0, replay_buf_len},
            [face_r_dim]
            {
                // Number of instructions per face (minus 1 for the last special instruction)
                const std::uint32_t num_instrs_per_face = (face_r_dim >> 1) - 1;

                // Face 0 -> mask rows 1010
                // First num_instrs_per_face instructions use ADDR_MOD_0
                for (std::uint32_t i = 0; i < num_instrs_per_face; i++)
                {
                    hal::pack::Packer0.transfer<face0_row>();
                }
                // Last instruction for Face 0 uses ADDR_MOD_1
                hal::pack::Packer0.transfer<face0_last_row>();

                // Face 1 -> mask rows 0101
                // num_instrs_per_face instructions use ADDR_MOD_0
                // The last instruction is handled separately outside the replay buffer
                for (std::uint32_t i = 0; i < num_instrs_per_face; i++)
                {
                    hal::pack::Packer0.transfer<face1_row>();
                }
                // Last PACR instruction of the half-tile must go separately in the MOP. This is to be able to override it, to ensure that for the second half
                // the tile is closed correctly.
            });

        // Last face-1 row of each half-tile: ADDR_MOD_2, don't close the tile ...
        hal::pack::Transfer face1_last_row {
            .address_modifier = hal::AddressModifier::AddrMod2,
            .interfaces       = hal::pack::ReadInterfaces::Row1And3,
            .datum_override   = ZERO_OUTPUT_FLAG,
        };
        const std::uint32_t half_tile_end = packer.transfer(face1_last_row);
        // ... close the tile only when it is actually done, with ADDR_MOD_3, which leaves Z at 0.
        face1_last_row.address_modifier = hal::AddressModifier::AddrMod3;
        face1_last_row.boundary         = hal::pack::TileBoundary::Last;
        const std::uint32_t tile_close = packer.transfer(face1_last_row);

        hal::mop::program(
            hal::mop::loop(
                MOP_OUTER_LOOP, hal::mop::loop(MOP_INNER_LOOP, hal::replay::get_operation(hal::replay::BufferRange {0, replay_buf_len}), half_tile_end))
                .patch(hal::mop::last_outer, tile_close));
    }
    else
    {
        const hal::pack::ReadInterfaces PACK_INTF_SEL =
            face_r_dim == 1 ? hal::pack::ReadInterfaces::Row0 : (face_r_dim == 2 ? hal::pack::ReadInterfaces::Row0To1 : hal::pack::ReadInterfaces::All);

        const std::uint32_t MOP_INNER_LOOP = (face_r_dim < 4) ? 1 : face_r_dim >> 2;
        const std::uint32_t MOP_OUTER_LOOP = num_faces * num_tiles;

        hal::pack::Transfer transfer {
            .address_modifier = hal::AddressModifier::AddrMod0,
            .interfaces       = PACK_INTF_SEL,
            .datum_override   = ZERO_OUTPUT_FLAG,
        };
        const std::uint32_t rows = packer.transfer(transfer);

        transfer.address_modifier     = hal::AddressModifier::AddrMod2;
        const std::uint32_t last_row  = packer.transfer(transfer); // last inner iteration
        transfer.address_modifier     = hal::AddressModifier::AddrMod1;
        transfer.boundary             = hal::pack::TileBoundary::Last;
        const std::uint32_t last_face = packer.transfer(transfer); // last outer iteration: close the tile

        const auto config = hal::mop::loop(MOP_OUTER_LOOP, hal::mop::loop(MOP_INNER_LOOP, rows)).patch(hal::mop::last_outer, last_face);
        // The last-inner op is never issued with an outer count of 1 (HAL requires the patch to be skipped then).
        hal::mop::program(MOP_OUTER_LOOP > 1 ? config.patch(hal::mop::last_inner, last_row) : config);
    }
}

namespace llk_pack_internal_bh
{
/**
 * @brief Shared packer-init body behind the @ref _llk_pack_init_ overloads.
 *
 * Runs the common init sequence with each stage individually skippable: program the ADDR_MOD slots,
 * build the MOP template, set the packer strides, and program the packer X (datum) counter. The
 * skip_* template flags let a caller reuse state already established by a prior init or hw-configure.
 *
 * @tparam pack_mode: Packing layout, values = <Default/Tilize/Untilize>
 * @tparam zero_output: When true, the packer emits zeros instead of dest data.
 * @tparam skip_addrmod_config: When true, leave the ADDR_MOD slots untouched.
 * @tparam skip_packer_strides: When true, do not re-program the packer strides.
 * @tparam mutex_ADC: When true, serialize the SETADCXX issue against mutex::THREAD2_ADC. Needed only
 *         when another thread borrows the pack thread's ADCs.
 * @tparam live: Bit 0 (LLK_PACK_INIT_LIVE), the default program is live (llk_pack_init_live): leave the ADDR_MOD slots, strides and
 *         X counter as hw_configure left them. Bit 1 (LLK_PACK_INIT_LIVE_MOP): its one-tile MOP is live too (a one-tile init writes it only if pack_mop_dirty).
 *         Bit 2 (LLK_PACK_INIT_LIVE_WIDTHS): the CBs differ in width, so write the strides where pack_strides_width differs. 0 is the full init.
 * @param pack_src_format: Source (dest register) data format; only used when programming strides.
 * @param face_r_dim: Number of rows per face.
 * @param tile_c_dim: Tile column dimension (datums).
 * @param num_faces: Faces per tile, valid values = <1, 2, 4>
 * @param num_tiles: Number of tiles processed per MOP run.
 * @note Init owns the packer X (datum) counter (SETADCXX): every init programs its own value, mirroring the Wormhole contract;
 *       with live != 0 it does not: the ADDR_MODs, strides and X counter stay hw_configure's and only the MOP and the state
 *       word are written (bit 1: the MOP only for more than one tile, zero output or if pack_mop_dirty; bit 2: and the strides when the width differs).
 * @note PackMode::Tilize with tile_c_dim < TILE_C_DIM (narrow tiles) falls back to PackMode::Default:
 *       narrow tilize unpack already leaves the faces in row-major order, and the Tilize MOP's row
 *       unswizzling assumes full-width tiles.
 * @note mutex_ADC has to match the value given to @ref _llk_pack_ ; guarding only one of the two
 *       leaves unguarded SETADC issues. Supported for PackMode::Default only.
 */
template <PackMode pack_mode, bool zero_output, bool skip_addrmod_config, bool skip_packer_strides, bool mutex_ADC, std::uint32_t live = 0>
inline void pack_init_apply(
    const std::uint32_t pack_src_format,
    const std::uint32_t face_r_dim,
    const std::uint32_t tile_c_dim,
    const std::uint32_t num_faces,
    const std::uint32_t num_tiles)
{
    static_assert(
        !mutex_ADC || pack_mode == PackMode::Default,
        "mutex_ADC is supported for PackMode::Default only: other modes issue ADC instructions from inside the MOP, "
        "which the mutex cannot cover");
    static_assert(!live || pack_mode == PackMode::Default, "only the default program is kept live");

    if constexpr (pack_mode == PackMode::Tilize)
    {
        // Narrow tiles already leave unpack in row-major face order, so they must not go through
        // the two-column row-unswizzling MOP.
        if (tile_c_dim < TILE_C_DIM)
        {
            pack_init_apply<PackMode::Default, zero_output, skip_addrmod_config, skip_packer_strides, mutex_ADC, live>(
                pack_src_format, face_r_dim, tile_c_dim, num_faces, num_tiles);
            return;
        }
    }

    // A MOP other than hw_configure's one-tile default (a tile count above one, zero output, another pack mode) makes the next live
    // one-tile init write its MOP again (pack_mop_dirty). The compute API's llk_pack_init marks it for its own inits (llk_pack_init_of_output_inl);
    // the mutex_ADC init (llk_pack_init_mutex_ADC, any num_tiles) does not pass through it, so it is marked here. Only under mutex_ADC: the
    // runtime num_tiles check and the store here cost code in every other pack init.
    if constexpr (mutex_ADC)
    {
        if constexpr (zero_output || pack_mode != PackMode::Default)
        {
            pack_mop_dirty = true;
        }
        else if (num_tiles != 1)
        {
            pack_mop_dirty = true;
        }
    }

    // live bit 0 (llk_pack_init_live): the address modes, strides and X counter are hw_configure's; the state store stays.
    // Bit 1 (llk_pack_mop_live): its one-tile MOP too, unless an init wrote another (pack_mop_dirty, set by llk_pack_init).
    // Bit 2: the CBs differ in width, so the strides are written where pack_strides_width differs, unless the caller skips them.
    if constexpr (live != 0)
    {
        if ((live & LLK_PACK_INIT_LIVE_WIDTHS) != 0 && !skip_packer_strides && datum_size_in_bytes(pack_src_format) != pack_strides_width)
        {
            hal_lib::set_packer_strides<pack_mode>(pack_src_format, tile_c_dim);
        }
        else
        {
            llk_pack_state_set_half(0);
        }
        if constexpr ((live & LLK_PACK_INIT_LIVE_MOP) == 0 || zero_output)
        {
            _llk_pack_mop_config_<pack_mode, zero_output>(face_r_dim, tile_c_dim, num_faces, num_tiles);
        }
        else if (num_tiles != 1 || pack_mop_dirty)
        {
            _llk_pack_mop_config_<pack_mode, zero_output>(face_r_dim, tile_c_dim, num_faces, num_tiles);
        }
        return;
    }
    // The flag store first: behind the config writes it waits for them. A default init that leaves the address modes alone (a caller that
    // skips them reuses what is live, which may be another program's) does not make the default program live, so it keeps the flag. The
    // strides are not part of the condition: the fast tilize uninit and the fast untilize close write them themselves and call this init
    // with skip_packer_strides.
    if constexpr (pack_mode == PackMode::Default)
    {
        if constexpr (!skip_addrmod_config)
        {
            LLK_PACK_OTHER_PROGRAM_CLEAR();
        }
    }
    else
    {
        LLK_PACK_OTHER_PROGRAM_SET();
        llk_pack_live_forget();
    }
    if constexpr (!skip_addrmod_config)
    {
        _llk_pack_configure_addrmod_<pack_mode>();
    }
    _llk_pack_mop_config_<pack_mode, zero_output>(face_r_dim, tile_c_dim, num_faces, num_tiles);
    if constexpr (!skip_packer_strides)
    {
        hal_lib::set_packer_strides<pack_mode>(pack_src_format, tile_c_dim);
    }
    // Program the packer X (datum) counter. Per the "inits own SETADCXX" contract, every init sets its
    // own value; on Blackhole x_start/x_end must stay within a single row (0..FACE_C_DIM-1).
    {
        hal_lib::AdcMutexGuard<mutex_ADC> guard;
        hal::counters::adc::set<
            hal::counters::adc::AddrCounter {.channel0 = {.x = 0}, .channel1 = {.x = FACE_C_DIM - 1}}.for_clients<hal::counters::adc::Client::Packers>()>();
    }
}
} // namespace llk_pack_internal_bh

/**
 * @brief Reconfigure the packer source/destination data formats and tile geometry at runtime.
 *
 * Used to switch the packer to a new data format without a full HW re-configure.
 *
 * @tparam is_fp32_dest_acc_en: True if the destination register accumulates in FP32.
 * @tparam skip: Bit mask of the reconfigure writes the caller proves constant (LLK_PACK_RECONFIG_SKIP_*). LLK_PACK_RECONFIG_SKIP_ALL makes
 *         the call a no-op (no drain, no config writes, no state store). Precondition: the formats are uniform kernel wide and no other
 *         writer of those fields runs (see llk_pack_mask_ok in the metal pack API).
 * @tparam inl: True keeps the reconfigure inline at the call site instead of the out-of-line copy.
 * @tparam size: LLK_SIZE_MODE, the smaller reconfigure (size-mode strides).
 * @param pack_src_format: Source (dest register) data format.
 * @param pack_dst_format: Destination (L1) data format.
 * @param tile_size: Size of one output tile in bytes.
 * @param tile_c_dim: Tile column dimension (datums).
 * @param num_faces: Faces per tile, valid values = <1, 2, 4>
 * @param partial_face: True if packing a partial (sub-face-row) face.
 */
template <bool is_fp32_dest_acc_en, std::uint32_t skip = 0, bool inl = false, bool size = false>
inline void _llk_pack_reconfig_data_format_(
    const std::uint32_t pack_src_format,
    const std::uint32_t pack_dst_format,
    const std::uint32_t tile_size,
    const std::uint32_t tile_c_dim = TILE_C_DIM,
    const std::uint32_t num_faces  = 4,
    const bool partial_face        = false)
{
    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");
    if constexpr (skip & LLK_PACK_RECONFIG_SKIP_ALL)
    {
        // Nothing is written, but _llk_pack_block_ is asserted against the output now current.
        LLK_ASSERT_BLOCK(llk_assert_pack_block_faces4 = num_faces == 4);
        LLK_ASSERT_BLOCK(llk_assert_pack_block_no_bfp = !IS_BFP_FORMAT(pack_dst_format));
        LLK_ASSERT(
            is_pack_reads_per_xy_plane(1),
            "_llk_pack_reconfig_data_format_: pack_reads_per_xy_plane counter must be 1 before packer reconfig "
            "(invariant violated; reduce mask should have been cleared via _llk_pack_reduce_mask_clear_).");
        return;
    }

    hal_lib::reconfig_packer_data_format_and_state<is_fp32_dest_acc_en, skip, inl, size>(pack_src_format, pack_dst_format, tile_size, tile_c_dim, num_faces, partial_face);
}

/**
 * @brief One-time hardware configuration of the packer for a given data format and tile geometry.
 *
 * Programs the packer config registers (formats, strides, relu) for the chosen pack mode. Call once
 * before the init/execute sequence, or again when a later op needs a different packer configuration.
 *
 * @note Drains the packer and blocks this RISC until it is idle before any register is rewritten, so it
 *       is safe to call while a pack from the previous op is still in flight.
 *
 * @tparam is_fp32_dest_acc_en: True if the destination register accumulates in FP32.
 * @tparam pack_mode: Packing layout, values = <Default/Tilize/Untilize>
 * @tparam size: LLK_SIZE_MODE, the size-mode strides.
 * @param pack_src_format: Source (dest register) data format.
 * @param pack_dst_format: Destination (L1) data format.
 * @param tile_size: Size of one output tile in bytes.
 * @param face_r_dim: Number of rows per face.
 * @param tile_c_dim: Tile column dimension (datums).
 * @param num_faces: Faces per tile, valid values = <1, 2, 4>
 * @param partial_face: True if packing a partial (sub-face-row) face.
 * @param relu_config: Packed relu mode and threshold configuration (0 disables relu).
 * @note For 8-bit unpack-source datums, do not use PackMode::Tilize: the Blackhole row-unswizzling workaround is skipped (and is unnecessary, as 8-bit formats
 * are unaffected by the issue).
 * @note Establishes the ADDR_MOD_6/7 invariants (dest += 2 / zero advance) this thread's SFPU ops assume.
 *       Any op that reprograms either slot must restore its invariant before returning.
 */
template <bool is_fp32_dest_acc_en, PackMode pack_mode = PackMode::Default, bool size = false>
inline void _llk_pack_hw_configure_(
    const std::uint32_t pack_src_format,
    const std::uint32_t pack_dst_format,
    const std::uint32_t tile_size,
    const std::uint32_t face_r_dim  = FACE_R_DIM,
    const std::uint32_t tile_c_dim  = TILE_C_DIM,
    const std::uint32_t num_faces   = 4,
    const bool partial_face         = false,
    const std::uint32_t relu_config = 0)
{
    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");

    LLK_ASSERT_BLOCK(llk_assert_fp32_dest_acc_en = is_fp32_dest_acc_en);
    LLK_ASSERT_BLOCK(llk_assert_pack_block_faces4 = num_faces == 4);
    LLK_ASSERT_BLOCK(llk_assert_pack_block_no_bfp = !IS_BFP_FORMAT(pack_dst_format));
    hal_lib::configure_pack<is_fp32_dest_acc_en, pack_mode, size>(
        pack_src_format, pack_dst_format, tile_size, face_r_dim, tile_c_dim, num_faces, partial_face, relu_config);

    // SFPU ops also run from this thread.
    hal_lib::addr_mod::set_invariants();
}

/**
 * @brief Initialize the packer (addrmod + MOP + strides) for a pack op given a source format.
 *
 * The single Blackhole pack-init entry point: programs ADDR_MODs, the MOP template, (unless skipped)
 * the packer strides, and the packer X (datum) counter. Per the "inits own SETADCXX" contract, every
 * init sets its own X-counter value (FACE_C_DIM - 1 on Blackhole). When packing tilized 8-bit datums
 * the Blackhole row-unswizzle workaround can be skipped (the issue does not affect 8-bit datums).
 * With live != 0 (see @tparam live) the init does not program the X counter, the ADDR_MODs or (mostly) the strides, nor (bit 1) a one-tile MOP.
 *
 * @tparam pack_mode: Packing layout, values = <Default/Tilize/Untilize>
 * @tparam zero_output: When true, packer emits zeros instead of dest data.
 * @tparam skip_addrmod_config: When true, leave ADDR_MOD slots untouched (assume already programmed).
 * @tparam skip_packer_strides: When true, do not re-program the packer strides (e.g. when a prior
 *         hw-configure / reconfig already established them, or the caller programs them itself).
 * @tparam mutex_ADC: When true, serialize the SETADCXX issue against mutex::THREAD2_ADC. Needed only
 *         when another thread borrows the pack thread's ADCs. Exposed upstream as
 *         llk_pack_init_mutex_ADC / pack_init_mutex_ADC.
 * @tparam live: Bit 0 (LLK_PACK_INIT_LIVE), the default program is live (llk_pack_init_live): leave the ADDR_MOD slots, strides and
 *         X counter as hw_configure left them. Bit 1 (LLK_PACK_INIT_LIVE_MOP): its one-tile MOP is live too (a one-tile init writes it only if pack_mop_dirty).
 *         Bit 2 (LLK_PACK_INIT_LIVE_WIDTHS): the CBs differ in width, so write the strides where pack_strides_width differs. 0 is the full init.
 * @param pack_src_format: Source (dest register) data format. Only consulted when programming strides.
 * @param face_r_dim: Number of rows per face.
 * @param tile_c_dim: Tile column dimension (datums).
 * @param num_faces: Faces per tile, valid values = <1, 2, 4>
 * @param num_tiles: Number of tiles processed per MOP run.
 * @param skip_bh_tilize_workaround: When true (8-bit src datums), skip the Blackhole tilize row-unswizzle workaround.
 * @note Pair with @ref _llk_pack_uninit_ after the matching @ref _llk_pack_ execute calls.
 * @note mutex_ADC has to match the value given to @ref _llk_pack_ ; guarding only one of the two
 *       leaves unguarded SETADC issues. Supported for PackMode::Default only: the other modes embed ADC
 *       instructions in the MOP itself, which execute inside the MOP run where a scope guard cannot reach them.
 */
template <
    PackMode pack_mode       = PackMode::Default,
    bool zero_output         = false,
    bool skip_addrmod_config = false,
    bool skip_packer_strides = false,
    bool mutex_ADC           = false,
    std::uint32_t live       = 0>
inline void _llk_pack_init_(
    const std::uint32_t pack_src_format,
    const std::uint32_t face_r_dim,
    const std::uint32_t tile_c_dim,
    const std::uint32_t num_faces,
    const std::uint32_t num_tiles,
    const bool skip_bh_tilize_workaround)
{
    static_assert(
        !mutex_ADC || pack_mode == PackMode::Default,
        "mutex_ADC is supported for PackMode::Default only: other modes issue ADC instructions from inside the MOP, "
        "which the mutex cannot cover");

    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");
    LLK_ASSERT_BLOCK(llk_assert_pack_block_faces4 = num_faces == 4);
    const DataFormat src_format = static_cast<DataFormat>(pack_src_format);
    if (src_format == DataFormat::Float32)
    {
        LLK_ASSERT(num_tiles <= 4, "Max supported num_tiles for FLOAT32 is 4.");
    }
    else if ((src_format == DataFormat::Float16) || (src_format == DataFormat::Float16_b))
    {
        LLK_ASSERT(num_tiles <= 8, "Max supported num_tiles for FLOAT16 or FLOAT16_B is 8.");
    }

    // 8bit datums in the unpack src format are not affected by the blackhole issue,
    // so we can skip the workaround which involves unswizzling rows in the tile.
    if (skip_bh_tilize_workaround && pack_mode == PackMode::Tilize)
    {
        llk_pack_internal_bh::pack_init_apply<PackMode::Default, zero_output, skip_addrmod_config, skip_packer_strides, mutex_ADC>(
            pack_src_format, face_r_dim, tile_c_dim, num_faces, num_tiles);
    }
    else
    {
        llk_pack_internal_bh::pack_init_apply<pack_mode, zero_output, skip_addrmod_config, skip_packer_strides, mutex_ADC, live>(
            pack_src_format, face_r_dim, tile_c_dim, num_faces, num_tiles);
    }
}

/**
 * @brief Tear down the packer after a pack op (no-op on Blackhole).
 *
 * On Blackhole @ref _llk_pack_init_ sets the PAC X counter to FACE_C_DIM - 1 (a single row; a live init leaves the same value
 * hw_configure wrote), which is also its default value, so there is no per-pack state for this teardown to restore.
 *
 * @note Pairs with @ref _llk_pack_init_.
 */
inline void _llk_pack_uninit_()
{
    // No state to restore: pack_init sets (or, live, keeps) the PAC X counter at FACE_C_DIM - 1, which is the default.
}

/**
 * @brief Return the packer to _llk_pack_init_'s default program for 32x32 tiles: strides (also zeroing the channel-1 Y stride the
 * fast untilize strided path sets), address modes and the X counter.
 *
 * @param pack_src_format: Packer source format of the output.
 * @note The fast untilize uninit and the block pack close both call it; pairs with _llk_pack_fast_untilize_init_.
 */
inline void _llk_pack_restore_default_program_(const std::uint32_t pack_src_format)
{
    // set_packer_strides also zeroes the channel-1 Y stride the fast untilize strided path programs.
    hal_lib::set_packer_strides<PackMode::Default, false, true, true>(pack_src_format, TILE_C_DIM);
    // init owns the X counter and sets it itself; strides are restored just above, so skip them in init.
    _llk_pack_init_<PackMode::Default, false /* zero_output */, false /* skip_addrmod_config */, true /* skip_packer_strides */>(
        pack_src_format, FACE_R_DIM, TILE_C_DIM, TILE_NUM_FACES, 1 /* num_tiles */, false /* skip_bh_tilize_workaround */);
}

// Cold, so out of line: the call sites of the block packs carry a load, a branch and a call.
template <DstSync Dst>
__attribute__((cold)) inline void pack_close_fast_untilize_slow_(const std::uint32_t pack_src_format)
{
    _llk_pack_restore_default_program_(pack_src_format);
    // Restore the DEST offset registers the fast untilize moved; the offset id flips with the math thread, so it stays.
    _llk_init_packer_dest_offset_registers_<Dst>();
}

/**
 * @brief Close a fast untilize left open before a block pack: restore the default pack program and the DEST offset registers.
 *
 * @tparam Dst: Destination sync mode of the kernel.
 * @param pack_src_format: Packer source format of the output about to be packed (not the format the fast untilize was
 *        initialized with, which a reconfigure may have replaced).
 * @note Only compiled in a kernel that includes llk_pack_fast_untilize.h; a closed or never opened fast untilize costs a
 *       load and a branch.
 * @note Pack side only: with Dst = SyncFull the math thread must already be back on SyncFull (the compute API fast untilize
 *       uninit does it), because the fast untilize init moved it to SyncHalf.
 * @note Pairs with _llk_pack_fast_untilize_init_ and runs before _llk_pack_block_ and _llk_pack_block_closed_.
 */
template <DstSync Dst>
inline void _llk_pack_close_fast_untilize_(const std::uint32_t pack_src_format)
{
    if constexpr (pack_fast_untilize_linked<Dst>)
    {
        if (pack_fast_untilize_seen && LLK_PACK_FAST_UNTILIZE_OPEN())
        {
            pack_close_fast_untilize_slow_<Dst>(pack_src_format);
        }
    }
}

/**
 * @brief Pack one tile from the destination register to an L1 address.
 *
 * Selects the source dest tile, programs the L1 destination address, runs the packer MOP, and resets
 * the Z counters afterward.
 *
 * @tparam Dst: Destination sync mode, values = <SyncHalf/SyncFull>
 * @tparam is_fp32_dest_acc_en: True if the destination register accumulates in FP32.
 * @tparam pack_mode: Packing layout, values = <Default/Untilize> (Tilize not supported here)
 * @tparam mutex_ADC: When true, serialize the per-tile SETADC issues against mutex::THREAD2_ADC. Needed
 *         only when another thread borrows the pack thread's ADCs. Exposed upstream as
 *         llk_pack_mutex_ADC / pack_tile_mutex_ADC.
 * @tparam rmw_dest: True writes the L1 destination byte-wise (RMWCIB) ahead of the DEST write address; false programs it from GPRs.
 * @tparam w_invalidate: True marks the W offset state stale (program_packer_destination, LLK_PACK_W_INVALIDATE); false leaves that
 *         to the caller, which must store pack_state itself (llk_pack_block's own packs); both emit the same hardware sequence.
 * @tparam skip_z_reset: With rmw_dest and PackMode::Default, leave out the SETADCZW that resets the Z counters after the run. The caller then
 *         asserts the invariant: Z is 0 on entry and the last PACR of the program that runs (ADDR_MOD_1 of the default MOP, ADDR_MOD_3 of the
 *         tilize MOP) leaves it at 0; a pack MOP whose last PACR does not clear Z, or a custom kernel MOP, breaks the next pack silently.
 *         False (the default) keeps the reset, so the byte-wise form alone does not rely on it.
 * @note The byte-wise form (rmw_dest, PackMode::Default) writes the destination ahead of the DEST write address. It is off by default:
 *       production per tile packs program the destination from GPRs.
 * @param tile_index: Index of the source tile in the destination register.
 * @param address: L1 destination address for the packed tile.
 * @note Call @ref _llk_pack_init_ with matching template/runtime args before this function, and
 *       @ref _llk_pack_uninit_ once all pack calls are complete.
 * @note mutex_ADC has to match the value given to @ref _llk_pack_init_ ; guarding only one of the two
 *       leaves unguarded SETADC issues. Supported for PackMode::Default only, see @ref _llk_pack_init_.
 */
template <
    DstSync Dst,
    bool is_fp32_dest_acc_en,
    PackMode pack_mode = PackMode::Default,
    bool mutex_ADC     = false,
    bool rmw_dest      = false,
    bool w_invalidate  = true,
    bool skip_z_reset  = false>
inline void _llk_pack_(const std::uint32_t tile_index, const std::uint32_t address)
{
    static_assert(
        pack_mode == PackMode::Default || pack_mode == PackMode::Untilize, "Blackhole: _llk_pack_ supports PackMode::Default and PackMode::Untilize only");
    static_assert(
        !mutex_ADC || pack_mode == PackMode::Default,
        "mutex_ADC is supported for PackMode::Default only: other modes issue ADC instructions from inside the MOP, "
        "which the mutex cannot cover");

    if constexpr (rmw_dest)
    {
        program_packer_destination_t<false, w_invalidate>(address);
    }

    set_dst_write_addr<mutex_ADC>(tile_index);

    if constexpr (!rmw_dest)
    {
        hal_lib::program_packer_destination<w_invalidate>(address);
    }

    hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();

    // With skip_z_reset the caller relies on every pack program leaving Z at 0 (the last PACR of the default and tilize MOPs clears it; the
    // others reset it) and on the pack dest init resetting it at kernel start: the byte-wise form then leaves the reset out.
    if constexpr (!(rmw_dest && skip_z_reset && pack_mode == PackMode::Default))
    {
        hal_lib::AdcMutexGuard<mutex_ADC> guard;
        hal::counters::adc::set<hal::counters::adc::AddrCounter {.channel0 = {.z = 0}, .channel1 = {.z = 0}}
                                    .for_clients<hal::counters::adc::Client::Packers>()>(); // reset z counters
    }
}

/**
 * @brief _llk_pack_'s byte-wise default form for a tile whose destination follows prev_address within the same pack call.
 *
 * The address's high byte is written only where it differs from prev_address's, the last value written.
 *
 * @tparam Dst: Destination sync mode, values = <SyncHalf/SyncFull>
 * @tparam w_invalidate: True marks the W offset state stale first (LLK_PACK_W_INVALIDATE).
 * @param tile_index: Index of the source tile in the destination register.
 * @param address: L1 destination address for the packed tile.
 * @param prev_address: L1 destination address written by the previous call of the same pack.
 * @note Needs _llk_pack_ (same program) before it, which writes the address prev_address names.
 */
template <DstSync Dst, bool w_invalidate = true>
inline void _llk_pack_next_(const std::uint32_t tile_index, const std::uint32_t address, const std::uint32_t prev_address)
{
    LLK_ASSERT(is_valid_L1_address(address), "L1 address must be in valid L1 memory region");
    if constexpr (w_invalidate)
    {
        LLK_PACK_W_INVALIDATE();
    }
    TT_RMWCIB0(0xff, address & 0xff, THCON_SEC0_REG1_L1_Dest_addr_ADDR32);
    TT_RMWCIB1(0xff, (address >> 8) & 0xff, THCON_SEC0_REG1_L1_Dest_addr_ADDR32);
    if (((address ^ prev_address) >> 16) != 0)
    {
        TT_INSN(TT_OP_RMWCIB2(0xff, 0, THCON_SEC0_REG1_L1_Dest_addr_ADDR32) + ((address >> 8) & 0xff00));
    }
    set_dst_write_addr(tile_index);
    hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
}

/**
 * @brief Pack num_tiles consecutive 32x32 tiles from DEST to consecutive L1 tiles with one run of the default pack program.
 *
 * @tparam Dst: Destination sync mode, values = <SyncHalf/SyncFull>
 * @tparam is_fp32_dest_acc_en: True if DEST accumulates in FP32.
 * @tparam pack_mode: Packing layout, only PackMode::Default.
 * @tparam rmw_dest: True writes the L1 destination byte-wise (RMWCIB) ahead of the DEST write address, so the config writes
 *         finish during the pack SEMWAIT; false programs it from GPRs.
 * @tparam w_invalidate: True calls program_packer_destination (the name a kernel may wrap), false calls the
 *         unwrapped program_packer_destination_t; both emit the same hardware sequence.
 *         True also marks the W offset state stale (LLK_PACK_W_INVALIDATE); false leaves that to the caller, which must
 *         store pack_state itself (llk_pack_block's own packs).
 * @param start_tile_index: First source tile in DEST.
 * @param address: L1 destination address of the first tile, in the unit of _llk_pack_.
 * @param num_tiles: Tiles to pack, from 1 up to the DEST sync region.
 * @note Needs _llk_pack_init_ with the default 4 face MOP and 32x32 tiles, and a non block float output: the single MOP run
 *       closes only its last tile, so block float exponent sections and padded pages need _llk_pack_block_closed_.
 *       (Asserted in builds with ENABLE_LLK_ASSERT, for the format and face count of the last hw configure, reconfigure and init.)
 * @note Leaves the packer Z counters at 0 (SETADCZW after the run, or the last PACR's ADDR_MOD for rmw_dest).
 */
template <DstSync Dst, bool is_fp32_dest_acc_en, PackMode pack_mode = PackMode::Default, bool rmw_dest = false, bool w_invalidate = true>
inline void _llk_pack_block_(const std::uint32_t start_tile_index, const std::uint32_t address, const std::uint32_t num_tiles)
{
    static_assert(pack_mode == PackMode::Default, "Blackhole: _llk_pack_block_ supports PackMode::Default only");

    LLK_ASSERT(num_tiles >= 1, "num_tiles must be at least 1");
    LLK_ASSERT(
        ((start_tile_index + num_tiles) <= get_dest_max_tiles<Dst, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()),
        "The block exceeds the destination register sync region");
    LLK_ASSERT(llk_assert_pack_block_faces4 && llk_assert_pack_block_no_bfp, "_llk_pack_block_ needs 4 face tiles and a non block float output");

    if constexpr (rmw_dest)
    {
        program_packer_destination_t<false, w_invalidate>(address);
    }

    set_dst_write_addr(start_tile_index);

    if constexpr (!rmw_dest)
    {
        if constexpr (w_invalidate)
        {
            program_packer_destination(address); // the call a kernel may wrap
        }
        else
        {
            program_packer_destination_t<true, false>(address);
        }
    }

    // Template 1 MOP: non-zero bits 19:10 override the programmed outer loop count for this run only.
    const std::uint32_t outer_loop_len = TILE_NUM_FACES * num_tiles;
    ckernel::ckernel_template::run_outer(TT_OP_MOP(1, outer_loop_len >> 6, (outer_loop_len & 0x3F) << 10));

    // The byte-wise destination write leaves the Z counters to the last PACR's ADDR_MOD, which ends every pack at Z 0.
    if constexpr (!rmw_dest)
    {
        hal::counters::adc::set<hal::counters::adc::AddrCounter {.channel0 = {.z = 0}, .channel1 = {.z = 0}}
                                    .for_clients<hal::counters::adc::Client::Packers>()>();
    }
}

// The packer adds the channel-1 W counter times its stride to the output address and wraps at 256 KB.
constexpr std::uint32_t PACK_W_REACH_WORDS = 1 << 14;

/**
 * @brief Pack num_tiles tiles from DEST to L1 tiles tile_stride bytes apart, closing every tile.
 *
 * @tparam Dst: Destination sync mode, values = <SyncHalf/SyncFull>
 * @tparam is_fp32_dest_acc_en: True if DEST accumulates in FP32.
 * @tparam rmw_dest: True writes the L1 destination byte-wise (RMWCIB) ahead of the DEST write address; false programs it from GPRs.
 * @tparam w_invalidate: True calls program_packer_destination (the name a kernel may wrap), false calls the
 *         unwrapped program_packer_destination_t; both emit the same hardware sequence.
 *         True also marks the W offset state stale (LLK_PACK_W_INVALIDATE); false leaves that to the caller, which must
 *         store pack_state itself (llk_pack_block's own packs).
 * @param start_tile_index: First source tile in DEST.
 * @param address: L1 destination address of the first tile, in the unit of _llk_pack_.
 * @param num_tiles: Tiles to pack, from 1 up to the DEST sync region.
 * @param tile_stride: Distance between consecutive output tiles in bytes, a multiple of 16 below 64 KB, written to the
 *        channel-1 W stride (the packer adds W x stride to the L1 address); (num_tiles - 1) x stride must stay below 256 KB.
 * @param num_faces: Faces per tile, 1, 2 or 4.
 * @note Needs _llk_pack_init_ with the default MOP: each tile's run overrides only its outer loop count.
 * @note Closes every tile, so block float exponent sections and padded pages stay intact. The channel-1 W stride register
 *       keeps tile_stride on exit.
 */
template <DstSync Dst, bool is_fp32_dest_acc_en, bool rmw_dest = false, bool w_invalidate = true>
inline void _llk_pack_block_closed_(
    const std::uint32_t start_tile_index,
    const std::uint32_t address,
    const std::uint32_t num_tiles,
    const std::uint32_t tile_stride,
    const std::uint32_t num_faces = TILE_NUM_FACES)
{
    LLK_ASSERT(num_tiles >= 1, "num_tiles must be at least 1");
    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");
    LLK_ASSERT(
        ((start_tile_index + num_tiles) <= get_dest_max_tiles<Dst, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()),
        "The block exceeds the destination register sync region");
    LLK_ASSERT((tile_stride & 0xF) == 0 && tile_stride < 0x10000, "tile_stride must be a multiple of 16 below 64 KB");
    LLK_ASSERT(
        (num_tiles - 1) * (tile_stride >> 4) < PACK_W_REACH_WORDS, "the channel 1 W offset of the block exceeds the packer reach of 256 KB");

    if constexpr (!rmw_dest)
    {
        set_dst_write_addr(start_tile_index);
    }

    if constexpr (!rmw_dest && w_invalidate)
    {
        program_packer_destination(address); // the call a kernel may wrap
    }
    else
    {
        program_packer_destination_t<!rmw_dest, w_invalidate>(address);
    }

    // The output address adds the packer W counter of channel 1 times this stride; no other pack program moves it.
    // An unchanged stride is not rewritten, which saves up to 8 cycles; a changed one first drains the previous pack, which
    // reads it.
    if (tile_stride != pack_ch1_w_stride())
    {
        hal::sync::wait::stall<hal::sync::StallTarget::Config, hal::sync::StallCondition::PackerIdle>();
        cfg_reg_rmw_tensix<PCK0_ADDR_CTRL_ZW_REG_1_Wstride_RMW>(tile_stride);
        pack_ch1_w_stride_set(tile_stride);
    }

    if constexpr (rmw_dest)
    {
        set_dst_write_addr(start_tile_index);
    }

    for (std::uint32_t tile = 0; tile < num_tiles; tile++)
    {
        ckernel::ckernel_template::run_outer(TT_OP_MOP(1, 0, num_faces << 10));
        hal::counters::adc::set<hal::counters::adc::AddrCounter {
            .action = hal::counters::adc::Action::Increment, .channel0 = {.w = 1}, .channel1 = {.w = 1}}
                                    .for_clients<hal::counters::adc::Client::Packers>()>();
    }

    hal::counters::adc::set<hal::counters::adc::AddrCounter {.channel0 = {.z = 0}, .channel1 = {.z = 0, .w = 0}}
                                .for_clients<hal::counters::adc::Client::Packers>()>();
}

/**
 * @brief _llk_pack_block_ with the output out_tile tiles from a W base the caller programmed.
 *
 * @tparam Dst: Destination sync mode, values = <SyncHalf/SyncFull>
 * @tparam is_fp32_dest_acc_en: True if the destination register accumulates in FP32.
 * @param start_tile_index: Index of the first source tile in the destination register.
 * @param out_tile: Tile offset of the block in the output.
 * @param num_tiles: Number of consecutive tiles, one MOP run.
 * @note Needs the W base and stride programmed first by llk_pack_w_take; leaves W back at 0.
 */
template <DstSync Dst, bool is_fp32_dest_acc_en>
inline void _llk_pack_block_w_(const std::uint32_t start_tile_index, const std::uint32_t out_tile, const std::uint32_t num_tiles)
{
    LLK_ASSERT(num_tiles >= 1, "num_tiles must be at least 1");
    LLK_ASSERT(
        ((start_tile_index + num_tiles) <= get_dest_max_tiles<Dst, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()),
        "The block exceeds the destination register sync region");

    set_dst_write_addr(start_tile_index);
    hal::counters::adc::set(hal::counters::adc::AddrCounter {.channel1 = {.w = out_tile}}.for_clients<hal::counters::adc::Client::Packers>());

    // Template 1 MOP: non-zero bits 19:10 override the programmed outer loop count for this run only.
    const std::uint32_t outer_loop_len = TILE_NUM_FACES * num_tiles;
    ckernel::ckernel_template::run_outer(TT_OP_MOP(1, outer_loop_len >> 6, (outer_loop_len & 0x3F) << 10));
    // Back to W 0 so that packs without the W offset write where they program
    hal::counters::adc::set<hal::counters::adc::AddrCounter {.channel0 = {.z = 0}, .channel1 = {.z = 0, .w = 0}}
                                .for_clients<hal::counters::adc::Client::Packers>()>();
}

/**
 * @brief _llk_pack_block_closed_ (one MOP run per tile, any shape) with the output out_tile tiles from the W init base.
 *
 * @tparam Dst: Destination sync mode, values = <SyncHalf/SyncFull>
 * @tparam is_fp32_dest_acc_en: True if the destination register accumulates in FP32.
 * @param start_tile_index: Index of the first source tile in the destination register.
 * @param out_tile: Tile offset of the block in the output.
 * @param num_tiles: Number of tiles, one MOP run each.
 * @param num_faces: Faces per tile, valid values = <1, 2, 4>
 * @note Needs the W base and stride programmed first by llk_pack_w_take; leaves W back at 0.
 */
template <DstSync Dst, bool is_fp32_dest_acc_en>
inline void _llk_pack_block_closed_w_mop_(
    const std::uint32_t start_tile_index, const std::uint32_t out_tile, const std::uint32_t num_tiles, const std::uint32_t num_faces = TILE_NUM_FACES)
{
    LLK_ASSERT(num_tiles >= 1, "num_tiles must be at least 1");
    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");
    LLK_ASSERT(
        ((start_tile_index + num_tiles) <= get_dest_max_tiles<Dst, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()),
        "The block exceeds the destination register sync region");

    set_dst_write_addr(start_tile_index);
    hal::counters::adc::set(hal::counters::adc::AddrCounter {.channel1 = {.w = out_tile}}.for_clients<hal::counters::adc::Client::Packers>());

    for (std::uint32_t tile = 0; tile < num_tiles; tile++)
    {
        ckernel::ckernel_template::run_outer(TT_OP_MOP(1, 0, num_faces << 10));
        hal::counters::adc::set<hal::counters::adc::AddrCounter {
            .action = hal::counters::adc::Action::Increment, .channel0 = {.w = 1}, .channel1 = {.w = 1}}
                                    .for_clients<hal::counters::adc::Client::Packers>()>();
    }

    hal::counters::adc::set<hal::counters::adc::AddrCounter {.channel0 = {.z = 0}, .channel1 = {.z = 0, .w = 0}}
                                .for_clients<hal::counters::adc::Client::Packers>()>();
}

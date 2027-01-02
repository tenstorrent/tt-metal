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
#include "tensor_shape_coverage_pack.h"

using namespace ckernel;
using namespace ckernel::packer;

/**
 * @brief Configure the packer address-modification (ADDR_MOD) slots for the selected pack mode.
 *
 * Programs hal::AddressModifier::AddrMod0/1/2 with the src Y and Z increment/clear patterns the pack MOP relies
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
        // Rewind Y and Z on the final PACR of the tile so _llk_pack_ does not need a trailing SETADCZW.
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
 * @param tensor_shape: Tile geometry; face_r_dim is the rows per face and total_col_dim() the tile width.
 * @param num_tiles: Number of tiles processed per MOP run.
 * @note Unlike Wormhole, no pack_dst_format, partial_face, or narrow_tile MOP arguments are needed.
 *       Blackhole has one packer: face_r_dim/tile_c_dim select its interfaces and loop counts, while
 *       configure_pack/set_packer_config handle BFP partial-face exponent sizing.
 * @note The Tilize MOP unswizzles rows across two face columns, so it assumes full-width
 *       (total_col_dim() == TILE_C_DIM) tiles.
 * @note @ref _llk_pack_configure_addrmod_ must have programmed the ADDR_MOD slots for the same pack_mode.
 */
template <PackMode pack_mode = PackMode::Default, bool zero_output = false>
inline void _llk_pack_mop_config_(const ckernel::TensorShape tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE, [[maybe_unused]] const std::uint32_t num_tiles = 1)
{
    constexpr auto packer = hal::pack::Packer0.operation();

    LLK_VALIDATE_TENSOR_SHAPE_PACK("_llk_pack_mop_config_", tensor_shape);
    const std::uint32_t face_r_dim = tensor_shape.face_r_dim;
    const std::uint32_t num_faces  = tensor_shape.total_num_faces();
    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");

    constexpr hal::pack::DatumOverride ZERO_OUTPUT_FLAG = zero_output ? hal::pack::DatumOverride::Zero : hal::pack::DatumOverride::None;

    if constexpr (pack_mode == PackMode::Untilize)
    {
        const std::uint32_t tile_c_dim                = tensor_shape.total_col_dim();
        const hal::pack::ReadInterfaces PACK_INTF_SEL = (tile_c_dim < TILE_C_DIM) ? hal::pack::ReadInterfaces::Row0 : hal::pack::ReadInterfaces::Row0To1;
        const std::uint32_t MOP_INNER_LOOP            = face_r_dim;
        const std::uint32_t MOP_OUTER_LOOP            = (tile_c_dim < TILE_C_DIM) ? num_faces : (num_faces >> 1);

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
        LLK_ASSERT(tensor_shape.total_col_dim() == TILE_C_DIM, "Tilize pack MOP needs full-width tiles; narrow tiles pack with PackMode::Default");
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
            // Interfaces 0 and 1 read DEST rows 0 and 1 (face 0 and face 1); ADDR_MOD_3 rewinds Y/Z and closes the tile.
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
        // ... close the tile only when it is actually done, rewinding Y and Z via ADDR_MOD_3.
        face1_last_row.address_modifier = hal::AddressModifier::AddrMod3;
        face1_last_row.boundary         = hal::pack::TileBoundary::Last;
        const std::uint32_t tile_close  = packer.transfer(face1_last_row);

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
// Slices of hal::cfg::Thcon[hal::cfg::Reg1].L1_Dest_addr for byte-level RMWCIB programming on Blackhole.
// Blackhole L1 addresses (16B units) fit in 24 bits (1.5 MiB = 0x18000 units).
// Clearing byte 3 (bits 24..31) in pack_init_apply allows per-call programming via 3 single-cycle RMWCIB writes.
inline constexpr hal::cfg::Field L1DestAddrLo24 {hal::cfg::RegisterScope::State, 32, 64, 5, 0, 24, 2, 1536};
inline constexpr hal::cfg::Field L1DestAddrHi8 {hal::cfg::RegisterScope::State, 32, 64, 5, 24, 8, 2, 1536};

static_assert(
    L1DestAddrLo24.addr32(hal::cfg::Sec::S0) == hal::cfg::Thcon[hal::cfg::Reg1].L1_Dest_addr.addr32(hal::cfg::Sec::S0), "L1DestAddrLo24 addr32 mismatch");
static_assert(
    L1DestAddrHi8.addr32(hal::cfg::Sec::S0) == hal::cfg::Thcon[hal::cfg::Reg1].L1_Dest_addr.addr32(hal::cfg::Sec::S0), "L1DestAddrHi8 addr32 mismatch");
static_assert(L1DestAddrLo24.shamt(hal::cfg::Sec::S0) == 0, "L1DestAddrLo24 shamt mismatch");
static_assert(L1DestAddrHi8.shamt(hal::cfg::Sec::S0) == 24, "L1DestAddrHi8 shamt mismatch");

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
 * @param pack_src_format: Source (dest register) data format; only used when programming strides.
 * @param tensor_shape: Tile geometry; total_col_dim() is the tile width for the packer strides.
 * @param num_tiles: Number of tiles processed per MOP run.
 * @note Init owns the packer X (datum) counter (SETADCXX): every init programs its own value, mirroring
 *       the Wormhole contract. On Blackhole the value is always a single row (FACE_C_DIM - 1).
 * @note PackMode::Tilize with total_col_dim() < TILE_C_DIM (narrow tiles) falls back to PackMode::Default:
 *       narrow tilize unpack already leaves the faces in row-major order, and the Tilize MOP's row
 *       unswizzling assumes full-width tiles.
 * @note mutex_ADC has to match the value given to @ref _llk_pack_ ; guarding only one of the two
 *       leaves unguarded SETADC issues. Supported for PackMode::Default only.
 */
template <PackMode pack_mode, bool zero_output, bool skip_addrmod_config, bool skip_packer_strides, bool mutex_ADC>
inline void pack_init_apply(const std::uint32_t pack_src_format, const ckernel::TensorShape tensor_shape, const std::uint32_t num_tiles)
{
    static_assert(
        !mutex_ADC || pack_mode == PackMode::Default,
        "mutex_ADC is supported for PackMode::Default only: other modes issue ADC instructions from inside the MOP, "
        "which the mutex cannot cover");

    if constexpr (pack_mode == PackMode::Tilize)
    {
        // Narrow tiles already leave unpack in row-major face order, so they must not go through
        // the two-column row-unswizzling MOP.
        if (tensor_shape.total_col_dim() < TILE_C_DIM)
        {
            pack_init_apply<PackMode::Default, zero_output, skip_addrmod_config, skip_packer_strides, mutex_ADC>(pack_src_format, tensor_shape, num_tiles);
            return;
        }
    }

    if constexpr (!skip_addrmod_config)
    {
        _llk_pack_configure_addrmod_<pack_mode>();
    }
    _llk_pack_mop_config_<pack_mode, zero_output>(tensor_shape, num_tiles);
    if constexpr (!skip_packer_strides)
    {
        const std::uint32_t tile_c_dim = tensor_shape.total_col_dim();
        hal_lib::set_packer_strides<pack_mode>(pack_src_format, tile_c_dim);
    }

    // Program the packer X (datum) counter. Per the "inits own SETADCXX" contract, every init sets its
    // own value; on Blackhole x_start/x_end must stay within a single row (0..FACE_C_DIM-1).
    {
        hal_lib::AdcMutexGuard<mutex_ADC> guard;
        hal::counters::adc::set<
            hal::counters::adc::AddrCounter {.channel0 = {.x = 0}, .channel1 = {.x = FACE_C_DIM - 1}}.for_clients<hal::counters::adc::Client::Packers>()>();
    }

    // Clear byte 3 (bits 24..31) of THCON_SEC0_REG1_L1_Dest_addr once during init so SyncFull can use 24-bit RMWCIB0..2.
    hal::cfg::write<hal::cfg::Access::TensixCfgUnit, L1DestAddrHi8, hal::cfg::Sec::S0, 0>();
}
} // namespace llk_pack_internal_bh

/**
 * @brief Reconfigure the packer source/destination data formats and tile geometry at runtime.
 *
 * Used to switch the packer to a new data format without a full HW re-configure.
 *
 * @tparam is_fp32_dest_acc_en: True if the destination register accumulates in FP32.
 * @tparam src_formats: Formats pack_src_format can take, see @ref data_format_set.
 * @tparam dst_formats: Formats pack_dst_format can take, see @ref data_format_set.
 * @param pack_src_format: Source (dest register) data format.
 * @param pack_dst_format: Destination (L1) data format.
 * @param tile_size: Size of one output tile in bytes.
 * @param tensor_shape: Tile geometry; total_col_dim() is the tile width and total_num_faces() the face count.
 * @param partial_face: True if packing a partial (sub-face-row) face.
 */
template <bool is_fp32_dest_acc_en, std::uint32_t src_formats = ANY_DATA_FORMAT, std::uint32_t dst_formats = ANY_DATA_FORMAT>
inline void _llk_pack_reconfig_data_format_(
    const std::uint32_t pack_src_format,
    const std::uint32_t pack_dst_format,
    const std::uint32_t tile_size,
    const ckernel::TensorShape tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE,
    const bool partial_face                 = false)
{
    LLK_VALIDATE_TENSOR_SHAPE_PACK("_llk_pack_reconfig_data_format_", tensor_shape);
    const std::uint32_t num_faces = tensor_shape.total_num_faces();
    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");
    LLK_ASSERT(may_contain_format(src_formats, static_cast<DataFormat>(pack_src_format)), "pack_src_format is not in src_formats");
    LLK_ASSERT(may_contain_format(dst_formats, static_cast<DataFormat>(pack_dst_format)), "pack_dst_format is not in dst_formats");

    hal_lib::reconfig_packer_data_format<is_fp32_dest_acc_en, src_formats, dst_formats>(
        pack_src_format, pack_dst_format, tile_size, tensor_shape.total_col_dim(), tensor_shape.total_num_faces(), partial_face);
}

/**
 * @brief Legacy-argument overload of @ref _llk_pack_reconfig_data_format_, kept for the 2_0/ callers.
 * @note Maps the arguments with @ref ckernel::tensor_shape_from_legacy_pack_geometry: num_faces=1 with tile_c_dim=32 becomes a 16-wide 1x1 shape.
 */
template <bool is_fp32_dest_acc_en>
inline void _llk_pack_reconfig_data_format_(
    const std::uint32_t pack_src_format,
    const std::uint32_t pack_dst_format,
    const std::uint32_t tile_size,
    const std::uint32_t tile_c_dim,
    const std::uint32_t num_faces,
    const bool partial_face)
{
    // No coverage probe: face_r_dim is not passed in, so FACE_R_DIM below is a placeholder, not the real shape.
    // Reconfig never reads face_r_dim; the geometry helper still asserts num_faces and tile_c_dim.
    const ckernel::TensorShape tensor_shape = ckernel::tensor_shape_from_legacy_pack_geometry(FACE_R_DIM, tile_c_dim, num_faces);
    hal_lib::reconfig_packer_data_format<is_fp32_dest_acc_en>(
        pack_src_format, pack_dst_format, tile_size, tensor_shape.total_col_dim(), tensor_shape.total_num_faces(), partial_face);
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
 * @param pack_src_format: Source (dest register) data format.
 * @param pack_dst_format: Destination (L1) data format.
 * @param tile_size: Size of one output tile in bytes.
 * @param tensor_shape: Tile geometry; total_col_dim() is the tile width and total_num_faces() the face count.
 * @param partial_face: True if packing a partial (sub-face-row) face.
 * @param relu_config: Packed relu mode and threshold configuration (0 disables relu).
 * @note For 8-bit unpack-source datums, do not use PackMode::Tilize: the Blackhole row-unswizzling workaround is skipped (and is unnecessary, as 8-bit formats
 * are unaffected by the issue).
 * @note Establishes the ADDR_MOD_6/7 invariants (dest += 2 / zero advance) this thread's SFPU ops assume.
 *       Any op that reprograms either slot must restore its invariant before returning.
 */
template <bool is_fp32_dest_acc_en, PackMode pack_mode = PackMode::Default>
inline void _llk_pack_hw_configure_(
    const std::uint32_t pack_src_format,
    const std::uint32_t pack_dst_format,
    const std::uint32_t tile_size,
    const ckernel::TensorShape tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE,
    const bool partial_face                 = false,
    const std::uint32_t relu_config         = 0)
{
    LLK_VALIDATE_TENSOR_SHAPE_PACK("_llk_pack_hw_configure_", tensor_shape);
    const std::uint32_t num_faces = tensor_shape.total_num_faces();
    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");

    LLK_ASSERT_BLOCK(llk_assert_fp32_dest_acc_en = is_fp32_dest_acc_en);
    hal_lib::configure_pack<is_fp32_dest_acc_en, pack_mode>(
        pack_src_format,
        pack_dst_format,
        tile_size,
        tensor_shape.face_r_dim,
        tensor_shape.total_col_dim(),
        tensor_shape.total_num_faces(),
        partial_face,
        relu_config);

    // SFPU ops also run from this thread.
    hal_lib::addr_mod::set_invariants();
}

/**
 * @brief Legacy-argument overload of @ref _llk_pack_hw_configure_, kept for the experimental/ and 2_0/ callers.
 * @note Maps the arguments with @ref ckernel::tensor_shape_from_legacy_pack_geometry: num_faces=1 with tile_c_dim=32 becomes a 16-wide 1x1 shape.
 */
template <bool is_fp32_dest_acc_en, PackMode pack_mode = PackMode::Default>
inline void _llk_pack_hw_configure_(
    const std::uint32_t pack_src_format,
    const std::uint32_t pack_dst_format,
    const std::uint32_t tile_size,
    const std::uint32_t face_r_dim,
    const std::uint32_t tile_c_dim,
    const std::uint32_t num_faces,
    const bool partial_face         = false,
    const std::uint32_t relu_config = 0)
{
    _llk_pack_hw_configure_<is_fp32_dest_acc_en, pack_mode>(
        pack_src_format,
        pack_dst_format,
        tile_size,
        ckernel::tensor_shape_from_legacy_pack_geometry(face_r_dim, tile_c_dim, num_faces),
        partial_face,
        relu_config);
}

/**
 * @brief Initialize the packer (addrmod + MOP + strides) for a pack op given a source format.
 *
 * The single Blackhole pack-init entry point: programs ADDR_MODs, the MOP template, (unless skipped)
 * the packer strides, and the packer X (datum) counter. Per the "inits own SETADCXX" contract, every
 * init sets its own X-counter value (FACE_C_DIM - 1 on Blackhole). When packing tilized 8-bit datums
 * the Blackhole row-unswizzle workaround can be skipped (the issue does not affect 8-bit datums).
 *
 * @tparam pack_mode: Packing layout, values = <Default/Tilize/Untilize>
 * @tparam zero_output: When true, packer emits zeros instead of dest data.
 * @tparam skip_addrmod_config: When true, leave ADDR_MOD slots untouched (assume already programmed).
 * @tparam skip_packer_strides: When true, do not re-program the packer strides (e.g. when a prior
 *         hw-configure / reconfig already established them, or the caller programs them itself).
 * @tparam mutex_ADC: When true, serialize the SETADCXX issue against mutex::THREAD2_ADC. Needed only
 *         when another thread borrows the pack thread's ADCs. Exposed upstream as
 *         llk_pack_init_mutex_ADC / pack_init_mutex_ADC.
 * @param pack_src_format: Source (dest register) data format. Only consulted when programming strides.
 * @param tensor_shape: Tile geometry; total_col_dim() is the tile width and total_num_faces() the face count.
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
    bool mutex_ADC           = false>
inline void _llk_pack_init_(
    const std::uint32_t pack_src_format, const ckernel::TensorShape tensor_shape, const std::uint32_t num_tiles, const bool skip_bh_tilize_workaround)
{
    static_assert(
        !mutex_ADC || pack_mode == PackMode::Default,
        "mutex_ADC is supported for PackMode::Default only: other modes issue ADC instructions from inside the MOP, "
        "which the mutex cannot cover");

    LLK_VALIDATE_TENSOR_SHAPE_PACK("_llk_pack_init_", tensor_shape);
    const std::uint32_t num_faces = tensor_shape.total_num_faces();
    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");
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
            pack_src_format, tensor_shape, num_tiles);
    }
    else
    {
        llk_pack_internal_bh::pack_init_apply<pack_mode, zero_output, skip_addrmod_config, skip_packer_strides, mutex_ADC>(
            pack_src_format, tensor_shape, num_tiles);
    }
}

/**
 * @brief Legacy-argument overload of @ref _llk_pack_init_, kept for the experimental/ and LLK test callers.
 * @note Maps the arguments with @ref ckernel::tensor_shape_from_legacy_pack_geometry: num_faces=1 with tile_c_dim=32 becomes a 16-wide 1x1 shape.
 */
template <
    PackMode pack_mode       = PackMode::Default,
    bool zero_output         = false,
    bool skip_addrmod_config = false,
    bool skip_packer_strides = false,
    bool mutex_ADC           = false>
inline void _llk_pack_init_(
    const std::uint32_t pack_src_format,
    const std::uint32_t face_r_dim,
    const std::uint32_t tile_c_dim,
    const std::uint32_t num_faces,
    const std::uint32_t num_tiles,
    const bool skip_bh_tilize_workaround)
{
    _llk_pack_init_<pack_mode, zero_output, skip_addrmod_config, skip_packer_strides, mutex_ADC>(
        pack_src_format, ckernel::tensor_shape_from_legacy_pack_geometry(face_r_dim, tile_c_dim, num_faces), num_tiles, skip_bh_tilize_workaround);
}

/**
 * @brief Tear down the packer after a pack op (no-op on Blackhole).
 *
 * On Blackhole @ref _llk_pack_init_ always sets the PAC X counter to FACE_C_DIM - 1 (a single row),
 * which is also its default value, so there is no per-pack state for this teardown to restore.
 *
 * @note Pairs with @ref _llk_pack_init_.
 */
inline void _llk_pack_uninit_()
{
    // No state to restore - Blackhole pack_init sets PAC X counter to FACE_C_DIM - 1 which is the default.
}

/**
 * @brief Pack one tile from the destination register to an L1 address.
 *
 * Selects the source dest tile, programs the L1 destination address, and runs the packer MOP
 * (plus a trailing Z-counter reset in SyncHalf).
 *
 * @tparam Dst: Destination sync mode, values = <SyncHalf/SyncFull>
 * @tparam is_fp32_dest_acc_en: Unused; kept for API compatibility. True if the destination register accumulates in FP32.
 * @tparam pack_mode: Packing layout, values = <Default/Untilize> (Tilize not supported here)
 * @tparam mutex_ADC: When true, serialize the per-tile SETADC issues against mutex::THREAD2_ADC. Needed
 *         only when another thread borrows the pack thread's ADCs. Exposed upstream as
 *         llk_pack_mutex_ADC / pack_tile_mutex_ADC.
 * @param tile_index: Index of the source tile in the destination register.
 * @param address: L1 destination address for the packed tile.
 * @note Call @ref _llk_pack_init_ with matching template/runtime args before this function, and
 *       @ref _llk_pack_uninit_ once all pack calls are complete.
 * @note mutex_ADC has to match the value given to @ref _llk_pack_init_ ; guarding only one of the two
 *       leaves unguarded SETADC issues. Supported for PackMode::Default only, see @ref _llk_pack_init_.
 */
template <DstSync Dst, bool /*is_fp32_dest_acc_en*/, PackMode pack_mode = PackMode::Default, bool mutex_ADC = false>
inline void _llk_pack_(const std::uint32_t tile_index, const std::uint32_t address)
{
    static_assert(
        pack_mode == PackMode::Default || pack_mode == PackMode::Untilize, "Blackhole: _llk_pack_ supports PackMode::Default and PackMode::Untilize only");
    static_assert(
        !mutex_ADC || pack_mode == PackMode::Default,
        "mutex_ADC is supported for PackMode::Default only: other modes issue ADC instructions from inside the MOP, "
        "which the mutex cannot cover");

    set_dst_write_addr<mutex_ADC>(tile_index);

    if constexpr (Dst == DstSync::SyncFull)
    {
        // In SyncFull, Pack executes uncontended while Unpack and Math wait on MATH_PACK.
        // Programming L1_Dest_addr via 3 single-cycle RMWCIB writes (after set_dst_write_addr so
        // STALL_CFG cannot slip past SEMWAIT(TDMA | SYNC)) avoids SETDMAREG + STALLWAIT + WRCFG + DMANOP,
        // and all PackModes rewind Y/Z on tile close so no trailing SETADCZW is needed.
        LLK_ASSERT(is_valid_L1_address(address), "L1 address must be in valid L1 memory region");
        LLK_ASSERT((address >> 24) == 0, "L1 address must fit in 24 bits for RMWCIB0..2");
        hal::cfg::write<hal::cfg::Access::TensixCfgUnit, llk_pack_internal_bh::L1DestAddrLo24, hal::cfg::Sec::S0>(address);

        hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
    }
    else
    {
        // In SyncHalf, Pack runs concurrently with Unpack and Math on the opposite Dest half.
        // Keep the single-WRCFG + trailing SETADCZW cadence so Pack does not shift into L1 bank,
        // Dest port, or Matrix Unit (ZEROACC) arbitration stalls against concurrent Unpack/Math.
        hal_lib::program_packer_destination(address);

        hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();

        {
            hal_lib::AdcMutexGuard<mutex_ADC> guard;
            hal::counters::adc::set<hal::counters::adc::AddrCounter {.channel0 = {.z = 0}, .channel1 = {.z = 0}}
                                        .for_clients<hal::counters::adc::Client::Packers>()>(); // reset z counters
        }
    }
}

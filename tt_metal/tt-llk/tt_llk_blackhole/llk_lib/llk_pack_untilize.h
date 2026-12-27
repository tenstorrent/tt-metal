// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_globals.h"
#include "ckernel_ops.h"
#include "ckernel_template.h" // not used here: kept for headers that include llk_pack_untilize.h and use ckernel_template
#include "hal/cfg.h"
#include "hal/counters/adc.h"
#include "hal/mop.h"
#include "hal/nop.h"
#include "hal/pack.h"
#include "hal/replay.h"
#include "hal/scalar.h"
#include "hal/sync.h"
#include "llk_assert.h"
#include "llk_defs.h"
#include "llk_pack_common.h"

using namespace ckernel;
using namespace ckernel::packer;

namespace llk_pack_untilize_internal_bh
{
// Slices of hal::cfg::Thcon[hal::cfg::Reg1].L1_Dest_addr for byte-level RMWCIB programming on Blackhole.
// Blackhole L1 addresses (16B units) fit in 24 bits (1.5 MiB = 0x18000 units).
// Clearing byte 3 (bits 24..31) in _llk_pack_untilize_init_ allows per-block programming via 3 single-cycle RMWCIB writes.
inline constexpr hal::cfg::Field L1DestAddrLo24 {hal::cfg::RegisterScope::State, 32, 64, 5, 0, 24, 2, 1536};
inline constexpr hal::cfg::Field L1DestAddrHi8 {hal::cfg::RegisterScope::State, 32, 64, 5, 24, 8, 2, 1536};

static_assert(
    L1DestAddrLo24.addr32(hal::cfg::Sec::S0) == hal::cfg::Thcon[hal::cfg::Reg1].L1_Dest_addr.addr32(hal::cfg::Sec::S0), "L1DestAddrLo24 addr32 mismatch");
static_assert(
    L1DestAddrHi8.addr32(hal::cfg::Sec::S0) == hal::cfg::Thcon[hal::cfg::Reg1].L1_Dest_addr.addr32(hal::cfg::Sec::S0), "L1DestAddrHi8 addr32 mismatch");
static_assert(L1DestAddrLo24.shamt(hal::cfg::Sec::S0) == 0, "L1DestAddrLo24 shamt mismatch");
static_assert(L1DestAddrHi8.shamt(hal::cfg::Sec::S0) == 24, "L1DestAddrHi8 shamt mismatch");

// Blackhole packer carries the destination Y offset (Ch1.Y * Ch1.Ystride) relative to
// L1_Dest_addr inside a 256 KiB window; beyond that high address bits wrap. Requiring
// rows_per_call * output_addr_offset <= 256 KiB (and output_addr_offset <= 65535 for the
// 16-bit Ch1.Ystride register) keeps every byte of the final row inside the window:
// up to ct=64 (FP32), ct=128 (BF16), ct=256 (FP8) for 4-face 32x32 tiles.
inline constexpr std::uint32_t PACKER_CARRIED_OUTPUT_Y_OFFSET_WINDOW_BYTES = 256 * 1024;

template <std::uint32_t block_ct_dim, std::uint32_t full_ct_dim, bool narrow_row, bool dense, bool unpack_to_dest>
struct Plan
{
    static constexpr std::uint32_t mop_inner_loop = dense ? block_ct_dim / 2 : block_ct_dim;
    // When unpack_to_dest is enabled on multi-tile blocks (block_ct_dim > 1), close each row with
    // TileBoundary::Last via Ch1.Ystride instead of holding a multi-row L1 stream open so UNPACKER0 u2d
    // keeps its Dest/L1 cycles without contention. Single-tile contiguous blocks (1x1) are PACK-bound
    // and benefit from continuous streaming.
    static constexpr bool is_contiguous_block  = (block_ct_dim == full_ct_dim) && !narrow_row && (!unpack_to_dest || block_ct_dim == 1);
    static constexpr bool always_fits_ch1_ydst = !is_contiguous_block && (full_ct_dim <= 64);
    static constexpr bool use_u2d_b3_paced     = unpack_to_dest && !is_contiguous_block && !narrow_row && (block_ct_dim == 3) && (full_ct_dim > block_ct_dim);
    static constexpr bool use_single_mop       = is_contiguous_block || (always_fits_ch1_ydst && !use_u2d_b3_paced && (mop_inner_loop <= 2));
};
} // namespace llk_pack_untilize_internal_bh

/**
 * @brief Configure the ADDR_MOD slots used by the untilize pack MOP.
 *
 * AddrMod0 advances z_src to step tiles in Dest during the inner loop.
 * AddrMod1 advances y_src to the next face-row and clears z_src (and increments y_dst for strided rows).
 * AddrMod2 (for single-MOP blocks) closes the L1 stream and clears y_src, y_dst, and z_src for the next block.
 */
template <bool use_ch1_ydst_strided = false, bool use_single_mop = true>
inline __attribute__((always_inline)) void _llk_pack_untilize_configure_addrmod_()
{
    // In DST_STRIDED_MODE, y_src tracks the row within each Dest face and Z tracks the tile within Dest.
    // Used by inner-loop PACRs for tiles 0..MOP_INNER_LOOP-2: advance tile in Dest via Z, hold y_src and y_dst.
    constexpr hal_lib::addr_mod::Pack next_tile {.z_src = {.incr = 1}};
    hal_lib::addr_mod::set<hal::AddressModifier::AddrMod0, next_tile>();

    if constexpr (use_ch1_ydst_strided)
    {
        // Last tile of every row: advance row in face (y_src += 1), next L1 row via Ch1.Ystride (y_dst += 1), reset z_src to 0.
        constexpr hal_lib::addr_mod::Pack next_row_strided {.y_src = {.incr = 1}, .y_dst = {.incr = 1}, .z_src = {.clr = 1}};
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod1, next_row_strided>();
    }
    else
    {
        // Contiguous or replay: advance row in face (y_src += 1), reset z_src to 0.
        constexpr hal_lib::addr_mod::Pack next_row {.y_src = {.incr = 1}, .z_src = {.clr = 1}};
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod1, next_row>();
    }

    if constexpr (use_single_mop)
    {
        // Final PACR of the block: close L1 stream and reset y_src, y_dst, z_src to 0 for the next block,
        // eliminating per-block SETADCXY prologue instructions.
        constexpr hal_lib::addr_mod::Pack close_block {.y_src = {.clr = 1}, .y_dst = {.clr = 1}, .z_src = {.clr = 1}};
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod2, close_block>();
    }
}

/*
block_ct_dim represents the number of input tiles in a block.
dense is used with num_faces == 2 and even block_ct_dim, where two 16x32 (or smaller) tiles are packed in a single 32x32 tile region in dest.
*/
/**
 * @brief Build and program the packer MOP template for an untilize (tilized -> row-major) pack.
 *
 * Programs a MOP that walks face rows in the outer loop and tiles within the block in the inner loop,
 * using DST_STRIDED_MODE with Z-based tile stepping.
 *
 * @tparam block_ct_dim: Number of input tiles per block.
 * @tparam full_ct_dim: Total number of input tiles across all blocks.
 * @tparam narrow_row: True when faces occupy only the first column of the tile (single packer interface).
 * @tparam dense: True to pack two tiles into one 32x32 dest region using all interfaces; requires num_faces == 2 and even block_ct_dim.
 * @tparam unpack_to_dest: True when unpack unpacks directly into Dest.
 * @param face_r_dim: Number of rows per face.
 * @param num_faces: Faces per tile, valid values = <1, 2, 4>
 */
template <std::uint32_t block_ct_dim, std::uint32_t full_ct_dim = block_ct_dim, bool narrow_row = false, bool dense = false, bool unpack_to_dest = false>
inline __attribute__((always_inline)) void _llk_pack_untilize_mop_config_(
    const std::uint32_t face_r_dim = FACE_R_DIM, const std::uint32_t num_faces = 4, const bool use_ch1_ydst = true, const bool pace_32bit_rows = false)
{
    static_assert(!dense || (block_ct_dim % 2 == 0), "block_ct_dim must be even when dense");
    static_assert(!dense || (!narrow_row), "narrow_row must be false when dense");
    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");
    LLK_ASSERT(!dense || (num_faces == 2), "num_faces must be 2 when dense");

    using Plan                             = llk_pack_untilize_internal_bh::Plan<block_ct_dim, full_ct_dim, narrow_row, dense, unpack_to_dest>;
    constexpr std::uint32_t MOP_INNER_LOOP = Plan::mop_inner_loop;

    // For narrow row, the faces are stored in the first column of the tile, therefore requiring only one packer interface.
    const hal::pack::ReadInterfaces PACK_INTF_SEL = (dense)                          ? hal::pack::ReadInterfaces::All
                                                    : (narrow_row || num_faces == 1) ? hal::pack::ReadInterfaces::Row0
                                                                                     : hal::pack::ReadInterfaces::Row0To1;

    constexpr bool is_contiguous_block = Plan::is_contiguous_block;
    constexpr bool use_single_mop      = Plan::use_single_mop;

    constexpr auto packer = hal::pack::Packer0.operation();

    hal::pack::Transfer transfer {
        .address_modifier = hal::AddressModifier::AddrMod0,
        .interfaces       = PACK_INTF_SEL,
        .dest_access      = hal::pack::DestAccess::Strided,
    };

    if constexpr (use_single_mop)
    {
        // Single-MOP: outer = (num_faces > 2 ? 2 : 1) face-pairs, inner = face_r_dim rows.
        // Contiguous blocks keep ONE continuous 32-row L1 stream across both face pairs (Last only at row 31);
        // strided blocks close each row with Last and step Ch1.Y via AddrMod1.
        // Final PACR uses AddrMod2 to close the stream and reset y_src/y_dst/z_src to 0 for the next block.
        constexpr auto row_boundary = is_contiguous_block ? hal::pack::TileBoundary::NotLast : hal::pack::TileBoundary::Last;

        hal::pack::Transfer row_end_transfer = transfer;
        row_end_transfer.address_modifier    = hal::AddressModifier::AddrMod1;
        row_end_transfer.boundary            = row_boundary;
        const hal::Operation row_end_op      = packer.transfer(row_end_transfer);

        hal::pack::Transfer close_transfer = transfer;
        close_transfer.address_modifier    = hal::AddressModifier::AddrMod2;
        close_transfer.boundary            = hal::pack::TileBoundary::Last;
        const hal::Operation close_op      = packer.transfer(close_transfer);

        constexpr std::uint32_t prefix_slots = (MOP_INNER_LOOP >= 3) ? (MOP_INNER_LOOP - 1) : 0;
        constexpr hal::replay::BufferRange prefix_range {ckernel::packer::replay_buf_offset, prefix_slots};
        constexpr hal::replay::BufferRange seam_range {ckernel::packer::replay_buf_offset + prefix_slots, 2};
        constexpr hal::replay::BufferRange combined_range {ckernel::packer::replay_buf_offset, prefix_slots + 2};

        const std::uint32_t outer = (num_faces > 2) ? 2 : 1;

        // Program MOP_CFG before recording into the replay buffer so hal::sync::wait::mop_expander_idle()
        // does not stall waiting for the replay load to drain. When outer == 1 (num_faces <= 2), the
        // MOP expander never executes last_inner, so patching it unconditionally avoids a runtime branch.
        if constexpr (MOP_INNER_LOOP == 1)
        {
            hal::mop::program(hal::mop::loop(outer, hal::mop::loop(face_r_dim, row_end_op))
                                  .patch(hal::mop::last_outer, close_op)
                                  .patch(hal::mop::last_inner, hal::replay::get_operation<seam_range>()));
            if (num_faces > 2)
            {
                hal::replay::record<seam_range>(
                    [&]
                    {
                        hal::run(row_end_op);
                        namespace adc = hal::counters::adc;
                        if (face_r_dim == FACE_R_DIM)
                        {
                            adc::set<adc::AddrCounter {.channel0 = {.y = 2 * FACE_R_DIM}}.for_clients<adc::Client::Packers>()>();
                        }
                        else
                        {
                            adc::set(adc::AddrCounter {.channel0 = {.y = 2 * face_r_dim}}.for_clients<adc::Client::Packers>());
                        }
                    });
            }
        }
        else if constexpr (MOP_INNER_LOOP == 2)
        {
            const hal::Operation tile0_op = packer.transfer(transfer);
            hal::mop::program(hal::mop::loop(outer, hal::mop::loop(face_r_dim, tile0_op, row_end_op))
                                  .patch(hal::mop::last_outer, close_op)
                                  .patch(hal::mop::last_inner, hal::replay::get_operation<seam_range>()));
            if (num_faces > 2)
            {
                hal::replay::record<seam_range>(
                    [&]
                    {
                        hal::run(row_end_op);
                        namespace adc = hal::counters::adc;
                        if (face_r_dim == FACE_R_DIM)
                        {
                            adc::set<adc::AddrCounter {.channel0 = {.y = 2 * FACE_R_DIM}}.for_clients<adc::Client::Packers>()>();
                        }
                        else
                        {
                            adc::set(adc::AddrCounter {.channel0 = {.y = 2 * face_r_dim}}.for_clients<adc::Client::Packers>());
                        }
                    });
            }
        }
        else
        {
            const hal::Operation tile_op = packer.transfer(transfer);
            hal::mop::program(hal::mop::loop(outer, hal::mop::loop(face_r_dim, hal::replay::get_operation<prefix_range>(), row_end_op))
                                  .patch(hal::mop::last_outer, close_op)
                                  .patch(hal::mop::last_inner, hal::replay::get_operation<seam_range>()));
            if (num_faces > 2)
            {
                hal::replay::record<combined_range>(
                    [&]
                    {
#pragma GCC unroll 8
                        for (std::uint32_t t = 0; t < prefix_slots; ++t)
                        {
                            hal::run(tile_op);
                        }
                        hal::run(row_end_op);
                        namespace adc = hal::counters::adc;
                        if (face_r_dim == FACE_R_DIM)
                        {
                            adc::set<adc::AddrCounter {.channel0 = {.y = 2 * FACE_R_DIM}}.for_clients<adc::Client::Packers>()>();
                        }
                        else
                        {
                            adc::set(adc::AddrCounter {.channel0 = {.y = 2 * face_r_dim}}.for_clients<adc::Client::Packers>());
                        }
                    });
            }
            else
            {
                hal::replay::record<prefix_range>(
                    [&]
                    {
#pragma GCC unroll 8
                        for (std::uint32_t t = 0; t < prefix_slots; ++t)
                        {
                            hal::run(tile_op);
                        }
                    });
            }
        }
    }
    else
    {
        const std::uint32_t MOP_OUTER_LOOP = face_r_dim;
        const std::uint32_t row            = packer.transfer(transfer);
        transfer.address_modifier          = hal::AddressModifier::AddrMod1;
        transfer.boundary                  = hal::pack::TileBoundary::Last;
        const std::uint32_t last_loop_op   = packer.transfer(transfer);

        if constexpr (Plan::always_fits_ch1_ydst && !Plan::use_u2d_b3_paced)
        {
            const auto config = hal::mop::loop(MOP_OUTER_LOOP, hal::mop::loop(MOP_INNER_LOOP, row)).patch(hal::mop::last_outer, last_loop_op);
            hal::mop::program(MOP_OUTER_LOOP > 1 ? config.patch(hal::mop::last_inner, last_loop_op) : config);
        }
        else if (use_ch1_ydst)
        {
            const auto config = hal::mop::loop(MOP_OUTER_LOOP, hal::mop::loop(MOP_INNER_LOOP, row)).patch(hal::mop::last_outer, last_loop_op);
            hal::mop::program(MOP_OUTER_LOOP > 1 ? config.patch(hal::mop::last_inner, last_loop_op) : config);
        }
        else
        {
            constexpr hal::replay::BufferRange l1_advance {ckernel::packer::replay_buf_offset, 2};
            if (Plan::use_u2d_b3_paced && pace_32bit_rows)
            {
                constexpr auto dmanop = hal::nop::scalar_operation();
                const auto config =
                    hal::mop::loop(MOP_OUTER_LOOP, dmanop, hal::mop::loop(MOP_INNER_LOOP, dmanop, row), hal::replay::get_operation<l1_advance>())
                        .patch(hal::mop::last_outer, last_loop_op);
                hal::mop::program(MOP_OUTER_LOOP > 1 ? config.patch(hal::mop::last_inner, last_loop_op) : config);
            }
            else
            {
                const auto config = hal::mop::loop(MOP_OUTER_LOOP, hal::mop::loop(MOP_INNER_LOOP, row), hal::replay::get_operation<l1_advance>())
                                        .patch(hal::mop::last_outer, last_loop_op);
                hal::mop::program(MOP_OUTER_LOOP > 1 ? config.patch(hal::mop::last_inner, last_loop_op) : config);
            }
            hal::replay::record<l1_advance>(
                []
                {
                    hal::cfg::add_scratch<
                        hal::cfg::Thcon[hal::cfg::Reg1].L1_Dest_addr,
                        hal::cfg::Sec::S0,
                        hal::cfg::ScratchSec::Thread,
                        hal::cfg::WrcfgCompletion::Wait>();
                });
        }
    }
}

/**
 * @brief Initialize the packer for an untilize pack op.
 *
 * Configures ADDR_MODs and the untilize MOP, programs the Z stride, and sets up L1 row advance.
 *
 * @tparam block_ct_dim: Number of input tiles per block.
 * @tparam full_ct_dim: Total number of input tiles across all blocks (must be divisible by block_ct_dim).
 * @tparam narrow_row: True when packing narrow rows of 1 to FACE_C_DIM datums (row_num_datums).
 * @tparam row_num_datums: Number of datums per output row; 1 to FACE_C_DIM when narrow_row is set.
 * @tparam dense: True to pack two tiles into one dest region; requires num_faces == 2 and even block_ct_dim.
 * @tparam unpack_to_dest: True when unpack unpacks directly into Dest (closes each row with Last on multi-tile blocks and paces 32-bit block_ct_dim == 3
 * strided rows to avoid UNPACKER0 contention).
 * @param pack_src_format: Source (dest register) data format.
 * @param pack_dst_format: Destination (L1) data format.
 * @param face_r_dim: Number of rows per face.
 * @param num_faces: Faces per tile, valid values = <1, 2, 4>
 * @note On the math thread, @ref _llk_math_eltwise_unary_datacopy_ (A2D) populates the dest register this packer reads.
 * @note Pair with @ref _llk_pack_untilize_uninit_ after the matching @ref _llk_pack_untilize_ execute calls.
 */
template <
    std::uint32_t block_ct_dim,
    std::uint32_t full_ct_dim    = block_ct_dim,
    bool narrow_row              = false,
    std::uint32_t row_num_datums = TILE_C_DIM,
    bool dense                   = false,
    bool unpack_to_dest          = false>
inline void _llk_pack_untilize_init_(
    const std::uint32_t pack_src_format, const std::uint32_t pack_dst_format, const std::uint32_t face_r_dim = FACE_R_DIM, const std::uint32_t num_faces = 4)
{
    static_assert(block_ct_dim <= (dense ? 16 : 8), "block_ct_dim must be <= 8 when not dense, <= 16 when dense");
    static_assert(!dense || (block_ct_dim % 2 == 0), "block_ct_dim must be even when dense");
    static_assert(!dense || (!narrow_row), "narrow_row must be false when dense");
    static_assert(full_ct_dim % block_ct_dim == 0, "full_ct_dim must be divisible by block_ct_dim");
    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");
    LLK_ASSERT(!dense || (num_faces == 2), "num_faces must be 2 when dense");

    if constexpr (narrow_row)
    {
        // Each narrow row is read from one face of the dest register, so it holds at most FACE_C_DIM datums.
        static_assert(row_num_datums >= 1 && row_num_datums <= FACE_C_DIM, "row_num_datums must be 1 to FACE_C_DIM for narrow_row packing");
    }

    using Plan                         = llk_pack_untilize_internal_bh::Plan<block_ct_dim, full_ct_dim, narrow_row, dense, unpack_to_dest>;
    constexpr bool is_contiguous_block = Plan::is_contiguous_block;
    constexpr bool use_single_mop      = Plan::use_single_mop;

    const bool pace_32bit_rows = Plan::use_u2d_b3_paced && (datum_size_in_bytes(pack_dst_format) == 4);

    auto compute_output_addr_offset = [&]() -> std::uint32_t
    {
        if constexpr (narrow_row)
        {
            return SCALE_DATUM_SIZE(pack_dst_format, full_ct_dim * row_num_datums);
        }
        else
        {
            return SCALE_DATUM_SIZE(pack_dst_format, full_ct_dim * ((num_faces == 1) ? 1 : 2) * FACE_C_DIM);
        }
    };

    std::uint32_t wide_output_addr_offset = 0;
    bool use_ch1_ydst                     = false;
    if constexpr (Plan::always_fits_ch1_ydst)
    {
        use_ch1_ydst = !pace_32bit_rows;
    }
    else if constexpr (!is_contiguous_block)
    {
        wide_output_addr_offset           = compute_output_addr_offset();
        const std::uint32_t rows_per_call = (num_faces > 2) ? (2 * face_r_dim) : face_r_dim;
        use_ch1_ydst                      = !pace_32bit_rows && (wide_output_addr_offset <= 0xFFFFu) &&
                       (rows_per_call * wide_output_addr_offset <= llk_pack_untilize_internal_bh::PACKER_CARRIED_OUTPUT_Y_OFFSET_WINDOW_BYTES);
    }

    if constexpr (is_contiguous_block)
    {
        _llk_pack_untilize_configure_addrmod_<false, true>();
    }
    else if constexpr (Plan::always_fits_ch1_ydst && !Plan::use_u2d_b3_paced)
    {
        _llk_pack_untilize_configure_addrmod_<true, use_single_mop>();
    }
    else
    {
        if (use_ch1_ydst)
        {
            _llk_pack_untilize_configure_addrmod_<true, false>();
        }
        else
        {
            _llk_pack_untilize_configure_addrmod_<false, false>();
        }
    }

    _llk_pack_untilize_mop_config_<block_ct_dim, full_ct_dim, narrow_row, dense, unpack_to_dest>(face_r_dim, num_faces, use_ch1_ydst, pace_32bit_rows);

    // Set CH0 Zstride = 64 * y_stride, .z_src = {.incr = 1} steps to the next tile in Dest
    const std::uint32_t x_stride = datum_size_in_bytes(pack_src_format);
    const std::uint32_t y_stride = FACE_C_DIM * x_stride;
    const std::uint32_t z_stride = TILE_NUM_FACES * FACE_R_DIM * y_stride;
    hal::cfg::write<hal::cfg::Access::TensixCfgUnit, hal::cfg::Packer[0].AddrCtrl[hal::cfg::PackerReg::Reg0].Zstride, hal::cfg::Sec::S0>(z_stride);

    if constexpr (!is_contiguous_block)
    {
        const std::uint32_t output_addr_offset = Plan::always_fits_ch1_ydst ? compute_output_addr_offset() : wide_output_addr_offset;
        constexpr auto Ch1                     = hal::cfg::Packer[0].AddrCtrl[hal::cfg::PackerReg::Reg1];
        if constexpr (Plan::always_fits_ch1_ydst && !Plan::use_u2d_b3_paced)
        {
            hal::cfg::write<hal::cfg::Access::TensixCfgUnit, Ch1.Ystride, hal::cfg::Sec::S0>(output_addr_offset);
            hal::nop::thread();
        }
        else if (use_ch1_ydst)
        {
            hal::cfg::write<hal::cfg::Access::TensixCfgUnit, Ch1.Ystride, hal::cfg::Sec::S0>(output_addr_offset);
            hal::nop::thread();
        }
        else
        {
            // Store 16B aligned row offset into a scratch cfg slot so the MOP replay buf can use
            // CFGSHIFTMASK to do `THCON_SEC0_REG1_L1_Dest_addr += SCRATCH` per row.
            constexpr auto row_offset = hal::gpr<p_gpr_pack::OUTPUT_ADDR_OFFSET>();
            hal::scalar::set_low(row_offset, LOWER_HALFWORD(output_addr_offset / 16));
            hal::scalar::set_high(row_offset, UPPER_HALFWORD(output_addr_offset / 16));
            hal::sync::wait::stall<hal::sync::StallTarget::Config, hal::sync::StallCondition::ScalarIdle>();
            hal::cfg::write<
                hal::cfg::Access::TensixCfgUnit,
                hal::cfg::Scratch::val,
                hal::cfg::Sec::S2,
                hal::cfg::GprTransferSize::Bits32,
                hal::cfg::WrcfgCompletion::Deferred>(row_offset);
            hal::nop::thread();
        }
    }

    // Program packer to pack out the correct number of datums per row and initialize counters to 0.
    // For single-MOP configs, AddrMod2 clears y_src/y_dst/z_src on the final PACR of every block,
    // so initializing y_src/y_dst/z_src here eliminates per-block SETADCXY.
    namespace adc                 = hal::counters::adc;
    constexpr std::uint32_t x_end = narrow_row ? row_num_datums - 1 : FACE_C_DIM - 1;
    adc::set<adc::AddrCounter {.channel0 = {.x = 0}, .channel1 = {.x = x_end}}.for_clients<adc::Client::Packers>()>();
    if constexpr (use_single_mop)
    {
        adc::set<adc::AddrCounter {.channel0 = {.y = 0, .z = 0}, .channel1 = {.y = 0}}.for_clients<adc::Client::Packers>()>();
    }

    // Clear byte 3 (bits 24..31) of THCON_SEC0_REG1_L1_Dest_addr once during init so per-block
    // programming in _llk_pack_untilize_ only writes the low 24 bits via 3 single-cycle RMWCIBs.
    hal::cfg::write<hal::cfg::Access::TensixCfgUnit, llk_pack_untilize_internal_bh::L1DestAddrHi8, hal::cfg::Sec::S0, 0>();
}

/**
 * @brief Untilize-pack one block of tiles from the destination register to L1.
 *
 * Programs the 24-bit L1 destination address via RMWCIB0..2 and the packer W offset, then runs the
 * programmed untilize MOP (single-MOP across face pairs or two-MOP for wide/paced strided blocks).
 *
 * @tparam block_ct_dim: Number of input tiles per block.
 * @tparam full_ct_dim: Total number of input tiles across all blocks.
 * @tparam narrow_row: True when packing narrow rows of 1 to FACE_C_DIM datums (row_num_datums).
 * @tparam tile_dst_ct_offset: Compile-time column-tile offset into the destination register.
 * @tparam dense: True to pack two tiles into one dest region; requires num_faces == 2 and even block_ct_dim.
 * @tparam unpack_to_dest: True when unpack unpacks directly into Dest.
 * @param address: L1 destination base address for the block.
 * @param num_faces: Faces per tile, valid values = <1, 2, 4>
 * @param tile_dst_rt_offset: Runtime row-tile offset into the destination register.
 * @param face_r_dim: Number of rows per face.
 * @note Call @ref _llk_pack_untilize_init_ with matching template/runtime args before this function, and
 *       @ref _llk_pack_untilize_uninit_ once all untilize-pack calls are complete.
 */
template <
    std::uint32_t block_ct_dim,
    std::uint32_t full_ct_dim        = block_ct_dim,
    bool narrow_row                  = false,
    std::uint32_t tile_dst_ct_offset = 0,
    bool dense                       = false,
    bool unpack_to_dest              = false>
inline void _llk_pack_untilize_(
    const std::uint32_t address, const std::uint32_t num_faces = 4, const std::uint32_t tile_dst_rt_offset = 0, const std::uint32_t face_r_dim = FACE_R_DIM)
{
    static_assert(block_ct_dim <= (dense ? 16 : 8), "block_ct_dim must be <= 8 when not dense, <= 16 when dense");
    static_assert(!dense || (block_ct_dim % 2 == 0), "block_ct_dim must be even when dense");
    static_assert(!dense || (!narrow_row), "narrow_row must be false when dense");
    static_assert(full_ct_dim % block_ct_dim == 0, "full_ct_dim must be divisible by block_ct_dim");
    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");
    LLK_ASSERT(!dense || (num_faces == 2), "num_faces must be 2 when dense");

    /*
    full_ct_dim represents the number of input tiles.
    For input widths greater than 8 tiles, input is split into blocks of equal sizes,
    each block the size of block_ct_dim. This function is called for each block.
    */
    LLK_ASSERT(is_valid_L1_address(address), "L1 address must be in valid L1 memory region");
    LLK_ASSERT((address >> 24) == 0, "L1 address must fit in 24 bits for RMWCIB0..2");
    hal::cfg::write<hal::cfg::Access::TensixCfgUnit, llk_pack_untilize_internal_bh::L1DestAddrLo24, hal::cfg::Sec::S0>(address);

    namespace adc = hal::counters::adc;
    if (tile_dst_rt_offset == 0)
    {
        adc::set<adc::AddrCounter {.channel0 = {.w = tile_dst_ct_offset}}.for_clients<adc::Client::Packers>()>();
    }
    else
    {
        set_dst_write_addr(tile_dst_ct_offset + tile_dst_rt_offset);
    }

    using Plan = llk_pack_untilize_internal_bh::Plan<block_ct_dim, full_ct_dim, narrow_row, dense, unpack_to_dest>;

    if constexpr (Plan::use_single_mop)
    {
        hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
    }
    else
    {
        adc::set<adc::AddrCounter {.channel0 = {.x = 0, .y = 0}, .channel1 = {.y = 0}}.for_clients<adc::Client::Packers>()>();

        hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();

        if (num_faces > 2)
        {
            if (face_r_dim == FACE_R_DIM)
            {
                adc::set<adc::AddrCounter {.channel0 = {.y = 2 * FACE_R_DIM}}.for_clients<adc::Client::Packers>()>();
            }
            else
            {
                adc::set(adc::AddrCounter {.channel0 = {.y = 2 * face_r_dim}}.for_clients<adc::Client::Packers>());
            }
            hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
        }
    }
}

/**
 * @brief Restore the packer Z and Y strides after an untilize pack op.
 *
 * Stalls on the pack pipe, reprograms the Z stride to its default (single face) value, and clears
 * channel-1 output strides and packer ADC counters.
 *
 * @tparam unpack_to_dest: Retained for source compatibility.
 * @param pack_src_format: Source (dest register) data format used to size the default Z stride.
 * @note Pairs with @ref _llk_pack_untilize_init_.
 */
template <bool unpack_to_dest = false>
inline void _llk_pack_untilize_uninit_(const std::uint32_t pack_src_format)
{
    hal::sync::wait::stall<hal::sync::StallTarget::Config, hal::sync::StallCondition::PackerIdle>();
    const std::uint32_t z_stride = SCALE_DATUM_SIZE(pack_src_format, FACE_R_DIM * FACE_C_DIM);
    hal::cfg::write<hal::cfg::Access::TensixCfgUnit, hal::cfg::Packer[0].AddrCtrl[hal::cfg::PackerReg::Reg0].Zstride, hal::cfg::Sec::S0>(z_stride);
    namespace adc = hal::counters::adc;
    adc::set<adc::AddrCounter {.channel0 = {.y = 0, .z = 0}, .channel1 = {.y = 0, .z = 0}}.for_clients<adc::Client::Packers>()>();
    constexpr auto Ch1 = hal::cfg::Packer[0].AddrCtrl[hal::cfg::PackerReg::Reg1];
    hal::cfg::write<hal::cfg::Access::TensixCfgUnit, Ch1.Ystride, hal::cfg::Sec::S0>(0);
    hal::nop::thread();
}

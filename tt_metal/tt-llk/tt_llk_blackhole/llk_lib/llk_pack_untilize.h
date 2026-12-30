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
#include "tensor_shape_coverage_pack.h"

using namespace ckernel;
using namespace ckernel::packer;

// Widest row the channel-1 Y stride can address. That path leaves the L1 base alone and lets the packer carry
// ADC.Y * Ch1.Ystride, which only holds inside PACKER_CARRIED_OUTPUT_Y_OFFSET_WINDOW_16B. The worst case is the
// last row of a block, 31 rows past the base: 31 * 64 tiles * 32 datums * 4 B = 253,952 B, the widest row that
// stays in the 256 KiB window at every output format. A wider row takes the replay path, which reprograms the
// L1 base once per row instead.
constexpr std::uint32_t PACK_UNTILIZE_MAX_CH1_YSTRIDE_CT_DIM = 64;
static_assert(
    PACK_UNTILIZE_MAX_CH1_YSTRIDE_CT_DIM * 31 * TILE_C_DIM * 4 / 16 < PACKER_CARRIED_OUTPUT_Y_OFFSET_WINDOW_16B,
    "the widest row the channel-1 Y stride carries must stay inside the packer's carried-offset window");

namespace llk_pack_untilize_internal
{
// L1 path of the Z-step untilize, chosen at compile time from the block shape.
template <std::uint32_t block_ct_dim, std::uint32_t full_ct_dim, bool narrow_row, bool dense, bool unpack_to_dest>
struct Plan
{
    static constexpr std::uint32_t mop_inner_loop = dense ? block_ct_dim / 2 : block_ct_dim;
    // With unpack to Dest, a multi-tile block closes every row with Last instead of holding one L1 stream open
    // across its rows: the long stream measured slower there, where the unpacker also writes Dest.
    static constexpr bool is_contiguous_block  = (block_ct_dim == full_ct_dim) && !narrow_row && (!unpack_to_dest || block_ct_dim == 1);
    static constexpr bool use_ch1_ydst_strided = !is_contiguous_block && !narrow_row && (full_ct_dim <= PACK_UNTILIZE_MAX_CH1_YSTRIDE_CT_DIM);
    // Unpack to Dest with 3-tile blocks of a wider row: with a 32-bit output the rows go through the replay path with
    // one DMANOP before each PACR. The channel-1 rows measured slower on those configs.
    static constexpr bool use_u2d_paced_rows = unpack_to_dest && !is_contiguous_block && !narrow_row && (block_ct_dim == 3) && (full_ct_dim > block_ct_dim);
    // A contiguous block runs one MOP over both face pairs, in one 32-row L1 stream. A strided block keeps one
    // MOP run per face pair: one run for the whole block measured no faster there, and its replayed seam cost init.
    static constexpr bool use_single_mop = is_contiguous_block;

    // Runtime part of the plan: true when the rows go through the DMANOP-paced replay path.
    static bool pace_rows(const std::uint32_t pack_dst_format)
    {
        return use_u2d_paced_rows && (datum_size_in_bytes(pack_dst_format) == 4);
    }
};
} // namespace llk_pack_untilize_internal

/**
 * @brief Configure the ADDR_MOD slots used by the untilize pack MOP.
 *
 * AddrMod0 advances z_src to step tiles in Dest during the inner loop.
 * AddrMod1 advances y_src to the next face-row and clears z_src (and increments y_dst for channel-1 rows).
 * AddrMod2 (single-MOP blocks) closes the L1 stream and clears y_src, y_dst and z_src.
 */
template <bool use_single_mop = true, bool use_ch1_ydst = false>
inline void _llk_pack_untilize_configure_addrmod_()
{
    // In DST_STRIDED_MODE, y_src tracks the row within each Dest face and Z tracks the tile within Dest.
    // Used by inner-loop PACRs for tiles 0..MOP_INNER_LOOP-2: advance tile in Dest via Z, hold y_src and y_dst.
    constexpr hal_lib::addr_mod::Pack next_tile {.z_src = {.incr = 1}};
    hal_lib::addr_mod::set<hal::AddressModifier::AddrMod0, next_tile>();

    if constexpr (use_ch1_ydst)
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
        // Last PACR of the block: close the L1 stream and clear y_src, y_dst and z_src, so the block leaves
        // the Y and Z counters at zero for the packer ops that follow.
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
 * @tparam unpack_to_dest: True when the unpacker writes Dest directly. Multi-tile blocks then close every row with
 *                         Last, and 3-tile blocks of a wider row with a 32-bit output take the DMANOP-paced replay.
 * @param tensor_shape: Tile geometry; face_r_dim is the rows per face and total_num_faces() the faces per tile.
 * @param pace_rows: Plan::pace_rows(pack_dst_format): rows go through the DMANOP-paced replay path.
 */
template <std::uint32_t block_ct_dim, std::uint32_t full_ct_dim = block_ct_dim, bool narrow_row = false, bool dense = false, bool unpack_to_dest = false>
inline void _llk_pack_untilize_mop_config_(const ckernel::TensorShape tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE, const bool pace_rows = false)
{
    LLK_VALIDATE_TENSOR_SHAPE_PACK("_llk_pack_untilize_mop_config_", tensor_shape);
    const std::uint32_t face_r_dim = tensor_shape.face_r_dim;
    const std::uint32_t num_faces  = tensor_shape.total_num_faces();
    static_assert(!dense || (block_ct_dim % 2 == 0), "block_ct_dim must be even when dense");
    static_assert(!dense || (!narrow_row), "narrow_row must be false when dense");
    LLK_ASSERT(num_faces == 1 || num_faces == 2 || num_faces == 4, "num_faces must be 1, 2, or 4");
    LLK_ASSERT(!dense || (num_faces == 2), "num_faces must be 2 when dense");

    constexpr std::uint32_t MOP_INNER_LOOP = dense ? block_ct_dim / 2 : block_ct_dim;
    const std::uint32_t MOP_OUTER_LOOP     = face_r_dim;

    // For narrow row, the faces are stored in the first column of the tile, therefore requiring only one packer interface.
    const hal::pack::ReadInterfaces PACK_INTF_SEL = (dense)                          ? hal::pack::ReadInterfaces::All
                                                    : (narrow_row || num_faces == 1) ? hal::pack::ReadInterfaces::Row0
                                                                                     : hal::pack::ReadInterfaces::Row0To1;

    using Plan                          = llk_pack_untilize_internal::Plan<block_ct_dim, full_ct_dim, narrow_row, dense, unpack_to_dest>;
    constexpr bool use_ch1_ydst_strided = Plan::use_ch1_ydst_strided;

    constexpr auto packer = hal::pack::Packer0.operation();

    hal::pack::Transfer transfer {
        .address_modifier = hal::AddressModifier::AddrMod0,
        .interfaces       = PACK_INTF_SEL,
        .dest_access      = hal::pack::DestAccess::Strided,
    };

    if constexpr (Plan::use_single_mop)
    {
        // Outer loop: one pass per face pair. Inner loop: face_r_dim rows, each the block's tiles in a row.
        // The block keeps one L1 stream open across all its rows (Last only on the final PACR). Between face
        // pairs the replayed seam ends the row and moves the dest row to the second face pair. The final
        // PACR (AddrMod2) closes the stream and clears the Y and Z counters.
        hal::pack::Transfer row_end_transfer = transfer;
        row_end_transfer.address_modifier    = hal::AddressModifier::AddrMod1;
        row_end_transfer.boundary            = hal::pack::TileBoundary::NotLast;
        const hal::Operation row_end_op      = packer.transfer(row_end_transfer);

        hal::pack::Transfer close_transfer = transfer;
        close_transfer.address_modifier    = hal::AddressModifier::AddrMod2;
        close_transfer.boundary            = hal::pack::TileBoundary::Last;
        const hal::Operation close_op      = packer.transfer(close_transfer);

        const hal::Operation row_op = packer.transfer(transfer);

        // The leading tiles of a row (all but the last) run from the replay buffer when there are three or more;
        // the seam (row end + dest Y step) follows them in the same buffer.
        constexpr std::uint32_t prefix_slots = (MOP_INNER_LOOP >= 3) ? (MOP_INNER_LOOP - 1) : 0;
        constexpr hal::replay::BufferRange prefix_range {ckernel::packer::replay_buf_offset, prefix_slots};
        constexpr hal::replay::BufferRange seam_range {ckernel::packer::replay_buf_offset + prefix_slots, 2};
        constexpr hal::replay::BufferRange prefix_and_seam_range {ckernel::packer::replay_buf_offset, prefix_slots + 2};

        const auto record_seam = [&]
        {
            hal::run(row_end_op);
            namespace adc = hal::counters::adc;
            adc::set<adc::AddrCounter {.channel0 = {.y = 2 * FACE_R_DIM}}.for_clients<adc::Client::Packers>()>();
        };

        // MOP_CFG is programmed before the replay recording, so hal::sync::wait::mop_expander_idle() does not wait
        // for the recording to drain. With one face pair the outer loop runs once and never reaches last_inner.
        const std::uint32_t outer = (num_faces > 2) ? 2 : 1;
        if constexpr (MOP_INNER_LOOP == 1)
        {
            hal::mop::program(hal::mop::loop(outer, hal::mop::loop(face_r_dim, row_end_op))
                                  .patch(hal::mop::last_outer, close_op)
                                  .patch(hal::mop::last_inner, hal::replay::get_operation<seam_range>()));
        }
        else if constexpr (MOP_INNER_LOOP == 2)
        {
            hal::mop::program(hal::mop::loop(outer, hal::mop::loop(face_r_dim, row_op, row_end_op))
                                  .patch(hal::mop::last_outer, close_op)
                                  .patch(hal::mop::last_inner, hal::replay::get_operation<seam_range>()));
        }
        else
        {
            hal::mop::program(hal::mop::loop(outer, hal::mop::loop(face_r_dim, hal::replay::get_operation<prefix_range>(), row_end_op))
                                  .patch(hal::mop::last_outer, close_op)
                                  .patch(hal::mop::last_inner, hal::replay::get_operation<seam_range>()));
        }

        if constexpr (prefix_slots > 0)
        {
            if (num_faces > 2)
            {
                hal::replay::record<prefix_and_seam_range>(
                    [&]
                    {
#pragma GCC unroll 8
                        for (std::uint32_t t = 0; t < prefix_slots; ++t)
                        {
                            hal::run(row_op);
                        }
                        record_seam();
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
                            hal::run(row_op);
                        }
                    });
            }
        }
        else if (num_faces > 2)
        {
            hal::replay::record<seam_range>(record_seam);
        }
    }
    else
    {
        const std::uint32_t row = packer.transfer(transfer);

        if (use_ch1_ydst_strided && !pace_rows)
        {
            transfer.address_modifier       = hal::AddressModifier::AddrMod1;
            transfer.boundary               = hal::pack::TileBoundary::Last;
            const std::uint32_t last_row_op = packer.transfer(transfer);

            const auto config = hal::mop::loop(MOP_OUTER_LOOP, hal::mop::loop(MOP_INNER_LOOP, row)).patch(hal::mop::last_outer, last_row_op);
            hal::mop::program(MOP_OUTER_LOOP > 1 ? config.patch(hal::mop::last_inner, last_row_op) : config);
        }
        else
        {
            constexpr hal::replay::BufferRange l1_advance {ckernel::packer::replay_buf_offset, 2};
            hal::replay::record<l1_advance>(
                []
                {
                    hal::cfg::add_scratch<
                        hal::cfg::Thcon[hal::cfg::Reg1].L1_Dest_addr,
                        hal::cfg::Sec::S0,
                        hal::cfg::ScratchSec::Thread,
                        hal::cfg::WrcfgCompletion::Wait>();
                });

            transfer.address_modifier        = hal::AddressModifier::AddrMod1;
            transfer.boundary                = hal::pack::TileBoundary::Last;
            const std::uint32_t last_loop_op = packer.transfer(transfer);

            if (pace_rows)
            {
                // One DMANOP before every PACR spaces the packer's L1 writes on the paced unpack-to-Dest configs.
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
 * @tparam unpack_to_dest: True when the unpacker writes Dest directly. Multi-tile blocks then close every row with
 *                         Last, and 3-tile blocks of a wider row with a 32-bit output take the DMANOP-paced replay.
 * @param pack_src_format: Source (dest register) data format.
 * @param pack_dst_format: Destination (L1) data format.
 * @param tensor_shape: Tile geometry; face_r_dim is the rows per face and total_num_faces() the faces per tile,
 *        valid values = <1, 2, 4>. 4 faces require face_r_dim == FACE_R_DIM:
 *        the second face pair is reached with a fixed 2 * FACE_R_DIM step in the dest Y counter.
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
    const std::uint32_t pack_src_format, const std::uint32_t pack_dst_format, const ckernel::TensorShape tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE)
{
    LLK_VALIDATE_TENSOR_SHAPE_PACK("_llk_pack_untilize_init_", tensor_shape);
    const std::uint32_t face_r_dim = tensor_shape.face_r_dim;
    const std::uint32_t num_faces  = tensor_shape.total_num_faces();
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

    LLK_ASSERT(num_faces <= 2 || face_r_dim == FACE_R_DIM, "4-face pack_untilize requires face_r_dim == FACE_R_DIM");

    using Plan                         = llk_pack_untilize_internal::Plan<block_ct_dim, full_ct_dim, narrow_row, dense, unpack_to_dest>;
    constexpr bool is_contiguous_block = Plan::is_contiguous_block;
    const bool pace_rows               = Plan::pace_rows(pack_dst_format);
    const bool use_ch1_ydst            = Plan::use_ch1_ydst_strided && !pace_rows;

    if (use_ch1_ydst)
    {
        _llk_pack_untilize_configure_addrmod_<Plan::use_single_mop, true>();
    }
    else
    {
        _llk_pack_untilize_configure_addrmod_<Plan::use_single_mop, false>();
    }

    _llk_pack_untilize_mop_config_<block_ct_dim, full_ct_dim, narrow_row, dense, unpack_to_dest>(tensor_shape, pace_rows);

    // Set CH0 Zstride = 64 * y_stride, .z_src = {.incr = 1} steps to the next tile in Dest
    const std::uint32_t x_stride = ckernel::packer::packer_src_datum_size_in_bytes(pack_src_format);
    const std::uint32_t y_stride = FACE_C_DIM * x_stride;
    const std::uint32_t z_stride = TILE_NUM_FACES * FACE_R_DIM * y_stride;
    hal::cfg::write<hal::cfg::Access::TensixCfgUnit, hal::cfg::Packer[0].AddrCtrl[hal::cfg::PackerReg::Reg0].Zstride, hal::cfg::Sec::S0>(z_stride);

    std::uint32_t output_addr_offset;
    if constexpr (narrow_row)
    {
        output_addr_offset = SCALE_DATUM_SIZE(pack_dst_format, full_ct_dim * row_num_datums);
    }
    else
    {
        output_addr_offset = SCALE_DATUM_SIZE(pack_dst_format, full_ct_dim * ((num_faces == 1) ? 1 : 2) * FACE_C_DIM);
    }

    constexpr auto Ch1 = hal::cfg::Packer[0].AddrCtrl[hal::cfg::PackerReg::Reg1];
    if constexpr (is_contiguous_block)
    {
        // One L1 stream covers every row of the block: no channel-1 Y stride, no L1 base update.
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

    // Program packer to pack out the correct number of datums per row
    namespace adc                 = hal::counters::adc;
    constexpr std::uint32_t x_end = narrow_row ? row_num_datums - 1 : FACE_C_DIM - 1;
    adc::set<adc::AddrCounter {.channel0 = {.x = 0}, .channel1 = {.x = x_end}}.for_clients<adc::Client::Packers>()>();
}

/**
 * @brief Untilize-pack one block of tiles from the destination register to L1.
 *
 * Programs the L1 destination address and the packer counters, then runs the MOP once per face group,
 * advancing the Y counter between face groups and restoring counters afterward.
 *
 * @tparam block_ct_dim: Number of input tiles per block.
 * @tparam full_ct_dim: Total number of input tiles across all blocks.
 * @tparam narrow_row: True when packing narrow rows of 1 to FACE_C_DIM datums (row_num_datums).
 * @tparam tile_dst_ct_offset: Compile-time column-tile offset into the destination register.
 * @tparam dense: True to pack two tiles into one dest region; requires num_faces == 2 and even block_ct_dim.
 * @tparam unpack_to_dest: True when the unpacker writes Dest directly. Multi-tile blocks then close every row with
 *                         Last, and 3-tile blocks of a wider row with a 32-bit output take the DMANOP-paced replay.
 * @param address: L1 destination base address for the block.
 * @param tensor_shape: Tile geometry; total_num_faces() is the faces per tile, valid values = <1, 2, 4>
 * @param tile_dst_rt_offset: Runtime row-tile offset into the destination register.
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
    const std::uint32_t address, const ckernel::TensorShape tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE, const std::uint32_t tile_dst_rt_offset = 0)
{
    LLK_VALIDATE_TENSOR_SHAPE_PACK("_llk_pack_untilize_", tensor_shape);
    const std::uint32_t num_faces = tensor_shape.total_num_faces();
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
    hal_lib::program_packer_destination(address);

    using Plan = llk_pack_untilize_internal::Plan<block_ct_dim, full_ct_dim, narrow_row, dense, unpack_to_dest>;

    // Every counter the MOP reads is set here, so the call does not depend on what the pack thread ran
    // before it: X/Y and Z of channel 0 (dest row and tile), Y and Z of channel 1 (L1 row), then W (the
    // block's first tile in dest). W is an immediate when the runtime offset is zero.
    namespace adc = hal::counters::adc;
    adc::set<adc::AddrCounter {.channel0 = {.x = 0, .y = 0, .z = 0}, .channel1 = {.y = 0, .z = 0}}.for_clients<adc::Client::Packers>()>();
    if (tile_dst_rt_offset == 0)
    {
        adc::set<adc::AddrCounter {.channel0 = {.w = tile_dst_ct_offset}}.for_clients<adc::Client::Packers>()>();
    }
    else
    {
        set_dst_write_addr(tile_dst_ct_offset + tile_dst_rt_offset);
    }

    if constexpr (Plan::use_single_mop)
    {
        // The final PACR's AddrMod2 leaves channel-0 Y/Z and channel-1 Y at zero; channel-1 Z is never stepped.
        hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
    }
    else
    {
        hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();

        if (num_faces > 2)
        {
            adc::set<adc::AddrCounter {.channel0 = {.y = 2 * FACE_R_DIM}}.for_clients<adc::Client::Packers>()>();
            hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
        }

        // _llk_pack_ and the other packer ops set only W on entry, so the Y and Z counters go back to zero here.
        adc::set<adc::AddrCounter {.channel0 = {.y = 0, .z = 0}, .channel1 = {.y = 0, .z = 0}}.for_clients<adc::Client::Packers>()>();
    }
}

/**
 * @brief Restore the packer Z and Y strides after an untilize pack op.
 *
 * Stalls on the pack pipe, reprograms the Z stride to its default (single face) value, and clears
 * channel-1 Y stride.
 *
 * @param pack_src_format: Source (dest register) data format used to size the default Z stride.
 * @note Pairs with @ref _llk_pack_untilize_init_.
 */
inline void _llk_pack_untilize_uninit_(const std::uint32_t pack_src_format)
{
    hal::sync::wait::stall<hal::sync::StallTarget::Config, hal::sync::StallCondition::PackerIdle>();
    const std::uint32_t z_stride = FACE_R_DIM * FACE_C_DIM * ckernel::packer::packer_src_datum_size_in_bytes(pack_src_format);
    hal::cfg::write<hal::cfg::Access::TensixCfgUnit, hal::cfg::Packer[0].AddrCtrl[hal::cfg::PackerReg::Reg0].Zstride, hal::cfg::Sec::S0>(z_stride);
    constexpr auto Ch1 = hal::cfg::Packer[0].AddrCtrl[hal::cfg::PackerReg::Reg1];
    hal::cfg::write<hal::cfg::Access::TensixCfgUnit, Ch1.Ystride, hal::cfg::Sec::S0>(0);
    hal::nop::thread();
}

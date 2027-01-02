// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
//
// TopK-XL copy: math datacopy MOP for A2D with a single outer loop; inner count matches total
// MOVA2D/ELWADD steps across all faces (same instruction count as stock 4×inner, different nesting).
#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_globals.h"
#include "ckernel_ops.h"
#include "hal/cfg.h"
#include "hal/counters/rwc.h"
#include "hal/fpu.h"
#include "hal/mop.h"
#include "hal/tensix_registers.h"
#include "llk_assert.h"
#include "llk_defs.h"
#include "llk_math_common.h"

namespace hal_lib
{
namespace topk_xl_copy
{
inline constexpr std::uint32_t ELWADD_COPY = hal::fpu::MatrixUnit.operation()
                                                 .eltwise<hal::fpu::Eltwise {
                                                     .operation        = hal::fpu::EltwiseOperation::Add,
                                                     .broadcast        = hal::fpu::SrcBBroadcast::None,
                                                     .dest_write       = hal::fpu::DestWriteMode::Overwrite,
                                                     .address_modifier = hal::AddressModifier::AddrMod0,
                                                     .dest_row_offset  = 0,
                                                     .release          = hal::fpu::SourceRelease::None}>();

inline constexpr std::uint32_t SETRWC_CLR_AB_SET_AB =
    hal::counters::rwc::MathCounter {
        .src_a = hal::counters::rwc::Set(0), .src_b = hal::counters::rwc::Set(0), .flip = hal::counters::rwc::Src::A | hal::counters::rwc::Src::B}
        .operation();
} // namespace topk_xl_copy
} // namespace hal_lib

namespace ckernel
{

inline void _llk_math_topk_xl_copy_init_([[maybe_unused]] const std::uint32_t dst_format)
{
    namespace cfg      = hal::cfg;
    namespace mop      = hal::mop;
    namespace addr_mod = hal_lib::addr_mod;

    // Address mod for unpacking from srcA to dest.
    constexpr addr_mod::Math step_rows {.srca = {.incr = 8}, .dest = {.incr = 8}};
    constexpr addr_mod::Math hold {};
    addr_mod::set<hal::AddressModifier::AddrMod0, step_rows>();
    addr_mod::set<hal::AddressModifier::AddrMod3, hold>();

    // MOP for unpacking from srcA to dest
    mop::program(mop::loop(1, mop::loop(8, hal_lib::topk_xl_copy::ELWADD_COPY), hal_lib::topk_xl_copy::SETRWC_CLR_AB_SET_AB));

    hal_lib::enable_src_dvalid_clear();
    ckernel::math::_configure_elw_zero_flag_state_(); // ELW* need the Src zero flag clear
    hal_lib::reset_counters_abd_f();
}

/**
 * @brief Copy one tile to Dest for TopK-XL, with -inf in every lane past the active elements.
 *
 * Minimal slice of _llk_math_eltwise_unary_datacopy_: A2D, no SrcB broadcast.
 *
 * @param dst_index: Dest tile index to write
 * @param dst_format: Data format of the unpacked tile
 * @param elements_this_tile: Active elements in the tile, 0 to 1024
 * @note Call @ref _llk_math_topk_xl_copy_init_ first: it programs the MOP.
 * @note Pair with @ref _llk_unpack_topk_xl_copy_ on T0. For a partial 32-bit tile the unpacker must supply the padding
 *       sources before it waits for the Dest address: math sends the address only after the padding has used them.
 */
inline void _llk_math_topk_xl_copy_(const std::uint32_t dst_index, const std::uint32_t dst_format, const std::uint32_t elements_this_tile)
{
    namespace tr = hal::tensix_registers;

    if (elements_this_tile != 0 && is_32bit_input(dst_format, dst_format))
    {
        // clear to -inf first for padding
        if (elements_this_tile < 1024)
        {
            hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);
            hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
            hal_lib::clear_dst_reg_addr();
        }
        // Waits for the padding writes above: the address below lets the unpacker start writing the same tile.
        hal_lib::math_unpack_to_dest_math_ready();
        hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::DestReg>(dst_index);
        hal_lib::math_unpack_to_dest_tile_ready();

        if (elements_this_tile == 1024)
        {
            const std::uint32_t dst_format_masked = masked_data_format(dst_format);
            const int clear_fp32                  = static_cast<int>(
                dst_format_masked == static_cast<std::uint32_t>(DataFormat::Float32) || dst_format_masked == static_cast<std::uint32_t>(DataFormat::Int32) ||
                dst_format_masked == static_cast<std::uint32_t>(DataFormat::UInt32));
            const std::uint32_t tiles_per_bank = clear_fp32 ? 4 : 8;
            const std::uint32_t local_tile     = dst_index & (tiles_per_bank - 1);
#pragma GCC unroll 0
            for (std::uint32_t i = 0; i < 4; i++)
            {
                tr::Dst.mark_valid(
                    {.face             = get_dest_index_in_faces(local_tile, i),
                     .width            = clear_fp32 ? tr::DestWidth::Bits32 : tr::DestWidth::Bits16,
                     .address_modifier = hal::AddressModifier::AddrMod3});
            }
        }
    }
    else
    {
        hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);
        hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
        hal_lib::clear_dst_reg_addr();
    }
}

} // namespace ckernel

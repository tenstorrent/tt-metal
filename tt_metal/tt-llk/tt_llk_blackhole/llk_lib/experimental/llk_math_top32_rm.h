// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_globals.h"
#include "ckernel_include.h"
#include "ckernel_ops.h"
#include "cmath_common.h"
#include "hal/cfg.h"
#include "hal/counters/rwc.h"
#include "hal/fpu.h"
#include "hal/mop.h"
#include "hal/tensix_registers.h"
#include "llk_assert.h"
#include "llk_math_common.h"

using namespace ckernel;

namespace hal_lib
{
namespace top32_rm
{
// Eight SrcA rows into Dest through the adder (SrcA + SrcB), for 32-bit and integer Dest.
inline constexpr std::uint32_t SRCA_8_ROWS_TO_DEST_BY_ADD = hal::fpu::MatrixUnit.operation()
                                                                .eltwise<hal::fpu::Eltwise {
                                                                    .operation        = hal::fpu::EltwiseOperation::Add,
                                                                    .broadcast        = hal::fpu::SrcBBroadcast::None,
                                                                    .dest_write       = hal::fpu::DestWriteMode::Overwrite,
                                                                    .address_modifier = hal::AddressModifier::AddrMod2,
                                                                    .dest_row_offset  = 0,
                                                                    .release          = hal::fpu::SourceRelease::None}>();

// Eight SrcA rows into Dest.
inline constexpr std::uint32_t SRCA_8_ROWS_TO_DEST = hal::fpu::MatrixUnit.operation().transfer(hal::move::Transfer<hal::move::SrcA, hal::move::Dst> {
    .from_row = 0, .to_row = 0, .number_of_rows = hal::move::rows::Eight, .address_modifier = hal::AddressModifier::AddrMod2});
} // namespace top32_rm
} // namespace hal_lib

inline void llk_math_top32_rm_configure_addrmod()
{
    namespace addr_mod = hal_lib::addr_mod;

    constexpr addr_mod::Math hold {};
    constexpr addr_mod::Math step_row {.srca = {.incr = 1}, .dest = {.incr = 1}};
    constexpr addr_mod::Math step_rows {.srca = {.incr = 8}, .dest = {.incr = 8}};
    addr_mod::set<hal::AddressModifier::AddrMod3, hold>();
    addr_mod::set<hal::AddressModifier::AddrMod0, step_row>();
    addr_mod::set<hal::AddressModifier::AddrMod2, step_rows>();
}

template <bool is_fp32_dest_acc_en, bool is_int_fpu_en = false>
inline void llk_math_top32_rm_configure_mop([[maybe_unused]] const std::uint32_t total_rows, const std::uint32_t dst_format)
{
    namespace mop = hal::mop;

    const std::uint32_t innerloop = 2;
    const std::uint32_t outerloop = 1;

    if (((is_fp32_dest_acc_en || is_int_fpu_en) && !(dst_format == to_underlying(DataFormat::UInt16))) || (dst_format == to_underlying(DataFormat::UInt8)))
    {
        mop::program(mop::loop(outerloop, mop::loop(innerloop, hal_lib::top32_rm::SRCA_8_ROWS_TO_DEST_BY_ADD)));
    }
    else
    {
        mop::program(mop::loop(outerloop, mop::loop(innerloop, hal_lib::top32_rm::SRCA_8_ROWS_TO_DEST)));
    }
}

template <bool is_fp32_dest_acc_en, bool is_int_fpu_en = false>
inline void _llk_math_top32_rm_init_([[maybe_unused]] const std::uint32_t num_faces = 4, const std::uint32_t dst_format = 255)
{
    namespace cfg = hal::cfg;

    llk_math_top32_rm_configure_addrmod();

    const std::uint32_t num_rows = 8;
    llk_math_top32_rm_configure_mop<is_fp32_dest_acc_en, is_int_fpu_en>(num_rows, dst_format);

    // Both fields of the word
    cfg::write<cfg::Access::TensixCfgUnit>(
        cfg::set<cfg::ClrDvalid::SrcA_Disable, cfg::Sec::S0, 0>(), cfg::set<cfg::ClrDvalid::SrcB_Disable, cfg::Sec::S0, 0>());

    hal_lib::reset_counters_abd_f();
}

template <DstSync Dst, bool is_fp32_dest_acc_en, bool unpack_to_dest = false>
inline void _llk_math_top32_rm_(const std::uint32_t dst_index, const std::uint32_t src_format, const std::uint32_t dst_format, const std::uint32_t num_faces)
{
    namespace rwc = hal::counters::rwc;
    namespace tr  = hal::tensix_registers;

    if (unpack_to_dest && is_32bit_input(src_format, dst_format))
    {
        hal_lib::math_unpack_to_dest_math_ready();
        hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::DestReg>(dst_index);
        hal_lib::math_unpack_to_dest_tile_ready();

        // Due to bug in Blackhole Tensix (more details in budabackend/#2730) when an event with side effect of clearing
        // DEST zero flags (such as Unpack-to-dest or RISC-to-dest) and a ZEROACC instruction from packer occur in the
        // same cycle, zero flags clearing is dropped. To mitigate that, we issue additional zero flag clear instruction
        // immediately after unpack tile to dest is done. RISC-to-dest event is not currently used.

        const std::uint32_t dst_format_masked = masked_data_format(dst_format);
        const int clear_fp32                  = static_cast<int>(
            dst_format_masked == static_cast<std::uint32_t>(DataFormat::Float32) || dst_format_masked == static_cast<std::uint32_t>(DataFormat::Int32) ||
            dst_format_masked == static_cast<std::uint32_t>(DataFormat::UInt32));
        const std::uint32_t tiles_per_bank = clear_fp32 ? 4 : 8;
        const std::uint32_t local_tile     = dst_index & (tiles_per_bank - 1);
#pragma GCC unroll 0
        for (std::uint32_t i = 0; i < num_faces; i++)
        {
            tr::Dst.mark_valid(
                {.face             = get_dest_index_in_faces(local_tile, i),
                 .width            = clear_fp32 ? tr::DestWidth::Bits32 : tr::DestWidth::Bits16,
                 .address_modifier = hal::AddressModifier::AddrMod3});
        }
    }
    else
    {
        hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);

        // always do all 4 faces because the lower faces are set to -inf for sorting
        for (std::uint32_t i = 0; i < 4; i++)
        {
            hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
        }
        rwc::set<rwc::MathCounter {.src_a = rwc::Set(0), .src_b = rwc::Set(0), .flip = rwc::Src::A | rwc::Src::B}>();

        hal_lib::clear_dst_reg_addr();
    }
}

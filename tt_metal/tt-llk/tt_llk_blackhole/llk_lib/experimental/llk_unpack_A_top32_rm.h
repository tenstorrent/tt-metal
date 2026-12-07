// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_globals.h"
#include "ckernel_ops.h"
#include "cunpack_common.h"
#include "hal/cfg.h"
#include "hal/sync.h"
#include "hal/tensix_counters.h"
#include "hal/unpack.h"
#include "llk_assert.h"
#include "llk_unpack_A.h"
#include "llk_unpack_common.h"

using namespace ckernel;
using namespace ckernel::unpacker;

namespace hal_lib
{
namespace top32_rm
{
// one face into SrcA, channel-0 and channel-1 Y += 1, explicit context 0.
template <bool SetDvalid>
inline constexpr hal::unpack::Transfer UNPACK_FACE {
    .increments = {.channel0 = {.y = 1}, .channel1 = {.y = 1}},
    .handoff    = SetDvalid ? hal::unpack::SrcHandoff::FlipAndSetDataValid : hal::unpack::SrcHandoff::Keep,
};
} // namespace top32_rm
} // namespace hal_lib

// Low-level unpack for Top32 row-major tiles.

template <bool unpack_to_dest = false>
inline void _llk_unpack_A_top32_rm_init_(
    const std::uint32_t within_face_16x16_transpose, const std::uint32_t unpack_src_format, const std::uint32_t unpack_dst_format)
{
    namespace cfg = hal::cfg;
    namespace adc = hal::counters::adc;

    // cfg_reg_rmw_tensix<THCON_SEC0_REG2_Haloize_mode_RMW>(within_face_16x16_transpose)
    cfg::write<cfg::Access::TensixCfgUnit, cfg::Thcon[cfg::Reg2].Haloize_mode, cfg::Sec::S0>(within_face_16x16_transpose);

    // X start on channel 0, X end on channel 1
    adc::set<adc::AddrCounter {.channel0 = {.x = 0}, .channel1 = {.x = 16 - 1}}.for_clients<adc::Client::Unpacker0>()>();

    // set y stride in src to 16 data elements and dst to 16x16 data elements
    const DataFormat dst_format       = static_cast<DataFormat>(unpack_dst_format & 0x3);
    const std::uint32_t unpA_x_stride = dst_format == DataFormat::Float32 ? 4 : dst_format == DataFormat::Float16 ? 2 : 1;

    // cfg_reg_rmw_tensix<THCON_SEC0_REG5_Tile_x_dim_cntx0_ADDR32, 0, 0xffffffff>(16 | (16 << 16)): both halves of the word
    constexpr auto R5 = cfg::Thcon[cfg::Reg5];
    cfg::write<cfg::Access::TensixCfgUnit>(cfg::set<R5.Tile_x_dim_cntx0, cfg::Sec::S0, 16>(), cfg::set<R5.Tile_x_dim_cntx1, cfg::Sec::S0, 16>());

    // cfg_reg_rmw_tensix<UNP0_ADDR_CTRL_XY_REG_1_Ystride_RMW>(16 * 16 * unpA_x_stride)
    constexpr auto Unp0Ch1 = cfg::Unpacker[0].AddrCtrl[cfg::UnpackerReg::Reg1];
    cfg::write<cfg::Access::TensixCfgUnit, Unp0Ch1.Ystride, cfg::Sec::S0>(16 * 16 * unpA_x_stride);
}

template <bool unpack_to_dest = false>
inline void _llk_unpack_A_top32_rm_(
    const std::uint32_t num_faces, const std::uint32_t address, const std::uint32_t unpack_src_format, const std::uint32_t unpack_dst_format)
{
    namespace hcfg   = hal::cfg;
    namespace sync   = hal::sync;
    namespace adc    = hal::counters::adc;
    namespace unpack = hal::unpack;

    LLK_ASSERT(is_valid_L1_address(address), "L1 address must be in valid L1 memory region");

    // Y of both channels
    adc::set<adc::AddrCounter {.channel0 = {.y = 0}, .channel1 = {.y = 0}}.for_clients<adc::Client::Unpacker0>()>();
    // Z and W of both channels
    adc::set<adc::AddrCounter {.channel0 = {.z = 0, .w = 0}, .channel1 = {.z = 0, .w = 0}}.for_clients<adc::Client::Unpacker0>()>();

    // Program srcA and srcB base addresses
    const hal::cfg::StateBank bank = hal::cfg::state_bank();
    // Wait for free context
    hal_lib::wait_for_next_context(2);

    // Set upk0/1 L1 read addr
    bank.write_indexed<hcfg::Sec::S0, hcfg::Unpacker[0].Cntx[0].Base, hcfg::Unpacker[0].Cntx[1].Base>(unp_cfg_context, address);

    // Trisc::SEMPOST for context acquire
    sync::semaphore::post<sync::Access::MMIO, hal_lib::UNPACK_SYNC_SEM>();

    if constexpr (unpack_to_dest)
    {
        if (ckernel::unpacker::is_32bit_input(unpack_src_format, unpack_dst_format))
        {
            hal_lib::set_dst_write_addr(unp_cfg_context, unpack_dst_format);
            hal_lib::wait_for_dest_available();
        }
    }

    // Stall unpacker until pending CFG writes from Trisc have completed
    sync::wait::stall<sync::StallTarget::Unpack, sync::StallCondition::RiscvAccessProcessed>();

    // Run unpack sequence
    if constexpr (unpack_to_dest)
    {
        for (std::uint32_t face_index = 0; face_index < num_faces; face_index++)
        {
            unpack::Unpacker0.transfer<hal_lib::top32_rm::UNPACK_FACE<false>>();
        }
    }
    else
    {
        // clear A to -infinity
        hal::unpack::Unpacker0.clear<hal::unpack::Clear {.value = hal::unpack::ClearValue::NegativeInfinity, .handoff = hal::unpack::SrcHandoff::Keep}>();
        // clear B to zero
        hal::unpack::Unpacker1.clear<hal::unpack::Clear {.handoff = hal::unpack::SrcHandoff::FlipAndSetDataValid}>();

        for (std::uint32_t face_index = 0; face_index < num_faces - 1; face_index++)
        {
            unpack::Unpacker0.transfer<hal_lib::top32_rm::UNPACK_FACE<false>>();
        }

        unpack::Unpacker0.transfer<hal_lib::top32_rm::UNPACK_FACE<true>>();
    }

    if (unpack_to_dest)
    {
        if (ckernel::unpacker::is_32bit_input(unpack_src_format, unpack_dst_format))
        {
            hal_lib::unpack_to_dest_tile_done(unp_cfg_context, unpack_dst_format);
        }
    }

    // T6::SEMGET for context release, after unpack_to_dest_tile_done's config writes so that
    // configure_unpack_AB's wait_for_idle also waits for them
    sync::semaphore::get<hal_lib::UNPACK_SYNC_SEM>();

    // Switch unpacker config context
    hal_lib::switch_config_context(unp_cfg_context);
}

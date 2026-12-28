// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
//
// TopK-XL copy: single UNPACR (unpack_srca_to_dest encoding) per tile run for FP32 and 16-bit
// unpack-to-dest — no MOP wrapper — instead of face-by-face loops from stock _llk_unpack_A_mop_config_.
#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_globals.h"
#include "ckernel_ops.h"
#include "cunpack_common.h"
#include "hal/cfg.h"
#include "hal/mop.h"
#include "hal/sync.h"
#include "hal/tensix_counters.h"
#include "hal/unpack.h"
#include "llk_assert.h"
#include "llk_unpack_common.h"

using namespace ckernel::unpacker;

namespace hal_lib
{
namespace topk_xl_copy
{
// No counter increments, explicit context 0.
template <bool SetDvalid>
inline constexpr std::uint32_t UNPACK_SRCA = hal::unpack::Unpacker0.operation()
                                                 .transfer<hal::unpack::Transfer {
                                                     .handoff = SetDvalid ? hal::unpack::SrcHandoff::FlipAndSetDataValid : hal::unpack::SrcHandoff::Keep,
                                                 }>();

inline constexpr std::uint32_t CLEAR_SRCA_TO_NEGINF =
    hal::unpack::Unpacker0.operation()
        .clear<hal::unpack::Clear {.value = hal::unpack::ClearValue::NegativeInfinity, .handoff = hal::unpack::SrcHandoff::Keep}>();
inline constexpr std::uint32_t CLEAR_SRCB_DVALID =
    hal::unpack::Unpacker1.operation().clear<hal::unpack::Clear {.handoff = hal::unpack::SrcHandoff::FlipAndSetDataValid}>();
} // namespace topk_xl_copy
} // namespace hal_lib

namespace ckernel
{

inline void _llk_unpack_topk_xl_copy_init_(const std::uint32_t unpack_src_format, const std::uint32_t unpack_dst_format)
{
    namespace mop          = hal::mop;
    namespace topk_xl_copy = hal_lib::topk_xl_copy;

    if (is_32bit_input(unpack_src_format, unpack_dst_format))
    {
        mop::program(mop::loop(1, mop::loop(1, topk_xl_copy::UNPACK_SRCA<false>)));
    }
    else
    {
        mop::program(mop::loop(1, topk_xl_copy::CLEAR_SRCA_TO_NEGINF, mop::loop(1, topk_xl_copy::CLEAR_SRCB_DVALID, topk_xl_copy::UNPACK_SRCA<true>)));
    }
}

// Minimal unpack-to-dest execute path for TopK-XL copy (one TTI_UNPACR per tile).
inline void _llk_unpack_topk_xl_copy_(
    const std::uint32_t address, const std::uint32_t unpack_src_format, const std::uint32_t unpack_dst_format, const std::uint32_t elements_this_tile)
{
    namespace hcfg = hal::cfg;
    namespace sync = hal::sync;
    namespace adc  = hal::counters::adc;

    // Z and W of both channels of both unpackers
    adc::set<adc::AddrCounter {.channel0 = {.z = 0, .w = 0}, .channel1 = {.z = 0, .w = 0}}.for_clients<adc::Client::Unpacker0, adc::Client::Unpacker1>()>();

    const hal::cfg::StateBank bank = hal::cfg::state_bank();
    hal_lib::wait_for_next_context(2);

    bank.write_indexed<hcfg::Sec::S0, hcfg::Unpacker[0].Cntx[0].Base, hcfg::Unpacker[0].Cntx[1].Base>(unp_cfg_context, address);

    sync::semaphore::post<sync::Access::MMIO, hal_lib::UNPACK_SYNC_SEM>();

    if (elements_this_tile == 0)
    {
        // Zero-element tile: clear SrcA to -inf so math datacopy writes full -inf padding.
        // This avoids SETADC underflow behavior and avoids reading source tile data.
        hal::unpack::Unpacker0
            .clear<hal::unpack::Clear {.value = hal::unpack::ClearValue::NegativeInfinity, .handoff = hal::unpack::SrcHandoff::FlipAndSetDataValid}>();
        hal::unpack::Unpacker1.clear<hal::unpack::Clear {.handoff = hal::unpack::SrcHandoff::FlipAndSetDataValid}>();

        sync::semaphore::get<hal_lib::UNPACK_SYNC_SEM>();
        hal_lib::switch_config_context(unp_cfg_context);
        return;
    }

    if (is_32bit_input(unpack_src_format, unpack_dst_format))
    {
        if (elements_this_tile < 1024)
        {
            // Clear to -inf first for padding. Must stay ahead of the Dest address wait below: math sends the address
            // only after the padding has used these sources.
            hal::unpack::Unpacker0
                .clear<hal::unpack::Clear {.value = hal::unpack::ClearValue::NegativeInfinity, .handoff = hal::unpack::SrcHandoff::FlipAndSetDataValid}>();
            hal::unpack::Unpacker1.clear<hal::unpack::Clear {.handoff = hal::unpack::SrcHandoff::FlipAndSetDataValid}>();
        }
        hal_lib::set_dst_write_addr(unp_cfg_context, unpack_dst_format);
        hal_lib::wait_for_dest_available();
    }

    sync::wait::stall<sync::StallTarget::Unpack, sync::StallCondition::RiscvAccessProcessed>();

    // Run MOP
    hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();

    if (is_32bit_input(unpack_src_format, unpack_dst_format))
    {
        hal_lib::unpack_to_dest_tile_done(unp_cfg_context, unpack_dst_format);
    }

    // T6::SEMGET for context release, after unpack_to_dest_tile_done's config writes so that
    // configure_unpack_AB's wait_for_idle also waits for them
    sync::semaphore::get<hal_lib::UNPACK_SYNC_SEM>();

    hal_lib::switch_config_context(unp_cfg_context);
}

} // namespace ckernel

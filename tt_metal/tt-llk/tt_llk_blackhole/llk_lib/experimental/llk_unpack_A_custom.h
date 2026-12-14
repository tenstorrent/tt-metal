// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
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
#include "llk_unpack_common.h"

using namespace ckernel;
using namespace ckernel::unpacker;

template <typename = void>
inline void _llk_unpack_A_custom_(const std::uint32_t address)
{
    namespace hcfg = hal::cfg;
    namespace sync = hal::sync;
    namespace adc  = hal::counters::adc;
    LLK_ASSERT(is_valid_L1_address(address), "L1 address must be in valid L1 memory region");
    // Clear z/w start counters
    adc::set<adc::AddrCounter {.channel0 = {.z = 0, .w = 0}, .channel1 = {.z = 0, .w = 0}}.for_clients<adc::Client::Unpacker0, adc::Client::Unpacker1>()>();

    // Should be propagated to the unpacker as parameter if we wish to use this LLK standalone
    // cfg_reg_rmw_tensix<THCON_SEC0_REG2_Haloize_mode_RMW>(1); // Disable haloize mode

    // Program srcA base address
    const hal::cfg::StateBank bank = hal::cfg::state_bank();
    // Wait for free context
    hal_lib::wait_for_next_context(2);

    bank.write_indexed<hcfg::Sec::S0, hcfg::Unpacker[0].Cntx[0].Base, hcfg::Unpacker[0].Cntx[1].Base>(unp_cfg_context, address);

    // Trisc::SEMPOST for context acquire
    sync::semaphore::post<sync::Access::MMIO, hal_lib::UNPACK_SYNC_SEM>();

    // Stall unpacker until pending CFG writes from Trisc have completed
    sync::wait::stall<sync::StallTarget::Unpack, sync::StallCondition::RiscvAccessProcessed>();
    adc::set<adc::AddrCounter {.channel0 = {.x = 0}, .channel1 = {.x = 1023}}.for_clients<adc::Client::Unpacker0>()>();
    hal::unpack::Unpacker0.transfer<hal::unpack::Transfer {.handoff = hal::unpack::SrcHandoff::FlipAndSetDataValid}>();
    // T6::SEMGET for context release
    sync::semaphore::get<hal_lib::UNPACK_SYNC_SEM>();

    // Switch unpacker config context
    hal_lib::switch_config_context(unp_cfg_context);
}

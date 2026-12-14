// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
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
#include "llk_unpack_AB_reduce.h"
#include "llk_unpack_common.h"
#include "tensor_shape.h"

namespace ckernel
{

template <typename = void>
inline void _llk_unpack_AB_scalar_block_init_(const ckernel::TensorShape& tensor_shape_a, const ckernel::TensorShape& tensor_shape_b)
{
    namespace cfg = hal::cfg;
    namespace adc = hal::counters::adc;

    // cfg_reg_rmw_tensix<THCON_SEC0_REG2_Haloize_mode_RMW>(0)
    cfg::write<cfg::Access::TensixCfgUnit, cfg::Thcon[cfg::Reg2].Haloize_mode, cfg::Sec::S0, 0>();
    adc::set(adc::AddrCounter {.channel0 = {.x = 0}, .channel1 = {.x = tensor_shape_a.total_tensor_size() - 1u}}.for_clients<adc::Client::Unpacker0>());
    adc::set(adc::AddrCounter {.channel0 = {.x = 0}, .channel1 = {.x = tensor_shape_b.total_tensor_size() - 1u}}.for_clients<adc::Client::Unpacker1>());
}

template <typename = void>
inline void _llk_unpack_AB_scalar_block_(const std::uint32_t address_a, const std::uint32_t address_b, const std::uint32_t block_size)
{
    namespace adc  = hal::counters::adc;
    namespace sync = hal::sync;

    adc::set<adc::AddrCounter {.channel0 = {.z = 0, .w = 0}, .channel1 = {.z = 0, .w = 0}}.for_clients<adc::Client::Unpacker0, adc::Client::Unpacker1>()>();

    const hal::cfg::StateBank bank = hal::cfg::state_bank();
    hal_lib::wait_for_next_context(2);
    _llk_unpack_configure_addresses_(address_a, address_b, bank);
    sync::semaphore::post<sync::Access::MMIO, hal_lib::UNPACK_SYNC_SEM>();
    sync::wait::stall<sync::StallTarget::Unpack, sync::StallCondition::RiscvAccessProcessed>();

    constexpr hal::Operation unpack_srcb = hal_lib::reduce_unpack(hal::unpack::Engine::Unpacker1, 0, 0, hal::unpack::SrcHandoff::FlipAndSetDataValid);
    constexpr hal::Operation unpack_srca = hal_lib::reduce_unpack(hal::unpack::Engine::Unpacker0, 0, 0, hal::unpack::SrcHandoff::FlipAndSetDataValid);
    hal::run(unpack_srcb);

    for (std::uint32_t i = 0; i < block_size; ++i)
    {
        hal::run(unpack_srca);
        // Channel 0 W += 1
        adc::set<adc::AddrCounter {.action = adc::Action::Increment, .channel0 = {.w = 1}}.for_clients<adc::Client::Unpacker0>()>();
    }

    sync::semaphore::get<hal_lib::UNPACK_SYNC_SEM>();
    hal_lib::switch_config_context(unp_cfg_context);
}

} // namespace ckernel

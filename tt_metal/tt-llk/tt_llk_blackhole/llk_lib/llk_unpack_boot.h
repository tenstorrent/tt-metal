// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Unpack-thread setup that runs once when TRISC0 boots, before any kernel. Included by the TRISC firmware, so it only
// depends on the HAL.

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "hal/cfg.h"
#include "hal/tensix_counters.h"
#include "hal/unpack.h"

/**
 * @brief Do unpacker 1's first L1 unpack since the chip reset, so that no kernel's op depends on it.
 *
 * That first unpack gives zeros if SrcB clears are queued ahead of it, as a datacopy does (#62995). This spends it on one
 * Float16_b row, read from the start of L1, into a SrcB bank that is not handed to math.
 *
 * @note Leaves unpacker 1 configured for that row: _llk_unpack_hw_configure_, every op's init and every op's own base
 *       address write set all of it again before a kernel unpacks.
 */
inline void _llk_unpack_boot_warm_up_srcb_unpacker_()
{
    namespace adc                  = hal::counters::adc;
    namespace cfg                  = hal::cfg;
    constexpr auto TileDsc         = cfg::Thcon[cfg::Reg0].TileDescriptor;
    constexpr auto R2              = cfg::Thcon[cfg::Reg2];
    constexpr std::uint32_t format = ckernel::to_underlying(DataFormat::Float16_b);

    cfg::write<cfg::Access::TensixCfgUnit, TileDsc.InDataFormat, cfg::Sec::S1, format>();
    cfg::write<cfg::Access::TensixCfgUnit, TileDsc.Uncompressed, cfg::Sec::S1, 1>();
    cfg::write<cfg::Access::TensixCfgUnit, TileDsc.XDim, cfg::Sec::S1, ckernel::FACE_C_DIM>();
    cfg::write<cfg::Access::TensixCfgUnit, TileDsc.YDim, cfg::Sec::S1, 1>();
    cfg::write<cfg::Access::TensixCfgUnit, TileDsc.ZDim, cfg::Sec::S1, 1>();
    cfg::write<cfg::Access::TensixCfgUnit, R2.Out_data_format, cfg::Sec::S1, format>();
    cfg::write<cfg::Access::TensixCfgUnit, R2.Disable_zero_compress_cntx0, cfg::Sec::S1, 1>();
    cfg::write<cfg::Access::TensixCfgUnit, cfg::Unpacker[1].Cntx[0].Base, cfg::Sec::S0, 0>();
    // As configure_unpack_AB sets it: an UNPACR to a source register needs it, and it is 0 after a reset.
    cfg::write<cfg::Access::TensixCfgUnit>(cfg::set<cfg::SrcASet::Base, cfg::Sec::S0, 0>(), cfg::set<cfg::SrcASet::SetOvrdWithAddr, cfg::Sec::S0, 1>());

    adc::set<adc::AddrCounter {.channel0 = {.x = 0, .y = 0}, .channel1 = {.x = ckernel::FACE_C_DIM - 1, .y = 0}}.for_clients<adc::Client::Unpacker1>()>();
    adc::set<adc::AddrCounter {.channel0 = {.z = 0, .w = 0}, .channel1 = {.z = 0, .w = 0}}.for_clients<adc::Client::Unpacker1>()>();
    hal::unpack::Unpacker1.transfer<hal::unpack::Transfer {.handoff = hal::unpack::SrcHandoff::Keep}>();
    // No queued write may land after a kernel's own, and the row must be done before a kernel queues SrcB clears.
    ckernel::tensix_sync();
}

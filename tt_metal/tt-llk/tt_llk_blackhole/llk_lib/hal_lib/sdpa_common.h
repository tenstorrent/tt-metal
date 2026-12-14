// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_structs.h"
#include "hal/sync.h"
#include "hal/tensix_registers.h"
#include "hal/utils/address_modifier.h"
#include "llk_defs.h"

// Helpers shared by the SDPA math kernels.

namespace hal_lib
{

template <typename = void>
inline void sdpa_post_fpu_sfpu()
{
    namespace sync = hal::sync;
    sync::wait::stall<sync::StallTarget::Sync, sync::StallCondition::MathIdle>();
    sync::semaphore::post<sync::Semaphore::S0>();
}

// The SDPA preambles' optional dest clear.
template <ckernel::DstSync DST, bool IS_FP32_MATH_DEST_EN>
inline void sdpa_clear_dest()
{
    namespace tr                  = hal::tensix_registers;
    constexpr tr::DestWidth width = IS_FP32_MATH_DEST_EN ? tr::DestWidth::Bits32 : tr::DestWidth::Bits16;
    if constexpr (DST == ckernel::DstSync::SyncFull)
    {
        tr::Dst
            .mark_invalid<tr::DstMarkInvalid {.scope = tr::ZeroScope::All, .index = 0, .width = width, .address_modifier = hal::AddressModifier::AddrMod1}>();
    }
    else
    {
        static_assert(DST == ckernel::DstSync::SyncHalf);
        tr::Dst.mark_invalid(tr::DstMarkInvalid {
            .scope = tr::ZeroScope::Half, .index = ckernel::dest_offset_id, .width = width, .address_modifier = hal::AddressModifier::AddrMod1});
    }
}

} // namespace hal_lib

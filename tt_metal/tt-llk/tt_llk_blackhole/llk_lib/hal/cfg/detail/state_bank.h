// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "internal/risc_attribs.h"
#include "register_layout.h"
#include "tensix.h"

namespace ckernel
{
/** @brief Legacy software tracker of the selected state-CFG bank, shared until its callers migrate to HAL. */
extern std::uint32_t cfg_state_id;
} // namespace ckernel

namespace hal::cfg::detail
{

// TODO: #58443 Remove the duplicate ckernel::get_cfg_pointer.

/**
 * @brief Return the state-CFG MMIO bank selected by the software state tracker.
 *
 * @return Bank base indexed in 32-bit words, selected using ckernel::cfg_state_id.
 * @note Keep ckernel::cfg_state_id synchronized with the thread's CFG_STATE_ID when changing banks.
 */
inline volatile std::uint32_t tt_reg_ptr* state_cfg_bank()
{
    if (__builtin_expect(ckernel::cfg_state_id == 0, 1))
    {
        return reinterpret_cast<volatile std::uint32_t tt_reg_ptr*>(TENSIX_CFG_BASE);
    }
    return reinterpret_cast<volatile std::uint32_t tt_reg_ptr*>(TENSIX_CFG_BASE) + StateCfgWordCount;
}

} // namespace hal::cfg::detail

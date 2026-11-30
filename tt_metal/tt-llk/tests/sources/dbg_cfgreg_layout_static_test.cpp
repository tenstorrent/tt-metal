// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Compile-only (hardware_free/kernels/test_dbg_cfgreg_layout.py): dbg_read_cfgreg's bank bases must match the HAL's CFG layout.

#include <cstdint>

#include "build.h"
#include "ckernel.h"
#include "ckernel_debug.h"
#include "hal/cfg/detail/register_layout.h"

static_assert(ckernel::dbg_cfgreg::HW_CFG_SIZE == hal::cfg::detail::StateCfgWordCount, "debug read state-bank size disagrees with the HAL");
static_assert(ckernel::dbg_cfgreg::THREAD_CFG_BASE == hal::cfg::detail::ThreadCfgBase, "debug read thread-bank base disagrees with the HAL");
static_assert(ckernel::dbg_cfgreg::THREAD_CFG_SIZE == hal::cfg::detail::ThreadCfgWordCount, "debug read thread-bank size disagrees with the HAL");
static_assert(ckernel::dbg_cfgreg::MAX_INDEX == hal::cfg::detail::CregSelectorMax, "debug read index mask disagrees with the HAL");

// Globals
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

void run_kernel(RUNTIME_PARAMETERS params)
{
}

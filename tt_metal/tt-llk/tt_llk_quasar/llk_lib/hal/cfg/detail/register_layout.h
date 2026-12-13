// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "cfg_defines.h"
#include "internal/risc_attribs.h"
#include "tensix.h"

namespace hal::cfg::detail
{

inline constexpr std::uint32_t CfgWordCount       = CFG_STATE_SIZE * 4u;               ///< Total 32-bit words in Quasar's unified CFG space (376).
inline constexpr std::uint32_t ShadowWordCount    = 80u;                               ///< Words 0..79 (ALU + THCON) are live/shadow paired.
inline constexpr std::uint32_t ShadowSlotWords    = 4u;                                ///< 128-bit shadow commit granularity (4 x 32-bit words).
inline constexpr std::uint32_t ShadowSlotCount    = ShadowWordCount / ShadowSlotWords; ///< 20 shadow slots (COMMIT_SHADOW 20-bit mask).
inline constexpr std::uint32_t RmwcibLowWordLimit = 256u;                              ///< Words >= 256 use bit-8-aliased RMWCIB/CFGSHIFTMASK opcodes.

static_assert(ShadowWordCount == GLOBAL_CFGREG_BASE_ADDR32, "shadowed CFG range must match ALU + THCON below GLOBAL_CFGREG_BASE_ADDR32");
static_assert(ShadowSlotCount == 20u, "COMMIT_SHADOW force_commit field is 20 bits");
static_assert(FP16A_FORCE_SEC3_Enable_ADDR32 < CfgWordCount, "highest CFG register lies outside Quasar CFG space");

/** @brief Return the base pointer of Quasar's single 32-bit CFG MMIO window. */
inline volatile std::uint32_t tt_reg_ptr* cfg_base()
{
    return reinterpret_cast<volatile std::uint32_t tt_reg_ptr*>(TENSIX_CFG_BASE);
}

} // namespace hal::cfg::detail

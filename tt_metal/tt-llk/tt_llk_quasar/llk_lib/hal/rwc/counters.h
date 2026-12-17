// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "types.h"

/**
 * @brief Quasar RWC instruction fields for the compile-time counter planner.
 *
 * For compile-time multi-counter instruction fusion, see `hal/rwc/planner.h` (@ref hal::rwc::Counters).
 *
 * @note `SETRWC` and `INCRWC` execute on instruction issue (`INSTISSUE`). `ClearDvalid`
 *       unconditionally clears source data-valid and releases the bank (like `CLEARDVALID`,
 *       overriding per-thread `hal::cfg::ClrDvalid[thread]` disable bits). The 2-bit `Fidelity`
 *       counter adds onto `hal::cfg::FidelityBase[thread].Phase`.
 * @note `SfpuSp` has no carriage-return mode (`SETRWC` sets `x_counter = value` and clears
 *       `x_cr = 0`), and cannot share a `SETRWC` with `Dest` `Save` (`C_TO_CR_MODE`).
 */
namespace hal::rwc
{

namespace detail
{

inline constexpr std::uint32_t SRCA_BIT     = 1u << 0;
inline constexpr std::uint32_t SRCB_BIT     = 1u << 1;
inline constexpr std::uint32_t DEST_BIT     = 1u << 2;
inline constexpr std::uint32_t FIDELITY_BIT = 1u << 3;
inline constexpr std::uint32_t SFPU_SP_BIT  = 1u << 4;

inline constexpr std::uint32_t CR_A_BIT = 1u << 0;
inline constexpr std::uint32_t CR_B_BIT = 1u << 1;
inline constexpr std::uint32_t CR_D_BIT = 1u << 2;

// On Quasar SETRWC, Dest C_TO_CR_MODE (rwc_cr[3]) must be paired with CR_D (rwc_cr[2]) so hardware
// selects rwc_val[11:0] rather than the low 8 instruction bits. Invalid when sfpu_sp is also set.
inline constexpr std::uint32_t DEST_SAVE_CR_BITS = 0xcu;

} // namespace detail

/** @brief Optional `Fidelity` update (`Clear` only). */
struct FidelityUpdate
{
    bool clear = false;

    constexpr FidelityUpdate() = default;

    constexpr __attribute__((always_inline)) FidelityUpdate(Clear) : clear(true)
    {
    }
};

} // namespace hal::rwc

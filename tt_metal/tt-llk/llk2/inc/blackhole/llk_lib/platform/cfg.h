// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Gap: configuration fields by their cfg_defines.h names. Each becomes a HAL Field, written through the HAL's
// cfg::write (RMWCIB or SETC16 from the instruction stream, or a RISC store for whole state words), so llk-lib
// names a field once, as 1.0 does, without the HAL's per-block descriptor objects.

#include <cstdint>

#include "cfg_defines.h"
#include "hal/cfg/access.h"
#include "llk_lib/platform/issue.h"

namespace llk::platform
{

constexpr std::uint32_t mask_width(std::uint32_t mask)
{
    std::uint32_t width = 0;
    for (; mask != 0; mask >>= 1)
    {
        width += mask & 1u;
    }
    return width;
}

template <std::uint32_t Addr, std::uint32_t Shamt, std::uint32_t Mask>
inline constexpr hal::cfg::Field state_field {hal::cfg::RegisterScope::State, 32, Addr, 0, Shamt, mask_width(Mask), 1, 0};

template <std::uint32_t Addr>
inline constexpr hal::cfg::Field thread_word {hal::cfg::RegisterScope::Thread, 16, Addr, 0, 0, 16, 1, 0};

// One field from the Tensix instruction stream (RMWCIB on the touched bytes), ordered with the thread's instructions.
template <const hal::cfg::Field& F>
inline __attribute__((always_inline)) void rmw(const std::uint32_t value)
{
    hal::cfg::write<hal::cfg::Access::TensixCfgUnit, F, hal::cfg::Sec::S0>(value);
}

// A whole state word stored by the RISC (MMIO), as 1.0's cfg[...] = word.
template <std::uint32_t Addr>
inline __attribute__((always_inline)) void store_word(const std::uint32_t value)
{
    hal::cfg::write<hal::cfg::Access::MMIO, state_field<Addr, 0, 0xffffffffu>, hal::cfg::Sec::S0>(value);
}

// A whole 16-bit thread word (SETC16).
template <std::uint32_t Addr>
inline __attribute__((always_inline)) void setc16(const std::uint32_t value)
{
    hal::cfg::write<hal::cfg::Access::TensixCfgUnit, thread_word<Addr>, hal::cfg::Sec::S0>(value);
}

// A state word from a GPR (WRCFG, 32 bits).
template <std::uint32_t Gpr, std::uint32_t Addr>
inline __attribute__((always_inline)) void wrcfg()
{
    issue<TT_OP_WRCFG(Gpr, 0, Addr)>();
}

} // namespace llk::platform

#define LLK2_FIELD(NAME) ::llk::platform::state_field<NAME##_ADDR32, NAME##_SHAMT, NAME##_MASK>

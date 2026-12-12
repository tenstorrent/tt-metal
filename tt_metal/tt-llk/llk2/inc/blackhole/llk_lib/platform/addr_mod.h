// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Gap: ADDR_MOD registers. The encoders are ckernel's (addr_mod_t, addr_mod_pack_t), so the words match 1.0's.

#include <cstdint>

#include "ckernel_addrmod.h"

namespace llk::platform
{

// Math address modifier: SrcA, SrcB and Dest increments (and Dest clear).
inline __attribute__((always_inline)) void set_math_addr_mod(
    const std::uint8_t index, const std::uint8_t srca, const std::uint8_t srcb, const std::int16_t dest)
{
    ckernel::addr_mod_t {.srca = {.incr = srca}, .srcb = {.incr = srcb}, .dest = {.incr = dest}}.set(index);
}

// Math address modifier that sets the SrcA and Dest counters back to 0.
inline __attribute__((always_inline)) void set_math_addr_mod_clear(const std::uint8_t index)
{
    ckernel::addr_mod_t {.srca = {.clr = 1}, .dest = {.clr = 1}}.set(index);
}

// Pack address modifier: the source Y and Z counters (increment, clear).
inline __attribute__((always_inline)) void set_pack_addr_mod(
    const std::uint8_t index, const std::uint8_t y_incr, const std::uint8_t y_clr, const std::uint8_t z_incr, const std::uint8_t z_clr)
{
    ckernel::addr_mod_pack_t {.y_src = {.incr = y_incr, .clr = y_clr, .cr = 0}, .z_src = {.incr = z_incr, .clr = z_clr}}.set(index);
}

} // namespace llk::platform

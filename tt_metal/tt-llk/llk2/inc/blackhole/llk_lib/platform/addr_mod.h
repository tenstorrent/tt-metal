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

// One counter's step in a math address modifier: increment, clear to zero, or (cr) step the carriage-return copy.
struct counter_step
{
    std::uint8_t incr = 0;
    std::uint8_t clr  = 0;
    std::uint8_t cr   = 0;
};

struct dest_step
{
    std::int16_t incr    = 0;
    std::uint8_t clr     = 0;
    std::uint8_t cr      = 0;
    std::uint8_t c_to_cr = 0; // the carriage return takes the new value (eltwise binary's end of a face)
};

// The full math address modifier: SrcA, SrcB, Dest and the fidelity phase counter.
struct math_addr_mod
{
    counter_step srca;
    counter_step srcb;
    dest_step dest;
    std::uint8_t fidelity_incr = 0;
    std::uint8_t fidelity_clr  = 0;
};

// A compile-time modifier, so every SETC16 it makes has constant operands.
template <std::uint8_t Index, math_addr_mod M>
inline __attribute__((always_inline)) void set_math_addr_mod()
{
    constexpr auto mod = ckernel::addr_mod_t {
        .srca     = {.incr = M.srca.incr, .clr = M.srca.clr, .cr = M.srca.cr},
        .srcb     = {.incr = M.srcb.incr, .clr = M.srcb.clr, .cr = M.srcb.cr},
        .dest     = {.incr = M.dest.incr, .clr = M.dest.clr, .cr = M.dest.cr, .c_to_cr = M.dest.c_to_cr},
        .fidelity = {.incr = M.fidelity_incr, .clr = M.fidelity_clr},
    };
    mod.set(Index);
}

// Pack address modifier: the source Y and Z counters (increment, clear).
inline __attribute__((always_inline)) void set_pack_addr_mod(
    const std::uint8_t index, const std::uint8_t y_incr, const std::uint8_t y_clr, const std::uint8_t z_incr, const std::uint8_t z_clr)
{
    ckernel::addr_mod_pack_t {.y_src = {.incr = y_incr, .clr = y_clr, .cr = 0}, .z_src = {.incr = z_incr, .clr = z_clr}}.set(index);
}

} // namespace llk::platform

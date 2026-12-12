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

// A math address modifier with the fields the FPU ops use beyond increments: Src clears, the Dest carriage return
// (cr: back to it; c_to_cr: set it to the new value) and the fidelity-phase counter.
struct math_addr_mod
{
    std::uint8_t srca_incr     = 0;
    std::uint8_t srca_clr      = 0;
    std::uint8_t srcb_incr     = 0;
    std::uint8_t srcb_clr      = 0;
    std::int16_t dest_incr     = 0;
    std::uint8_t dest_cr       = 0;
    std::uint8_t dest_c_to_cr  = 0;
    std::uint8_t fidelity_incr = 0;
    std::uint8_t fidelity_clr  = 0;
};

inline __attribute__((always_inline)) void set_math_addr_mod(const std::uint8_t index, const math_addr_mod& m)
{
    ckernel::addr_mod_t {
        .srca     = {.incr = m.srca_incr, .clr = m.srca_clr},
        .srcb     = {.incr = m.srcb_incr, .clr = m.srcb_clr},
        .dest     = {.incr = m.dest_incr, .clr = 0, .cr = m.dest_cr, .c_to_cr = m.dest_c_to_cr},
        .fidelity = {.incr = m.fidelity_incr, .clr = m.fidelity_clr}}
        .set(index);
}

// Pack address modifier: the source Y and Z counters (increment, clear).
inline __attribute__((always_inline)) void set_pack_addr_mod(
    const std::uint8_t index, const std::uint8_t y_incr, const std::uint8_t y_clr, const std::uint8_t z_incr, const std::uint8_t z_clr)
{
    ckernel::addr_mod_pack_t {.y_src = {.incr = y_incr, .clr = y_clr, .cr = 0}, .z_src = {.incr = z_incr, .clr = z_clr}}.set(index);
}

} // namespace llk::platform

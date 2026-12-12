// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Gap: the SFPU instructions llk-lib encodes itself around a vector function (the HAL has no SFPU descriptors):
// the lane control reset, and the Dest row counter steps between faces. ckernel's encoders, issued through the
// HAL's issue path (platform/issue.h), so the compiler's visibility table sees them.

#include <cstdint>

#include "llk_lib/platform/issue.h"

namespace llk::platform
{

// SFPCONFIG with mod1 1, imm 0, dest 0xF: every lane enabled, the lane config reset (1.0's _init_sfpu_config_reg).
inline __attribute__((always_inline)) void sfpu_lane_config_reset()
{
    issue<static_cast<std::uint32_t>(TT_OP_SFPCONFIG(0, 0xF, 1))>(); // opcode 0x91: past INT_MAX as an int
}

// Dest row counter: CR_D += Rows, D = CR_D (1.0's step_faces), in steps of at most 8 rows.
template <std::uint32_t Rows>
inline __attribute__((always_inline)) void sfpu_dest_step_from_base()
{
    static_assert(Rows % 8 == 0, "steps of 8 Dest rows");
    for (std::uint32_t i = 0; i < Rows / 8; i++)
    {
        issue<TT_OP_SETRWC(ckernel::p_setrwc::CLR_NONE, ckernel::p_setrwc::CR_D, 8, 0, 0, ckernel::p_setrwc::SET_D)>();
    }
}

// Dest row counter and its base back to 0 (1.0's clear_dst_reg_addr).
inline __attribute__((always_inline)) void sfpu_dest_counter_reset()
{
    issue<TT_OP_SETRWC(ckernel::p_setrwc::CLR_NONE, 0, 0, 0, 0, ckernel::p_setrwc::SET_D)>();
}

// Every row counter (A, B, Dest and the fidelity phase) to 0 (1.0's reset_counters(SET_ABD_F)).
inline __attribute__((always_inline)) void sfpu_counters_reset()
{
    issue<TT_OP_SETRWC(ckernel::p_setrwc::CLR_NONE, 0, 0, 0, 0, ckernel::p_setrwc::SET_ABD_F)>();
}

} // namespace llk::platform

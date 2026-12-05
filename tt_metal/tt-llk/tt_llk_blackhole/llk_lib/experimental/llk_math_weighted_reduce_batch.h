// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_addrmod.h"
#include "ckernel_ops.h"
#include "cmath_common.h"
#include "experimental/llk_math_sdpa_custom_mm_fidelity.h"

// Math side of the weighted head sum over a DEST batch of qk tiles, with the weights kept in SrcB. Math thread only.

namespace ckernel
{

// weighted_reduce_math_impl (with phases fidelity phases) for a DEST batch of n qk tiles, tile i into the DEST slot
// dest_slot_rows * i: the last MVMUL of every tile but the batch's last clears only SrcA, so the weights stay in SrcB.
// At one phase the first MVMUL uses ADDR_MOD_5 (SrcA +16, qk face 0 to 1), programmed here because other math reuses
// slot 5. With more phases ADDR_MOD_5 is the fidelity hold, so it uses ADDR_MOD_6, and the SFPU's dest += 2 invariant
// is restored after the batch.
template <std::uint32_t phases, std::uint32_t dest_slot_rows>
inline void _llk_math_weighted_reduce_batch_(const std::uint32_t n)
{
    constexpr std::uint32_t sum_mod = phases == 1 ? ADDR_MOD_5 : ADDR_MOD_6;
    addr_mod_t {
        .srca     = {.incr = 16},
        .srcb     = {.incr = 0},
        .dest     = {.incr = 8},
        .fidelity = {.incr = 0, .clr = phases > 1},
    }
        .set(sum_mod);
#pragma GCC unroll 1
    for (std::uint32_t i = 0; i < n; ++i)
    {
        math::reset_counters(p_setrwc::SET_ABD_F);
        TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, get_dest_buffer_base() + i * dest_slot_rows);
        _llk_math_fidelity_hold_<phases>();
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, sum_mod, 0);
        _llk_math_fidelity_hold_<phases>();
        if (i + 1 < n)
        {
            TTI_MVMUL(p_setrwc::CLR_A, 0, ADDR_MOD_3, 0);
        }
        else
        {
            TTI_MVMUL(p_setrwc::CLR_AB, 0, ADDR_MOD_3, 0);
        }
    }
    if constexpr (phases > 1)
    {
        addr_mod_t {.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
    }
}

} // namespace ckernel

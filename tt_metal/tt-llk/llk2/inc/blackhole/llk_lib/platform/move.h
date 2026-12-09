// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "llk_lib/platform/issue.h"

// Moves the HAL has no descriptor for (hal/move.h has no Transfer<SrcB, SrcA>): MOVB2A, used by reduce's scalar form
// (llk_lib/reduce.h). Ported from tt-llk's _llk_math_reduce_<REDUCE_SCALAR> (llk_math_reduce.h).
namespace llk::platform
{

/**
 * @brief MOVB2A, four rows: SrcB rows SrcBRow..SrcBRow+3 of math's current bank to SrcA rows SrcARow..SrcARow+3 of
 *        math's current bank, then the counters move by address modifier AddrMod.
 *
 * @note Both rows must be multiples of four (the four-row form); math must hold both banks.
 */
template <std::uint32_t SrcARow, std::uint32_t SrcBRow, std::uint32_t AddrMod>
inline __attribute__((always_inline)) void move_srcb_to_srca_four_rows()
{
    static_assert(SrcARow % 4 == 0 && SrcBRow % 4 == 0 && SrcARow < 64 && SrcBRow < 64, "four aligned rows of a Src bank");
    issue<TT_OP_MOVB2A(SrcARow, AddrMod, ckernel::p_movb2a::MOV_4_ROWS, SrcBRow)>();
}

} // namespace llk::platform

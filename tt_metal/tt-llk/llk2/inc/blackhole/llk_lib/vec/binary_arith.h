// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// llk-lib, vec: add, sub, mul of two Dest tiles into a third (ext.vec_binary_family; llk_lib/vec_binary.h walks the
// tiles and faces). Moved from tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_binary.h
// (calculate_sfpu_binary<false, ADD | SUB, 8, fp32 = true, DstRoundingMode::Default> and
// calculate_sfpu_binary_mul<false, MUL, 8, fp32 = true>): the same SFPI expression per datum, one SFPMAD. The FP32 Dest
// arm only (resolver/vec_binary.h refuses a 16-bit Dest): 1.0's bf16 RNE and mul's zero fix-up are not ported.
//
// Operands are addressed as 1.0 does: the Dest offset is fixed for the call (llk_lib/vec_binary.h sets it to Dest row
// 0) and each operand's tile is the SFPI load / store address, in SFPI rows (two Dest rows each), so out may be a, b
// or a third tile.

#pragma once

#include <cstdint>

#include "llk_lib/vec/common.h"
#include "resolver/vec_binary_function.h"

#ifdef LLK2_SFPU_THREAD

namespace llk::llk_lib
{

/// add / sub / mul's init: nothing of its own.
inline void vec_binary_arith_init()
{
}

/// out = a Op b on Iterations iterations from the Dest row counter on. a, b and out are SFPI row addresses (Dest rows
/// / 2) of the operands' current tiles.
template <VecBinaryFunction Op, int Iterations>
inline void vec_binary_arith_iterations(const std::uint32_t a, const std::uint32_t b, const std::uint32_t out)
{
    static_assert(Op == VecBinaryFunction::Add || Op == VecBinaryFunction::Sub || Op == VecBinaryFunction::Mul, "add, sub or mul");
    for (int d = 0; d < Iterations; d++)
    {
        sfpi::vFloat in0    = sfpi::dst_reg[a];
        sfpi::vFloat in1    = sfpi::dst_reg[b];
        sfpi::vFloat result = 0.0f;
        if constexpr (Op == VecBinaryFunction::Add)
        {
            result = in0 + in1;
        }
        else if constexpr (Op == VecBinaryFunction::Sub)
        {
            result = in0 - in1;
        }
        else
        {
            result = in0 * in1;
        }
        sfpi::dst_reg[out] = result;
        sfpi::dst_reg++;
    }
}

} // namespace llk::llk_lib

#endif // LLK2_SFPU_THREAD

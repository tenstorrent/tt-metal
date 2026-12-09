// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// llk-lib, vec: mul_scalar (llk_lib/vec/common.h has the shape of a function file).
// x * scalar, the scalar an FP32 bit pattern given at run time. Moved from
// tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_binop_with_unary.h
// (calculate_binop_with_scalar<BINOP_MODE = MUL>; 1.0's mul_unary_tile): the scalar converted once to an
// LReg, one SFPMAD per datum, no rounding step (1.0 rounds only for RSUB on a 16-bit Dest; a 16-bit Dest store keeps
// the high half, as 1.0's does). 1.0's SUB / DIV / RSUB modes are not ported (not used by the model).

#pragma once

#include <cstdint>

#include "llk_lib/vec/common.h"

#ifdef LLK2_SFPU_THREAD

namespace llk::llk_lib
{

/// mul_scalar's part of vec_configure: nothing of its own. Fast and Fp32 are not read.
template <bool Fast, bool Fp32>
inline void vec_mul_scalar_init()
{
}

/// x * scalar on Iterations iterations; the scalar is an FP32 bit pattern. One form: Fast and Fp32 are not read.
template <bool Fast, bool Fp32, int Iterations>
inline void vec_mul_scalar_iterations(std::uint32_t scalar_bits)
{
    const sfpi::vFloat parameter = vec_float_of(scalar_bits);
    for (int d = 0; d < Iterations; d++)
    {
        sfpi::vFloat val = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = val * parameter;
        sfpi::dst_reg++;
    }
}

} // namespace llk::llk_lib

#endif // LLK2_SFPU_THREAD

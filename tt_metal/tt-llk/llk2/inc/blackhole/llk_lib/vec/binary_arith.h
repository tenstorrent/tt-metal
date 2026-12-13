// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// llk-lib, vec: add, sub, mul of two Dest tiles into a third (ext.vec_binary_family; llk_lib/vec_binary.h walks the
// tiles and faces). Moved from tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_binary.h
// (calculate_sfpu_binary<false, ADD | SUB, 8, fp32 = true, DstRoundingMode::Default> and
// calculate_sfpu_binary_mul<false, MUL, 8, fp32 = true | false>): the same SFPI expression per datum, one SFPMAD.
// add / sub: the FP32 Dest arm only (resolver/vec_binary.h refuses a 16-bit Dest; their DstRoundingMode arm is not
// ported). mul: both arms; with a 16-bit (BF16) Dest, 1.0's software RNE to bf16 (float32_to_bf16_rne,
// ckernel_sfpu_conversions.h) and its zero fix-up (0 * x = x * 0 = +0, as the FPU's bf16 multiply), expression for
// expression (llk-regen unit u05-sfpu-scalar).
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

/// 1.0's float32_to_bf16_rne (ckernel_sfpu_conversions.h): round an FP32 value to the nearest bf16, ties to even, in
/// the high 16 bits of an FP32 word (the low 16 cleared), on the integer pattern.
sfpi_inline sfpi::vFloat vec_float32_to_bf16_rne(sfpi::vFloat in)
{
    sfpi::vUInt bits = sfpi::as<sfpi::vUInt>(in);
    sfpi::vUInt lsb  = (bits >> 16) & 1; // the bf16 mantissa's LSB: the tie goes to even
    bits             = bits + 0x7fffU + lsb;
    bits             = bits & 0xFFFF0000U;
    return sfpi::as<sfpi::vFloat>(bits);
}

/// out = a Op b on Iterations iterations from the Dest row counter on. a, b and out are SFPI row addresses (Dest rows
/// / 2) of the operands' current tiles. DestFp32 false (mul only): the result is rounded to bf16 as 1.0 does.
template <VecBinaryFunction Op, int Iterations, bool DestFp32 = true>
inline void vec_binary_arith_iterations(const std::uint32_t a, const std::uint32_t b, const std::uint32_t out)
{
    static_assert(Op == VecBinaryFunction::Add || Op == VecBinaryFunction::Sub || Op == VecBinaryFunction::Mul, "add, sub or mul");
    static_assert(DestFp32 || Op == VecBinaryFunction::Mul, "a 16-bit Dest: mul only (add / sub's rounding arm is not ported)");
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
            if constexpr (!DestFp32)
            {
                // 1.0's calculate_sfpu_binary_mul<..., is_fp32_dest_acc_en = false>: software RNE, then 0 * x = x * 0 = 0
                result = vec_float32_to_bf16_rne(result);
                v_if (in0 == 0 || in1 == 0)
                {
                    result = 0.0f;
                }
                v_endif;
            }
        }
        sfpi::dst_reg[out] = result;
        sfpi::dst_reg++;
    }
}

} // namespace llk::llk_lib

#endif // LLK2_SFPU_THREAD

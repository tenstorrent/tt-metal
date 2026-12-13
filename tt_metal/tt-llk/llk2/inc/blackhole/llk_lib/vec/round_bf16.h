// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// llk-lib, vec: round_bf16 (llk_lib/vec/common.h has the shape of a function file).
// Every FP32 datum of a 32-bit Dest rounded to bf16, nearest even, kept as FP32 with its low 16 bits zero: LLK 1.0's
// Float32 -> Float16_b typecast (typecast_tile<Float32, Float16_b>). Moved from
// tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_typecast.h (calculate_typecast_fp32_to_fp16b,
// init_typecast_fp32_to_fp16b), instruction for instruction, the same registers:
//   L1 = x; L0 = (L1 >> 16) & 1; L1 += 0x7fff; L1 += L0; L1 &= 0xffff0000; store L1 as FP32
// with Prgm0 (L12) = 1, Prgm1 (L13) = 0x7fff, Prgm2 (L14) = 0xffff0000. Integer arithmetic on the bits: no denormal
// flush, -0.0 stays -0.0, a NaN whose rounding carries into the sign wraps exactly as in 1.0. The packer then writes
// the high halves as Float16_b exactly.
//
// The load holds the row counter (addr_mod_hold, 1.0's ADDR_MOD_7); the store steps it one iteration
// (vec_addr_mod_step, 1.0's ADDR_MOD_6 with its dest += 2), which this init programs. One form, 32-bit Dest only.

#pragma once

#include <cstdint>

#include "llk_lib/math_common.h"
#include "llk_lib/vec/common.h"

#ifdef LLK2_SFPU_THREAD

namespace llk::llk_lib
{

/// round_bf16's part of vec_configure: the three integer constants and the stepping store. Fast is not read.
template <bool Fast, bool Fp32>
inline void vec_round_bf16_init()
{
    static_assert(Fp32, "round_bf16: a 32-bit Dest only (the FP32 store keeps the rounded word)");
    sfpi::vConstIntPrgm0 = 1;
    sfpi::vConstIntPrgm1 = 0x7fff;
    sfpi::vConstIntPrgm2 = 0xffff0000;
    set_addr_mod<vec_addr_mod_step, counter_stay, counter_stay, counter_step {.incr = vec_rows_per_iteration_step}>();
}

/// x rounded to bf16 (nearest even) in place, on Iterations iterations. One form: Fast is not read.
template <bool Fast, bool Fp32, int Iterations>
inline void vec_round_bf16_iterations()
{
#pragma GCC unroll 0
    for (int d = 0; d < Iterations; d++)
    {
        TTI_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, addr_mod_hold, 0);
        TTI_SFPSHFT((-16) & 0xFFF, p_sfpu::LREG1, p_sfpu::LREG0, 5);                // L0 = L1 >> 16
        TTI_SFPAND(0, p_sfpu::LREG12, p_sfpu::LREG0, 0);                            // L0 &= 1
        TTI_SFPIADD(0, p_sfpu::LREG13, p_sfpu::LREG1, sfpi::SFPIADD_MOD1_CC_NONE);  // L1 += 0x7fff
        TTI_SFPIADD(0, p_sfpu::LREG0, p_sfpu::LREG1, sfpi::SFPIADD_MOD1_CC_NONE);   // L1 += L0
        TTI_SFPAND(0, p_sfpu::LREG14, p_sfpu::LREG1, 0);                            // L1 &= 0xffff0000
        TTI_SFPSTORE(p_sfpu::LREG1, InstrModLoadStore::FP32, vec_addr_mod_step, 0);
    }
}

} // namespace llk::llk_lib

#endif // LLK2_SFPU_THREAD

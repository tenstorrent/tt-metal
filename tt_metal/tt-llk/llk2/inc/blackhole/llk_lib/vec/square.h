// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// llk-lib, vec: square (llk_lib/vec/common.h has the shape of a function file).
// x * x. Moved from tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_square.h (calculate_square,
// square_init), expression for expression: two iterations' rows per pass, one SFPMUL per datum.
//
// The paired store. Each pass loads rows r and r + 2 (dst_reg[0], dst_reg[1]), stores both, and the second store
// steps the Dest row counter by 4 rows (two iterations) through the stepping address modifier slot
// (vec_addr_mod_step). 1.0 reprograms ADDR_MOD_6 to += 4 inside every call and restores += 2 at its end; here the
// slot is the function's for the duration of the call: vec_square_init programs it to += 4, and every function that
// steps through the slot programs it again in its own init (vec_configure runs it in front of every call), so
// nothing is restored.

#pragma once

#include <cstdint>

#include "llk_lib/math_common.h"
#include "llk_lib/vec/common.h"

#ifdef LLK2_SFPU_THREAD

namespace llk::llk_lib
{

/// Dest rows one pass of square covers: two iterations.
inline constexpr std::uint32_t vec_square_rows_per_pass = 2 * vec_rows_per_iteration_step;

/// fp32 -> bf16 round-to-nearest-even ("bits + 0x7fff + lsb") for a value that goes straight to a 16-bit Dest store
/// (1.0's float32_to_bf16_rne_for_16b_store). The low 16 bits are left unspecified: the 16-bit SFPSTORE keeps only
/// the high half. Needs vec_square_init's Prgm0 (1) and Prgm1 (0x7fff).
sfpi_inline sfpi::vFloat vec_square_bf16_rne_for_16b_store(sfpi::vFloat in)
{
    sfpi::vUInt bits = sfpi::as<sfpi::vUInt>(in);
    sfpi::vUInt lsb  = (bits >> 16) & sfpi::as<sfpi::vUInt>(sfpi::vConstIntPrgm0);
    bits             = bits + sfpi::as<sfpi::vUInt>(sfpi::vConstIntPrgm1) + lsb;
    return sfpi::as<sfpi::vFloat>(bits);
}

/// square's part of vec_configure: the rounding constants of the 16-bit Dest arm (Prgm0 = 1, Prgm1 = 0x7fff, as 1.0's
/// square_init) and the paired store's step (vec_addr_mod_step: += 4 rows). Fast and Fp32 are not read.
template <bool Fast, bool Fp32>
inline void vec_square_init()
{
    sfpi::vConstIntPrgm0 = 1;
    sfpi::vConstIntPrgm1 = 0x7fff;
    set_addr_mod<vec_addr_mod_step, counter_stay, counter_stay, counter_step {.incr = vec_square_rows_per_pass}>();
}

/// x * x on Iterations iterations, two per pass. One form: Fast is not read. A 16-bit Dest rounds to bf16 (nearest
/// even) before the store, as 1.0 does.
template <bool Fast, bool Fp32, int Iterations>
inline void vec_square_iterations()
{
    static_assert(Iterations % 2 == 0, "square runs Dest rows in pairs of iterations");
#pragma GCC unroll 4
    for (int d = 0; d < Iterations; d += 2)
    {
        sfpi::vFloat v0 = sfpi::dst_reg[0];
        sfpi::vFloat v1 = sfpi::dst_reg[1];
        sfpi::vFloat r0 = v0 * v0;
        sfpi::vFloat r1 = v1 * v1;
        if constexpr (!Fp32)
        {
            r0 = vec_square_bf16_rne_for_16b_store(r0);
            r1 = vec_square_bf16_rne_for_16b_store(r1);
        }
        sfpi::dst_reg[0]                          = r0;
        sfpi::dst_reg[1].mode(vec_addr_mod_step) = r1;
    }
}

} // namespace llk::llk_lib

#endif // LLK2_SFPU_THREAD

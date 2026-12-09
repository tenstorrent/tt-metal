// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// llk-lib, vec: the Bf16 accuracy of exp and silu on a 32-bit Dest (VecAccuracy::Bf16, ext.vec_accuracy_modifier).
//
// A 32-bit Dest normally gets each function's fp32 arithmetic. VecAccuracy::Bf16 asks for the 16-bit Dest's
// arithmetic instead, run on the 32-bit Dest with the fp32 result stored unrounded: bf16-accurate (max 1 bf16 ULP),
// fewer instructions. Two functions have it, both in their exact form:
//
//   exp   the replayed exp_21f body (vec_exp_21f_replayed<Scaled, Fp32 = true>): the 15 instructions of the 16-bit
//         Dest's body without the final SFP_STOCH_RND. Init: vec_exp_init<false> (L12 = 1/ln2, L13 = c2, the
//         stepping address modifier). LLK 1.0: _sfpu_exp_21f_bf16_tti_<false, true, true, 8> with ps_sdpa3's kernel-
//         local ps_exp21_init_ (qwen-investigation ps_sdpa3_compute.cpp:51-76, PS3_EXP21=1), which loads the same
//         L12 / L13 by raw TTI_SFPLOADI / TTI_SFPCONFIG; here that init is the op's own configure.
//   silu  x * sigmoid(x) with the sigmoid's bf16 arm: exp_21f (fp32, c0..c2 hoisted into LRegs, 1/ln2 from Prgm1)
//         and one Newton reciprocal step (Prgm0 = 2.0), the product stored unrounded. Init: vec_silu_init (Prgm0, Prgm1).
//         LLK 1.0: qwen-investigation pg_sfpu_fast.h calculate_fast_silu<8>, which has no init of its own and reads
//         the Prgm0 / Prgm1 that silu_tile_init left behind (a coupling to whatever SFPU op ran last). Here the init
//         runs in front of every call (vec_configure), so no other op's constants can reach it.
//
// vec_configure / vec_function_face (llk_lib/vec.h) call vec_bf16_accuracy_init / vec_bf16_accuracy_face when the
// Plan's accuracy is Bf16; the Resolver (resolver/vec.h: vec_has_accuracy) refuses it for anything else.

#pragma once

#include <cstdint>

#include "llk_lib/vec/common.h"
#include "llk_lib/vec/exp.h"
#include "llk_lib/vec/sigmoid.h"
#include "llk_lib/vec/silu.h"
#include "resolver/vec_function.h"

#ifdef LLK2_SFPU_THREAD

namespace llk::llk_lib
{

/// silu's Bf16 arm on Iterations iterations: x * sigmoid(x), the sigmoid's exp_21f and one Newton step, on a 32-bit
/// Dest, stored unrounded. Needs vec_silu_init (Prgm0 = 2.0, Prgm1 = 1/ln2). The fp32 exp's constants are not read
/// by this arm (0.0f, folded away), as in LLK 1.0's calculate_fast_silu.
template <int Iterations>
inline void vec_silu_bf16_iterations()
{
    // exp_21f's constants, loaded once and kept in LRegs for the whole loop.
    sfpi::vFloat c0 = vec_exp_21f_c0, c1 = vec_exp_21f_c1, c2 = vec_exp_21f_c2;
#pragma GCC unroll 8
    for (int d = 0; d < Iterations; d++)
    {
        sfpi::vFloat x   = sfpi::dst_reg[0];
        sfpi::vFloat s   = vec_sigmoid_value<false /*Fp32: the bf16 arm*/>(x, c0, c1, c2, 0.0f, 0.0f, 0.0f);
        sfpi::dst_reg[0] = x * s; // the 32-bit Dest keeps the fp32 product: no rounding to bf16
        sfpi::dst_reg++;
    }
}

/// The Bf16 accuracy's part of vec_configure: the init of the 16-bit Dest's body of function F.
template <VecFunction F>
inline void vec_bf16_accuracy_init()
{
    static_assert(F == VecFunction::Exp || F == VecFunction::Silu, "Bf16 accuracy: exp and silu only");
    if constexpr (F == VecFunction::Exp)
    {
        vec_exp_init<false /*Fp32: the 16-bit Dest's constants*/>();
    }
    else
    {
        vec_silu_init<false, true>();
    }
}

/// The Bf16 accuracy's body of function F on one face (Iterations iterations from the Dest row counter on). exp's
/// scale is a bf16 pattern, multiplied in when Scaled.
template <VecFunction F, bool Scaled, int Iterations>
inline void vec_bf16_accuracy_face([[maybe_unused]] const std::uint16_t scale_bf16)
{
    static_assert(F == VecFunction::Exp || F == VecFunction::Silu, "Bf16 accuracy: exp and silu only");
    if constexpr (F == VecFunction::Exp)
    {
        vec_exp_21f_replayed<Scaled, true /*Fp32: no bf16 rounding*/, Iterations>(scale_bf16);
    }
    else
    {
        vec_silu_bf16_iterations<Iterations>();
    }
}

} // namespace llk::llk_lib

#endif // LLK2_SFPU_THREAD

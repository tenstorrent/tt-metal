// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// llk-lib, vec: relu (llk_lib/vec/common.h has the shape of a function file).
// max(x, 0) as LLK 1.0's relu_tile computes it: moved from
// tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_relu.h _relu_min_impl_ (the float branch) with
// _relu_min_<vFloat>(0u), threshold +0.0, expression for expression.
//
// Only the lanes below the threshold are stored (0.0); every other datum keeps its Dest bits. That is what makes it
// differ from relu_max(+inf), which stores every lane through SFPSWAP: positive fp32 denormals keep their bits here
// (the SFPU's load flushes them, but they are never stored back), and so do NaNs (llk-regen U09 TI-3).
// The compare is SFPI's float less-than, so -0.0 and the negative denormals take the store, as in 1.0.

#pragma once

#include <cstdint>

#include "llk_lib/vec/common.h"

#ifdef LLK2_SFPU_THREAD

namespace llk::llk_lib
{

/// max(x, 0) on Iterations iterations, storing only the negative lanes. One form: Fast and Fp32 are not read.
template <bool Fast, bool Fp32, int Iterations>
inline void vec_relu_iterations()
{
    const sfpi::vFloat threshold = 0.0f;
    for (int d = 0; d < Iterations; d++)
    {
        sfpi::vFloat a = sfpi::dst_reg[0];
        v_if (a < threshold)
        {
            sfpi::dst_reg[0] = threshold;
        }
        v_endif;
        sfpi::dst_reg++;
    }
}

/// relu's part of vec_configure: nothing of its own (1.0's relu_min init programs nothing either). Fast and Fp32 are
/// not read.
template <bool Fast, bool Fp32>
inline void vec_relu_init()
{
}

} // namespace llk::llk_lib

#endif // LLK2_SFPU_THREAD

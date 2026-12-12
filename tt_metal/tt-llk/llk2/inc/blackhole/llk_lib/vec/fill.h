// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// vec_fill: every datum of the region set to one scalar (an FP32 bit pattern; a 16-bit Dest keeps its high half).
// 1.0's fill_tile (a float) and fill_tile_bitcast (its bits) are both this. Forms: Exact. Regions: All, LeftFaces.

#include <cstdint>

#include "llk_lib/vec/common.h"

namespace llk::llk_lib
{

template <>
struct vec_function<VecFunction::Fill>
{
    template <vec_params P>
    static void init()
    {
    }

#if LLK2_SFPU_THREAD
    template <vec_params P, class Loop>
    __attribute__((always_inline)) static void face(const Loop loop, const std::uint32_t value)
    {
        const sfpi::vFloat v = vec_scalar(value);
        loop([&]() __attribute__((always_inline)) { sfpi::dst_reg[0] = v; });
    }
#endif
};

} // namespace llk::llk_lib

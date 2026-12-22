// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include <type_traits>
#include <utility>

#include "llk_math_eltwise_sfpu_common.h"

template <ckernel::trisc::DstTileShape TILE_SHAPE = ckernel::trisc::DstTileShape::Tile32x32, typename Callable, typename... Args>
inline void _llk_math_eltwise_binary_sfpu_params_(
    Callable&& sfpu_func,
    std::uint32_t dst_index_in0,
    std::uint32_t dst_index_in1,
    std::uint32_t dst_index_out,
    VectorMode vector_mode = VectorMode::RC,
    Args&&... args)
{
    _llk_math_eltwise_sfpu_start_<TILE_SHAPE>(0);
    if constexpr (std::is_invocable_v<Callable, std::uint32_t, std::uint32_t, std::uint32_t, VectorMode, Args...>)
    {
        // The kernel walks the selected faces itself, so it records its body once per call instead of once per face.
        std::forward<Callable>(sfpu_func)(dst_index_in0, dst_index_in1, dst_index_out, vector_mode, std::forward<Args>(args)...);
    }
    else
    {
        _llk_math_eltwise_sfpu_apply_vector_mode_(
            std::forward<Callable>(sfpu_func), vector_mode, dst_index_in0, dst_index_in1, dst_index_out, std::forward<Args>(args)...);
    }
    _llk_math_eltwise_sfpu_done_();
}

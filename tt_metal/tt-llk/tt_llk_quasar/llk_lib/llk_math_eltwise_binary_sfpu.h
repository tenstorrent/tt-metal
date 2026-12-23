// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include <type_traits>
#include <utility>

#include "llk_math_eltwise_sfpu_common.h"

/**
 * @brief Dispatches a binary SFPU kernel, selecting the contract from the kernel signature.
 *
 * Sets the DEST section base to tile 0, runs the kernel, then signals SFPU done. Two kernel contracts are supported,
 * chosen at compile time with @c std::is_invocable_v:
 *  - Per-face kernel: @c f(in0, in1, out, args...) processes one face. The wrapper calls it once per face selected by
 *    @p vector_mode and advances the face pointer between calls.
 *  - Face-walking kernel: @c f(in0, in1, out, VectorMode, args...) takes a 4th @c VectorMode argument. The wrapper
 *    calls it exactly once and forwards @p vector_mode; the kernel must walk every selected face and advance the
 *    face pointer itself, otherwise only one face is processed.
 *
 * @note A callable invocable with @c VectorMode is called once and walks the faces; any other callable is called once
 *       per face. A generic lambda, or a per-face kernel that takes @c VectorMode for another reason, is invocable with
 *       it and so takes the single-call path.
 *
 * @tparam TILE_SHAPE: Dest tile shape used when setting the tile-zero destination base.
 * @tparam Callable: Callable type matching one of the two kernel contracts above.
 * @tparam Args: Any extra arguments forwarded verbatim to @p sfpu_func.
 *
 * @param sfpu_func: Binary SFPU kernel, per-face or face-walking (@c calculate_sfpu_binary is face-walking).
 * @param dst_index_in0: DEST tile index for the first input operand.
 * @param dst_index_in1: DEST tile index for the second input operand.
 * @param dst_index_out: DEST tile index that receives the result.
 * @param vector_mode: Faces to process: R (faces 0 and 1), C (faces 0 and 2), RC (all 4, default), or one face.
 *                     Forwarded to the kernel only when it is face-walking.
 * @param args: Extra arguments forwarded to @p sfpu_func after the tile indices (and @c VectorMode).
 */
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

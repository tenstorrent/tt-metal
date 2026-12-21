// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include <utility>

#include "llk_math_eltwise_sfpu_common.h"

/**
 * @brief Run a binary SFPU kernel on Dest tiles, over the faces the vector mode selects.
 *
 * Sets the Dest section base to tile 0; the kernel turns the tile indices into offsets from it.
 *
 * @tparam TILE_SHAPE: Destination tile shape that sizes a tile. The default, DstTileShape::Recorded, is the stride the
 *         last math init recorded. The kernel must turn its indices into offsets with the same shape. A kernel that
 *         takes @ref ckernel::trisc::Tile32x32Only gets 32x32 tiles instead, see @ref sfpu_kernel_dst_tile_shape.
 * @tparam Callable: Type of the per-face SFPU kernel
 * @tparam Args: Argument types forwarded to the kernel
 * @param sfpu_func: SFPU kernel, called once per selected face with the three tile indices
 * @param dst_index_in0: Dest tile index of the first operand
 * @param dst_index_in1: Dest tile index of the second operand
 * @param dst_index_out: Dest tile index that receives the result
 * @param vector_mode: Faces to process, see @ref _llk_math_eltwise_sfpu_apply_vector_mode_
 * @param args: Arguments forwarded to sfpu_func after the tile indices
 * @note Call @ref _llk_math_eltwise_sfpu_init_ and the kernel's own init before this function.
 */
template <ckernel::trisc::DstTileShape TILE_SHAPE = ckernel::trisc::DstTileShape::Recorded, typename Callable, typename... Args>
inline void _llk_math_eltwise_binary_sfpu_params_(
    Callable&& sfpu_func,
    std::uint32_t dst_index_in0,
    std::uint32_t dst_index_in1,
    std::uint32_t dst_index_out,
    VectorMode vector_mode = VectorMode::RC,
    Args&&... args)
{
    constexpr ckernel::trisc::DstTileShape tile_shape = sfpu_kernel_dst_tile_shape<TILE_SHAPE, Callable, std::uint32_t, std::uint32_t, std::uint32_t, Args...>;
    _llk_math_eltwise_sfpu_start_<tile_shape>(0);
    _llk_math_eltwise_sfpu_apply_vector_mode_<tile_shape>(
        std::forward<Callable>(sfpu_func), vector_mode, dst_index_in0, dst_index_in1, dst_index_out, std::forward<Args>(args)...);
    _llk_math_eltwise_sfpu_done_();
}

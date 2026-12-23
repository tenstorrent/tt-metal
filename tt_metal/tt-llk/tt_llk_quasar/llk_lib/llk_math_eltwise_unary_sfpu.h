// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include <utility>

#include "ckernel_sfpu.h"
#include "ckernel_trisc_common.h"
#include "llk_defs.h"
#include "llk_math_eltwise_sfpu_common.h"

/**
 * @brief Run a unary SFPU kernel in place on one Dest tile, over the faces the vector mode selects.
 *
 * @tparam TILE_SHAPE: Destination tile shape that locates and sizes the tile. The default, DstTileShape::Recorded, is
 *         the stride the last math init recorded, so dst_index names the tile a datacopy or FPU op put there. A kernel
 *         that takes @ref ckernel::trisc::Tile32x32Only gets a 32x32 tile instead, see @ref sfpu_kernel_dst_tile_shape.
 * @tparam Callable: Type of the per-face SFPU kernel
 * @tparam Args: Argument types forwarded to the kernel
 * @param sfpu_func: SFPU kernel, called once per selected face
 * @param dst_index: Tile index into the destination register
 * @param vector_mode: Faces to process, see @ref _llk_math_eltwise_sfpu_apply_vector_mode_
 * @param args: Arguments forwarded to sfpu_func
 * @note Call @ref _llk_math_eltwise_sfpu_init_ and the kernel's own init before this function.
 */
template <ckernel::trisc::DstTileShape TILE_SHAPE = ckernel::trisc::DstTileShape::Recorded, typename Callable, typename... Args>
inline void _llk_math_eltwise_unary_sfpu_params_(Callable&& sfpu_func, std::uint32_t dst_index, VectorMode vector_mode = VectorMode::RC, Args&&... args)
{
    constexpr ckernel::trisc::DstTileShape tile_shape = sfpu_kernel_dst_tile_shape<TILE_SHAPE, Callable, Args...>;
    _llk_math_eltwise_sfpu_start_<tile_shape>(dst_index);

    _llk_math_eltwise_sfpu_apply_vector_mode_<tile_shape>(std::forward<Callable>(sfpu_func), vector_mode, std::forward<Args>(args)...);

    _llk_math_eltwise_sfpu_done_();
}

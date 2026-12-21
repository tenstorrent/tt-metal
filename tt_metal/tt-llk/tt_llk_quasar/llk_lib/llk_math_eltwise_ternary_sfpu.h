// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include <type_traits>
#include <utility>

#include "ckernel_addrmod.h"
#include "ckernel_sfpu.h"
#include "ckernel_trisc_common.h"
#include "llk_defs.h"
#include "llk_math_eltwise_sfpu_common.h"

/**
 * @brief Initializes shared SFPU state for ternary element-wise operations.
 *
 * Programs ADDR_MOD_7 with dest.incr=0 via the common SFPU init. For
 * @c SfpuType::where it also programs ADDR_MOD_6 (dest.incr=2), which the
 * replayed where body stores through; other ternary ops get no extra state here.
 *
 * @tparam sfpu_op  The ternary SFPU operation type (e.g. @c SfpuType::where).
 */
template <SfpuType sfpu_op>
inline void _llk_math_eltwise_ternary_sfpu_init_()
{
    _llk_math_sfpu_init_();
    if constexpr (sfpu_op == SfpuType::where)
    {
        // The replayed where body stores through ADDR_MOD_6 (dest.incr=2: one SFP-row pair per store).
        ckernel::addr_mod_t {.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ckernel::ADDR_MOD_6);
    }
}

/**
 * @brief Dispatches a ternary SFPU kernel, selecting the contract from the kernel signature.
 *
 * Sets the DEST section base to tile 0, runs the kernel, then signals SFPU done. Two kernel
 * contracts are supported, chosen at compile time with @c std::is_invocable_v:
 *  - Per-face kernel: @c f(in0, in1, in2, out, args...) processes one face. The wrapper calls it once per
 *    face selected by @p vector_mode and advances the face pointer between calls.
 *  - Face-walking kernel: @c f(in0, in1, in2, out, VectorMode, args...) takes a 5th @c VectorMode argument.
 *    The wrapper calls it exactly once and forwards @p vector_mode; the kernel must walk every selected face
 *    and advance the face pointer itself, otherwise only one face is processed.
 *
 * A kernel that takes @c VectorMode for any other reason is treated as face-walking.
 *
 * @tparam TILE_SHAPE: Dest tile shape that sizes a tile. The default, DstTileShape::Recorded, is the stride the last math
 *         init recorded. The kernel must turn its indices into offsets with the same shape. A per-face kernel that
 *         takes @ref ckernel::trisc::Tile32x32Only gets 32x32 tiles instead, see @ref sfpu_kernel_dst_tile_shape.
 * @tparam Callable: Callable type matching one of the two kernel contracts above.
 * @tparam Args: Any extra arguments forwarded verbatim to @p sfpu_func.
 *
 * @param sfpu_func: Ternary SFPU kernel, per-face or face-walking (@c calculate_where<DataFormat::Float32, false> is face-walking).
 * @param dst_index_in0: DEST tile index for the first input operand (e.g. condition).
 * @param dst_index_in1: DEST tile index for the second input operand (e.g. true_val).
 * @param dst_index_in2: DEST tile index for the third input operand (e.g. false_val).
 * @param dst_index_out: DEST tile index that receives the result.
 * @param vector_mode: Faces to process, see @ref _llk_math_eltwise_sfpu_apply_vector_mode_ (RC is the default).
 *                     Forwarded to the kernel only when it is face-walking.
 * @param args: Extra arguments forwarded to @p sfpu_func after the tile indices (and @c VectorMode).
 */
template <ckernel::trisc::DstTileShape TILE_SHAPE = ckernel::trisc::DstTileShape::Recorded, typename Callable, typename... Args>
inline void _llk_math_eltwise_ternary_sfpu_params_(
    Callable&& sfpu_func,
    std::uint32_t dst_index_in0,
    std::uint32_t dst_index_in1,
    std::uint32_t dst_index_in2,
    std::uint32_t dst_index_out,
    VectorMode vector_mode = VectorMode::RC,
    Args&&... args)
{
    _llk_math_eltwise_sfpu_start_<TILE_SHAPE>(0);
    if constexpr (std::is_invocable_v<Callable, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, VectorMode, Args...>)
    {
        // The kernel walks the selected faces itself, so it records its body once per call instead of once per face.
        std::forward<Callable>(sfpu_func)(dst_index_in0, dst_index_in1, dst_index_in2, dst_index_out, vector_mode, std::forward<Args>(args)...);
    }
    else
    {
        constexpr ckernel::trisc::DstTileShape tile_shape =
            sfpu_kernel_dst_tile_shape<TILE_SHAPE, Callable, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, Args...>;
        _llk_math_eltwise_sfpu_apply_vector_mode_<tile_shape>(
            std::forward<Callable>(sfpu_func), vector_mode, dst_index_in0, dst_index_in1, dst_index_in2, dst_index_out, std::forward<Args>(args)...);
    }
    _llk_math_eltwise_sfpu_done_();
}

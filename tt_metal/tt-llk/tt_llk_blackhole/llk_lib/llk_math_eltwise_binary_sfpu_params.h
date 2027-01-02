// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include <type_traits>
#include <utility>

#include "llk_math_eltwise_binary_sfpu.h"
#include "llk_math_eltwise_sfpu_common.h"

namespace llk::sfpu::detail
{
// True for functors with a setup(in0, in1, out) member; see _llk_math_eltwise_binary_sfpu_params_.
template <typename F, typename = void>
inline constexpr bool has_setup = false;
template <typename F>
inline constexpr bool has_setup<F, std::void_t<decltype(std::declval<F>().setup(0u, 0u, 0u))>> = true;
} // namespace llk::sfpu::detail

/**
 * @brief Run @p sfpu_func as a complete SFPU calculation, over the Dest region @p vector_mode selects.
 *
 * RC, R and C call @p sfpu_func once per face of their region, through @ref llk::sfpu::walk_faces. None and
 * RC_custom call it once, for functors that walk Dest themselves.
 *
 * A functor may split off work that does not depend on the face: setup(in0, in1, out) then runs once, before the
 * walk, and face(in0, in1, out) once per face.
 */
template <typename Callable, typename... Args>
__attribute__((always_inline)) inline void _llk_math_eltwise_binary_sfpu_params_(
    Callable&& sfpu_func,
    std::uint32_t dst_index_in0,
    std::uint32_t dst_index_in1,
    std::uint32_t dst_index_out,
    VectorMode vector_mode = VectorMode::RC,
    Args&&... args)
{
    constexpr bool has_setup = llk::sfpu::detail::has_setup<Callable>;
    const auto face          = [&]() __attribute__((always_inline))
    {
        if constexpr (has_setup)
        {
            sfpu_func.face(dst_index_in0, dst_index_in1, dst_index_out, args...);
        }
        else
        {
            sfpu_func(dst_index_in0, dst_index_in1, dst_index_out, args...);
        }
    };

    if constexpr (has_setup)
    {
        if (vector_mode == VectorMode::RC || vector_mode == VectorMode::R || vector_mode == VectorMode::C)
        {
            sfpu_func.setup(dst_index_in0, dst_index_in1, dst_index_out);
        }
    }

    if (vector_mode == VectorMode::RC)
    {
        llk::sfpu::walk_faces<llk::sfpu::detail::legacy_shape<VectorMode::RC>()>(0, face);
    }
    else if (vector_mode == VectorMode::R)
    {
        llk::sfpu::walk_faces<llk::sfpu::detail::legacy_shape<VectorMode::R>()>(0, face);
    }
    else if (vector_mode == VectorMode::C)
    {
        llk::sfpu::walk_faces<llk::sfpu::detail::legacy_shape<VectorMode::C>()>(0, face);
    }
    else
    {
        llk::sfpu::CalculationScope scope(0);
        std::forward<Callable>(sfpu_func)(dst_index_in0, dst_index_in1, dst_index_out, std::forward<Args>(args)...);
    }
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>
#include <utility>

#include "ckernel_sfpu.h"
#include "llk_assert.h"
#include "llk_defs.h"
#include "llk_math_common.h"
#include "llk_sfpu_types.h"
#include "sfpu/common.h"
#include "sfpu/traverse.h"
#include "tensor_shape.h"

/**
 * Legacy SFPU entry points, kept for callers that have not moved to TensorShape yet.
 */

namespace llk::sfpu::detail
{

/**
 * @brief The Dest region a legacy SFPU call walks.
 *
 * @tparam Mode: Faces to walk: RC all four, R faces 0 and 1, C faces 0 and 2, any other mode face 0
 * @tparam Iterations: Vectors per face, 1 to 8. Every 2 are a band of DEST_VECTOR_ROWS rows of all columns; an odd count
 *         ends on the even columns of its last band, so it walks a one-column face.
 */
template <VectorMode Mode, int Iterations = 8>
constexpr ckernel::TensorShape legacy_shape()
{
    static_assert(Iterations >= 1 && Iterations <= 8, "a face is 1 to 8 iterations");

    constexpr int face_r_dim      = DEST_VECTOR_ROWS * ((Iterations + 1) / 2);
    constexpr int face_c_dim      = Iterations % 2 == 0 ? ckernel::MAX_FACE_C_DIM : 1;
    constexpr int num_faces_r_dim = Mode == VectorMode::RC || Mode == VectorMode::C ? ckernel::MAX_NUM_FACES_R_DIM : 1;
    constexpr int num_faces_c_dim = Mode == VectorMode::RC || Mode == VectorMode::R ? ckernel::MAX_NUM_FACES_C_DIM : 1;

    return ckernel::make_tensor_shape(face_r_dim, face_c_dim, num_faces_r_dim, num_faces_c_dim);
}

/**
 * @brief Call @p functor with @ref legacy_shape for a runtime @p vector_mode, as a std::integral_constant.
 *
 * @p functor reads the shape as `decltype(shape)::value`.
 */
template <int Iterations = 8, typename Functor>
__attribute__((always_inline)) inline void with_legacy_shape(const VectorMode vector_mode, Functor&& functor)
{
    if (vector_mode == VectorMode::RC)
    {
        functor(std::integral_constant<ckernel::TensorShape, legacy_shape<VectorMode::RC, Iterations>()> {});
    }
    else if (vector_mode == VectorMode::R)
    {
        functor(std::integral_constant<ckernel::TensorShape, legacy_shape<VectorMode::R, Iterations>()> {});
    }
    else if (vector_mode == VectorMode::C)
    {
        functor(std::integral_constant<ckernel::TensorShape, legacy_shape<VectorMode::C, Iterations>()> {});
    }
    else
    {
        functor(std::integral_constant<ckernel::TensorShape, legacy_shape<VectorMode::None, Iterations>()> {});
    }
}

} // namespace llk::sfpu::detail

/// Legacy name of @ref llk::sfpu::calculation_start.
inline void _llk_math_eltwise_sfpu_start_(const std::uint32_t dst_index)
{
    llk::sfpu::calculation_start(dst_index);
}

/// Legacy name of @ref llk::sfpu::calculation_end.
inline void _llk_math_eltwise_sfpu_done_()
{
    llk::sfpu::calculation_end();
}

/// Legacy name of @ref llk::sfpu::step_faces over one face.
inline void _llk_math_eltwise_sfpu_inc_dst_face_addr_()
{
    llk::sfpu::step_faces<1>();
}

/// Legacy name of @ref llk::sfpu::assert_dest_index_valid.
template <ckernel::DstSync Dst>
inline void _llk_math_eltwise_sfpu_assert_dst_index_(std::uint32_t dst_index, const char* message)
{
    llk::sfpu::assert_dest_index_valid<Dst>(dst_index, message);
}

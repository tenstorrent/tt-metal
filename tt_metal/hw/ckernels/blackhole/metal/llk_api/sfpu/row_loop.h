// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "sfpu/common.h"
#include "sfpu/traverse.h"
#include "tensor_shape.h"

namespace llk::sfpu {

/**
 * @brief Run a kernel written as a loop over consecutive Dest vectors over the region Shape selects.
 *
 * @p loop is called with a std::integral_constant<int, N>: it must process N consecutive vectors from the Dest
 * counter and may leave the counter anywhere. Whole faces side by side are consecutive in Dest, so a region made of
 * them is one call: the kernel sets up once and no counter instruction is issued between its faces. Any other region
 * is one call per face, through @ref walk_faces.
 *
 * @tparam Shape: Region of the Dest tile to walk
 * @param tile: Dest tile the Dest counter is based at
 * @param loop: The kernel's loop over vectors
 */
template <ckernel::TensorShape Shape, typename RowLoop>
[[gnu::always_inline]] inline void walk_rows(const std::uint32_t tile, RowLoop&& loop) {
    constexpr std::size_t faces = face_count(Shape);
    constexpr std::size_t face_vectors = vector_count(Shape) / faces;
    constexpr bool consecutive =
        faces == 1 || (Shape.num_faces_c_dim == ckernel::MAX_NUM_FACES_C_DIM && face_vectors == MAX_FACE_VECTORS);

    if constexpr (consecutive) {
        CalculationScope scope(tile);
        loop(std::integral_constant<int, static_cast<int>(faces * face_vectors)>{});
    } else {
        walk_faces<Shape>(tile, [&]() __attribute__((always_inline)) {
            loop(std::integral_constant<int, static_cast<int>(face_vectors)>{});
        });
    }
}

}  // namespace llk::sfpu

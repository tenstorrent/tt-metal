// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "tensix_types.h"
#include "tensor_shape.h"

// COMPRESSED_CUSTOM_MM
// Quasar version of the Blackhole compressed_custom_mm: a matmul where every weight (in1) tile has its own format and
// all-zero weight tiles are not stored. It has the following limitations:
// in0 tile shape: [{1, 2, 4, 8}, 32]
// in1 tile shape: [32, 32]
// in1 tile format: MxInt8, MxInt4 or MxInt2, chosen per tile
// rt_dim: 1
// ct_dim: any integer from 1 to 16
// kt_dim: any integer >= 1
//
// Weight stream in L1: the stored tiles in row-major (k, c) order, back to back, each at the size of its own format.
//
// Metadata: one 32-bit word per weight tile, in the same order. The unpack thread reads it on the RISC-V.
//   [27:20] format of the tile (DataFormat), 0 for a zero tile
//   [19:0]  offset of the tile from the start of the weight stream, in 16 B units
// The word of a zero tile is 0. The word of a stored tile is its UNPACR0 ARG FIFO entry once the stream address is
// added to it.

// Format code 0 is Float32, which is never a weight format here, so it can mark the zero tile.
static_assert(static_cast<std::uint32_t>(DataFormat::Float32) == 0, "compressed_custom_mm uses format code 0 as the zero-tile marker");

/**
 * @brief Returns true when a metadata word marks an all-zero weight tile, which has no data in L1.
 *
 * @param entry: Metadata word of the tile.
 */
inline bool _llk_compressed_custom_mm_is_zero_tile_(const std::uint32_t entry)
{
    return entry == 0;
}

/**
 * @brief Returns true when compressed_custom_mm supports the Input0 tile shape: [{1, 2, 4, 8}, 32].
 *
 * @param src_b_shape: Input 0/SrcB tile shape.
 */
inline bool _llk_compressed_custom_mm_is_valid_src_b_shape_(const ckernel::TensorShape src_b_shape)
{
    const bool valid_rows = src_b_shape.face_r_dim == 1 || src_b_shape.face_r_dim == 2 || src_b_shape.face_r_dim == 4 || src_b_shape.face_r_dim == 8;
    return valid_rows && src_b_shape.face_c_dim == ckernel::MAX_FACE_C_DIM && src_b_shape.num_faces_r_dim == 1 &&
           src_b_shape.num_faces_c_dim == ckernel::MAX_NUM_FACES_C_DIM;
}

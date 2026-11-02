// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_proj_params.h"
#include "tensix_types.h"
#include "tensor_shape.h"

// COMPRESSED_CUSTOM_MM
// Quasar version of the Blackhole compressed_custom_mm: a matmul where every weight (in1) tile has its own format and
// all-zero weight tiles are not stored. It has the following limitations:
// in0 tile shape: [{1, 2, 4, 8}, 32]
// in1 tile shape: [32, 32]
// in1 tile format: MxInt8, MxInt4 or MxInt2, chosen per tile
// rt_dim: 1
// ct_dim: any integer >= 1, as long as the ct_dim output tiles fit in one Dest section. An output tile takes
//         16 Dest rows, so 32 of them fit a 16-bit Dest in SyncHalf mode.
// kt_dim: any integer >= 1
//
// Weight stream in L1: the stored tiles in row-major (k, c) order, back to back, each at the size of its own format.
//
// Metadata: one 32-bit word per weight tile, in the same order. The unpack thread reads it on the RISC-V.
//   [27:20] format of the tile (DataFormat), 0 for a zero tile
//   [19:0]  offset of the tile from the start of the weight stream, in 16 B units
// The word of a zero tile is 0. The word of a stored tile is its UNPACR0 ARG FIFO entry once the stream address is
// added to it.
//
// FACE COMPRESSED_CUSTOM_MM
// Quasar version of the Blackhole face_compressed_mm: the same matmul with the weights compressed per 16x16 face.
// Every face of a weight tile has its own format, MxInt8, MxInt4 or MxInt2, and all-zero faces are not stored. The
// limitations are the ones above. Only the unpack side differs, see llk_unpack_face_compressed_custom_mm.h.
//
// Weight stream in L1: the stored faces, each packed as a tile that has one 16x16 face. The metadata holds the
// offset of every face, so the faces can be stored in any order.
//
// Metadata: four 32-bit words per weight tile, the tiles in row-major (k, c) order and the words of a tile in the
// order of its faces: top left, top right, bottom left, bottom right. A word has the layout above. A zero face has
// no marker: its word is the word of a stored face of zeros, and all zero faces can share one.

// Format code 0 is Float32, which is never a weight format here, so it can mark the zero tile.
static_assert(static_cast<std::uint32_t>(DataFormat::Float32) == 0, "compressed_custom_mm uses format code 0 as the zero-tile marker");

// The unpacker takes L1 addresses in units of this many bytes, and the offsets in the metadata are in the same units.
constexpr std::uint32_t COMPRESSED_MM_L1_ADDRESS_UNIT_BYTES = 16;

/**
 * @brief Returns true when an address is an L1 address in 16 B units, which the address of the weight stream must be.
 *
 * The stream address is added to the metadata word of every stored tile to make its ARG FIFO entry. An address inside
 * L1 leaves the format field of the entry alone. A byte address passed by mistake may not.
 *
 * @param l1_address: Address to check.
 */
constexpr bool _llk_compressed_custom_mm_is_l1_address_(const std::uint32_t l1_address)
{
    return l1_address < L1_SIZE_IN_BYTES / COMPRESSED_MM_L1_ADDRESS_UNIT_BYTES;
}

/**
 * @brief Returns true when a metadata word marks an all-zero weight tile, which has no data in L1.
 *
 * @param entry: Metadata word of the tile.
 */
constexpr bool _llk_compressed_custom_mm_is_zero_tile_(const std::uint32_t entry)
{
    return entry == 0;
}

/**
 * @brief Returns true when compressed_custom_mm supports the Input0 tile shape: [{1, 2, 4, 8}, 32].
 *
 * These are the shapes matmul takes next to a 32x32 Input1 tile that have at most MAX_FPU_ROWS rows.
 *
 * @param src_b_shape: Input 0/SrcB tile shape.
 */
constexpr bool _llk_compressed_custom_mm_is_valid_src_b_shape_(const ckernel::TensorShape src_b_shape)
{
    return ckernel::validate_matmul_tensor_shapes_(src_b_shape, ckernel::DEFAULT_TENSOR_SHAPE /*src_a_shape*/) &&
           src_b_shape.face_r_dim <= ckernel::MAX_FPU_ROWS;
}

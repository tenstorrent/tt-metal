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
// in0 tile shape: [{1, 2, 4, 8, 16}, 32] or [32, 32]
// in1 tile shape: [32, 32]
// in1 tile format: MxInt8, MxInt4 or MxInt2, chosen per tile
// rt_dim: any integer >= 1, as long as the output fits in one Dest section. The executes without rt_dim do one in0
//         tile-row.
// ct_dim: any integer >= 1, as long as the rt_dim * ct_dim output tiles fit in one Dest section. An output tile is
//         as tall as an in0 tile. It takes 16 Dest rows up to [8, 32], 32 rows for [16, 32] and 64 rows for
//         [32, 32]. A section in SyncHalf mode has 512 rows on a 16-bit Dest and 256 on a 32-bit Dest, and twice
//         that in SyncFull mode.
// kt_dim: any integer >= 1
// Dest: 16-bit or 32-bit. The op does not depend on the width, the math and the pack thread configure it.
//
// in0 is [rt_dim, kt_dim] tiles and the output [rt_dim, ct_dim] tiles. The executes with rt_dim do one in0 tile-row
// after another: every row is a pass over the weight tiles of the call, with output tile (r, c) in Dest tile
// dst_index + r * ct_dim + c. The weights are therefore unpacked once per tile-row and not once per activation row:
// a [32, 32] in0 tile puts 32 activation rows behind one unpack of each weight tile, four times what an [8, 32]
// tile does.
//
// Weight stream in L1: the stored tiles in row-major (k, c) order, back to back, each at the size of its own format.
//
// Metadata: one 32-bit word per weight tile, in the same order. The unpack thread reads it on the RISC-V.
//   [27:20] format of the tile (DataFormat), 0 for a zero tile
//   [19:0]  offset of the tile from the start of the weight stream, in 16 B units
// The word of a zero tile is 0. The word of a stored tile is its UNPACR0 ARG FIFO entry once the stream address is
// added to it.
// An execute call reads the kt_dim * ct_dim words of its tiles one after another, once per in0 tile-row. A caller
// that splits the output over Dest sections therefore keeps the words of one section together, in (k, c) order.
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
// As in the tile version, an execute call reads the words of its kt_dim * ct_dim tiles one after another, once per
// in0 tile-row.

// Format code 0 is Float32, which is never a weight format here, so it can mark the zero tile.
static_assert(static_cast<std::uint32_t>(DataFormat::Float32) == 0, "compressed_custom_mm uses format code 0 as the zero-tile marker");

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
 * @brief Returns true when compressed_custom_mm supports the Input0 tile shape: [{1, 2, 4, 8, 16}, 32] or [32, 32].
 *
 * These are the shapes matmul takes next to a 32x32 Input1 tile. The inits of both threads and the unpack executes
 * assert them through this function. The unpack side needs it: the op does not call the unpack init of matmul,
 * which asserts the pair of shapes, and the matmul functions it does call take the shape as it comes.
 *
 * @param src_b_shape: Input 0/SrcB tile shape.
 */
constexpr bool _llk_compressed_custom_mm_is_valid_src_b_shape_(const ckernel::TensorShape src_b_shape)
{
    return ckernel::validate_matmul_tensor_shapes_(src_b_shape, ckernel::DEFAULT_TENSOR_SHAPE /*src_a_shape*/);
}

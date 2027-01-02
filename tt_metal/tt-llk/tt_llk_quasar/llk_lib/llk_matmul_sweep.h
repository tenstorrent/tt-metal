// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

/*************************************************************************
 * LLK MATMUL BLOCK SWEEP
 *************************************************************************/

// The order of the tile products of one K step of a matmul block, which the unpack thread (_llk_unpack_matmul_) and
// the math thread (_llk_math_matmul_block_, _llk_math_matmul_block_no_mop_) must agree on.
//
// A K step multiplies rt_dim Input 0 tiles (SrcB) by ct_dim Input 1 tiles (SrcA) into rt_dim x ct_dim Dest tiles.
// The STREAM operand is the one the block has more tiles of (SrcA when ct_dim >= rt_dim, SrcB otherwise), the
// RESIDENT operand the other one.
//
// A block is taken resident tile after resident tile: one resident tile is unpacked, then every stream tile in turn,
// so each product waits for an unpack of its own on the stream operand's unpacker.
//
// A block with an even number of resident tiles is taken as a SWEEP instead, a pair of resident tiles at a time. The
// products of a pair go in a snake over its 2 x stream tiles, so that consecutive products share one operand:
//
//     stream tile          0        1        2        3
//     resident tile 0     P0       P3 ----> P4       P7
//                          |        ^        |        ^
//                          v        |        v        |
//     resident tile 1     P1 ----> P2       P5 ----> P6
//
// The math thread:
//   - A product that is the last of a run on one resident tile (P0, P2, P4, P6, P7) releases the resident Src
//     register and goes on to its other bank, where the pair's other tile is.
//   - The second product of a stream tile (P1, P3, P5) releases the stream Src register, and so does the instruction
//     behind the pair's last product (P7).
//   - Dest stays row-major: where the snake turns to the other resident tile, the Dest address is set.
//
// The unpack thread, each instruction in the order of the release it waits for:
//   - Stream tile 0 and both resident tiles (the releases are those of the pair before).
//   - For every stream tile after the first, the tile's unpack and a HAND-BACK. A hand-back sets the resident bank the
//     math thread released valid again with the tile it still holds (UNPACR_NOP's set-dvalid form): nothing is
//     unpacked. The pair's last two resident releases get none, which leaves both banks to the next pair.
//
// Each tile of a pair is therefore unpacked once, and each unpacker loads at most one tile for every two products.

namespace ckernel
{

/**
 * @brief Returns whether the stream operand of a matmul block is SrcA (Input 1); otherwise it is SrcB (Input 0).
 *
 * @param ct_dim: Number of tiles in the column dimension of the block.
 * @param rt_dim: Number of tiles in the row dimension of the block.
 */
constexpr bool matmul_block_streams_src_a(const std::uint32_t ct_dim, const std::uint32_t rt_dim)
{
    return ct_dim >= rt_dim;
}

/**
 * @brief Returns whether one K step of a matmul block is taken as a sweep over pairs of resident tiles.
 *
 * @param ct_dim: Number of tiles in the column dimension of the block.
 * @param rt_dim: Number of tiles in the row dimension of the block.
 * @note The resident tiles must pair up: a block with an odd number of them, one included, is not swept.
 */
constexpr bool matmul_block_is_sweep(const std::uint32_t ct_dim, const std::uint32_t rt_dim)
{
    const std::uint32_t resident_dim = matmul_block_streams_src_a(ct_dim, rt_dim) ? rt_dim : ct_dim;
    return resident_dim != 0 && resident_dim % 2 == 0;
}

} // namespace ckernel

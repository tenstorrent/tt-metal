// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The sparse ring op's K chunk policy, shared by the host and the kernels.

#pragma once

#include <cstdint>

namespace sparse_ring_k_chunk {

// 32-bit words of a piece bitmask: the reader folds a Q block's kept blocks into one bit per piece.
constexpr uint32_t kPieceWords = 4;
// K pieces a shard may hold.
constexpr uint32_t kMaxPieces = 32 * kPieceWords;
// The smallest derived K chunk, in rows.
constexpr uint32_t kChunkFloor = 256;

// The K chunk derived for shards of `rows` rows: the smallest multiple of the `block`-row block that fits a shard in
// kMaxPieces pieces, at least kChunkFloor rows.
constexpr uint32_t derived_k_chunk(uint32_t rows, uint32_t block) {
    const uint32_t chunk = (rows + kMaxPieces * block - 1) / (kMaxPieces * block) * block;
    return chunk > kChunkFloor ? chunk : kChunkFloor;
}

// Kernels: a call's K chunk in tiles, derived from its per-device tiles when the program derives it (the
// "derived_k_chunk" named arg), else the program's Sk_max_t.
template <bool kDerived, uint32_t Sk_max_t, uint32_t kBlockTiles>
constexpr uint32_t call_k_chunk_tiles(uint32_t shard_tiles) {
    if constexpr (kDerived) {
        constexpr uint32_t kTileRows = 32;
        return derived_k_chunk(shard_tiles * kTileRows, kBlockTiles * kTileRows) / kTileRows;
    } else {
        return Sk_max_t;
    }
}

}  // namespace sparse_ring_k_chunk

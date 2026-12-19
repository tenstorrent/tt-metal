// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace ttnn::prim {

// Shared by the host, reader and compute kernel. Assign the extra tiles to the
// last shards so that any partially filled tile belongs to a longer shard.
struct WelfordWidthPartition {
    std::uint32_t max_tiles;
    std::uint32_t short_shards;

    struct TileRange {
        std::uint32_t start;
        std::uint32_t count;
    };

    constexpr TileRange tile_range(std::uint32_t index) const {
        if (index < short_shards) {
            return {index * (max_tiles - 1), max_tiles - 1};
        }
        return {index * max_tiles - short_shards, max_tiles};
    }
};

}  // namespace ttnn::prim

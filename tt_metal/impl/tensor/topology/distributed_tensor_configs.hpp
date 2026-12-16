// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ostream>
#include <variant>
#include <tt-metalium/vocabulary/mesh_coord.hpp>

namespace tt::tt_metal::distributed {

struct MeshMapperConfig {
    // Specifies the tensor should be replicated across devices.
    struct Replicate {
        bool operator==(const Replicate&) const = default;
    };

    // Specifies the tensor should be sharded along the specified dimension.
    struct Shard {
        int dim = 0;
        bool operator==(const Shard&) const = default;
    };

    // TensorTopology holds one placement per dimension of its distribution shape.
    //
    // For example, sharding a 2x8 tensor over 2x2 mesh with {Replicate(), Shard{1}} will yield the following result:
    //
    //    Input Tensor [2, 8]:
    // +----+----+----+----+----+----+---+-----+
    // |  0 |  1 |  2 |  3 |  4 |  5 |  6 |  7 |
    // |----+----+----+----+----+----+---+-----+
    // |  8 |  9 | 10 | 11 | 12 | 13 | 14 | 15 |
    // +----+----+----+----+----+----+---+-----+
    //
    //    Shape [2, 2]:
    // +-------+-------+
    // | (0,0) | (0,1) |
    // +-------+-------+
    // | (1,0) | (1,1) |
    // +-------+-------+
    //
    // Distributed Tensor on Mesh (placements = {Replicate{}, Shard{1}}):
    //
    // +-----------------------------+-----------------------------+
    // |     (0,0)                   |     (0,1)                   |
    // |    +----+----+----+----+    |    +----+----+----+----+    |
    // |    |  0 |  1 |  2 |  3 |    |    |  4 |  5 |  6 |  7 |    |
    // |    +----+----+----+----+    |    +----+----+----+----+    |
    // |    |  8 |  9 | 10 | 11 |    |    | 12 | 13 | 14 | 15 |    |
    // |    +----+----+----+----+    |    +----+----+----+----+    |
    // +-----------------------------+-----------------------------+
    // |     (1,0)                   |     (1,1)                   |
    // |    +----+----+----+----+    |    +----+----+----+----+    |
    // |    |  0 |  1 |  2 |  3 |    |    |  4 |  5 |  6 |  7 |    |
    // |    +----+----+----+----+    |    +----+----+----+----+    |
    // |    |  8 |  9 | 10 | 11 |    |    | 12 | 13 | 14 | 15 |    |
    // |    +----+----+----+----+    |    +----+----+----+----+    |
    // +-----------------------------+-----------------------------+
    //

    using Placement = std::variant<Replicate, Shard>;
};

bool operator==(const MeshMapperConfig::Placement& lhs, const MeshMapperConfig::Placement& rhs);
std::ostream& operator<<(std::ostream& os, const MeshMapperConfig::Placement& placement);

}  // namespace tt::tt_metal::distributed

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "impl/tensor/topology/distributed_tensor_configs.hpp"
#include <tt_stl/overloaded.hpp>

namespace tt::tt_metal::distributed {

std::ostream& operator<<(std::ostream& os, const MeshMapperConfig::Placement& placement) {
    std::visit(
        ttsl::overloaded{
            [&](const MeshMapperConfig::Replicate& /*replicate*/) { os << "PlacementReplicate()"; },
            [&](const MeshMapperConfig::Shard& shard) { os << "PlacementShard(" << shard.dim << ")"; },
        },
        placement);
    return os;
}

bool operator==(const MeshMapperConfig::Placement& lhs, const MeshMapperConfig::Placement& rhs) {
    return std::visit(
        ttsl::overloaded{
            [&](const MeshMapperConfig::Replicate& l, const MeshMapperConfig::Replicate& r) { return l == r; },
            [&](const MeshMapperConfig::Shard& l, const MeshMapperConfig::Shard& r) { return l == r; },
            [&](const auto&, const auto&) { return false; },  // Different types are never equal
        },
        lhs,
        rhs);
}

}  // namespace tt::tt_metal::distributed

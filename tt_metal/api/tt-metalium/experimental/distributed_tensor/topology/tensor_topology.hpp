// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <ostream>
#include <tt-metalium/mesh_coord.hpp>

#include <tt-metalium/experimental/distributed_tensor/topology/distributed_tensor_configs.hpp>
#include <tt_stl/small_vector.hpp>
#include <utility>
#include <vector>

namespace tt::tt_metal {
class TensorTopology {
public:
    TensorTopology() :
        distribution_shape_(tt::tt_metal::distributed::MeshShape{1}),
        placements_({tt::tt_metal::distributed::MeshMapperConfig::Replicate{}}),
        mesh_coords_(default_mesh_coords()) {}

    TensorTopology(
        tt::tt_metal::distributed::MeshShape distribution_shape,
        ttsl::SmallVector<tt::tt_metal::distributed::MeshMapperConfig::Placement> placements,
        std::vector<tt::tt_metal::distributed::MeshCoordinate> mesh_coords) :
        distribution_shape_(std::move(distribution_shape)),
        placements_(std::move(placements)),
        mesh_coords_(std::make_shared<const std::vector<tt::tt_metal::distributed::MeshCoordinate>>(
            std::move(mesh_coords))) {}

    // A topology with `other`'s mesh coordinates (shared, not copied) and the given distribution.
    static TensorTopology with_mesh_coords_of(
        tt::tt_metal::distributed::MeshShape distribution_shape,
        ttsl::SmallVector<tt::tt_metal::distributed::MeshMapperConfig::Placement> placements,
        const TensorTopology& other) {
        TensorTopology t;
        t.distribution_shape_ = std::move(distribution_shape);
        t.placements_ = std::move(placements);
        t.mesh_coords_ = other.mesh_coords_;
        return t;
    }

    // Creates a tensor topology for a fully replicated tensor with 1D distribution shape.
    static TensorTopology create_fully_replicated_tensor_topology(
        const tt::tt_metal::distributed::MeshShape& mesh_shape);

    // Creates a tensor topology for a sharded tensor with 1D distribution shape.
    // `shard_dim` is the dimension to shard over (assumes sharded along dim 0 if not provided).
    static TensorTopology create_sharded_tensor_topology(
        const tt::tt_metal::distributed::MeshShape& mesh_shape, int shard_dim = 0);

    // Returns the shape that the original tensor was sharded over.
    const tt::tt_metal::distributed::MeshShape& distribution_shape() const { return distribution_shape_; }
    const ttsl::SmallVector<tt::tt_metal::distributed::MeshMapperConfig::Placement>& placements() const {
        return placements_;
    }
    const std::vector<tt::tt_metal::distributed::MeshCoordinate>& mesh_coords() const {
        return mesh_coords_ ? *mesh_coords_ : empty_mesh_coords();
    }

    tt::tt_metal::distributed::MeshCoordinate get_neighbor(
        const tt::tt_metal::distributed::MeshCoordinate& tensor_coord, int32_t offset, int32_t dim) const;

    tt::tt_metal::distributed::MeshCoordinate get_next_neighbor(
        const tt::tt_metal::distributed::MeshCoordinate& tensor_coord, int32_t dim) const;

    tt::tt_metal::distributed::MeshCoordinate get_prev_neighbor(
        const tt::tt_metal::distributed::MeshCoordinate& tensor_coord, int32_t dim) const;

    // Returns the physical device coordinate for the given tensor coordinate
    tt::tt_metal::distributed::MeshCoordinate get_device_coord(
        const tt::tt_metal::distributed::MeshCoordinate& tensor_coord) const;

    // Returns the tensor coordinate for the given physical device coordinate
    // If no tensor coordinate corresponds to the given physical device coordinate, returns std::nullopt
    std::optional<tt::tt_metal::distributed::MeshCoordinate> get_tensor_coord(
        const tt::tt_metal::distributed::MeshCoordinate& device_coord) const;

    friend bool operator==(const TensorTopology& lhs, const TensorTopology& rhs);

private:
    static const std::shared_ptr<const std::vector<tt::tt_metal::distributed::MeshCoordinate>>& default_mesh_coords();
    static const std::vector<tt::tt_metal::distributed::MeshCoordinate>& empty_mesh_coords();

    tt::tt_metal::distributed::MeshShape distribution_shape_;
    ttsl::SmallVector<tt::tt_metal::distributed::MeshMapperConfig::Placement> placements_;

    // Physical device coordinates
    // Shared between copies: no member function changes the coordinates once constructed (a copy costs a reference,
    // not a vector; every tensor carries a topology).
    std::shared_ptr<const std::vector<tt::tt_metal::distributed::MeshCoordinate>> mesh_coords_;
};

bool operator==(const TensorTopology& lhs, const TensorTopology& rhs);
bool operator!=(const TensorTopology& lhs, const TensorTopology& rhs);

std::ostream& operator<<(std::ostream& os, const TensorTopology& tensor_topology);

}  // namespace tt::tt_metal

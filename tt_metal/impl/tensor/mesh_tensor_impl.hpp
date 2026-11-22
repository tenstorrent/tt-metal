// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <optional>
#include <utility>

#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>
#include <tt-metalium/experimental/distributed_tensor/topology/tensor_topology.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt_stl/assert.hpp>

/**
 * Internal implementation header for MeshTensor.
 *
 * This header exposes MeshTensorImpl so that translation units within tt_metal (e.g. tensor_apis.cpp)
 * can operate directly on the implementation without going through the public MeshTensor compatibility accessors.
 * It is private to tt_metal and is not part of the installed public API.
 */

namespace tt::tt_metal {

class MeshTensorImpl {
public:
    MeshTensorImpl(std::shared_ptr<distributed::MeshBuffer> mesh_buffer, TensorSpec spec, TensorTopology topology) :
        mesh_buffer_(std::move(mesh_buffer)), spec_(std::move(spec)), topology_(std::move(topology)) {
        TT_FATAL(mesh_buffer_ != nullptr, "MeshBuffer cannot be nullptr.");
        TT_FATAL(mesh_buffer_->is_allocated(), "MeshBuffer must be allocated.");
        TT_FATAL(
            mesh_buffer_->size() >= spec_.compute_packed_buffer_size_bytes(),
            "MeshBuffer must be large enough to hold the tensor.");
        validate_topology(topology_);
    }

    const distributed::MeshBuffer& mesh_buffer() const { return *raw_mesh_buffer(); }
    const std::shared_ptr<distributed::MeshBuffer>& raw_mesh_buffer() const { return mesh_buffer_; }
    const TensorSpec& spec() const { return spec_; }
    const TensorTopology& topology() const { return topology_; }
    void update_topology(TensorTopology topology) {
        validate_topology(topology);
        topology_ = std::move(topology);
    }
    void update_spec(TensorSpec spec) {
        TT_FATAL(
            mesh_buffer_->size() >= spec.compute_packed_buffer_size_bytes(),
            "MeshBuffer must be large enough to hold the tensor.");
        spec_ = std::move(spec);
    }

private:
    // A label naming a device outside the mesh would send readers of the topology to a device the tensor isn't on.
    // Checked here because every device tensor's label is set through the constructor or update_topology, whatever API
    // produced it. Only the coordinates are checked: the distribution shape and placements describe how the data was
    // split, and may name fewer devices than the mesh has.
    void validate_topology(const TensorTopology& topology) const {
        // Once the mesh device has closed, the buffer is deallocated and there is no mesh to check against; relabelling
        // such a tensor stays a metadata change.
        if (!mesh_buffer_->is_allocated()) {
            return;
        }
        const auto& mesh_shape = mesh_buffer_->device()->shape();
        const distributed::MeshCoordinateRange mesh_range(mesh_shape);
        // The topology helpers list a 1-D mesh's devices as (0, i), the coordinates of a 1 x N mesh.
        const auto row_range =
            mesh_shape.dims() == 1
                ? std::optional(distributed::MeshCoordinateRange(distributed::MeshShape(1, mesh_shape[0])))
                : std::nullopt;
        for (const auto& coord : topology.mesh_coords()) {
            const bool on_mesh = (coord.dims() == mesh_shape.dims() && mesh_range.contains(coord)) ||
                                 (row_range.has_value() && coord.dims() == 2 && row_range->contains(coord));
            TT_FATAL(
                on_mesh,
                "Tensor topology names device {}, which is outside the tensor's mesh of shape {}",
                coord,
                mesh_shape);
        }
    }

    // Invariant:
    // 1. Cannot be nullptr and must be allocated.
    // 2. Must be large enough to hold a tensor describale with spec_
    std::shared_ptr<distributed::MeshBuffer> mesh_buffer_;
    TensorSpec spec_;
    // Checked on construction and update_topology: every device it names lies on mesh_buffer_'s mesh. Not rechecked if
    // the mesh is reshaped.
    TensorTopology topology_;
};

}  // namespace tt::tt_metal

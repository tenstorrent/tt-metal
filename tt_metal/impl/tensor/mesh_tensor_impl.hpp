// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <optional>
#include <utility>

#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>
#include <tt-metalium/experimental/distributed_tensor/topology/tensor_topology.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt_stl/assert.hpp>
#include <enchantum/enchantum.hpp>

#include "spec/layout/tensor_layout_impl.hpp"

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
        validate_buffer_for_spec(*mesh_buffer_, spec_);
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
        validate_buffer_for_spec(*mesh_buffer_, spec);
        spec_ = std::move(spec);
    }

private:
    // The buffer must hold the tensor in the memory type and memory layout the spec describes. A view's page can be
    // larger than the spec's: a narrowed ROW_MAJOR view keeps the source's row as the page stride.
    static void validate_buffer_for_spec(const distributed::MeshBuffer& mesh_buffer, const TensorSpec& spec) {
        TT_FATAL(
            mesh_buffer.size() >= spec.compute_packed_buffer_size_bytes(),
            "MeshBuffer must be large enough to hold the tensor.");
        const auto& config = mesh_buffer.device_local_config();
        TT_FATAL(
            config.buffer_type == spec.memory_config().buffer_type(),
            "MeshBuffer type {} differs from the tensor's {}",
            enchantum::to_string(config.buffer_type),
            enchantum::to_string(spec.memory_config().buffer_type()));
        TT_FATAL(
            is_sharded(config.sharding_args.buffer_layout()) == spec.memory_config().is_sharded(),
            "MeshBuffer layout {} doesn't match the tensor's {}",
            enchantum::to_string(config.sharding_args.buffer_layout()),
            enchantum::to_string(spec.memory_config().memory_layout()));
        // From the cached physical shape: this runs for every tensor an op creates.
        const auto& layout = spec.tensor_layout().impl();
        const size_t page_size = layout.compute_page_size_bytes(layout.compute_page_shape(spec.physical_shape()));
        TT_FATAL(
            config.page_size >= page_size,
            "MeshBuffer page size {} is smaller than the tensor's page size {}",
            config.page_size,
            page_size);
    }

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

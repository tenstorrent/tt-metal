// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "mesh_partition.hpp"
#include "device/mesh_partition_device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/operations/ccl/ccl_host_types.hpp"
#include "ttnn/operations/experimental/reshape/view.hpp"
#include <tt-metalium/mesh/sub_device.hpp>

namespace ttnn {
namespace {

// Moves every non-negative Shard dim of a topology by `offset`, to follow a view that adds or drops a leading dim.
tt::tt_metal::TensorTopology shift_shard_dims(const tt::tt_metal::TensorTopology& topology, int offset) {
    using tt::tt_metal::distributed::MeshMapperConfig;
    ttsl::SmallVector<MeshMapperConfig::Placement> placements;
    for (const auto& placement : topology.placements()) {
        if (const auto* shard = std::get_if<MeshMapperConfig::Shard>(&placement); shard && shard->dim >= 0) {
            placements.push_back(MeshMapperConfig::Shard{shard->dim + offset});
        } else {
            placements.push_back(placement);
        }
    }
    return tt::tt_metal::TensorTopology(topology.distribution_shape(), std::move(placements), topology.mesh_coords());
}

}  // namespace

ttnn::Tensor mesh_partition(
    const ttnn::Tensor& input_tensor,
    int32_t dim,
    std::optional<uint32_t> cluster_axis,
    const std::optional<ttnn::MemoryConfig>& memory_config) {
    if (ttnn::operations::ccl::detail::get_cluster_axis_size(input_tensor, cluster_axis) == 1) {
        return input_tensor;
    }

    // The partition slices each device's share with the slice device operation, whose tile path addresses the
    // height dim and so needs rank >= 2. A rank-1 TILE tensor is stored as a single tile row, so viewing it as
    // [1, N] moves no data: partition that along its last dim and view the result back to rank 1.
    if (input_tensor.layout() == Layout::TILE && input_tensor.logical_shape().rank() == 1) {
        TT_FATAL(dim == 0 || dim == -1, "dim ({}) is out of range for a rank-1 tensor", dim);
        const uint32_t length = input_tensor.logical_shape()[0];
        const uint32_t cluster_size = operations::ccl::detail::get_cluster_axis_size(input_tensor, cluster_axis);
        const uint32_t tile_width = input_tensor.tensor_spec().tile().get_width();
        // The device operation slices the padded length, so a share that isn't whole tiles would start at the wrong
        // element on every device but the first.
        TT_FATAL(
            length % (cluster_size * tile_width) == 0,
            "A rank-1 TILE tensor of length {} can't be split into {} shares of whole {}-wide tiles",
            length,
            cluster_size,
            tile_width);
        auto as_row = ttnn::experimental::view(input_tensor, ttnn::Shape({1, length}));
        as_row.update_tensor_topology(shift_shard_dims(input_tensor.tensor_topology(), 1));

        auto partitioned =
            ttnn::prim::mesh_partition(as_row, 1, cluster_axis, memory_config.value_or(input_tensor.memory_config()));

        auto output = ttnn::experimental::view(partitioned, ttnn::Shape({partitioned.logical_shape()[-1]}));
        output.update_tensor_topology(shift_shard_dims(partitioned.tensor_topology(), -1));
        return output;
    }

    return ttnn::prim::mesh_partition(
        input_tensor, dim, cluster_axis, memory_config.value_or(input_tensor.memory_config()));
}

}  // namespace ttnn

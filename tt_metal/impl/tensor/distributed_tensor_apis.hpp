// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/memory/buffer/distributed_host_buffer.hpp>
#include <tt-metalium/memory/buffer/host_buffer.hpp>
#include "impl/tensor/topology/tensor_topology.hpp"
#include <tt-metalium/memory/tensor/host_tensor.hpp>
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>

#include <tt_stl/span.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>

namespace tt::tt_metal {

// ======================================================================================
//                        Factories
// ======================================================================================

// Construct Runtime Tensor with TensorTopology.

// NOLINTNEXTLINE(readability-redundant-declaration)
HostTensor host_tensor_from_buffer_with_topology(
    DistributedHostBuffer buffer, TensorSpec spec, TensorTopology topology);

// NOLINTNEXTLINE(readability-redundant-declaration)
MeshTensor mesh_tensor_from_buffer_with_topology(
    distributed::MeshBuffer mesh_buffer, TensorSpec spec, TensorTopology topology);

// NOLINTNEXTLINE(readability-redundant-declaration)
MeshTensor allocate_mesh_tensor_on_device_with_topology(
    distributed::MeshDevice& mesh_device, TensorSpec spec, TensorTopology topology);

// ======================================================================================
//                        Topology accessors
// ======================================================================================

// Get and mutate the TensorTopology of a Runtime Tensor.

const TensorTopology& get_tensor_topology(const MeshTensor& tensor);
const TensorTopology& get_tensor_topology(const HostTensor& tensor);

void update_tensor_topology(MeshTensor& tensor, TensorTopology topology);
void update_tensor_topology(HostTensor& tensor, TensorTopology topology);

// ======================================================================================
//                        Transfer classification
// ======================================================================================

// Returns true if a H2D between the HostTensor and target MeshDevice is uniform.
// A transfer is uniform if the host shards cover the entire shape of the MeshDevice.
//
// Example of uniform transfer:
// HostTensor with a DistributedHostBuffer of shards [0, 0], [0, 1], [1, 0], [1, 1] (shape 2x2).
// MeshDevice of shape 2x2.
// Here the shards map exactly to the shape of the MeshDevice.
//
// Example of non-uniform transfers:
//
// 1: one to many replicas
// HostTensor with a single shard at [0,0].
// MeshDevice of shape 2x2.
// This is a replica-based non-uniform transfer.
//
// 2: partial coverage:
// HostTensor with a DistributedHostBuffer of shards [0, 0], and [1, 0]
// MeshDevice of shape 2x2.
// This is a partial coverage non-uniform transfer.
// Only opposite sides of the MeshDevice will receive new data.
bool is_uniform_write(const HostTensor& host_tensor, const distributed::MeshDevice& device);

// ======================================================================================
//                                  Utility functions
// ======================================================================================

namespace host_buffer {

// TODO(#40348): This function has single device assumptions over inheritely multi-device constructs.
HostBuffer get_host_buffer(const HostTensor& tensor);

template <typename T>
ttsl::Span<const T> get_as(const HostTensor& tensor);

template <typename T>
ttsl::Span<T> get_as(HostTensor& tensor);

}  // namespace host_buffer

}  // namespace tt::tt_metal

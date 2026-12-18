// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Tests for the TensorTopology a MeshTensor carries: the devices it names must belong to the tensor's mesh.

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include <tt-metalium/experimental/distributed_tensor/distributed_tensor_apis.hpp>
#include <tt-metalium/experimental/distributed_tensor/topology/distributed_tensor_configs.hpp>
#include <tt-metalium/experimental/distributed_tensor/topology/tensor_topology.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include <tt-metalium/memory/tensor/spec/layout/page_config.hpp>
#include <tt-metalium/memory/tensor/spec/layout/tensor_layout.hpp>
#include <tt-metalium/memory/tensor/spec/memory_config/memory_config.hpp>
#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>
#include <tt-metalium/memory/tensor/tensor_types.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/vocabulary/shape.hpp>
#include <tt_stl/small_vector.hpp>

#include "tt_metal/tt_metal/common/multi_device_fixture.hpp"

namespace tt::tt_metal {
namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

using MeshTensorTopologyTest = GenericMeshDeviceFixture;

class MeshTensor1DMeshTest : public MeshDeviceFixtureBase {
protected:
    MeshTensor1DMeshTest() : MeshDeviceFixtureBase(Config{.mesh_shape = distributed::MeshShape(1)}) {}
};

TensorSpec row_major_spec() {
    return TensorSpec(
        Shape{1, 32},
        TensorLayout(
            DataType::BFLOAT16,
            PageConfig(Layout::ROW_MAJOR),
            MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM}));
}

std::shared_ptr<distributed::MeshBuffer> create_replicated_buffer(
    distributed::MeshDevice& mesh_device, const TensorSpec& spec) {
    const distributed::DeviceLocalBufferConfig local_config{
        .page_size = static_cast<uint32_t>(spec.compute_page_size_bytes()),
        .buffer_type = BufferType::DRAM,
    };
    const distributed::ReplicatedBufferConfig buffer_config{.size = spec.compute_packed_buffer_size_bytes()};
    return distributed::MeshBuffer::create(buffer_config, local_config, &mesh_device);
}

TensorTopology replicated_on(std::vector<distributed::MeshCoordinate> coords) {
    return TensorTopology(
        distributed::MeshShape(coords.size()), {distributed::MeshMapperConfig::Replicate{}}, std::move(coords));
}

TEST_F(MeshTensor1DMeshTest, AllocatesOnOneDimensionalMesh) {
    ASSERT_EQ(mesh_device_->shape().dims(), 1u);
    // The topology helpers label a 1-D mesh's devices (0, i), which the topology check accepts.
    MeshTensor tensor = MeshTensor::allocate_on_device(*mesh_device_, row_major_spec());
    EXPECT_EQ(get_tensor_topology(tensor).mesh_coords(), std::vector{distributed::MeshCoordinate(0, 0)});
}

TEST_F(MeshTensorTopologyTest, OutsideMeshIsRejected) {
    const auto spec = row_major_spec();
    const auto& mesh_shape = mesh_device_->shape();
    const distributed::MeshCoordinate first(ttsl::SmallVector<uint32_t>(mesh_shape.dims(), 0));
    // One past the last row of the mesh.
    ttsl::SmallVector<uint32_t> outside_values(mesh_shape.dims(), 0);
    outside_values[0] = mesh_shape[0];
    const distributed::MeshCoordinate outside(outside_values);

    // Creating a tensor with a topology that names a device outside its mesh throws.
    EXPECT_ANY_THROW(mesh_tensor_from_buffer_with_topology(
        std::move(*create_replicated_buffer(*mesh_device_, spec)), spec, replicated_on({outside})));

    // So does updating a valid tensor's topology to one.
    MeshTensor tensor = mesh_tensor_from_buffer_with_topology(
        std::move(*create_replicated_buffer(*mesh_device_, spec)), spec, replicated_on({first}));
    EXPECT_ANY_THROW(update_tensor_topology(tensor, replicated_on({outside})));
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace
}  // namespace tt::tt_metal

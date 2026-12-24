// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <cstdlib>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <vector>

#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/mesh/dispatch_core_config.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include "gmock/gmock.h"
#include "hostdevcommon/common_values.hpp"
#include <tt-metalium/mesh/mesh_config.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/experimental/per_core_allocation/allocator_state.hpp>
#include <tt-metalium/discovery/system_mesh.hpp>
#include <tt-metalium/vocabulary/maybe_remote.hpp>
#include "impl/context/metal_context.hpp"
#include "tt_metal/distributed/fd_mesh_command_queue.hpp"
#include "tests/tt_metal/tt_metal/common/multi_device_fixture.hpp"
#include "tests/tt_metal/test_utils/env_vars.hpp"
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-umd/types/arch.hpp>

namespace tt::tt_metal::distributed {
namespace {

using ::testing::ElementsAre;
using ::testing::SizeIs;

std::vector<MeshShape> get_mesh_shapes() {
    static ttsl::Indestructible<std::vector<MeshShape>> kMeshShapes(std::vector<MeshShape>{
        MeshShape{1, 1}, MeshShape{1, 2}, MeshShape{1, 3}, MeshShape{1, 4}, MeshShape{1, 5}, MeshShape{1, 6},
        MeshShape{1, 7}, MeshShape{1, 8}, MeshShape{2, 1}, MeshShape{2, 2}, MeshShape{2, 3}, MeshShape{2, 4},
        MeshShape{3, 1}, MeshShape{3, 2}, MeshShape{4, 1}, MeshShape{4, 2}, MeshShape{8, 1}, MeshShape{7, 1},
        MeshShape{6, 1}, MeshShape{5, 1}, MeshShape{4, 1}, MeshShape{3, 1}, MeshShape{2, 1}, MeshShape{1, 1}});
    return kMeshShapes.get();
}

class MeshConfigurationTest : public MeshDeviceFixtureBase, public ::testing::WithParamInterface<MeshShape> {
public:
    MeshConfigurationTest() :
        MeshDeviceFixtureBase(Config{
            .mesh_shape = GetParam(),
        }) {}
};

TEST_P(MeshConfigurationTest, MeshConfigurations) { EXPECT_EQ(mesh_device_->shape(), GetParam()); }

TEST_P(MeshConfigurationTest, GetMappedDevices) {
    const auto& shape = GetParam();

    auto& system_mesh = MetalContext::instance().get_system_mesh();
    EXPECT_THAT(system_mesh.get_mapped_devices(shape).device_ids, SizeIs(shape.mesh_size()));
    EXPECT_THAT(system_mesh.get_mapped_devices(shape).fabric_node_ids, SizeIs(shape.mesh_size()));
}

// Test all possible mesh configurations on T3000
INSTANTIATE_TEST_SUITE_P(AllMeshShapes, MeshConfigurationTest, ::testing::ValuesIn(get_mesh_shapes()));

class MeshDeviceReshapeRoundtripTest : public MeshDeviceFixtureBase,
                                       public ::testing::WithParamInterface<std::tuple<MeshShape, MeshShape>> {
public:
    MeshDeviceReshapeRoundtripTest() :
        MeshDeviceFixtureBase(Config{
            .mesh_shape = std::get<0>(GetParam()),
        }) {}
};

TEST_P(MeshDeviceReshapeRoundtripTest, ReshapeBetweenConfigurations) {
    const auto& [old_shape, new_shape] = GetParam();

    if (old_shape.mesh_size() != new_shape.mesh_size()) {
        GTEST_SKIP() << "Device counts don't match; we test this in InvalidReshapeDimensions";
    }
    if (old_shape.is_line_topology() or new_shape.is_line_topology()) {
        GTEST_SKIP() << "Either old or new shape is in line configuration; we test this in From1x4To2x2Invalid";
    }

    EXPECT_EQ(mesh_device_->shape(), old_shape);

    auto original_order = mesh_device_->get_device_ids();

    // Attempt reshape
    mesh_device_->reshape(new_shape);

    // Verify new shape
    EXPECT_EQ(mesh_device_->shape(), new_shape);

    // Verify device ordering is preserved
    if (old_shape == new_shape) {
        EXPECT_EQ(mesh_device_->get_device_ids(), original_order)
            << "Device ordering is preserved " << MeshShape(old_shape) << " -> " << new_shape;
    } else {
        EXPECT_NE(mesh_device_->get_device_ids(), original_order)
            << "Device ordering is not preserved " << MeshShape(old_shape) << " -> " << new_shape;
    }
}

// Generate all possible combinations of shapes from kMeshShapes
INSTANTIATE_TEST_SUITE_P(
    AllMeshShapes,
    MeshDeviceReshapeRoundtripTest,
    ::testing::Combine(::testing::ValuesIn(get_mesh_shapes()), ::testing::ValuesIn(get_mesh_shapes())));

class MeshDevice1x8ReshapeTest : public MeshDeviceFixtureBase {
public:
    MeshDevice1x8ReshapeTest() :
        MeshDeviceFixtureBase(Config{
            .mesh_shape = MeshShape{1, 8},
        }) {}
};

TEST_F(MeshDevice1x8ReshapeTest, InvalidRequestedShape) {
    auto& system_mesh = tt::tt_metal::MetalContext::instance().get_system_mesh();
    const auto& system_shape = system_mesh.shape();
    ASSERT_EQ(system_shape.dims(), 2);

    // Shape too big.
    EXPECT_ANY_THROW(system_mesh.get_mapped_devices(MeshShape(system_shape.mesh_size() + 1)));
    EXPECT_ANY_THROW(system_mesh.get_mapped_devices(MeshShape(system_shape[0] + 1, system_shape[1])));

    // Invalid offset.
    EXPECT_ANY_THROW(system_mesh.get_mapped_devices(
        MeshShape(2, 2), /*offset=*/MeshCoordinate(system_shape[0] - 1, system_shape[1] - 1)));

    // Offset dimensionality mismatch.
    EXPECT_ANY_THROW(system_mesh.get_mapped_devices(MeshShape(2, 3), /*offset=*/MeshCoordinate(1)));

    // Mismatch system mesh shape.
    EXPECT_ANY_THROW(system_mesh.get_mapped_devices(MeshShape(8), /*offset=*/MeshCoordinate(1)));
}

TEST_F(MeshDevice1x8ReshapeTest, InvalidReshapeDimensions) {
    // Test reshaping to dimensions that don't match total device count
    EXPECT_THROW(mesh_device_->reshape(MeshShape(3, 3)), std::runtime_error);  // 9 devices != 8
    EXPECT_THROW(mesh_device_->reshape(MeshShape(1, 9)), std::runtime_error);  // 9 devices != 8

    // Verify original shape is preserved after failed reshapes
    EXPECT_EQ(mesh_device_->shape(), MeshShape(1, 8));
}

TEST_F(MeshDevice1x8ReshapeTest, From1x8To2x4ThenBackTo1x8) {
    EXPECT_EQ(mesh_device_->shape(), MeshShape(1, 8));
    auto original_order = mesh_device_->get_device_ids();

    mesh_device_->reshape(MeshShape(2, 4));

    EXPECT_EQ(mesh_device_->shape(), MeshShape(2, 4));
    std::vector<ChipId> expected_physical_device_id_order = {
        original_order[0],
        original_order[1],
        original_order[2],
        original_order[3],
        original_order[7],
        original_order[6],
        original_order[5],
        original_order[4],
    };

    auto new_order = mesh_device_->get_device_ids();
    EXPECT_EQ(new_order, expected_physical_device_id_order);

    mesh_device_->reshape(MeshShape(1, 8));
    EXPECT_EQ(mesh_device_->get_device_ids(), original_order);
}

TEST_F(MeshDevice1x8ReshapeTest, InvalidTotalDeviceCount) {
    // Test reshaping to dimensions that don't match total device count
    EXPECT_THROW(mesh_device_->reshape(MeshShape(3, 3)), std::runtime_error);  // 9 devices != 8
    EXPECT_THROW(mesh_device_->reshape(MeshShape(1, 9)), std::runtime_error);  // 9 devices != 8

    // Verify original shape is preserved after failed reshapes
    EXPECT_EQ(mesh_device_->shape(), MeshShape(1, 8));
}

class MeshDevice2x2ReshapeTest : public MeshDeviceFixtureBase {
public:
    MeshDevice2x2ReshapeTest() :
        MeshDeviceFixtureBase(Config{
            .mesh_shape = MeshShape{2, 2},
        }) {}
};

TEST_F(MeshDevice2x2ReshapeTest, From1x4To2x2Valid) {
    // Fetch the device ids for a physically connected 2x2 mesh.
    EXPECT_EQ(mesh_device_->shape(), MeshShape(2, 2));
    std::vector<ChipId> physical_device_ids = mesh_device_->get_device_ids();

    // Supply the physical device ids to the mesh constructor that we know we know is 2x2 physically connected.
    // We will create a 1x4 mesh and then reshape it to 2x2.
    mesh_device_.reset();
    mesh_device_ = tt::tt_metal::distributed::MeshDevice::create(
        MeshDeviceConfig(MeshShape(1, 4), /*offset=*/std::nullopt, /*physical_device_ids=*/physical_device_ids),
        DEFAULT_L1_SMALL_SIZE,
        DEFAULT_TRACE_REGION_SIZE,
        1,
        tt::tt_metal::DispatchCoreType::WORKER);
    EXPECT_EQ(mesh_device_->shape(), MeshShape(1, 4));

    mesh_device_->reshape(MeshShape(2, 2));
    EXPECT_EQ(mesh_device_->shape(), MeshShape(2, 2));

    EXPECT_THAT(
        mesh_device_->get_device_ids(),
        ElementsAre(physical_device_ids[0], physical_device_ids[1], physical_device_ids[2], physical_device_ids[3]));
}

class MeshDevice2x2WithOffsetReshapeTest : public MeshDeviceFixtureBase,
                                           public testing::WithParamInterface<MeshCoordinate> {
public:
    MeshDevice2x2WithOffsetReshapeTest() :
        MeshDeviceFixtureBase(Config{
            .mesh_shape = MeshShape{2, 2},
            .mesh_offset = GetParam(),
        }) {}
};

TEST_P(MeshDevice2x2WithOffsetReshapeTest, From2x2To1x4ThenBackTo2x2) {
    auto mesh_2x2_device_ids = mesh_device_->get_device_ids();

    mesh_device_->reshape(MeshShape(1, 4));
    EXPECT_EQ(mesh_device_->shape(), MeshShape(1, 4));

    EXPECT_THAT(
        mesh_device_->get_device_ids(),
        ElementsAre(mesh_2x2_device_ids[0], mesh_2x2_device_ids[1], mesh_2x2_device_ids[3], mesh_2x2_device_ids[2]));

    mesh_device_->reshape(MeshShape(2, 2));
    EXPECT_EQ(mesh_device_->shape(), MeshShape(2, 2));

    EXPECT_THAT(
        mesh_device_->get_device_ids(),
        ElementsAre(mesh_2x2_device_ids[0], mesh_2x2_device_ids[1], mesh_2x2_device_ids[2], mesh_2x2_device_ids[3]));
}

INSTANTIATE_TEST_SUITE_P(
    AllMeshOffsets,
    MeshDevice2x2WithOffsetReshapeTest,
    testing::Values(MeshCoordinate(0, 0), MeshCoordinate(0, 1), MeshCoordinate(0, 2)));

class MeshDeviceHybridReshapeTest : public MeshDeviceFixtureBase {
public:
    MeshDeviceHybridReshapeTest() : MeshDeviceFixtureBase(Config{}) {}

protected:
    void SetUp() override {
        if (!MetalContext::instance().rtoptions().get_allocator_mode_hybrid()) {
            GTEST_SKIP() << "Needs the HYBRID allocator: run with TT_METAL_ALLOCATOR_MODE_HYBRID=1";
        }
        MeshDeviceFixtureBase::SetUp();
    }
};

TEST_F(MeshDeviceHybridReshapeTest, HybridL1MeshBufferDeallocatesAfterReshape) {
    const auto original_shape = mesh_device_->shape();
    const size_t mesh_size = original_shape.mesh_size();
    if (original_shape.dims() != 2 || mesh_size < 2) {
        GTEST_SKIP() << "Mesh reshape requires a 2D mesh with at least 2 devices to change coordinate space";
    }
    const auto num_devices = static_cast<uint32_t>(mesh_size);
    const auto reshaped = original_shape[0] == 1 ? MeshShape(num_devices, 1) : MeshShape(1, num_devices);
    const CoreCoord core(0, 0);

    std::unordered_map<tt::tt_fabric::FabricNodeId, experimental::per_core_allocation::AddressRanges> baseline_by_node;
    for (const auto& coord : mesh_device_->get_view().get_local_mesh_coord_range()) {
        baseline_by_node[mesh_device_->get_fabric_node_id(coord)] =
            experimental::per_core_allocation::get_l1_occupied_ranges(*mesh_device_, coord, core);
    }

    constexpr DeviceAddr kPageSize = 1024;
    auto l1_buffer = MeshBuffer::create(
        ReplicatedBufferConfig{.size = kPageSize},
        DeviceLocalBufferConfig{
            .page_size = kPageSize,
            .buffer_type = BufferType::L1,
            .bottom_up = false,
        },
        mesh_device_.get());

    const DeviceAddr allocated_addr = l1_buffer->address();
    for (const auto& coord : mesh_device_->get_view().get_local_mesh_coord_range()) {
        const auto occupied = experimental::per_core_allocation::get_l1_occupied_ranges(*mesh_device_, coord, core);
        EXPECT_NE(occupied, baseline_by_node.at(mesh_device_->get_fabric_node_id(coord)));
    }

    // Reshape changes the view's coordinate space while l1_buffer retains its pre-reshape buffers_ shape.
    mesh_device_->reshape(reshaped);

    // Dropping l1_buffer after reshape must cleanly unmirror the lockstep L1 allocation on every local device
    // without throwing TT_FATAL from ~MeshBuffer() on stale pre-reshape coordinates.
    l1_buffer.reset();

    for (const auto& coord : mesh_device_->get_view().get_local_mesh_coord_range()) {
        EXPECT_EQ(
            experimental::per_core_allocation::get_l1_occupied_ranges(*mesh_device_, coord, core),
            baseline_by_node.at(mesh_device_->get_fabric_node_id(coord)));
    }

    // Re-allocating an identical L1 MeshBuffer after deallocation should succeed and reuse the freed address.
    auto reallocated = MeshBuffer::create(
        ReplicatedBufferConfig{.size = kPageSize},
        DeviceLocalBufferConfig{
            .page_size = kPageSize,
            .buffer_type = BufferType::L1,
            .bottom_up = false,
        },
        mesh_device_.get());
    EXPECT_EQ(reallocated->address(), allocated_addr);
}

class MeshDeviceReshapeCoreReadTest : public MeshDeviceFixtureBase {
public:
    MeshDeviceReshapeCoreReadTest() : MeshDeviceFixtureBase(Config{}) {}
};

TEST_F(MeshDeviceReshapeCoreReadTest, NonBlockingCoreReadCompletesAcrossReshape) {
    auto* fd_cq = dynamic_cast<FDMeshCommandQueue*>(&mesh_device_->mesh_command_queue());
    if (fd_cq == nullptr) {
        GTEST_SKIP() << "Requires fast dispatch FDMeshCommandQueue";
    }

    const auto original_shape = mesh_device_->shape();
    const size_t mesh_size = original_shape.mesh_size();
    if (original_shape.dims() != 2 || mesh_size < 2) {
        GTEST_SKIP() << "Mesh reshape requires a 2D mesh with at least 2 devices to change coordinate space";
    }
    const auto num_devices = static_cast<uint32_t>(mesh_size);
    const auto reshaped = original_shape[0] == 1 ? MeshShape(num_devices, 1) : MeshShape(1, num_devices);

    // Pick a local coordinate that becomes out of bounds after reshape so any stale coordinate lookup
    // on the completion reader thread would fault or read the wrong device.
    std::optional<MeshCoordinate> target_coord;
    for (const auto& coord : mesh_device_->get_view().get_local_mesh_coord_range()) {
        if (coord[0] >= reshaped[0] || coord[1] >= reshaped[1]) {
            target_coord = coord;
            break;
        }
    }
    if (!target_coord.has_value()) {
        GTEST_SKIP() << "No local coordinate changes out of bounds across reshape";
    }

    constexpr uint32_t kNumElements = 1024;
    constexpr uint32_t kNumBytes = kNumElements * sizeof(uint32_t);
    constexpr size_t kNumReads = 16;

    std::vector<uint32_t> src_data(kNumElements);
    std::iota(src_data.begin(), src_data.end(), 0x12340000u);

    const CoreCoord virtual_core = mesh_device_->worker_core_from_logical_core(CoreCoord(0, 0));
    const DeviceAddr l1_addr = MetalContext::instance().hal().get_dev_addr(
        HalProgrammableCoreType::TENSIX, HalL1MemAddrType::DEFAULT_UNRESERVED);
    const DeviceMemoryAddress addr{*target_coord, virtual_core, l1_addr};

    fd_cq->enqueue_write_shard_to_core(addr, src_data.data(), kNumBytes, /*blocking=*/true);

    std::vector<std::vector<uint32_t>> dst_buffers(kNumReads, std::vector<uint32_t>(kNumElements, 0));
    for (auto& dst : dst_buffers) {
        fd_cq->enqueue_read_shard_from_core(addr, dst.data(), kNumBytes, /*blocking=*/false);
    }

    // Mutate MeshDeviceImpl::view_ while the completion reader is still draining the non-blocking reads.
    mesh_device_->reshape(reshaped);

    Finish(*fd_cq);

    for (const auto& dst : dst_buffers) {
        EXPECT_EQ(dst, src_data);
    }
}

}  // namespace
}  // namespace tt::tt_metal::distributed

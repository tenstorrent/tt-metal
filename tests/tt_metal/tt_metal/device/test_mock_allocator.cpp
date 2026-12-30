// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Pure-metal unit tests for experimental::MockAllocator.
// Drives allocations via MeshBuffer::create — no dependency on the TTNN layer.

#include <gtest/gtest.h>

#include <stdexcept>
#include <string_view>

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/discovery/metal_env.hpp>
#include <tt-metalium/experimental/allocation_context.hpp>
#include <tt-metalium/experimental/mock_device/mock_allocator.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/experimental/per_core_allocation/buffer.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/mesh/mesh_config.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/discovery/system_mesh.hpp>

#include <tt-umd/types/arch.hpp>

#include "distributed/mesh_device_impl.hpp"
#include "distributed/replay_memory_hazards.hpp"
#include "impl/allocator/allocator.hpp"
#include "impl/allocator/allocator_state.hpp"
#include "impl/buffers/buffer_impl.hpp"
#include "impl/context/metal_env_accessor.hpp"
#include "impl/device/mock_device_util.hpp"

namespace tt::tt_metal {

// ============================================================================
// MockAllocatorTest — single mock device fixture, one instance per arch
// ============================================================================

class MockAllocatorTest : public ::testing::TestWithParam<tt::ARCH> {
protected:
    std::unique_ptr<MetalEnv> mock_env_;
    std::shared_ptr<distributed::MeshDevice> mock_device_;

    virtual bool hybrid_mode() const { return false; }

    void SetUp() override {
        mock_env_ = std::make_unique<MetalEnv>(
            MetalEnvDescriptor{.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(GetParam(), 1)});
        MetalEnvAccessor(*mock_env_).impl().get_rtoptions().set_allocator_mode_hybrid(hybrid_mode());
        auto mesh_shape = mock_env_->get_system_mesh().shape();
        mock_device_ = distributed::MeshDevice::open_mesh_device(
            *mock_env_,
            distributed::MeshDeviceConfig(mesh_shape),
            distributed::OpenMeshDeviceOptions{.l1_small_size = 16 * 1024});
        ASSERT_GT(mock_device_->num_devices(), 0u);
    }

    void TearDown() override {
        mock_device_.reset();
        mock_env_.reset();
    }

    static BufferShardingArgs single_core_sharding(CoreCoord core) {
        return BufferShardingArgs(
            ShardSpecBuffer(
                CoreRangeSet(CoreRange(core, core)), {32, 32}, ShardOrientation::ROW_MAJOR, {32, 32}, {1, 1}),
            TensorMemoryLayout::HEIGHT_SHARDED);
    }

    detail::EphemeralL1Footprints replay_footprint(CoreCoord core, DeviceAddr address) const {
        return {
            .regions = {{
                .sub_device_id = SubDeviceId{0},
                .device_range = distributed::MeshCoordinateRange(mock_device_->shape()),
                .core_range = CoreRange(core, core),
                .begin = address,
                .end = address + 1024,
            }},
            .max_end = address + 1024,
        };
    }

    void expect_replay_collision(
        const detail::EphemeralL1Footprints& footprint, std::string_view expected_error) const {
        try {
            detail::verify_ephemeral_l1_footprints(*mock_device_, footprint, "Allocator reset");
            ADD_FAILURE() << "Replay accepted an overlapping replacement allocation";
        } catch (const std::runtime_error& error) {
            EXPECT_NE(std::string_view(error.what()).find(expected_error), std::string_view::npos) << error.what();
        }
    }

    void check_bulk_reset(BufferType buffer_type, bool clear, bool destroy_before_reuse) {
        auto& allocator = *mock_device_->allocator_impl();
        const auto core = allocator.get_logical_core_from_bank_id(0);
        const distributed::DeviceLocalBufferConfig local{
            .page_size = 1024, .buffer_type = buffer_type, .sharding_args = single_core_sharding(core)};
        const distributed::ReplicatedBufferConfig mesh{.size = 1024};
        auto a = distributed::MeshBuffer::create(mesh, local, mock_device_.get());
        const auto address = a->address();
        const auto footprint = replay_footprint(core, address);
        const auto old_id = a->unique_id().value();
        const auto owned = allocator.get_allocated_buffers();
        ASSERT_EQ(owned.size(), 1u);
        Buffer* stale = *owned.begin();
        ASSERT_TRUE(stale->is_allocated());
        // Populate the fast device-buffer cache before resetting its backing allocation.
        const distributed::MeshCoordinate coord(0, 0);
        ASSERT_NE(a->get_device_buffer(coord), nullptr);
        if (clear) {
            allocator.clear();
        } else {
            allocator.deallocate_buffers();
        }
        EXPECT_FALSE(stale->is_allocated());
        EXPECT_FALSE(a->is_allocated());
        EXPECT_THROW(a->get_device_buffer(coord), std::runtime_error);
        EXPECT_EQ(allocator.get_num_allocated_buffers(), 0u);
        EXPECT_TRUE(allocator.get_allocated_ranges(buffer_type).empty());
        EXPECT_FALSE(allocator.has_l1_small_allocations());
        EXPECT_FALSE(allocator.has_owned_lockstep_l1_allocations());
        EXPECT_FALSE(allocator.is_buffer_allocated_at(old_id, address));
        EXPECT_NO_THROW(detail::verify_ephemeral_l1_footprints(*mock_device_, footprint, "Allocator reset"));
        if (destroy_before_reuse) {
            a.reset();
        }

        auto b = distributed::MeshBuffer::create(mesh, local, mock_device_.get());
        ASSERT_EQ(b->address(), address);
        const auto new_id = b->unique_id().value();
        const auto ranges = allocator.get_allocated_ranges(buffer_type);
        const auto bytes = allocator.get_statistics(buffer_type).total_allocated_bytes;
        ASSERT_FALSE(ranges.empty());
        ASSERT_GT(bytes, 0u);
        if (a) {
            // Exercise the allocator's ownership guard independently of BufferImpl's invalidated status.
            allocator.deallocate_buffer(stale);
            a.reset();
        }
        EXPECT_TRUE(b->is_allocated());
        EXPECT_EQ(allocator.get_num_allocated_buffers(), 1u);
        EXPECT_EQ(allocator.get_allocated_ranges(buffer_type), ranges);
        EXPECT_EQ(allocator.get_statistics(buffer_type).total_allocated_bytes, bytes);
        EXPECT_TRUE(allocator.is_buffer_allocated_at(new_id, address));
        EXPECT_TRUE(allocator.is_buffer_allocated_at(new_id, core, address));
        EXPECT_EQ(allocator.has_l1_small_allocations(), buffer_type == BufferType::L1_SMALL);
        EXPECT_EQ(allocator.has_owned_lockstep_l1_allocations(), buffer_type == BufferType::L1);
        expect_replay_collision(
            footprint,
            buffer_type == BufferType::L1_SMALL ? "overlaps a live L1_SMALL allocation"
                                                : "overlaps a live L1 allocation");
        b.reset();
        EXPECT_EQ(allocator.get_num_allocated_buffers(), 0u);
        EXPECT_TRUE(allocator.get_allocated_ranges(buffer_type).empty());
        EXPECT_FALSE(allocator.has_l1_small_allocations());
        EXPECT_FALSE(allocator.has_owned_lockstep_l1_allocations());
        EXPECT_NO_THROW(detail::verify_ephemeral_l1_footprints(*mock_device_, footprint, "Allocator reset"));
    }
};

TEST_P(MockAllocatorTest, CPU_MockDeviceCreationAndQueries) {
    const auto props = mock_env_->get_device_properties();
    EXPECT_EQ(props.arch(), GetParam());
    EXPECT_GT(props.node_local_mem_size(), 0u);
    EXPECT_GT(props.dram_alignment(), 0u);
    EXPECT_GT(props.node_local_mem_alignment(), 0u);
    EXPECT_EQ(mock_device_->num_devices(), 1u);
}

TEST_P(MockAllocatorTest, CPU_BufferAllocationOnMockDevice) {
    constexpr size_t page_size = 4096;
    constexpr size_t buffer_size = page_size * 12;
    distributed::DeviceLocalBufferConfig local_config{.page_size = buffer_size, .buffer_type = BufferType::L1};
    distributed::ReplicatedBufferConfig buffer_config{.size = buffer_size};
    auto buffer = distributed::MeshBuffer::create(buffer_config, local_config, mock_device_.get());
    EXPECT_GT(buffer->address(), 0u);
    EXPECT_TRUE(buffer->is_allocated());
    buffer->deallocate();
    EXPECT_FALSE(buffer->is_allocated());
}

TEST_P(MockAllocatorTest, CPU_GetMockAllocatorReturnsNonNull) {
    auto* mock_alloc = experimental::get_mock_allocator(*mock_device_);
    ASSERT_NE(mock_alloc, nullptr);
}

TEST_P(MockAllocatorTest, CPU_ExtractAndOverrideRoundtrip) {
    // Fresh mock device — extracted state should be empty.
    auto empty_state = experimental::extract_mock_allocator_state(*mock_device_);
    EXPECT_TRUE(empty_state.is_empty(BufferType::L1));
    EXPECT_FALSE(empty_state.lowest_occupied(BufferType::L1).has_value());

    // Allocate a buffer, capture state while buffer is alive.
    constexpr size_t buffer_size = 4096 * 8;
    experimental::MockAllocatorState state_with_buffer;
    {
        distributed::DeviceLocalBufferConfig local{.page_size = buffer_size, .buffer_type = BufferType::L1};
        distributed::ReplicatedBufferConfig mesh{.size = buffer_size};
        auto buffer = distributed::MeshBuffer::create(mesh, local, mock_device_.get());
        state_with_buffer = experimental::extract_mock_allocator_state(*mock_device_);
        EXPECT_FALSE(state_with_buffer.is_empty(BufferType::L1));
        EXPECT_GT(state_with_buffer.total_allocated_size(BufferType::L1), 0u);
        EXPECT_TRUE(state_with_buffer.lowest_occupied(BufferType::L1).has_value());
    }

    // Buffer destroyed — allocator is clean.
    auto stats_clean = mock_device_->allocator()->get_statistics(BufferType::L1);
    EXPECT_EQ(stats_clean.total_allocated_bytes, 0u);

    // Restore the with-buffer snapshot — allocator reports the same occupancy again.
    experimental::override_mock_allocator_state(*mock_device_, state_with_buffer);
    auto stats_restored = mock_device_->allocator()->get_statistics(BufferType::L1);
    EXPECT_GT(stats_restored.total_allocated_bytes, 0u);

    // Restore the empty snapshot — allocator is clean.
    experimental::override_mock_allocator_state(*mock_device_, empty_state);
    auto stats_empty = mock_device_->allocator()->get_statistics(BufferType::L1);
    EXPECT_EQ(stats_empty.total_allocated_bytes, 0u);
}

TEST_P(MockAllocatorTest, CPU_CheckpointRestoreViaMeshBuffer) {
    constexpr size_t small_size = 4096 * 4;
    constexpr size_t large_size = 4096 * 16;

    // Take a checkpoint with one small buffer allocated.
    experimental::MockAllocatorState checkpoint;
    {
        distributed::DeviceLocalBufferConfig local{.page_size = small_size, .buffer_type = BufferType::L1};
        distributed::ReplicatedBufferConfig mesh{.size = small_size};
        auto buf = distributed::MeshBuffer::create(mesh, local, mock_device_.get());
        checkpoint = experimental::extract_mock_allocator_state(*mock_device_);
    }

    // Branch A: restore checkpoint, allocate a large buffer on top.
    experimental::MockAllocatorState state_a;
    {
        experimental::override_mock_allocator_state(*mock_device_, checkpoint);
        distributed::DeviceLocalBufferConfig local{.page_size = large_size, .buffer_type = BufferType::L1};
        distributed::ReplicatedBufferConfig mesh{.size = large_size};
        auto buf = distributed::MeshBuffer::create(mesh, local, mock_device_.get());
        state_a = experimental::extract_mock_allocator_state(*mock_device_);
    }

    // Branch B: restore the same checkpoint, allocate a smaller buffer instead.
    experimental::MockAllocatorState state_b;
    {
        experimental::override_mock_allocator_state(*mock_device_, checkpoint);
        distributed::DeviceLocalBufferConfig local{.page_size = small_size, .buffer_type = BufferType::L1};
        distributed::ReplicatedBufferConfig mesh{.size = small_size};
        auto buf = distributed::MeshBuffer::create(mesh, local, mock_device_.get());
        state_b = experimental::extract_mock_allocator_state(*mock_device_);
    }

    // Branch A allocated more bytes than branch B.
    EXPECT_GT(state_a.total_allocated_size(BufferType::L1), state_b.total_allocated_size(BufferType::L1));
}

TEST_P(MockAllocatorTest, CPU_BulkResetInvalidatesSurvivingOwners) {
    for (const auto buffer_type : {BufferType::L1, BufferType::L1_SMALL}) {
        for (const bool clear : {false, true}) {
            for (const bool destroy_before_reuse : {false, true}) {
                SCOPED_TRACE(
                    ::testing::Message() << "buffer_type=" << static_cast<int>(buffer_type) << " clear=" << clear
                                         << " destroy_before_reuse=" << destroy_before_reuse);
                check_bulk_reset(buffer_type, clear, destroy_before_reuse);
            }
        }
    }
}

TEST_P(MockAllocatorTest, CPU_OverrideStateInvalidatesOwnersWithoutOwningImportedRanges) {
    auto& allocator = *mock_device_->allocator_impl();
    const auto core = allocator.get_logical_core_from_bank_id(0);
    for (const auto buffer_type : {BufferType::L1, BufferType::L1_SMALL}) {
        SCOPED_TRACE(static_cast<int>(buffer_type));
        const distributed::DeviceLocalBufferConfig local{
            .page_size = 1024, .buffer_type = buffer_type, .sharding_args = single_core_sharding(core)};
        const distributed::ReplicatedBufferConfig mesh{.size = 1024};
        auto a = distributed::MeshBuffer::create(mesh, local, mock_device_.get());
        const auto address = a->address();
        const auto id = a->unique_id().value();
        const auto imported_state = allocator.extract_state();
        const auto ranges = allocator.get_allocated_ranges(buffer_type);
        allocator.override_state(imported_state);
        EXPECT_FALSE(a->is_allocated());
        EXPECT_EQ(allocator.get_num_allocated_buffers(), 0u);
        EXPECT_FALSE(allocator.has_owned_lockstep_l1_allocations());
        EXPECT_EQ(allocator.has_l1_small_allocations(), buffer_type == BufferType::L1_SMALL);
        EXPECT_FALSE(allocator.is_buffer_allocated_at(id, address));
        EXPECT_EQ(allocator.get_allocated_ranges(buffer_type), ranges);
        EXPECT_TRUE(allocator.get_lockstep_l1_allocations(false).empty());
        if (buffer_type == BufferType::L1) {
            EXPECT_FALSE(allocator.get_lockstep_l1_allocations(true).empty());
        }
        a.reset();
        EXPECT_EQ(allocator.get_allocated_ranges(buffer_type), ranges);
        allocator.deallocate_buffers();
    }
}

TEST_P(MockAllocatorTest, CPU_BulkResetRetainsActiveTraceRegistration) {
    if (!trace_allocation_tracking_enabled()) {
        GTEST_SKIP() << "Requires TT_METAL_TRACE_ALLOC_TRACKING=1 at process startup";
    }
    const distributed::MeshTraceId trace_id{987654};
    mock_device_->impl().register_active_trace(trace_id);
    const distributed::DeviceLocalBufferConfig local{.page_size = 1024, .buffer_type = BufferType::L1};
    const distributed::ReplicatedBufferConfig mesh{.size = 1024};
    auto& allocator = *mock_device_->allocator_impl();
    for (const bool clear : {false, true}) {
        auto a = distributed::MeshBuffer::create(mesh, local, mock_device_.get());
        EXPECT_TRUE(mock_device_->impl().get_unsafe_tracked_ids(trace_id).contains(a->unique_id().value()));
        if (clear) {
            allocator.clear();
        } else {
            allocator.deallocate_buffers();
        }
        EXPECT_TRUE(mock_device_->impl().get_unsafe_tracked_ids(trace_id).empty());
        auto b = distributed::MeshBuffer::create(mesh, local, mock_device_.get());
        const auto id = b->unique_id().value();
        EXPECT_TRUE(mock_device_->impl().get_unsafe_tracked_ids(trace_id).contains(id));
        a.reset();
        EXPECT_TRUE(mock_device_->impl().get_unsafe_tracked_ids(trace_id).contains(id));
        b.reset();
        EXPECT_TRUE(mock_device_->impl().get_unsafe_tracked_ids(trace_id).empty());
    }
    mock_device_->impl().unregister_active_trace(trace_id);
}

class MockHybridAllocatorTest : public MockAllocatorTest {
protected:
    bool hybrid_mode() const override { return true; }
};

TEST_P(MockHybridAllocatorTest, CPU_PhysicalResetPreservesSameAddressReplacement) {
    auto* device = mock_device_->impl().get_devices().at(0);
    auto& allocator = *device->allocator_impl();
    const auto core = allocator.get_logical_core_from_bank_id(0);
    for (const bool per_core : {false, true}) {
        for (const bool clear : {false, true}) {
            for (const bool destroy_before_reuse : {false, true}) {
                SCOPED_TRACE(
                    ::testing::Message() << "per_core=" << per_core << " clear=" << clear
                                         << " destroy_before_reuse=" << destroy_before_reuse);
                auto args = single_core_sharding(core);
                experimental::per_core_allocation::set_per_core_allocation(args, per_core);
                auto a = BufferImpl::create(device, 1024, 1024, BufferType::L1, args);
                const auto address = a->address();
                const auto footprint = replay_footprint(core, address);
                const auto old_id = a->unique_id();
                if (clear) {
                    allocator.clear();
                } else {
                    allocator.deallocate_buffers();
                }
                EXPECT_FALSE(a->is_allocated());
                EXPECT_FALSE(allocator.is_buffer_allocated_at(old_id, core, address));
                EXPECT_EQ(allocator.get_num_allocated_buffers(), 0u);
                EXPECT_FALSE(allocator.has_owned_lockstep_l1_allocations());
                EXPECT_TRUE(allocator.get_l1_per_core_allocations(0).empty());
                EXPECT_NO_THROW(detail::verify_ephemeral_l1_footprints(*mock_device_, footprint, "Allocator reset"));
                if (destroy_before_reuse) {
                    a.reset();
                }
                auto b = BufferImpl::create(device, 1024, 1024, BufferType::L1, args);
                ASSERT_EQ(b->address(), address);
                const auto ranges = per_core ? allocator.get_l1_per_core_allocations(0)
                                             : allocator.get_allocated_ranges(BufferType::L1);
                ASSERT_FALSE(ranges.empty());
                const auto bytes = allocator.get_statistics(BufferType::L1).total_allocated_bytes;
                auto nonowner = BufferImpl::create(device, address, 1024, 1024, BufferType::L1);
                allocator.deallocate_buffer(nonowner.get());
                if (a) {
                    allocator.deallocate_buffer(a.get());
                    a.reset();
                }
                EXPECT_TRUE(b->is_allocated());
                EXPECT_TRUE(allocator.is_buffer_allocated_at(b->unique_id(), core, address));
                EXPECT_EQ(allocator.get_num_allocated_buffers(), 1u);
                EXPECT_EQ(allocator.has_owned_lockstep_l1_allocations(), !per_core);
                EXPECT_EQ(allocator.get_statistics(BufferType::L1).total_allocated_bytes, bytes);
                EXPECT_EQ(
                    per_core ? allocator.get_l1_per_core_allocations(0)
                             : allocator.get_allocated_ranges(BufferType::L1),
                    ranges);
                if (!per_core) {
                    EXPECT_EQ(allocator.get_lockstep_l1_allocations(false).size(), 1u);
                }
                expect_replay_collision(
                    footprint,
                    per_core ? "overlaps a live per-core L1 allocation"
                             : "overlaps a live device lockstep L1 allocation");
                b.reset();
                EXPECT_EQ(allocator.get_num_allocated_buffers(), 0u);
                EXPECT_FALSE(allocator.has_owned_lockstep_l1_allocations());
                EXPECT_TRUE(allocator.get_l1_per_core_allocations(0).empty());
                EXPECT_TRUE(allocator.get_allocated_ranges(BufferType::L1).empty());
            }
        }
    }
}

TEST_P(MockHybridAllocatorTest, CPU_MeshResetRetiresMirrorsBeforeReusingTheirRanges) {
    auto& mesh_allocator = *mock_device_->allocator_impl();
    auto* device = mock_device_->impl().get_devices().at(0);
    auto& physical_allocator = *device->allocator_impl();
    const distributed::MeshCoordinate coord(0, 0);
    const auto core = physical_allocator.get_logical_core_from_bank_id(0);
    const distributed::DeviceLocalBufferConfig local{
        .page_size = 1024, .buffer_type = BufferType::L1, .bottom_up = true};
    for (const bool clear : {false, true}) {
        SCOPED_TRACE(::testing::Message() << "clear=" << clear);
        auto a = distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = 1024}, local, mock_device_.get());
        const auto address = a->address();
        ASSERT_NE(a->get_device_buffer(coord), nullptr);
        ASSERT_FALSE(physical_allocator.get_allocated_ranges(BufferType::L1).empty());
        EXPECT_FALSE(physical_allocator.has_owned_lockstep_l1_allocations());
        if (clear) {
            mesh_allocator.clear();
        } else {
            mesh_allocator.deallocate_buffers();
        }
        EXPECT_FALSE(a->is_allocated());
        EXPECT_THROW(a->get_device_buffer(coord), std::runtime_error);
        EXPECT_TRUE(physical_allocator.get_allocated_ranges(BufferType::L1).empty());
        // A larger replacement must reserve its full extent, not reuse A's smaller mirror.
        auto larger_local = local;
        larger_local.page_size = 2048;
        auto b = distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = 2048}, larger_local, mock_device_.get());
        ASSERT_EQ(b->address(), address);
        const auto mirrored_ranges = physical_allocator.get_allocated_ranges(BufferType::L1);
        ASSERT_EQ(mirrored_ranges.size(), 1u);
        EXPECT_EQ(mirrored_ranges.front().second - address, b->aligned_size_per_bank());
        a.reset();
        EXPECT_EQ(physical_allocator.get_allocated_ranges(BufferType::L1), mirrored_ranges);
        EXPECT_TRUE(b->is_allocated());
        auto args = single_core_sharding(core);
        experimental::per_core_allocation::set_per_core_allocation(args, true);
        auto per_core = BufferImpl::create(device, 1024, 1024, BufferType::L1, args, true);
        const auto per_core_address = experimental::per_core_allocation::get_per_core_address(*per_core, core);
        EXPECT_GE(per_core_address, mirrored_ranges.front().second);
        b.reset();
        EXPECT_TRUE(physical_allocator.get_allocated_ranges(BufferType::L1).empty());
    }
}

TEST_P(MockHybridAllocatorTest, CPU_PhysicalResetPreventsStaleMeshUnmirrorOfOwnedReplacement) {
    auto* device = mock_device_->impl().get_devices().at(0);
    auto& allocator = *device->allocator_impl();
    const distributed::DeviceLocalBufferConfig local{
        .page_size = 1024, .buffer_type = BufferType::L1, .bottom_up = true};
    auto a =
        distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{.size = 1024}, local, mock_device_.get());
    const auto address = a->address();
    allocator.deallocate_buffers();
    auto b = BufferImpl::create(device, 1024, 1024, BufferType::L1, std::nullopt, true);
    ASSERT_EQ(b->address(), address);
    const auto ranges = allocator.get_allocated_ranges(BufferType::L1);
    a.reset();
    EXPECT_TRUE(b->is_allocated());
    EXPECT_TRUE(allocator.has_owned_lockstep_l1_allocations());
    EXPECT_TRUE(allocator.is_buffer_allocated_at(b->unique_id(), address));
    EXPECT_EQ(allocator.get_allocated_ranges(BufferType::L1), ranges);
}

TEST_P(MockHybridAllocatorTest, CPU_MeshResetAllowsImmediatePhysicalPerCoreReuse) {
    auto* device = mock_device_->impl().get_devices().at(0);
    auto& physical_allocator = *device->allocator_impl();
    const auto core = physical_allocator.get_logical_core_from_bank_id(0);
    const auto shard_args = single_core_sharding(core);
    auto a = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = 1024},
        distributed::DeviceLocalBufferConfig{
            .page_size = 1024, .buffer_type = BufferType::L1, .sharding_args = shard_args, .bottom_up = true},
        mock_device_.get());
    const auto address = a->address();
    mock_device_->allocator_impl()->deallocate_buffers();
    auto per_core_args = shard_args;
    experimental::per_core_allocation::set_per_core_allocation(per_core_args, true);
    // No physical range query may retire the mirror before this allocation does.
    auto b = BufferImpl::create(device, 1024, 1024, BufferType::L1, per_core_args, true);
    ASSERT_EQ(experimental::per_core_allocation::get_per_core_address(*b, core), address);
    a.reset();
    EXPECT_TRUE(physical_allocator.is_buffer_allocated_at(b->unique_id(), core, address));
    EXPECT_FALSE(physical_allocator.get_l1_per_core_allocations(0).empty());
    expect_replay_collision(replay_footprint(core, address), "overlaps a live per-core L1 allocation");
}

TEST_P(MockHybridAllocatorTest, CPU_PerCoreMeshResetInvalidatesCachedDeviceBuffer) {
    auto* device = mock_device_->impl().get_devices().at(0);
    auto& allocator = *device->allocator_impl();
    const auto core = allocator.get_logical_core_from_bank_id(0);
    auto args = single_core_sharding(core);
    experimental::per_core_allocation::set_per_core_allocation(args, true);
    auto a = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = 1024},
        distributed::DeviceLocalBufferConfig{.page_size = 1024, .buffer_type = BufferType::L1, .sharding_args = args},
        mock_device_.get());
    const distributed::MeshCoordinate coord(0, 0);
    const auto address = a->get_device_buffer(coord)->address();
    allocator.deallocate_buffers();
    EXPECT_FALSE(a->is_allocated());
    EXPECT_THROW(a->get_device_buffer(coord), std::runtime_error);
    auto b = BufferImpl::create(device, 1024, 1024, BufferType::L1, args);
    ASSERT_EQ(b->address(), address);
    a.reset();
    EXPECT_TRUE(allocator.is_buffer_allocated_at(b->unique_id(), core, address));
    EXPECT_FALSE(allocator.get_l1_per_core_allocations(0).empty());
}

INSTANTIATE_TEST_SUITE_P(
    MockArch,
    MockAllocatorTest,
    ::testing::Values(tt::ARCH::WORMHOLE_B0, tt::ARCH::BLACKHOLE, tt::ARCH::QUASAR),
    ::testing::PrintToStringParamName());

INSTANTIATE_TEST_SUITE_P(
    MockArch,
    MockHybridAllocatorTest,
    ::testing::Values(tt::ARCH::WORMHOLE_B0, tt::ARCH::BLACKHOLE, tt::ARCH::QUASAR),
    ::testing::PrintToStringParamName());

}  // namespace tt::tt_metal

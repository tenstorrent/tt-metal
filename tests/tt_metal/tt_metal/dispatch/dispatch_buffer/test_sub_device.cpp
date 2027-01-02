// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/experimental/allocation_context.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/mesh/sub_device.hpp>
#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <variant>
#include <vector>

#include <fmt/format.h>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include "command_queue_fixture.hpp"
#include "gtest/gtest.h"
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include "llrt.hpp"
#include <tt_stl/span.hpp>
#include <tt-metalium/mesh/sub_device_types.hpp>
#include "tt_metal/test_utils/stimulus.hpp"
#include <tt-umd/types/xy_pair.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include "tt_metal/distributed/mesh_device_impl.hpp"
#include <tt-metalium/experimental/trace_allocation_tracker.hpp>

#include <tt-metalium/experimental/prefetcher_pipe.hpp>
#include "sub_device_test_utils.hpp"
#include "unit_tests_dispatch_utils.hpp"

namespace tt::tt_metal {

namespace {

// A one-pipe PrefetcherPipeSpace over sender (0,0) and receiver (1,0), 1 KiB ring.
experimental::PrefetcherPipeSpaceConfig make_pipe_space_config() {
    return experimental::PrefetcherPipeSpaceConfig{
        .sender_cores = CoreRangeSet(CoreRange({0, 0})),
        .receiver_domain = CoreRangeSet(CoreRange({1, 0})),
        .ring_size = 1024,
        .max_receivers_per_pipe = 1,
    };
}

}  // namespace

TEST_F(UnitMeshCQSingleCardFixture, TensixTestSubDeviceAllocations) {
    auto mesh_device = devices_[0];
    if (!has_at_least_worker_cores(*mesh_device, 2)) {
        GTEST_SKIP();
    }
    uint32_t local_l1_size = 3200;
    const auto [sharded_cores_1, sharded_cores_2] = two_disjoint_core_sets(
        *mesh_device,
        CoreRange({0, 0}, {2, 2}),
        CoreRangeSet(std::vector{CoreRange({3, 3}, {3, 3}), CoreRange({4, 4}, {4, 4})}));
    SubDevice sub_device_1(std::array{sharded_cores_1});
    SubDevice sub_device_2(std::array{sharded_cores_2});

    const auto device_id = mesh_device->get_device_ids()[0];
    auto sub_device_manager_1 = mesh_device->create_sub_device_manager({sub_device_1}, local_l1_size);
    auto sub_device_manager_2 = mesh_device->create_sub_device_manager({sub_device_1, sub_device_2}, local_l1_size);
    DeviceAddr l1_unreserved_base = mesh_device->allocator()->get_base_allocator_addr(HalMemType::L1);
    DeviceAddr max_addr = l1_unreserved_base + local_l1_size;

    auto sharded_cores_1_vec = corerange_to_cores(sharded_cores_1, std::nullopt, true);
    auto sharded_cores_2_vec = corerange_to_cores(sharded_cores_2, std::nullopt, true);

    uint32_t page_size_1 = 32;
    distributed::ReplicatedBufferConfig replicated_config_1 = {
        sharded_cores_1.num_cores() * page_size_1,
    };

    ShardSpecBuffer shard_spec_buffer_1 =
        ShardSpecBuffer(sharded_cores_1, {1, 1}, ShardOrientation::ROW_MAJOR, {1, 1}, {sharded_cores_1.num_cores(), 1});
    distributed::DeviceLocalBufferConfig local_config_1 = {
        .page_size = page_size_1,
        .buffer_type = BufferType::L1,
        .sharding_args = BufferShardingArgs(shard_spec_buffer_1, TensorMemoryLayout::HEIGHT_SHARDED),
        .bottom_up = false,
        .sub_device_id = SubDeviceId{0}};
    auto input_1 = tt::test_utils::generate_uniform_random_vector<uint32_t>(
        0, 100, sharded_cores_1.num_cores() * page_size_1 / sizeof(uint32_t));

    ShardSpecBuffer shard_spec_buffer_2 =
        ShardSpecBuffer(sharded_cores_2, {1, 1}, ShardOrientation::ROW_MAJOR, {1, 1}, {sharded_cores_2.num_cores(), 1});
    uint32_t page_size_2 = 64;
    distributed::ReplicatedBufferConfig replicated_config_2 = {
        sharded_cores_2.num_cores() * page_size_2,
    };
    distributed::DeviceLocalBufferConfig local_config_2 = {
        .page_size = page_size_2,
        .buffer_type = BufferType::L1,
        .sharding_args = BufferShardingArgs(shard_spec_buffer_2, TensorMemoryLayout::HEIGHT_SHARDED),
        .bottom_up = false,
        .sub_device_id = SubDeviceId{1}};
    auto input_2 = tt::test_utils::generate_uniform_random_vector<uint32_t>(
        0, 100, sharded_cores_2.num_cores() * page_size_2 / sizeof(uint32_t));

    uint32_t page_size_3 = 1024;
    distributed::ReplicatedBufferConfig replicated_config_3 = {
        page_size_3,
    };
    distributed::DeviceLocalBufferConfig local_config_3 = {
        .page_size = page_size_3,
        .buffer_type = BufferType::L1,
        .sharding_args = std::nullopt,
        .bottom_up = false,
        .sub_device_id = std::nullopt};
    auto input_3 = tt::test_utils::generate_uniform_random_vector<uint32_t>(0, 100, page_size_3 / sizeof(uint32_t));

    std::vector<CoreCoord> physical_cores_1;
    physical_cores_1.reserve(sharded_cores_1_vec.size());
    for (const auto& core : sharded_cores_1_vec) {
        physical_cores_1.push_back(mesh_device->worker_core_from_logical_core(core));
    }

    std::vector<CoreCoord> physical_cores_2;
    physical_cores_2.reserve(sharded_cores_2_vec.size());
    for (const auto& core : sharded_cores_2_vec) {
        physical_cores_2.push_back(mesh_device->worker_core_from_logical_core(core));
    }

    mesh_device->load_sub_device_manager(sub_device_manager_1);

    auto buffer_1 = distributed::MeshBuffer::create(replicated_config_1, local_config_1, mesh_device.get());
    EXPECT_TRUE(buffer_1->address() <= max_addr - buffer_1->aligned_page_size());
    distributed::EnqueueWriteMeshBuffer(mesh_device->mesh_command_queue(0), buffer_1, input_1, false);
    std::vector<uint32_t> output_1;
    distributed::ReadShard(mesh_device->mesh_command_queue(0), output_1, buffer_1, zero_coord_, true);
    EXPECT_EQ(input_1, output_1);
    auto input_1_it = input_1.begin();
    for (const auto& physical_core : physical_cores_1) {
        auto readback = tt::tt_metal::MetalContext::instance().get_cluster().read_core(
            device_id, physical_core, buffer_1->address(), page_size_1);
        EXPECT_TRUE(std::equal(input_1_it, input_1_it + page_size_1 / sizeof(uint32_t), readback.begin()));
        input_1_it += page_size_1 / sizeof(uint32_t);
    }

    auto buffer_2 = distributed::MeshBuffer::create(replicated_config_3, local_config_3, mesh_device.get());
    local_config_1.sub_device_id = SubDeviceId{1};
    EXPECT_THROW(
        distributed::MeshBuffer::create(replicated_config_1, local_config_1, mesh_device.get()), std::exception);
    EXPECT_THROW(mesh_device->clear_loaded_sub_device_manager(), std::exception);
    EXPECT_THROW(mesh_device->load_sub_device_manager(sub_device_manager_2), std::exception);
    buffer_1->deallocate();
    buffer_2->deallocate();
    mesh_device->clear_loaded_sub_device_manager();
    mesh_device->load_sub_device_manager(sub_device_manager_2);

    auto buffer_3 = distributed::MeshBuffer::create(replicated_config_2, local_config_2, mesh_device.get());
    EXPECT_TRUE(buffer_3->address() <= max_addr - buffer_3->aligned_page_size());
    distributed::EnqueueWriteMeshBuffer(mesh_device->mesh_command_queue(0), buffer_3, input_2, false);
    std::vector<uint32_t> output_2;
    distributed::ReadShard(mesh_device->mesh_command_queue(0), output_2, buffer_3, zero_coord_, true);
    EXPECT_EQ(input_2, output_2);
    auto input_2_it = input_2.begin();
    for (const auto& physical_core : physical_cores_2) {
        auto readback = tt::tt_metal::MetalContext::instance().get_cluster().read_core(
            device_id, physical_core, buffer_3->address(), page_size_2);
        EXPECT_TRUE(std::equal(input_2_it, input_2_it + page_size_2 / sizeof(uint32_t), readback.begin()));
        input_2_it += page_size_2 / sizeof(uint32_t);
    }
    local_config_1.sub_device_id = SubDeviceId{0};
    auto buffer_4 = distributed::MeshBuffer::create(replicated_config_1, local_config_1, mesh_device.get());
    EXPECT_TRUE(buffer_4->address() <= max_addr - buffer_4->aligned_page_size());
    local_config_3.sub_device_id = SubDeviceId{0};
    EXPECT_THROW(
        distributed::MeshBuffer::create(replicated_config_3, local_config_3, mesh_device.get()), std::exception);
}

TEST_F(UnitMeshCQSingleCardFixture, TensixTestSubDeviceAllocationsStartAbovePersistentPipe) {
    constexpr DeviceAddr local_l1_size = 3200;
    constexpr uint32_t page_size = 32;
    const CoreRangeSet cores(CoreRange({0, 0}, {1, 0}));
    auto mesh_device = devices_[0];
    if (!has_at_least_worker_cores(*mesh_device, 2)) {
        GTEST_SKIP();
    }

    // Persistent pipe L1 on (0,0)-(1,0): the space reserves it, the pipe claims it.
    auto space = experimental::CreatePrefetcherPipeSpace(mesh_device->mesh_command_queue(0), make_pipe_space_config());
    auto pipe = space.create_pipe(CoreCoord(0, 0), CoreRangeSet(CoreRange({1, 0})));
    const DeviceAddr persistent_end = pipe.config_address() + pipe.config_page_size();

    SubDevice sub_device(std::array{cores});
    const auto manager = mesh_device->create_sub_device_manager({sub_device}, local_l1_size);
    mesh_device->load_sub_device_manager(manager);

    ShardSpecBuffer shard_spec(cores, {1, 1}, ShardOrientation::ROW_MAJOR, {1, 1}, {cores.num_cores(), 1});
    distributed::ReplicatedBufferConfig local_replicated_config = {
        cores.num_cores() * page_size,
    };
    distributed::DeviceLocalBufferConfig local_config = {
        .page_size = page_size,
        .buffer_type = BufferType::L1,
        .sharding_args = BufferShardingArgs(shard_spec, TensorMemoryLayout::HEIGHT_SHARDED),
        .bottom_up = true,
        .sub_device_id = SubDeviceId{0},
    };
    auto local_buffer = distributed::MeshBuffer::create(local_replicated_config, local_config, mesh_device.get());
    EXPECT_GE(local_buffer->address(), persistent_end);
    EXPECT_LT(local_buffer->address(), persistent_end + local_l1_size);

    distributed::ReplicatedBufferConfig global_replicated_config = {
        page_size,
    };
    distributed::DeviceLocalBufferConfig global_config = {
        .page_size = page_size,
        .buffer_type = BufferType::L1,
        .sharding_args = std::nullopt,
        .bottom_up = true,
        .sub_device_id = std::nullopt,
    };
    auto global_buffer = distributed::MeshBuffer::create(global_replicated_config, global_config, mesh_device.get());
    EXPECT_GE(global_buffer->address(), persistent_end + local_l1_size);

    local_buffer->deallocate();
    global_buffer->deallocate();
    mesh_device->clear_loaded_sub_device_manager();
    mesh_device->remove_sub_device_manager(manager);
}

TEST_F(UnitMeshCQSingleCardFixture, TensixTestSubDeviceManagerSealsPersistentL1UntilRemoved) {
    constexpr DeviceAddr local_l1_size = 3200;
    auto mesh_device = devices_[0];
    if (!has_at_least_worker_cores(*mesh_device, 2)) {
        GTEST_SKIP();
    }

    const CoreRangeSet cores(CoreRange({0, 0}, {1, 0}));
    SubDevice sub_device(std::array{cores});
    const auto manager = mesh_device->create_sub_device_manager({sub_device}, local_l1_size);

    EXPECT_THROW(
        experimental::CreatePrefetcherPipeSpace(mesh_device->mesh_command_queue(0), make_pipe_space_config()),
        std::exception);

    mesh_device->remove_sub_device_manager(manager);
    EXPECT_NO_THROW(
        experimental::CreatePrefetcherPipeSpace(mesh_device->mesh_command_queue(0), make_pipe_space_config()));
}

TEST_F(UnitMeshCQSingleCardFixture, TensixTestSubDeviceBankIds) {
    uint32_t local_l1_size = 3200;
    auto mesh_device = devices_[0];
    const CoreRangeSet desired_cores(
        std::array{CoreRange({5, 4}, {5, 4}), CoreRange({3, 2}, {3, 3}), CoreRange({0, 0}, {2, 2})});
    const CoreRange workers = worker_grid(*mesh_device);
    SubDevice sub_device(std::array{workers.contains(desired_cores) ? desired_cores : CoreRangeSet(workers)});

    auto sub_device_manager = mesh_device->create_sub_device_manager({sub_device}, local_l1_size);
    mesh_device->load_sub_device_manager(sub_device_manager);

    auto cores_vec = corerange_to_cores(mesh_device->worker_cores(HalProgrammableCoreType::TENSIX, SubDeviceId{0}));
    for (const auto& core : cores_vec) {
        auto global_bank_id = mesh_device->allocator()->get_bank_ids_from_logical_core(BufferType::L1, core)[0];
        auto sub_device_bank_id =
            mesh_device->allocator(SubDeviceId{0})->get_bank_ids_from_logical_core(BufferType::L1, core)[0];
        EXPECT_EQ(global_bank_id, sub_device_bank_id);
    }
}

TEST_F(UnitMeshCQSingleCardFixture, TraceAllocationTrackerCoversSubDeviceAllocators) {
    if (!trace_allocation_tracking_enabled()) {
        GTEST_SKIP() << "requires TT_METAL_TRACE_ALLOC_TRACKING=1 at startup";
    }

    constexpr uint32_t page_size = 32;
    constexpr uint32_t local_l1_size = 3200;
    auto mesh_device = devices_[0];
    CoreRangeSet shard_cores = CoreRange({0, 0}, {0, 0});
    SubDevice sub_device(std::array{shard_cores});
    auto manager = mesh_device->create_sub_device_manager({sub_device}, local_l1_size);
    mesh_device->load_sub_device_manager(manager);

    distributed::ReplicatedBufferConfig replicated_config = {.size = page_size};
    ShardSpecBuffer shard_spec(shard_cores, {1, 1}, ShardOrientation::ROW_MAJOR, {1, 1}, {shard_cores.num_cores(), 1});
    distributed::DeviceLocalBufferConfig local_config = {
        .page_size = page_size,
        .buffer_type = BufferType::L1,
        .sharding_args = BufferShardingArgs(shard_spec, TensorMemoryLayout::HEIGHT_SHARDED),
        .bottom_up = false,
        .sub_device_id = SubDeviceId{0}};

    constexpr distributed::MeshTraceId trace_id{0x1234};
    distributed::trace_allocation_tracker::register_active_trace(mesh_device.get(), trace_id);

    auto tracked = distributed::MeshBuffer::create(replicated_config, local_config, mesh_device.get());
    auto tracked_id = tracked->unique_id().value();
    EXPECT_TRUE(distributed::trace_allocation_tracker::get_unsafe_tracked_ids(mesh_device.get(), trace_id)
                    .contains(tracked_id));
    EXPECT_TRUE(distributed::trace_allocation_tracker::get_all_unsafe_tracked_ids().contains(tracked_id));

    distributed::trace_allocation_tracker::push_corruptible_allocation_scope(mesh_device.get());
    auto acknowledged = distributed::MeshBuffer::create(replicated_config, local_config, mesh_device.get());
    distributed::trace_allocation_tracker::pop_corruptible_allocation_scope(mesh_device.get());
    EXPECT_FALSE(distributed::trace_allocation_tracker::get_unsafe_tracked_ids(mesh_device.get(), trace_id)
                     .contains(acknowledged->unique_id().value()));

    std::shared_ptr<distributed::MeshBuffer> program_cache_allocation;
    {
        AllocationContextGuard guard("program_cache:test");
        program_cache_allocation = distributed::MeshBuffer::create(replicated_config, local_config, mesh_device.get());
    }
    auto program_cache_allocation_id = program_cache_allocation->unique_id().value();
    EXPECT_EQ(
        distributed::trace_allocation_tracker::get_unsafe_tracked_ids(mesh_device.get(), trace_id)
            .contains(program_cache_allocation_id),
        !trace_allocation_skip_program_cache_enabled());

    tracked->deallocate();
    // Aggregate accounting is not allowed to rely on a per-trace query to
    // discover and lazily retire the deallocated buffer.
    if (trace_allocation_diagnostics_enabled()) {
        EXPECT_FALSE(distributed::trace_allocation_tracker::get_all_unsafe_tracked_ids().contains(tracked_id));
    }
    EXPECT_FALSE(distributed::trace_allocation_tracker::get_unsafe_tracked_ids(mesh_device.get(), trace_id)
                     .contains(tracked_id));
    if (trace_allocation_diagnostics_enabled()) {
        const auto pending_ids = distributed::trace_allocation_tracker::drain_pending_traceback_ids();
        EXPECT_EQ(std::ranges::find(pending_ids, tracked_id), pending_ids.end());
    }

    auto cross_thread = distributed::MeshBuffer::create(replicated_config, local_config, mesh_device.get());
    const auto cross_thread_id = cross_thread->unique_id().value();
    std::thread deallocator([cross_thread]() { cross_thread->deallocate(); });
    deallocator.join();
    if (trace_allocation_diagnostics_enabled()) {
        EXPECT_FALSE(distributed::trace_allocation_tracker::get_all_unsafe_tracked_ids().contains(cross_thread_id));
        // Deallocation from another thread is allowed to leave this thread's
        // pending ID for live-set reconciliation at its next drain.
        distributed::trace_allocation_tracker::drain_pending_traceback_ids();
    }

    program_cache_allocation->deallocate();
    EXPECT_FALSE(distributed::trace_allocation_tracker::get_unsafe_tracked_ids(mesh_device.get(), trace_id)
                     .contains(program_cache_allocation_id));
    distributed::trace_allocation_tracker::unregister_active_trace(mesh_device.get(), trace_id);
}

TEST_F(UnitMeshCQSingleCardFixture, TraceAllocationTrackerRegistrationIsIdempotent) {
    if (!trace_allocation_tracking_enabled()) {
        GTEST_SKIP() << "requires TT_METAL_TRACE_ALLOC_TRACKING=1 at startup";
    }

    constexpr uint32_t page_size = 32;
    constexpr distributed::MeshTraceId trace_id{0x1236};
    auto mesh_device = devices_[0];
    distributed::ReplicatedBufferConfig replicated_config = {.size = page_size};
    distributed::DeviceLocalBufferConfig global_config = {
        .page_size = page_size,
        .buffer_type = BufferType::DRAM,
    };

    distributed::trace_allocation_tracker::unregister_active_trace(mesh_device.get(), trace_id);
    distributed::trace_allocation_tracker::register_active_trace(mesh_device.get(), trace_id);
    distributed::trace_allocation_tracker::register_active_trace(mesh_device.get(), trace_id);

    auto tracked = distributed::MeshBuffer::create(replicated_config, global_config, mesh_device.get());
    const auto tracked_id = tracked->unique_id().value();
    EXPECT_TRUE(distributed::trace_allocation_tracker::get_unsafe_tracked_ids(mesh_device.get(), trace_id)
                    .contains(tracked_id));

    distributed::trace_allocation_tracker::unregister_active_trace(mesh_device.get(), trace_id);
    EXPECT_TRUE(distributed::trace_allocation_tracker::get_unsafe_tracked_ids(mesh_device.get(), trace_id).empty());
    EXPECT_FALSE(distributed::trace_allocation_tracker::get_all_unsafe_tracked_ids().contains(tracked_id));
    distributed::trace_allocation_tracker::unregister_active_trace(mesh_device.get(), trace_id);
    tracked->deallocate();
}

TEST_F(UnitMeshCQSingleCardFixture, TraceAllocationTrackerManagerRemovalClearsGlobalState) {
    if (!trace_allocation_tracking_enabled()) {
        GTEST_SKIP() << "requires TT_METAL_TRACE_ALLOC_TRACKING=1 at startup";
    }

    constexpr uint32_t page_size = 32;
    constexpr uint32_t local_l1_size = 3200;
    constexpr distributed::MeshTraceId trace_id{0x2347};
    auto mesh_device = devices_[0];

    CoreRangeSet shard_cores = CoreRange({0, 0}, {0, 0});
    SubDevice sub_device(std::array{shard_cores});
    auto manager = mesh_device->create_sub_device_manager({sub_device}, local_l1_size);
    mesh_device->load_sub_device_manager(manager);
    distributed::trace_allocation_tracker::register_active_trace(mesh_device.get(), trace_id);
    mesh_device->clear_loaded_sub_device_manager();

    // Removing the manager destroys its local allocators first. The tracker
    // must still retire that manager's traces from the surviving global allocator.
    mesh_device->remove_sub_device_manager(manager);

    distributed::ReplicatedBufferConfig replicated_config = {.size = page_size};
    distributed::DeviceLocalBufferConfig global_config = {
        .page_size = page_size,
        .buffer_type = BufferType::DRAM,
    };
    auto global = distributed::MeshBuffer::create(replicated_config, global_config, mesh_device.get());
    EXPECT_TRUE(mesh_device->impl().get_unsafe_tracked_ids(manager, trace_id).empty());
    global->deallocate();
}

// Runs in both tracking modes: registration lifecycle bookkeeping must tolerate
// unknown and repeated releases, while the same numeric trace id remains
// independent across sub-device managers.
TEST_F(UnitMeshCQSingleCardFixture, TraceAllocationTrackerLifecycleToleratesImbalance) {
    constexpr uint32_t page_size = 32;
    constexpr uint32_t local_l1_size = 3200;
    constexpr distributed::MeshTraceId never_registered{0x2345};
    constexpr distributed::MeshTraceId shared_trace_id{0x2346};
    auto mesh_device = devices_[0];

    distributed::trace_allocation_tracker::unregister_active_trace(mesh_device.get(), never_registered);

    CoreRangeSet shard_cores = CoreRange({0, 0}, {0, 0});
    SubDevice sub_device(std::array{shard_cores});
    auto manager_a = mesh_device->create_sub_device_manager({sub_device}, local_l1_size);
    auto manager_b = mesh_device->create_sub_device_manager({sub_device}, local_l1_size);

    mesh_device->load_sub_device_manager(manager_a);
    distributed::trace_allocation_tracker::register_active_trace(mesh_device.get(), shared_trace_id);
    distributed::trace_allocation_tracker::register_active_trace(mesh_device.get(), shared_trace_id);
    mesh_device->clear_loaded_sub_device_manager();

    mesh_device->load_sub_device_manager(manager_b);
    distributed::trace_allocation_tracker::register_active_trace(mesh_device.get(), shared_trace_id);
    distributed::trace_allocation_tracker::unregister_active_trace(mesh_device.get(), shared_trace_id);
    distributed::trace_allocation_tracker::unregister_active_trace(mesh_device.get(), shared_trace_id);
    mesh_device->clear_loaded_sub_device_manager();

    // Releasing manager B's trace must not release manager A's trace with the same numeric id.
    mesh_device->load_sub_device_manager(manager_a);
    distributed::ReplicatedBufferConfig replicated_config = {.size = page_size};
    distributed::DeviceLocalBufferConfig global_config = {
        .page_size = page_size,
        .buffer_type = BufferType::DRAM,
    };
    auto tracked = distributed::MeshBuffer::create(replicated_config, global_config, mesh_device.get());
    if (trace_allocation_tracking_enabled()) {
        EXPECT_TRUE(mesh_device->impl()
                        .get_unsafe_tracked_ids(manager_a, shared_trace_id)
                        .contains(tracked->unique_id().value()));
    }

    distributed::trace_allocation_tracker::unregister_active_trace(mesh_device.get(), shared_trace_id);
    distributed::trace_allocation_tracker::unregister_active_trace(mesh_device.get(), shared_trace_id);
    tracked->deallocate();
    mesh_device->clear_loaded_sub_device_manager();
    mesh_device->remove_sub_device_manager(manager_a);
    mesh_device->remove_sub_device_manager(manager_b);
}

TEST_F(UnitMeshCQSingleCardFixture, TraceAllocationTrackerRoutesGlobalAndManagerLocalAllocations) {
    if (!trace_allocation_tracking_enabled()) {
        GTEST_SKIP() << "requires TT_METAL_TRACE_ALLOC_TRACKING=1 at startup";
    }

    constexpr uint32_t page_size = 32;
    constexpr uint32_t local_l1_size = 3200;
    constexpr distributed::MeshTraceId shared_trace_id{0x1237};
    auto mesh_device = devices_[0];
    CoreRangeSet shard_cores = CoreRange({0, 0}, {0, 0});
    SubDevice sub_device(std::array{shard_cores});
    auto manager_a = mesh_device->create_sub_device_manager({sub_device}, local_l1_size);
    auto manager_b = mesh_device->create_sub_device_manager({sub_device}, local_l1_size);

    distributed::ReplicatedBufferConfig replicated_config = {.size = page_size};
    ShardSpecBuffer shard_spec(shard_cores, {1, 1}, ShardOrientation::ROW_MAJOR, {1, 1}, {1, 1});
    distributed::DeviceLocalBufferConfig local_config = {
        .page_size = page_size,
        .buffer_type = BufferType::L1,
        .sharding_args = BufferShardingArgs(shard_spec, TensorMemoryLayout::HEIGHT_SHARDED),
        .bottom_up = false,
        .sub_device_id = SubDeviceId{0}};
    distributed::DeviceLocalBufferConfig global_config = {
        .page_size = page_size,
        .buffer_type = BufferType::DRAM,
    };

    mesh_device->load_sub_device_manager(manager_a);
    distributed::trace_allocation_tracker::register_active_trace(mesh_device.get(), shared_trace_id);
    mesh_device->clear_loaded_sub_device_manager();

    mesh_device->load_sub_device_manager(manager_b);
    distributed::trace_allocation_tracker::register_active_trace(mesh_device.get(), shared_trace_id);
    auto local_b = distributed::MeshBuffer::create(replicated_config, local_config, mesh_device.get());
    auto global = distributed::MeshBuffer::create(replicated_config, global_config, mesh_device.get());
    const auto local_b_id = local_b->unique_id().value();
    const auto global_id = global->unique_id().value();

    auto unsafe_for_a = mesh_device->impl().get_unsafe_tracked_ids(manager_a, shared_trace_id);
    auto unsafe_for_b = mesh_device->impl().get_unsafe_tracked_ids(manager_b, shared_trace_id);
    EXPECT_FALSE(unsafe_for_a.contains(local_b_id));
    EXPECT_TRUE(unsafe_for_a.contains(global_id));
    EXPECT_TRUE(unsafe_for_b.contains(local_b_id));
    EXPECT_TRUE(unsafe_for_b.contains(global_id));

    local_b->deallocate();
    mesh_device->clear_loaded_sub_device_manager();
    mesh_device->load_sub_device_manager(manager_a);
    auto local_a = distributed::MeshBuffer::create(replicated_config, local_config, mesh_device.get());
    const auto local_a_id = local_a->unique_id().value();

    unsafe_for_a = mesh_device->impl().get_unsafe_tracked_ids(manager_a, shared_trace_id);
    unsafe_for_b = mesh_device->impl().get_unsafe_tracked_ids(manager_b, shared_trace_id);
    EXPECT_TRUE(unsafe_for_a.contains(local_a_id));
    EXPECT_TRUE(unsafe_for_a.contains(global_id));
    EXPECT_FALSE(unsafe_for_b.contains(local_a_id));
    EXPECT_TRUE(unsafe_for_b.contains(global_id));

    local_a->deallocate();
    distributed::trace_allocation_tracker::unregister_active_trace(mesh_device.get(), shared_trace_id);
    mesh_device->clear_loaded_sub_device_manager();
    mesh_device->load_sub_device_manager(manager_b);
    EXPECT_TRUE(distributed::trace_allocation_tracker::get_unsafe_tracked_ids(mesh_device.get(), shared_trace_id)
                    .contains(global_id));
    distributed::trace_allocation_tracker::unregister_active_trace(mesh_device.get(), shared_trace_id);
    global->deallocate();
}

TEST_F(UnitMeshCQSingleCardFixture, TraceAllocationTrackerTagsLazyProgramBuffersAtAllocationSite) {
    if (!trace_allocation_tracking_enabled()) {
        GTEST_SKIP() << "requires TT_METAL_TRACE_ALLOC_TRACKING=1 at startup";
    }

    auto mesh_device = devices_[0];
    auto buffers_before = mesh_device->allocator()->get_allocated_buffers();
    constexpr distributed::MeshTraceId trace_id{0x1235};
    distributed::trace_allocation_tracker::register_active_trace(mesh_device.get(), trace_id);

    distributed::MeshWorkload workload;
    Program program = make_single_kernel_program(
        *mesh_device,
        "blank",
        "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp",
        CoreRangeSet(CoreRange({0, 0})),
        {HalProgrammableCoreType::TENSIX, HalProcessorClassType::DM, 0});
    workload.add_program(distributed::MeshCoordinateRange(mesh_device->shape()), std::move(program));
    distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(0), workload, true);

    auto unsafe = distributed::trace_allocation_tracker::get_unsafe_tracked_ids(mesh_device.get(), trace_id);
    auto buffers_after = mesh_device->allocator()->get_allocated_buffers();
    std::vector<Buffer*> ordered_buffers_after(buffers_after.begin(), buffers_after.end());
    std::ranges::sort(ordered_buffers_after, {}, [](const Buffer* buffer) { return buffer->unique_id(); });
    std::vector<size_t> new_buffer_ids;
    for (auto* buffer : ordered_buffers_after) {
        if (!buffers_before.contains(buffer)) {
            new_buffer_ids.push_back(buffer->unique_id());
        }
    }

    EXPECT_FALSE(new_buffer_ids.empty());
    if (trace_allocation_skip_program_cache_enabled()) {
        for (size_t buffer_id : new_buffer_ids) {
            EXPECT_FALSE(unsafe.contains(buffer_id));
        }
    } else {
        EXPECT_TRUE(std::any_of(new_buffer_ids.begin(), new_buffer_ids.end(), [&](size_t buffer_id) {
            auto it = unsafe.find(buffer_id);
            return it != unsafe.end() && it->second == "program_cache: kernel binaries";
        }));
    }

    distributed::trace_allocation_tracker::unregister_active_trace(mesh_device.get(), trace_id);
}

// MeshCommandQueue::enqueue_trace is public, and the queue is where every replay is checked: a direct call is refused
// while an L1 buffer allocated after the capture sits in the trace's circular buffers, always, and while a buffer
// allocated after the capture is alive, with TT_METAL_TRACE_ALLOC_TRACKING=1.
TEST_F(UnitMeshCQSingleCardFixture, TraceAllocationTrackerChecksDirectQueueReplay) {
    auto mesh_device = devices_[0];
    auto& cq = mesh_device->mesh_command_queue(0);

    // Its only L1 is a circular buffer, which sits at the bottom of L1.
    constexpr uint32_t cb_page_size = 2048;
    const CoreRange core({0, 0}, {0, 0});
    Program program = CreateProgram(*mesh_device);
    CreateCircularBuffer(
        program,
        core,
        CircularBufferConfig(32 * cb_page_size, {{0, tt::DataFormat::Float16_b}}).set_page_size(0, cb_page_size));
    CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp",
        core,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
    distributed::MeshWorkload workload;
    workload.add_program(distributed::MeshCoordinateRange(mesh_device->shape()), std::move(program));
    distributed::EnqueueMeshWorkload(cq, workload, /*blocking=*/true);

    const auto trace_id = mesh_device->begin_mesh_trace(cq);
    distributed::EnqueueMeshWorkload(cq, workload, /*blocking=*/false);
    mesh_device->end_mesh_trace(cq, trace_id);

    auto expect_refused = [&](const std::string& message) {
        try {
            cq.enqueue_trace(trace_id, /*blocking=*/true);
            ADD_FAILURE() << "Expected the replay to be refused with: " << message;
        } catch (const std::exception& e) {
            EXPECT_NE(std::string(e.what()).find(message), std::string::npos)
                << "Expected: " << message << "\nGot: " << e.what();
        }
    };

    // Fill L1 from the top until the allocator runs out at the bottom, over the circular buffer.
    constexpr uint32_t page_size = 16 * 1024;
    const distributed::ReplicatedBufferConfig l1_size = {
        .size = page_size * mesh_device->allocator()->get_num_banks(BufferType::L1)};
    const distributed::DeviceLocalBufferConfig l1_config = {
        .page_size = page_size, .buffer_type = BufferType::L1, .bottom_up = false};
    std::vector<std::shared_ptr<distributed::MeshBuffer>> l1_buffers;
    try {
        while (l1_buffers.size() < 4096) {
            l1_buffers.push_back(distributed::MeshBuffer::create(l1_size, l1_config, mesh_device.get()));
        }
    } catch (const std::exception&) {
    }
    ASSERT_FALSE(l1_buffers.empty());
    expect_refused(fmt::format("Replaying trace {} would overwrite the L1 buffer at", *trace_id));
    l1_buffers.clear();
    cq.enqueue_trace(trace_id, /*blocking=*/true);

    if (trace_allocation_tracking_mode() == TraceAllocationTrackingMode::All) {
        auto late = distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = page_size},
            distributed::DeviceLocalBufferConfig{.page_size = page_size, .buffer_type = BufferType::DRAM},
            mesh_device.get());
        expect_refused(fmt::format("allocated after its capture:\n  buffer {}\n", late->unique_id().value()));
        late->deallocate();
        cq.enqueue_trace(trace_id, /*blocking=*/true);
    }
    mesh_device->release_mesh_trace(trace_id);
}
}  // namespace tt::tt_metal

// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Metal has no implicit command queue selection for these APIs: the queue that performs the write is passed as a
// MeshCommandQueue& (command queue 0 when the overload without a queue is used). These tests check that the given
// queue is honored, that objects are created on the queue's MeshDevice, and that resetting a semaphore through a queue
// of a different MeshDevice is rejected.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/forge_backdoor/global_semaphore.hpp>
#include <tt-metalium/experimental/global_circular_buffer.hpp>
#include <tt-metalium/experimental/inspector.hpp>
#include <tt-metalium/experimental/prefetcher_pipe.hpp>
#include <tt-metalium/memory/cross_program/global_circular_buffer.hpp>
#include <tt-metalium/memory/cross_program/global_semaphore.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/execution/mesh_command_queue.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>

#include "impl/context/metal_context.hpp"
#include "impl/dataflow_buffer/prefetcher_pipe.hpp"
#include "tests/tt_metal/tt_metal/common/multi_device_fixture.hpp"

namespace tt::tt_metal::distributed {
namespace {

using ExplicitCqTest = GenericMultiCQMeshDeviceFixture;

constexpr uint8_t kOutOfRangeCqId = 2;  // The fixture opens exactly 2 command queues.

uint32_t read_semaphore(const MeshDevice& mesh_device, const CoreCoord& logical_core, DeviceAddr address) {
    const auto device_id = mesh_device.get_device_ids()[0];
    return MetalContext::instance().get_cluster().read_core(
        device_id, mesh_device.worker_core_from_logical_core(logical_core), address, sizeof(uint32_t))[0];
}

TEST_F(ExplicitCqTest, GlobalSemaphoreCreateAndResetOnSecondQueue) {
    auto mesh_device = get_mesh_device();
    ASSERT_EQ(mesh_device->num_hw_cqs(), 2);
    auto& cq1 = mesh_device->mesh_command_queue(1);
    const CoreCoord core(0, 0);
    const CoreRangeSet cores(CoreRange(core, core));

    GlobalSemaphore semaphore(cq1, cores, /*initial_value=*/3);
    Synchronize(mesh_device.get(), std::nullopt);
    EXPECT_EQ(read_semaphore(*mesh_device, core, semaphore.address()), 3u);

    semaphore.reset_semaphore_value(7, cq1);
    Synchronize(mesh_device.get(), std::nullopt);
    EXPECT_EQ(read_semaphore(*mesh_device, core, semaphore.address()), 7u);

    // The overload without a queue uses cq 0.
    semaphore.reset_semaphore_value(9);
    Synchronize(mesh_device.get(), std::nullopt);
    EXPECT_EQ(read_semaphore(*mesh_device, core, semaphore.address()), 9u);
}

TEST_F(ExplicitCqTest, AddressBackedGlobalSemaphoreInitOnGivenQueue) {
    auto mesh_device = get_mesh_device();
    const CoreCoord core(0, 0);
    const CoreRangeSet cores(CoreRange(core, core));

    // Borrow the address of a regular semaphore as the caller-owned backing memory.
    GlobalSemaphore backing(*mesh_device, cores, /*initial_value=*/0);
    const DeviceAddr address = backing.address();

    auto at_address = experimental::CreateGlobalSemaphore(
        mesh_device->mesh_command_queue(1), cores, /*initial_value=*/5, BufferType::L1, address);
    Synchronize(mesh_device.get(), std::nullopt);
    EXPECT_EQ(read_semaphore(*mesh_device, core, address), 5u);

    auto at_address_default_cq =
        experimental::CreateGlobalSemaphore(*mesh_device, cores, /*initial_value=*/6, BufferType::L1, address);
    Synchronize(mesh_device.get(), std::nullopt);
    EXPECT_EQ(read_semaphore(*mesh_device, core, address), 6u);
}

TEST_F(ExplicitCqTest, GlobalCircularBufferConfigWriteOnSecondQueue) {
    auto mesh_device = get_mesh_device();
    const std::vector<std::pair<CoreCoord, CoreRangeSet>> mapping = {
        {CoreCoord(0, 0), CoreRangeSet(CoreRange(CoreCoord(1, 1), CoreCoord(1, 1)))}};

    {
        experimental::GlobalCircularBuffer gcb(mesh_device->mesh_command_queue(1), mapping, 3200);
        Synchronize(mesh_device.get(), std::nullopt);
    }
    {
        // The overload without a queue uses cq 0.
        experimental::GlobalCircularBuffer gcb(*mesh_device, mapping, 3200);
        Synchronize(mesh_device.get(), std::nullopt);
    }
}

TEST_F(ExplicitCqTest, InspectorTraceIdOfGivenQueue) {
    auto mesh_device = get_mesh_device();

    EXPECT_FALSE(experimental::inspector::GetCurrentMeshTraceId(mesh_device->mesh_command_queue(0)).has_value());
    EXPECT_FALSE(experimental::inspector::GetCurrentMeshTraceId(mesh_device->mesh_command_queue(1)).has_value());
}

experimental::PrefetcherPipeSpaceConfig allocator_pipe_space_config(CoreCoord sender, const CoreRangeSet& receivers) {
    return experimental::PrefetcherPipeSpaceConfig{
        .sender_cores = CoreRangeSet(CoreRange(sender)),
        .receiver_domain = receivers,
        .ring_size = 1024,
        .max_receivers_per_pipe = receivers.num_cores(),
        .l1_source = experimental::PrefetcherPipeL1Source::Allocator,
    };
}

TEST_F(ExplicitCqTest, PrefetcherPipeSpaceWritesConfigPagesOnItsQueue) {
    auto mesh_device = get_mesh_device();
    auto& cq1 = mesh_device->mesh_command_queue(1);
    const CoreCoord sender(0, 0);
    const CoreCoord receiver(1, 0);
    const CoreRangeSet receivers(CoreRange(receiver, receiver));

    auto space = experimental::CreatePrefetcherPipeSpace(cq1, allocator_pipe_space_config(sender, receivers));
    EXPECT_EQ(&space.impl().command_queue(), &cq1);

    // Carving writes the pipe's pages through the space's queue, so finishing that queue alone makes them visible.
    auto pipe = space.create_pipe(sender, receivers);
    Finish(cq1);
    const auto device_id = mesh_device->get_device_ids()[0];
    for (const CoreCoord& core : {sender, receiver}) {
        const auto page = MetalContext::instance().get_cluster().read_core(
            device_id,
            mesh_device->worker_core_from_logical_core(core),
            pipe.config_address(),
            pipe.config_page_size());
        EXPECT_TRUE(std::ranges::any_of(page, [](uint32_t word) { return word != 0; }))
            << "config page of core " << core.str() << " is still the zeroed template";
    }
}

TEST_F(ExplicitCqTest, PrefetcherPipeSpacesCreatedTogetherKeepTheirQueue) {
    auto mesh_device = get_mesh_device();
    auto& cq1 = mesh_device->mesh_command_queue(1);
    const std::vector<experimental::PrefetcherPipeSpaceConfig> configs = {
        allocator_pipe_space_config(CoreCoord(0, 0), CoreRangeSet(CoreRange(CoreCoord(1, 0)))),
        allocator_pipe_space_config(CoreCoord(2, 0), CoreRangeSet(CoreRange(CoreCoord(3, 0)))),
    };

    const auto spaces = experimental::CreatePrefetcherPipeSpaces(cq1, configs);
    ASSERT_EQ(spaces.size(), 2u);
    for (const auto& space : spaces) {
        EXPECT_EQ(&space.impl().command_queue(), &cq1);
    }
}

TEST_F(ExplicitCqTest, SemaphoreLivesOnQueueDeviceAndRejectsResetOnAnotherMeshDevice) {
    auto mesh_device = get_mesh_device();
    if (mesh_device->num_devices() < 2) {
        GTEST_SKIP() << "Needs a mesh with at least two devices to build a submesh that differs from the parent";
    }
    auto submeshes = mesh_device->create_submeshes(MeshShape(1, 1));
    ASSERT_GE(submeshes.size(), 1u);
    auto& submesh = *submeshes[0];
    const CoreRangeSet cores(CoreRange(CoreCoord(0, 0), CoreCoord(0, 0)));

    GlobalSemaphore semaphore(submesh.mesh_command_queue(0), cores, /*initial_value=*/1);
    EXPECT_EQ(semaphore.device(), &submesh);

    // The parent's queue does not belong to the submesh.
    EXPECT_ANY_THROW(semaphore.reset_semaphore_value(2, mesh_device->mesh_command_queue(0)));
}

// The overloads taking a raw command queue id (cq 0 by default) look the queue up with mesh_command_queue(cq_id).
TEST_F(ExplicitCqTest, GlobalSemaphoreByCqId) {
    auto mesh_device = get_mesh_device();
    const CoreCoord core(0, 0);
    const CoreRangeSet cores(CoreRange(core, core));

    GlobalSemaphore semaphore(*mesh_device, cores, /*initial_value=*/3, BufferType::L1, /*cq_id=*/1);
    Synchronize(mesh_device.get(), std::nullopt);
    EXPECT_EQ(read_semaphore(*mesh_device, core, semaphore.address()), 3u);

    semaphore.reset_semaphore_value(7, /*cq_id=*/1);
    Synchronize(mesh_device.get(), std::nullopt);
    EXPECT_EQ(read_semaphore(*mesh_device, core, semaphore.address()), 7u);

    // Omitted queue id is cq 0.
    semaphore.reset_semaphore_value(9);
    Synchronize(mesh_device.get(), std::nullopt);
    EXPECT_EQ(read_semaphore(*mesh_device, core, semaphore.address()), 9u);

    EXPECT_ANY_THROW(GlobalSemaphore(*mesh_device, cores, /*initial_value=*/1, BufferType::L1, kOutOfRangeCqId));
    EXPECT_ANY_THROW(semaphore.reset_semaphore_value(2, kOutOfRangeCqId));
}

TEST_F(ExplicitCqTest, AddressBackedGlobalSemaphoreByCqId) {
    auto mesh_device = get_mesh_device();
    const CoreCoord core(0, 0);
    const CoreRangeSet cores(CoreRange(core, core));
    GlobalSemaphore backing(*mesh_device, cores, /*initial_value=*/0);
    const DeviceAddr address = backing.address();

    auto at_address = experimental::CreateGlobalSemaphore(
        *mesh_device, cores, /*initial_value=*/5, BufferType::L1, address, /*cq_id=*/1);
    Synchronize(mesh_device.get(), std::nullopt);
    EXPECT_EQ(read_semaphore(*mesh_device, core, address), 5u);

    EXPECT_ANY_THROW(experimental::CreateGlobalSemaphore(
        *mesh_device, cores, /*initial_value=*/6, BufferType::L1, address, kOutOfRangeCqId));
}

// Compatibility test for the deprecated thread-local queue selection (removed after the deprecation window).
// Out-of-tree callers that only use Metal keep the old behavior; an explicit id always wins.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
TEST_F(ExplicitCqTest, DeprecatedThreadLocalSelectionStillHonoredWhenIdOmitted) {
    auto mesh_device = get_mesh_device();
    ASSERT_EQ(GetCurrentCommandQueueIdForThread(), 0);
    EXPECT_EQ(mesh_device->mesh_command_queue().id(), 0);

    PushCurrentCommandQueueIdForThread(1);
    EXPECT_EQ(GetCurrentCommandQueueIdForThread(), 1);
    EXPECT_EQ(mesh_device->mesh_command_queue().id(), 1);
    EXPECT_EQ(mesh_device->mesh_command_queue(0).id(), 0);  // explicit id wins
    EXPECT_EQ(mesh_device->mesh_command_queue(std::nullopt).id(), 1);
    EXPECT_EQ(mesh_device->mesh_command_queue(std::optional<uint8_t>{0}).id(), 0);
    EXPECT_EQ(PopCurrentCommandQueueIdForThread(), 1);

    EXPECT_EQ(mesh_device->mesh_command_queue().id(), 0);
}
#pragma GCC diagnostic pop

TEST_F(ExplicitCqTest, GlobalCircularBufferByCqId) {
    auto mesh_device = get_mesh_device();
    const std::vector<std::pair<CoreCoord, CoreRangeSet>> mapping = {
        {CoreCoord(0, 0), CoreRangeSet(CoreRange(CoreCoord(1, 1), CoreCoord(1, 1)))}};

    {
        experimental::GlobalCircularBuffer gcb(*mesh_device, mapping, 3200, BufferType::L1, /*cq_id=*/1);
        Synchronize(mesh_device.get(), std::nullopt);
    }
    EXPECT_ANY_THROW(experimental::GlobalCircularBuffer(*mesh_device, mapping, 3200, BufferType::L1, kOutOfRangeCqId));
}

TEST_F(ExplicitCqTest, InspectorTraceIdByCqId) {
    auto mesh_device = get_mesh_device();

    EXPECT_FALSE(experimental::inspector::GetCurrentMeshTraceId(mesh_device.get(), /*cq_id=*/0).has_value());
    EXPECT_FALSE(experimental::inspector::GetCurrentMeshTraceId(mesh_device.get(), /*cq_id=*/1).has_value());
    EXPECT_ANY_THROW(experimental::inspector::GetCurrentMeshTraceId(mesh_device.get(), kOutOfRangeCqId));
}

}  // namespace
}  // namespace tt::tt_metal::distributed

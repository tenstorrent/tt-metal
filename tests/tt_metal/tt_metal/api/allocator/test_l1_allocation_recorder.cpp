// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Tests for experimental::per_core_allocation's L1 allocation recording.

#include <algorithm>
#include <iterator>
#include <memory>
#include <optional>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/experimental/per_core_allocation/allocator_state.hpp>
#include <tt-metalium/experimental/per_core_allocation/buffer.hpp>
#include <tt-metalium/experimental/per_core_allocation/mesh_buffer.hpp>
#include <tt-metalium/experimental/range_lockstep_allocation/buffer.hpp>
#include "impl/allocator/allocator.hpp"
#include "tests/tt_metal/tt_metal/api/allocator/hybrid_allocator_fixture.hpp"

namespace tt::tt_metal {

namespace per_core = experimental::per_core_allocation;
using per_core::L1AllocationEvent;
using per_core::L1AllocationEventKind;
using per_core::L1AllocationPlacement;

namespace {

class L1AllocationRecorderTest : public HybridAllocatorTest {
protected:
    void TearDown() override {
        per_core::stop_l1_allocation_recording();
        HybridAllocatorTest::TearDown();
    }
};

constexpr DeviceAddr PAGE_SIZE = HYBRID_TEST_PAGE_SIZE;

// One page on each of cores (0, 0) and (1, 0), placed as asked.
std::shared_ptr<distributed::MeshBuffer> create_l1_mesh_buffer(
    distributed::MeshDevice& mesh_device, L1AllocationPlacement placement) {
    ShardSpecBuffer shard_spec(
        CoreRangeSet(CoreRange(CoreCoord(0, 0), CoreCoord(1, 0))),
        {32, 32},
        ShardOrientation::ROW_MAJOR,
        {32, 32},
        {2, 1});
    auto args = BufferShardingArgs(shard_spec, TensorMemoryLayout::HEIGHT_SHARDED);
    per_core::set_per_core_allocation(args, placement == L1AllocationPlacement::PER_CORE);
    experimental::range_lockstep_allocation::set_range_lockstep_allocation(
        args, placement == L1AllocationPlacement::RANGE_LOCKSTEP);
    return distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = 2 * PAGE_SIZE},
        distributed::DeviceLocalBufferConfig{
            .page_size = PAGE_SIZE, .buffer_type = BufferType::L1, .sharding_args = args, .bottom_up = false},
        &mesh_device);
}

std::vector<L1AllocationEvent> matching(
    const std::vector<L1AllocationEvent>& events,
    L1AllocationEventKind kind,
    DeviceAddr address,
    const std::optional<CoreCoord>& core) {
    std::vector<L1AllocationEvent> found;
    std::copy_if(events.begin(), events.end(), std::back_inserter(found), [&](const L1AllocationEvent& event) {
        return event.kind == kind && event.address == address && event.core == core;
    });
    return found;
}

// The one ALLOCATE and one later DEALLOCATE of a block, which must agree on everything but kind and bottom_up.
void expect_allocate_then_deallocate(
    const std::vector<L1AllocationEvent>& events,
    DeviceAddr address,
    const std::optional<CoreCoord>& core,
    L1AllocationPlacement placement,
    bool from_mesh_allocator,
    bool bottom_up = false) {
    const auto allocations = matching(events, L1AllocationEventKind::ALLOCATE, address, core);
    const auto deallocations = matching(events, L1AllocationEventKind::DEALLOCATE, address, core);
    ASSERT_EQ(allocations.size(), 1u);
    ASSERT_EQ(deallocations.size(), 1u);
    const L1AllocationEvent& allocation = allocations.front();
    const L1AllocationEvent& deallocation = deallocations.front();
    EXPECT_LT(allocation.sequence, deallocation.sequence);
    EXPECT_EQ(allocation.placement, placement);
    EXPECT_EQ(deallocation.placement, placement);
    EXPECT_EQ(allocation.buffer_type, BufferType::L1);
    EXPECT_EQ(allocation.from_mesh_allocator, from_mesh_allocator);
    EXPECT_EQ(allocation.allocator_id, deallocation.allocator_id);
    EXPECT_EQ(allocation.size, PAGE_SIZE);
    EXPECT_EQ(deallocation.size, PAGE_SIZE);
    ASSERT_TRUE(allocation.bottom_up.has_value());
    EXPECT_EQ(*allocation.bottom_up, bottom_up);
    EXPECT_FALSE(deallocation.bottom_up.has_value());
}

}  // namespace

TEST_F(L1AllocationRecorderTest, RecordsPerCoreAndLockstepAllocationsAndFrees) {
    auto& mesh_device = *this->devices_[0];
    const distributed::MeshCoordinate coord(0, 0);
    ASSERT_GE(mesh_device.compute_with_storage_grid_size().x, 2);

    per_core::start_l1_allocation_recording();
    auto per_core_buffer = create_l1_mesh_buffer(mesh_device, L1AllocationPlacement::PER_CORE);
    auto lockstep_buffer = create_l1_mesh_buffer(mesh_device, L1AllocationPlacement::LOCKSTEP);
    auto range_lockstep_buffer = create_l1_mesh_buffer(mesh_device, L1AllocationPlacement::RANGE_LOCKSTEP);
    const DeviceAddr lockstep_address = lockstep_buffer->address();
    const DeviceAddr range_lockstep_address = range_lockstep_buffer->address();
    std::vector<std::pair<CoreCoord, DeviceAddr>> per_core_addresses;
    for (const CoreCoord& core : {CoreCoord(0, 0), CoreCoord(1, 0)}) {
        per_core_addresses.emplace_back(core, per_core::get_per_core_address(*per_core_buffer, coord, core));
    }
    per_core_buffer.reset();
    lockstep_buffer.reset();
    range_lockstep_buffer.reset();
    per_core::stop_l1_allocation_recording();

    const auto events = per_core::get_l1_allocation_events(mesh_device, coord);
    for (const L1AllocationEvent& event : events) {
        EXPECT_EQ(event.device_coord, coord);
    }
    for (const auto& [core, address] : per_core_addresses) {
        expect_allocate_then_deallocate(
            events, address, core, L1AllocationPlacement::PER_CORE, /*from_mesh_allocator=*/false);
    }
    // A lockstep MeshBuffer is placed by the mesh allocator; its mirror in the device allocator is not an event.
    expect_allocate_then_deallocate(
        events, lockstep_address, std::nullopt, L1AllocationPlacement::LOCKSTEP, /*from_mesh_allocator=*/true);
    expect_allocate_then_deallocate(
        events,
        range_lockstep_address,
        std::nullopt,
        L1AllocationPlacement::RANGE_LOCKSTEP,
        /*from_mesh_allocator=*/true);
}

// The persistent L1 arena keeps its own lock and places one address on each of its cores.
TEST_F(L1AllocationRecorderTest, RecordsPersistentL1OnEachCore) {
    auto& mesh_device = *this->devices_[0];
    const distributed::MeshCoordinate coord(0, 0);
    const CoreRangeSet cores(CoreRange(CoreCoord(0, 0), CoreCoord(1, 0)));
    auto& arena = mesh_device.allocator_impl()->persistent_l1();

    per_core::start_l1_allocation_recording();
    const auto allocation = arena.allocate(cores, PAGE_SIZE, PAGE_SIZE);
    arena.deallocate(allocation.id);
    per_core::stop_l1_allocation_recording();

    const auto events = per_core::get_l1_allocation_events(mesh_device, coord);
    for (const CoreCoord& core : corerange_to_cores(cores)) {
        expect_allocate_then_deallocate(
            events,
            allocation.address,
            core,
            L1AllocationPlacement::PERSISTENT,
            /*from_mesh_allocator=*/true,
            /*bottom_up=*/true);
    }
}

// An op's temporary lives and dies inside one call, so occupancy before and after it shows nothing.
TEST_F(L1AllocationRecorderTest, RecordsTransientAllocationInsideOneCall) {
    auto& mesh_device = *this->devices_[0];
    const distributed::MeshCoordinate coord(0, 0);
    const CoreCoord core(0, 0);
    const auto occupied_before = per_core::get_l1_occupied_ranges(mesh_device, coord, core);

    auto allocate_and_free = [&] {
        auto temporary = create_l1_mesh_buffer(mesh_device, L1AllocationPlacement::PER_CORE);
        return per_core::get_per_core_address(*temporary, coord, core);
    };
    per_core::start_l1_allocation_recording();
    const DeviceAddr address = allocate_and_free();
    per_core::stop_l1_allocation_recording();

    EXPECT_EQ(per_core::get_l1_occupied_ranges(mesh_device, coord, core), occupied_before);
    expect_allocate_then_deallocate(
        per_core::get_l1_allocation_events(mesh_device, coord),
        address,
        core,
        L1AllocationPlacement::PER_CORE,
        /*from_mesh_allocator=*/false);
}

TEST_F(L1AllocationRecorderTest, RecordsNothingWhileStopped) {
    auto& mesh_device = *this->devices_[0];
    const distributed::MeshCoordinate coord(0, 0);

    per_core::start_l1_allocation_recording();
    auto recorded = create_l1_mesh_buffer(mesh_device, L1AllocationPlacement::LOCKSTEP);
    per_core::stop_l1_allocation_recording();
    const auto events = per_core::get_l1_allocation_events(mesh_device, coord);
    ASSERT_EQ(events.size(), 1u);
    EXPECT_EQ(events.front().address, recorded->address());

    // Stopping keeps the events, and nothing after it is added, a free of a recorded buffer included.
    recorded.reset();
    create_l1_mesh_buffer(mesh_device, L1AllocationPlacement::PER_CORE).reset();
    const auto after_stop = per_core::get_l1_allocation_events(mesh_device, coord);
    ASSERT_EQ(after_stop.size(), 1u);
    EXPECT_EQ(after_stop.front().sequence, events.front().sequence);

    // Starting again clears them.
    per_core::start_l1_allocation_recording();
    EXPECT_TRUE(per_core::get_l1_allocation_events(mesh_device, coord).empty());
}

}  // namespace tt::tt_metal

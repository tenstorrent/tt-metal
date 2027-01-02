// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include "gmock/gmock.h"
#include <cstdint>
#include <tt-metalium/mesh/allocator.hpp>
#include <vector>

#include <tt-metalium/experimental/per_core_allocation/allocator_mode.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include "device_fixture.hpp"
#include <tt-metalium/vocabulary/hal_types.hpp>
#include "impl/context/metal_context.hpp"
#include "tt_metal/impl/allocator/bank_manager.hpp"

namespace overlapped_bank_manager_tests {
uint32_t get_dram_alignment_from_hal() {
    return tt::tt_metal::MetalContext::instance().hal().get_alignment(tt::tt_metal::HalMemType::DRAM);
}

// Creates a HYBRID BankManager, which has one node allocator per bank.
tt::tt_metal::BankManager get_bank_manager_with_node_allocators(
    const uint64_t size, const uint32_t alignment, const uint32_t num_banks) {
    std::vector<int64_t> bank_desc(num_banks, 0);
    const uint64_t unreserved_base = 0;
    return tt::tt_metal::BankManager(
        tt::tt_metal::BufferType::DRAM,
        bank_desc,
        size,
        alignment,
        get_dram_alignment_from_hal(),
        unreserved_base,
        false,
        tt::tt_metal::AllocatorMode::HYBRID);
}

void expect_statistics_equal(const tt::tt_metal::Statistics& actual, const tt::tt_metal::Statistics& expected) {
    EXPECT_EQ(actual.total_allocatable_size_bytes, expected.total_allocatable_size_bytes);
    EXPECT_EQ(actual.total_allocated_bytes, expected.total_allocated_bytes);
    EXPECT_EQ(actual.total_free_bytes, expected.total_free_bytes);
    EXPECT_EQ(actual.largest_free_block_bytes, expected.largest_free_block_bytes);
}

}  // namespace overlapped_bank_manager_tests

using namespace overlapped_bank_manager_tests;
using namespace tt::tt_metal;

// Tests run on a BankManager with two node allocators next to the lockstep allocator.
constexpr std::optional<uint32_t> LOCKSTEP_ALLOCATOR = std::nullopt;
constexpr std::optional<uint32_t> NODE0 = 0;
constexpr std::optional<uint32_t> NODE1 = 1;

/*********************************
 * Overlapped BankManager Tests *
 *********************************/
TEST(OverlappedAllocators, CPU_InvalidNode) {
    BankManager bank_manager = get_bank_manager_with_node_allocators(1024 * 1024, 1024, 2);

    // Node 2 does not exist: there are only nodes 0 and 1
    constexpr uint32_t invalid_node = 2;
    EXPECT_THAT(
        [&]() {
            bank_manager.allocate_buffer(
                1024, 1024, true, CoreRangeSet(std::vector<CoreRange>{}), std::nullopt, invalid_node);
        },
        ::testing::ThrowsMessage<std::runtime_error>(::testing::HasSubstr("Invalid node 2 (num_node_allocators=2)")));
    EXPECT_THAT(
        [&]() { bank_manager.lowest_occupied_address(0, invalid_node); },
        ::testing::ThrowsMessage<std::runtime_error>(::testing::HasSubstr("Invalid node 2 (num_node_allocators=2)")));
}

TEST(OverlappedAllocators, CPU_ShrinkAndResetSize) {
    constexpr uint64_t bank_size = 1024 * 1024;
    constexpr uint32_t alignment = 1024;
    constexpr DeviceAddr shrink_size = 1024;
    BankManager bank_manager = get_bank_manager_with_node_allocators(bank_size, alignment, 2);

    // Shrinking resizes every allocator: the lockstep one, and the node allocators, whose
    // allocations then start above the shrunk region.
    bank_manager.shrink_size(shrink_size);
    EXPECT_EQ(bank_manager.get_statistics().total_allocatable_size_bytes, bank_size - shrink_size);
    const auto node_address = bank_manager.allocate_buffer(
        alignment, alignment, /*bottom_up=*/true, CoreRangeSet(std::vector<CoreRange>{}), std::nullopt, NODE1);
    EXPECT_EQ(node_address, shrink_size);
    bank_manager.deallocate_buffer(node_address, NODE1);

    bank_manager.reset_size();
    EXPECT_EQ(bank_manager.get_statistics().total_allocatable_size_bytes, bank_size);
    EXPECT_EQ(
        bank_manager.allocate_buffer(
            alignment, alignment, /*bottom_up=*/true, CoreRangeSet(std::vector<CoreRange>{}), std::nullopt, NODE1),
        0);
}

TEST(OverlappedAllocators, CPU_FailedShrinkDoesNotMutateAnyAllocator) {
    constexpr uint64_t bank_size = 1024 * 1024;
    constexpr uint32_t alignment = 1024;
    constexpr DeviceAddr shrink_size = 1024;
    BankManager bank_manager = get_bank_manager_with_node_allocators(bank_size, alignment, 2);

    // A node allocation in the region a shrink would remove makes the whole shrink fail
    const auto allocation_address = bank_manager.allocate_buffer(
        alignment, alignment, /*bottom_up=*/true, CoreRangeSet(std::vector<CoreRange>{}), std::nullopt, NODE1);
    const auto lockstep_stats = bank_manager.get_statistics();
    const auto lockstep_blocks = bank_manager.get_memory_block_table();
    const auto node_ranges = bank_manager.get_allocated_ranges(NODE1);

    EXPECT_THAT(
        [&]() { bank_manager.shrink_size(shrink_size); },
        ::testing::ThrowsMessage<std::runtime_error>(::testing::HasSubstr("cuts into allocated block")));

    expect_statistics_equal(bank_manager.get_statistics(), lockstep_stats);
    EXPECT_EQ(bank_manager.get_memory_block_table(), lockstep_blocks);
    EXPECT_EQ(bank_manager.get_allocated_ranges(NODE1), node_ranges);

    bank_manager.deallocate_buffer(allocation_address, NODE1);
    bank_manager.shrink_size(shrink_size);
    EXPECT_EQ(bank_manager.get_statistics().total_allocatable_size_bytes, bank_size - shrink_size);

    bank_manager.reset_size();
    EXPECT_EQ(bank_manager.get_statistics().total_allocatable_size_bytes, bank_size);
}

TEST(OverlappedAllocators, CPU_DeallocateAllAndClear) {
    // Two independent node allocators (0 and 1); the lockstep allocator overlaps both
    BankManager bank_manager = get_bank_manager_with_node_allocators(1024 * 1024, 1024, 2);
    const uint32_t bank_id = 0;

    // Hard-coded allocation sizes
    const uint32_t alloc_size_1K = 1024;
    const uint32_t alloc_size_2K = 2048;

    // Verify no allocations exist initially
    EXPECT_EQ(bank_manager.lowest_occupied_address(bank_id, NODE0), std::nullopt);
    EXPECT_EQ(bank_manager.lowest_occupied_address(bank_id, NODE1), std::nullopt);
    EXPECT_EQ(bank_manager.lowest_occupied_address(bank_id, LOCKSTEP_ALLOCATOR), std::nullopt);

    // Allocate in each allocator
    bank_manager.allocate_buffer(
        alloc_size_1K, alloc_size_1K, true, CoreRangeSet(std::vector<CoreRange>{}), std::nullopt, NODE0);
    auto addr1 = bank_manager.allocate_buffer(
        alloc_size_2K, alloc_size_2K, true, CoreRangeSet(std::vector<CoreRange>{}), std::nullopt, NODE1);
    bank_manager.allocate_buffer(
        alloc_size_1K, alloc_size_1K, true, CoreRangeSet(std::vector<CoreRange>{}), std::nullopt, LOCKSTEP_ALLOCATOR);

    // Verify allocations exist in all allocators
    EXPECT_EQ(bank_manager.lowest_occupied_address(bank_id, NODE0), 0);
    EXPECT_EQ(bank_manager.lowest_occupied_address(bank_id, NODE1), 0);
    EXPECT_EQ(bank_manager.lowest_occupied_address(bank_id, LOCKSTEP_ALLOCATOR), addr1 + alloc_size_2K);

    // Clear all allocations
    bank_manager.deallocate_all();
    bank_manager.clear();

    // Verify all allocations are cleared in all allocators
    EXPECT_EQ(bank_manager.lowest_occupied_address(bank_id, NODE0), std::nullopt);
    EXPECT_EQ(bank_manager.lowest_occupied_address(bank_id, NODE1), std::nullopt);
    EXPECT_EQ(bank_manager.lowest_occupied_address(bank_id, LOCKSTEP_ALLOCATOR), std::nullopt);

    // Verify we can allocate from the beginning again in all allocators
    auto new_addr0 = bank_manager.allocate_buffer(
        alloc_size_1K, alloc_size_1K, true, CoreRangeSet(std::vector<CoreRange>{}), std::nullopt, NODE0);
    auto new_addr1 = bank_manager.allocate_buffer(
        alloc_size_2K, alloc_size_2K, true, CoreRangeSet(std::vector<CoreRange>{}), std::nullopt, NODE1);
    auto new_addr2 = bank_manager.allocate_buffer(
        alloc_size_1K, alloc_size_1K, true, CoreRangeSet(std::vector<CoreRange>{}), std::nullopt, LOCKSTEP_ALLOCATOR);

    EXPECT_EQ(new_addr0, 0);
    EXPECT_EQ(new_addr1, 0);
    EXPECT_EQ(new_addr2, new_addr1 + alloc_size_2K);
}

TEST(OverlappedAllocators, CPU_IndependentAllocAndDeallocBottomUp) {
    // Two independent node allocators, no overlaps
    BankManager bank_manager = get_bank_manager_with_node_allocators(1024 * 1024, 1024, 2);
    const uint32_t bank_id = 0;

    // Hard-coded allocation sizes
    uint32_t alloc_size_1K = 1024;
    uint32_t alloc_size_2K = 2048;

    // Allocate 1K in node 0
    // - Node 0:   | 1K | free |
    // - Node 1:   |   free    |
    auto alloc0_addr0 = bank_manager.allocate_buffer(
        alloc_size_1K,
        alloc_size_1K,
        /*bottom_up=*/true,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE0);
    EXPECT_EQ(alloc0_addr0, 0);

    // Allocate 2K in node 1
    // - Node 0:   | 1K |   free   |
    // - Node 1:   |   2K   | free |
    auto alloc1_addr0 = bank_manager.allocate_buffer(
        alloc_size_2K,
        alloc_size_2K,
        /*bottom_up=*/true,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE1);
    EXPECT_EQ(alloc1_addr0, 0);

    // Allocate another 1K in node 0
    // - Node 0:   | 1K | 1K | free |
    // - Node 1:   |   2K    | free |
    auto alloc0_addr1 = bank_manager.allocate_buffer(
        alloc_size_1K,
        alloc_size_1K,
        /*bottom_up=*/true,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE0);
    EXPECT_EQ(alloc0_addr1, alloc0_addr0 + alloc_size_1K);

    // Allocate another 2K in node 1
    // - Node 0:   | 1K | 1K |     free      |
    // - Node 1:   |   2K    |   2K   | free |
    auto alloc1_addr1 = bank_manager.allocate_buffer(
        alloc_size_2K,
        alloc_size_2K,
        /*bottom_up=*/true,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE1);
    EXPECT_EQ(alloc1_addr1, alloc1_addr0 + alloc_size_2K);

    // Deallocate first 2K in node 1
    // - Node 0:   | 1K | 1K |     free      |
    // - Node 1:   | 2K free |   2K   | free |
    bank_manager.deallocate_buffer(alloc1_addr0, NODE1);
    EXPECT_EQ(bank_manager.lowest_occupied_address(bank_id, NODE1), alloc1_addr1);

    // Allocate 1K in node 1
    // - Node 0:   |   1K    |   1K    |       free        |
    // - Node 1:   |   1K    | 1K free |     2K     | free |
    auto alloc1_addr3 = bank_manager.allocate_buffer(
        alloc_size_1K,
        alloc_size_1K,
        /*bottom_up=*/true,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE1);
    EXPECT_EQ(alloc1_addr3, 0);

    // Deallocate first 1K in node 0
    // - Node 0:   | 1K free |   1K    |       free        |
    // - Node 1:   |   1K    | 1K free |     2K     | free |
    bank_manager.deallocate_buffer(alloc0_addr0, NODE0);
    EXPECT_EQ(bank_manager.lowest_occupied_address(bank_id, NODE0), alloc0_addr1);
}

TEST(OverlappedAllocators, CPU_IndependentAllocAndDeallocTopDown) {
    // Two independent node allocators, no overlaps
    const uint64_t total_size = 1024 * 1024;
    BankManager bank_manager = get_bank_manager_with_node_allocators(total_size, 1024, 2);
    const uint32_t bank_id = 0;

    // Hard-coded allocation sizes
    uint32_t alloc_size_1K = 1024;
    uint32_t alloc_size_2K = 2048;

    // Allocate 1K in node 0
    // - Node 0:   | free | 1K |
    // - Node 1:   |   free    |
    auto alloc0_addr0 = bank_manager.allocate_buffer(
        alloc_size_1K,
        alloc_size_1K,
        /*bottom_up=*/false,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE0);
    EXPECT_EQ(alloc0_addr0, total_size - alloc_size_1K);

    // Allocate 2K in node 1
    // - Node 0:   |   free   | 1K |
    // - Node 1:   | free |   2K   |
    auto alloc1_addr0 = bank_manager.allocate_buffer(
        alloc_size_2K,
        alloc_size_2K,
        /*bottom_up=*/false,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE1);
    EXPECT_EQ(alloc1_addr0, total_size - alloc_size_2K);

    // Allocate another 1K in node 0
    // - Node 0:   | free | 1K | 1K |
    // - Node 1:   | free |   2K    |
    auto alloc0_addr1 = bank_manager.allocate_buffer(
        alloc_size_1K,
        alloc_size_1K,
        /*bottom_up=*/false,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE0);
    EXPECT_EQ(alloc0_addr1, alloc0_addr0 - alloc_size_1K);

    // Allocate another 2K in node 1
    // - Node 0:   |     free      | 1K | 1K |
    // - Node 1:   | free |   2K   |   2K    |
    auto alloc1_addr1 = bank_manager.allocate_buffer(
        alloc_size_2K,
        alloc_size_2K,
        /*bottom_up=*/false,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE1);
    EXPECT_EQ(alloc1_addr1, alloc1_addr0 - alloc_size_2K);

    // Deallocate first 2K in node 1
    // - Node 0:   |      free      | 1K | 1K |
    // - Node 1:   | free |   2K    | 2K free |
    bank_manager.deallocate_buffer(alloc1_addr0, NODE1);
    EXPECT_EQ(bank_manager.lowest_occupied_address(bank_id, NODE1), alloc1_addr1);

    // Allocate 1K in node 1
    // - Node 0:   |       free        |   1K    |   1K    |
    // - Node 1:   | free |     2K     | 1K free |   1K    |
    auto alloc1_addr3 = bank_manager.allocate_buffer(
        alloc_size_1K,
        alloc_size_1K,
        /*bottom_up=*/false,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE1);
    EXPECT_EQ(alloc1_addr3, total_size - alloc_size_1K);

    // Deallocate first 1K in node 0
    // - Node 0:   |       free        |   1K    | 1K free |
    // - Node 1:   | free |     2K     | 1K free |   1K    |
    bank_manager.deallocate_buffer(alloc0_addr0, NODE0);
    EXPECT_EQ(bank_manager.lowest_occupied_address(bank_id, NODE0), alloc0_addr1);
}

TEST(OverlappedAllocators, CPU_OverlappedAllocAndDeallocBottomUp) {
    // Two independent node allocators (0 and 1); the lockstep allocator overlaps both
    BankManager bank_manager = get_bank_manager_with_node_allocators(1024 * 1024, 1024, 2);
    const uint32_t bank_id = 0;

    // Hard-coded allocation sizes
    const uint32_t alloc_size_1K = 1024;
    const uint32_t alloc_size_2K = 2048;

    // Allocate 1K in node 0
    // - Node 0:   | 1K | free |
    // - Node 1:   |   free    |
    // - Lockstep: |   free    |
    const auto alloc0_addr0 = bank_manager.allocate_buffer(
        alloc_size_1K,
        alloc_size_1K,
        /*bottom_up=*/true,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE0);
    EXPECT_EQ(alloc0_addr0, 0);

    // Allocate 2K in node 1
    // - Node 0:   | 1K |   free   |
    // - Node 1:   |   2K   | free |
    // - Lockstep: |     free      |
    const auto alloc1_addr0 = bank_manager.allocate_buffer(
        alloc_size_2K,
        alloc_size_2K,
        /*bottom_up=*/true,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE1);
    EXPECT_EQ(alloc1_addr0, 0);

    // Allocate 1K in node 1
    // - Node 0:   | 1K |     free      |
    // - Node 1:   |   2K   | 1K | free |
    // - Lockstep: |        free        |
    const auto alloc1_addr1 = bank_manager.allocate_buffer(
        alloc_size_1K,
        alloc_size_1K,
        /*bottom_up=*/true,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE1);
    EXPECT_EQ(alloc1_addr1, alloc1_addr0 + alloc_size_2K);

    // Allocate 1K in the lockstep allocator (should be placed after node 1's 1K)
    // - Node 0:   | 1K |        free        |
    // - Node 1:   |   2K   | 1K |   free    |
    // - Lockstep: |    free     | 1K | free |
    const auto alloc2_addr0 = bank_manager.allocate_buffer(
        alloc_size_1K,
        alloc_size_1K,
        /*bottom_up=*/true,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        LOCKSTEP_ALLOCATOR);
    EXPECT_EQ(alloc2_addr0, alloc1_addr1 + alloc_size_1K);

    // Allocate 1K in node 0 (should be placed after node 0's 1K and before the lockstep allocator's 1K)
    // - Node 0:   | 1K | 1K |      free      |
    // - Node 1:   |   2K    | 1K |   free    |
    // - Lockstep: |     free     | 1K | free |
    const auto alloc0_addr1 = bank_manager.allocate_buffer(
        alloc_size_1K,
        alloc_size_1K,
        /*bottom_up=*/true,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE0);
    EXPECT_EQ(alloc0_addr1, alloc0_addr0 + alloc_size_1K);

    // Allocate 1K in node 1 (should be placed after the lockstep allocator's 1K)
    // - Node 0:   | 1K | 1K |         free          |
    // - Node 1:   |   2K    | 1K | free | 1K | free |
    // - Lockstep: |     free     |  1K  |   free    |
    const auto alloc1_addr2 = bank_manager.allocate_buffer(
        alloc_size_1K,
        alloc_size_1K,
        /*bottom_up=*/true,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE1);
    EXPECT_EQ(alloc1_addr2, alloc2_addr0 + alloc_size_1K);

    /**********************************************************************************************
     * Deallocate from the lockstep allocator and allocate in nodes 0 and 1, reusing freed space *
     **********************************************************************************************/
    // Deallocate 1K from the lockstep allocator
    // - Node 0:   | 1K | 1K |           free           |
    // - Node 1:   |   2K    | 1K |  free   | 1K | free |
    // - Lockstep: |     free     | 1K free |   free    |
    bank_manager.deallocate_buffer(alloc2_addr0, LOCKSTEP_ALLOCATOR);
    // Lowest occupied address does not account for allocations in other allocators
    EXPECT_EQ(bank_manager.lowest_occupied_address(bank_id, LOCKSTEP_ALLOCATOR), std::nullopt);
    // Allocate 2K in node 0 (reusing freed space from the lockstep allocator)
    // - Node 0:   | 1K | 1K |      2K      |   free    |
    // - Node 1:   |   2K    | 1K |  free   | 1K | free |
    // - Lockstep: |     free     | 1K free |   free    |
    const auto alloc0_addr2 = bank_manager.allocate_buffer(
        alloc_size_2K,
        alloc_size_2K,
        /*bottom_up=*/true,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE0);
    EXPECT_EQ(alloc0_addr2, alloc0_addr1 + alloc_size_1K);
    // Allocate 1K in node 1 (reusing freed space from the lockstep allocator)
    // - Node 0:   | 1K | 1K |      2K      |   free    |
    // - Node 1:   |   2K    | 1K |   1K    | 1K | free |
    // - Lockstep: |     free     | 1K free |   free    |
    const auto alloc1_addr3 = bank_manager.allocate_buffer(
        alloc_size_1K,
        alloc_size_1K,
        /*bottom_up=*/true,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE1);
    EXPECT_EQ(alloc1_addr3, alloc2_addr0);

    /**********************************************************************************************
     * Deallocate from nodes 0 and 1 and allocate in the lockstep allocator, reusing freed space *
     **********************************************************************************************/
    // Deallocate 1K from node 0 and 2K from node 1
    // - Node 0:   | 1K | 1K free |      2K      |   free    |
    // - Node 1:   |   2K free    | 1K |   1K    | 1K | free |
    // - Lockstep: |       free        | 1K free |   free    |
    bank_manager.deallocate_buffer(alloc0_addr1, NODE0);
    bank_manager.deallocate_buffer(alloc1_addr0, NODE1);
    // Allocate 1K in the lockstep allocator (reusing freed space)
    // - Node 0:   |  1K  | 1K free |       2K       |   free    |
    // - Node 1:   |    2K free     |  1K  |   1K    | 1K | free |
    // - Lockstep: | free |   1K    | free | 1K free |   free    |
    const auto alloc2_addr1 = bank_manager.allocate_buffer(
        alloc_size_1K,
        alloc_size_1K,
        /*bottom_up=*/true,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        LOCKSTEP_ALLOCATOR);
    EXPECT_EQ(alloc2_addr1, alloc0_addr1);
}

TEST(OverlappedAllocators, CPU_OverlappedAllocAndDeallocTopDown) {
    // Two independent node allocators (0 and 1); the lockstep allocator overlaps both
    const uint64_t total_size = 1024 * 1024;
    BankManager bank_manager = get_bank_manager_with_node_allocators(total_size, 1024, 2);
    const uint32_t bank_id = 0;

    // Hard-coded allocation sizes
    const uint32_t alloc_size_1K = 1024;
    const uint32_t alloc_size_2K = 2048;

    // Allocate 1K in node 0
    // - Node 0:   | free | 1K |
    // - Node 1:   |   free    |
    // - Lockstep: |   free    |
    const auto alloc0_addr0 = bank_manager.allocate_buffer(
        alloc_size_1K,
        alloc_size_1K,
        /*bottom_up=*/false,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE0);
    EXPECT_EQ(alloc0_addr0, total_size - alloc_size_1K);

    // Allocate 2K in node 1
    // - Node 0:   |   free   | 1K |
    // - Node 1:   | free |   2K   |
    // - Lockstep: |     free      |
    const auto alloc1_addr0 = bank_manager.allocate_buffer(
        alloc_size_2K,
        alloc_size_2K,
        /*bottom_up=*/false,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE1);
    EXPECT_EQ(alloc1_addr0, total_size - alloc_size_2K);

    // Allocate 1K in node 1
    // - Node 0:   |     free      | 1K |
    // - Node 1:   | free | 1K |   2K   |
    // - Lockstep: |        free        |
    const auto alloc1_addr1 = bank_manager.allocate_buffer(
        alloc_size_1K,
        alloc_size_1K,
        /*bottom_up=*/false,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE1);
    EXPECT_EQ(alloc1_addr1, alloc1_addr0 - alloc_size_1K);

    // Allocate 1K in the lockstep allocator (should be placed before node 1's 1K)
    // - Node 0:   |        free        | 1K |
    // - Node 1:   |   free    | 1K |   2K   |
    // - Lockstep: | free | 1K |    free     |
    const auto alloc2_addr0 = bank_manager.allocate_buffer(
        alloc_size_1K,
        alloc_size_1K,
        /*bottom_up=*/false,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        LOCKSTEP_ALLOCATOR);
    EXPECT_EQ(alloc2_addr0, alloc1_addr1 - alloc_size_1K);

    // Allocate 1K in node 0 (should be placed before node 0's 1K and after the lockstep allocator's 1K)
    // - Node 0:   |      free      | 1K | 1K |
    // - Node 1:   |   free    | 1K |   2K    |
    // - Lockstep: | free | 1K |     free     |
    const auto alloc0_addr1 = bank_manager.allocate_buffer(
        alloc_size_1K,
        alloc_size_1K,
        /*bottom_up=*/false,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE0);
    EXPECT_EQ(alloc0_addr1, alloc0_addr0 - alloc_size_1K);

    // Allocate 1K in node 1 (should be placed before the lockstep allocator's 1K)
    // - Node 0:   |         free          | 1K | 1K |
    // - Node 1:   | free | 1K | free | 1K |   2K    |
    // - Lockstep: |   free    |  1K  |     free     |
    const auto alloc1_addr2 = bank_manager.allocate_buffer(
        alloc_size_1K,
        alloc_size_1K,
        /*bottom_up=*/false,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE1);
    EXPECT_EQ(alloc1_addr2, alloc2_addr0 - alloc_size_1K);

    /**********************************************************************************************
     * Deallocate from the lockstep allocator and allocate in nodes 0 and 1, reusing freed space *
     **********************************************************************************************/
    // Deallocate 1K from the lockstep allocator
    // - Node 0:   |           free           | 1K | 1K |
    // - Node 1:   | free | 1K |  free   | 1K |   2K    |
    // - Lockstep: |   free    | 1K free |     free     |
    bank_manager.deallocate_buffer(alloc2_addr0, LOCKSTEP_ALLOCATOR);
    // Lowest occupied address does not account for allocations in other allocators
    EXPECT_EQ(bank_manager.lowest_occupied_address(bank_id, LOCKSTEP_ALLOCATOR), std::nullopt);
    // Allocate 2K in node 0 (reusing freed space from the lockstep allocator)
    // - Node 0:   |   free    |      2K      | 1K | 1K |
    // - Node 1:   | free | 1K |  free   | 1K |   2K    |
    // - Lockstep: |   free    | 1K free |     free     |
    const auto alloc0_addr2 = bank_manager.allocate_buffer(
        alloc_size_2K,
        alloc_size_2K,
        /*bottom_up=*/false,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE0);
    EXPECT_EQ(alloc0_addr2, alloc0_addr1 - alloc_size_2K);
    // Allocate 1K in node 1 (reusing freed space from the lockstep allocator)
    // - Node 0:   |   free    |      2K      | 1K | 1K |
    // - Node 1:   | free | 1K |   1K    | 1K |   2K    |
    // - Lockstep: |   free    | 1K free |     free     |
    const auto alloc1_addr3 = bank_manager.allocate_buffer(
        alloc_size_1K,
        alloc_size_1K,
        /*bottom_up=*/false,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE1);
    EXPECT_EQ(alloc1_addr3, alloc2_addr0);

    /**********************************************************************************************
     * Deallocate from nodes 0 and 1 and allocate in the lockstep allocator, reusing freed space *
     **********************************************************************************************/
    // Deallocate 1K from node 0 and 2K from node 1
    // - Node 0:   |   free    |      2K      | 1K free | 1K |
    // - Node 1:   | free | 1K |   1K    | 1K |   2K free    |
    // - Lockstep: |   free    | 1K free |       free        |
    bank_manager.deallocate_buffer(alloc0_addr1, NODE0);
    bank_manager.deallocate_buffer(alloc1_addr0, NODE1);
    // Allocate 1K in the lockstep allocator (reusing freed space)
    // - Node 0:   |   free    |       2K       | 1K free |  1K  |
    // - Node 1:   | free | 1K |   1K    |  1K  |    2K free     |
    // - Lockstep: |   free    | 1K free | free |   1K    | free |
    const auto alloc2_addr1 = bank_manager.allocate_buffer(
        alloc_size_1K,
        alloc_size_1K,
        /*bottom_up=*/false,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        LOCKSTEP_ALLOCATOR);
    EXPECT_EQ(alloc2_addr1, alloc0_addr1);
}

TEST(OverlappedAllocators, CPU_OverlappedAllocationsWithUnalignedSizesBottomUp) {
    // Two independent node allocators (0 and 1); the lockstep allocator overlaps both
    const uint32_t alignment = 1024;
    BankManager bank_manager = get_bank_manager_with_node_allocators(1024 * 1024, alignment, 2);

    // Hard-coded allocation sizes
    const uint32_t alloc_size_unaligned = 512;
    const uint32_t alloc_size_aligned = (alloc_size_unaligned + alignment - 1) / alignment * alignment;
    ASSERT_EQ(alloc_size_aligned, 1024);
    const uint32_t alloc_size_2K = 2048;

    // Allocate unaligned size in node 0
    // - Node 0:   | 1K | free |
    // - Node 1:   |   free    |
    // - Lockstep: |   free    |
    const auto alloc0_addr0 = bank_manager.allocate_buffer(
        alloc_size_unaligned,
        alloc_size_unaligned,
        /*bottom_up=*/true,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE0);
    EXPECT_EQ(alloc0_addr0, 0);

    // Allocate unaligned size in the lockstep allocator
    // - Node 0:   |  1K  |   free    |
    // - Node 1:   |       free       |
    // - Lockstep: | free | 1K | free |
    const auto alloc2_addr0 = bank_manager.allocate_buffer(
        alloc_size_unaligned,
        alloc_size_unaligned,
        /*bottom_up=*/true,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        LOCKSTEP_ALLOCATOR);
    EXPECT_EQ(alloc2_addr0, alloc0_addr0 + alloc_size_aligned);

    // Allocate unaligned size in node 1
    // - Node 0:   |  1K  |   free    |
    // - Node 1:   |  1K  |   free    |
    // - Lockstep: | free | 1K | free |
    const auto alloc1_addr0 = bank_manager.allocate_buffer(
        alloc_size_unaligned,
        alloc_size_unaligned,
        /*bottom_up=*/true,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE1);
    EXPECT_EQ(alloc1_addr0, 0);

    // Allocate another unaligned size in node 1 (should be placed after the lockstep allocator's 1K)
    // - Node 0:   |  1K  |       free       |
    // - Node 1:   |  1K  | free | 1K | free |
    // - Lockstep: | free |  1K  |   free    |
    const auto alloc1_addr1 = bank_manager.allocate_buffer(
        alloc_size_unaligned,
        alloc_size_unaligned,
        /*bottom_up=*/true,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE1);
    EXPECT_EQ(alloc1_addr1, alloc2_addr0 + alloc_size_aligned);

    // Allocate 2K in node 0 (should be placed after the lockstep allocator's 1K)
    // - Node 0:   |  1K  | free |   2K   | free |
    // - Node 1:   |  1K  | free | 1K |   free   |
    // - Lockstep: | free |  1K  |     free      |
    const auto alloc0_addr1 = bank_manager.allocate_buffer(
        alloc_size_2K,
        alloc_size_2K,
        /*bottom_up=*/true,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE0);
    EXPECT_EQ(alloc0_addr1, alloc2_addr0 + alloc_size_aligned);
}

TEST(OverlappedAllocators, CPU_OverlappedAllocationsWithUnalignedSizesTopDown) {
    // Two independent node allocators (0 and 1); the lockstep allocator overlaps both
    const uint64_t total_size = 1024 * 1024;
    const uint32_t alignment = 1024;
    BankManager bank_manager = get_bank_manager_with_node_allocators(total_size, alignment, 2);

    // Hard-coded allocation sizes
    const uint32_t alloc_size_unaligned = 512;
    const uint32_t alloc_size_aligned = (alloc_size_unaligned + alignment - 1) / alignment * alignment;
    ASSERT_EQ(alloc_size_aligned, 1024);
    const uint32_t alloc_size_2K = 2048;

    // Allocate unaligned size in node 0
    // - Node 0:   | free | 1K |
    // - Node 1:   |   free    |
    // - Lockstep: |   free    |
    const auto alloc0_addr0 = bank_manager.allocate_buffer(
        alloc_size_unaligned,
        alloc_size_unaligned,
        /*bottom_up=*/false,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE0);
    EXPECT_EQ(alloc0_addr0, total_size - alloc_size_aligned);

    // Allocate unaligned size in the lockstep allocator
    // - Node 0:   |   free    |  1K  |
    // - Node 1:   |       free       |
    // - Lockstep: | free | 1K | free |
    const auto alloc2_addr0 = bank_manager.allocate_buffer(
        alloc_size_unaligned,
        alloc_size_unaligned,
        /*bottom_up=*/false,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        LOCKSTEP_ALLOCATOR);
    EXPECT_EQ(alloc2_addr0, alloc0_addr0 - alloc_size_aligned);

    // Allocate unaligned size in node 1
    // - Node 0:   |   free    |  1K  |
    // - Node 1:   |   free    |  1K  |
    // - Lockstep: | free | 1K | free |
    const auto alloc1_addr0 = bank_manager.allocate_buffer(
        alloc_size_unaligned,
        alloc_size_unaligned,
        /*bottom_up=*/false,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE1);
    EXPECT_EQ(alloc1_addr0, total_size - alloc_size_aligned);

    // Allocate another unaligned size in node 1 (should be placed before the lockstep allocator's 1K)
    // - Node 0:   |       free       |  1K  |
    // - Node 1:   | free | 1K | free |  1K  |
    // - Lockstep: |   free    |  1K  | free |
    const auto alloc1_addr1 = bank_manager.allocate_buffer(
        alloc_size_unaligned,
        alloc_size_unaligned,
        /*bottom_up=*/false,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE1);
    EXPECT_EQ(alloc1_addr1, alloc2_addr0 - alloc_size_aligned);

    // Allocate 2K in node 0 (should be placed before the lockstep allocator's 1K)
    // - Node 0:   | free |   2K   | free |  1K  |
    // - Node 1:   |   free   | 1K | free |  1K  |
    // - Lockstep: |     free      |  1K  | free |
    const auto alloc0_addr1 = bank_manager.allocate_buffer(
        alloc_size_2K,
        alloc_size_2K,
        /*bottom_up=*/false,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE0);
    EXPECT_EQ(alloc0_addr1, alloc2_addr0 - alloc_size_2K);
}

TEST(OverlappedAllocators, CPU_OverlappedAllocationsFromBothSides) {
    // Two independent node allocators (0 and 1); the lockstep allocator overlaps both
    const uint64_t total_size = 1024 * 1024;
    const uint32_t alignment = 1024;
    BankManager bank_manager = get_bank_manager_with_node_allocators(total_size, alignment, 2);

    // Hard-coded allocation sizes
    const uint32_t alloc_size_1K = 1024;
    const uint32_t alloc_size_2K = 2048;
    const uint32_t alloc_size_half_of_total_size = total_size / 2;
    const uint32_t alloc_size_quarter_of_total_size = total_size / 4;

    // Set up initial allocations
    const auto alloc0_addr0 = bank_manager.allocate_buffer(
        alloc_size_half_of_total_size,
        alloc_size_half_of_total_size,
        /*bottom_up=*/true,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE0);
    const auto alloc0_addr1 = bank_manager.allocate_buffer(
        alloc_size_1K,
        alloc_size_1K,
        /*bottom_up=*/true,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE0);
    const auto alloc1_addr0 = bank_manager.allocate_buffer(
        alloc_size_2K,
        alloc_size_2K,
        /*bottom_up=*/false,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE1);
    const auto alloc1_addr1 = bank_manager.allocate_buffer(
        alloc_size_half_of_total_size,
        alloc_size_half_of_total_size,
        /*bottom_up=*/false,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE1);

    // Initial allocator states after all allocations
    // Deallocate 512K from node 1
    // - Node 0:   |                     512k                      |  1K  |                  free                  |
    // - Node 1:   |                 free                 |                     512k                      |   2K   |
    // - Lockstep: |                                             free                                              |

    // Try to allocate in the lockstep allocator (overlapped) which should fail due to no available space
    EXPECT_THAT(
        [&]() {
            bank_manager.allocate_buffer(
                alloc_size_1K,
                alloc_size_1K,
                /*bottom_up=*/true,
                CoreRangeSet(std::vector<CoreRange>{}),
                std::nullopt,
                LOCKSTEP_ALLOCATOR);
        },
        ::testing::ThrowsMessage<std::runtime_error>(
            ::testing::HasSubstr("Out of Memory: Not enough space after considering dependencies to allocate 1024 B "
                                 "DRAM across 2 banks (1024 B per bank)")));

    // Deallocate 512K from node 1
    // - Node 0:   |                     512k                      |  1K  |                  free                  |
    // - Node 1:   |                 free                 |                   512k free                   |   2K   |
    // - Lockstep: |                                             free                                              |
    bank_manager.deallocate_buffer(alloc1_addr1, NODE1);

    // Allocate 1K in the lockstep allocator bottom-up (should be placed after node 0's 1K)
    // - Node 0:   |                     512k                      |  1K  |                  free                  |
    // - Node 1:   |                 free                 |                   512k free                   |   2K   |
    // - Lockstep: |                         free                         | 1K |               free                |
    const auto alloc2_addr0 = bank_manager.allocate_buffer(
        alloc_size_1K,
        alloc_size_1K,
        /*bottom_up=*/true,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        LOCKSTEP_ALLOCATOR);
    EXPECT_EQ(alloc2_addr0, alloc0_addr1 + alloc_size_1K);

    // Allocate another 1K in the lockstep allocator top-down (should be placed before node 1's 2K)
    // - Node 0:   |                     512k                      |  1K  |                  free                  |
    // - Node 1:   |                 free                 |                   512k free                   |   2K   |
    // - Lockstep: |                     free                      | free | 1K |        free         | 1K |  free  |
    const auto alloc2_addr1 = bank_manager.allocate_buffer(
        alloc_size_1K,
        alloc_size_1K,
        /*bottom_up=*/false,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        LOCKSTEP_ALLOCATOR);
    EXPECT_EQ(alloc2_addr1, alloc1_addr0 - alloc_size_1K);

    // Deallocate 512K from node 0
    // - Node 0:   |                   512k free                   |  1K  |                  free                  |
    // - Node 1:   |                 free                 |                   512k free                   |   2K   |
    // - Lockstep: |                     free                      | free | 1K |        free         | 1K |  free  |
    bank_manager.deallocate_buffer(alloc0_addr0, NODE0);

    // Allocate 512K in the lockstep allocator top-down:
    // - Node 0:   |                   512k free                   |  1K  |                  free                  |
    // - Node 1:   |                 free                 |                   512k free                   |   2K   |
    // - Lockstep: |                     512K                      | free | 1K |        free         | 1K |  free  |
    const auto alloc2_addr2 = bank_manager.allocate_buffer(
        alloc_size_half_of_total_size,
        alloc_size_half_of_total_size,
        /*bottom_up=*/false,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        LOCKSTEP_ALLOCATOR);
    EXPECT_EQ(alloc2_addr2, alloc0_addr1 - alloc_size_half_of_total_size);
    EXPECT_EQ(alloc2_addr2, 0);  // Should be placed at the start of the bank

    // Allocate 256K in the lockstep allocator bottom-up
    // - Node 0:   |                   512k free                   |  1K  |                  free                  |
    // - Node 1:   |                 free                 |                   512k free                   |   2K   |
    // - Lockstep: |                     512K                      | free | 1K |   256K   |   free   | 1K |  free  |
    const auto alloc2_addr3 = bank_manager.allocate_buffer(
        alloc_size_quarter_of_total_size,
        alloc_size_quarter_of_total_size,
        /*bottom_up=*/true,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        LOCKSTEP_ALLOCATOR);
    EXPECT_EQ(alloc2_addr3, alloc2_addr0 + alloc_size_1K);
}

TEST(OverlappedAllocators, CPU_NonzeroAddressLimit) {
    // Tests the clamping logic in BankManager::allocate_buffer when address_limit is not 0

    // Two independent node allocators (0 and 1); the lockstep allocator overlaps both
    const uint64_t total_size = 1024 * 1024;
    const uint32_t alignment = 1024;
    const DeviceAddr address_limit = 256 * 1024;  // 256KB - allocations must start from this address or later

    // Use the constructor that takes interleaved_address_limit for L1 buffer type
    std::unordered_map<uint32_t, int64_t> bank_id_to_offset = {{0, 0}, {1, 0}};
    BankManager bank_manager(
        BufferType::L1,
        bank_id_to_offset,
        total_size,
        address_limit,  // interleaved_address_limit
        alignment,
        get_dram_alignment_from_hal(),
        0,      // alloc_offset
        false,  // disable_interleaved
        AllocatorMode::HYBRID);

    const uint32_t alloc_size_1K = 1024;
    const uint32_t alloc_size_a_bit_more_than_half_of_total_size = (total_size / 2) + alloc_size_1K;
    const uint32_t alloc_size_same_as_address_limit = address_limit;

    // Allocate 1K in node 0 - should be placed at address_limit (256KB)
    // - Node 0:   |    256K addr_limit    | 1K |                               free                               |
    // - Node 1:   |    256K addr_limit    |                                 free                                  |
    // - Lockstep: |    256K addr_limit    |                                 free                                  |
    const auto alloc0_addr0 = bank_manager.allocate_buffer(
        alloc_size_1K,
        alloc_size_1K,
        /*bottom_up=*/true,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE0);
    EXPECT_EQ(alloc0_addr0, address_limit);  // Should start at 256KB, not 0

    // Allocate 2K in node 1 - should also start at address_limit since it's independent
    // - Node 0:   |    256K addr_limit    | 1K |                               free                               |
    // - Node 1:   |    256K addr_limit    |                      512K + 1K                       |      free      |
    // - Lockstep: |    256K addr_limit    |                                 free                                  |
    const auto alloc1_addr0 = bank_manager.allocate_buffer(
        alloc_size_a_bit_more_than_half_of_total_size,
        alloc_size_a_bit_more_than_half_of_total_size,
        /*bottom_up=*/true,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE1);
    EXPECT_EQ(alloc1_addr0, address_limit);  // Should start at 256KB, not 0

    EXPECT_THAT(
        [&]() {
            // address_limit is 256KB, which is a quarter of total size
            // In node 1, we allocated a bit over half of total size, so the only valid allocation of 256KB is
            // within the address_limit
            // - Node 0:   |    256K addr_limit    | 1K |                               free |
            // - Node 1:   |    256K addr_limit    |                      512K + 1K                       |      free |
            // - Lockstep: |    256K addr_limit    |                                 free |
            bank_manager.allocate_buffer(
                alloc_size_same_as_address_limit,
                alloc_size_same_as_address_limit,
                /*bottom_up=*/false,
                CoreRangeSet(std::vector<CoreRange>{}),
                std::nullopt,
                LOCKSTEP_ALLOCATOR);
        },
        ::testing::ThrowsMessage<std::runtime_error>(
            ::testing::HasSubstr("Out of Memory: Not enough space after considering dependencies to allocate 262144 B "
                                 "L1 across 2 banks (262144 B per bank)")));

    // Allocate 1K in the lockstep allocator (should be placed after node 1's allocation)
    // - Node 0:   |    256K addr_limit    | 1K |                               free                               |
    // - Node 1:   |    256K addr_limit    |                      512K + 1K                       |      free      |
    // - Lockstep: |    256K addr_limit    |                      512K + 1K                       | 1K |   free    |
    const auto alloc2_addr0 = bank_manager.allocate_buffer(
        alloc_size_1K,
        alloc_size_1K,
        /*bottom_up=*/true,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        LOCKSTEP_ALLOCATOR);
    EXPECT_EQ(alloc2_addr0, address_limit + alloc_size_a_bit_more_than_half_of_total_size);

    // Deallocate all allocations and reallocate
    // This tests BankManager's destructor when:
    // - There are dependencies between allocators
    // - Address limit is not 0
    // - Reallocating after BankManager::deallocate_buffer() or BankManager::deallocate_all()
    // (@TT-BrianLiu) In the above scenario, I saw some error with memory freeing when using a custom destructor.
    // The custom destructor calls BankManager::deallocate_all(). There are two ways to fix this situation:
    //   1. Use default destructor
    //   2. Call bank_manager.clear() after deallocate_all()
    // I am switching back to default destructor because it doesn't look like there's a need for the custom destructor
    bank_manager.deallocate_all();

    // Reallocate 1K in node 0
    // - Node 0:   |    256K addr_limit    | 1K |                               free                               |
    // - Node 1:   |    256K addr_limit    |                                 free                                  |
    // - Lockstep: |    256K addr_limit    |                                 free                                  |
    const auto alloc0_addr0_realloc = bank_manager.allocate_buffer(
        alloc_size_1K,
        alloc_size_1K,
        /*bottom_up=*/true,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE0);
    EXPECT_EQ(alloc0_addr0_realloc, address_limit);  // Should still start at 256KB
}

TEST(OverlappedAllocators, CPU_NonzeroAllocOffset) {
    // Tests that BankManager::allocate_buffer properly accounts for allocator offsets
    // If there are dependencies, allocate_buffer will rely on available_addresses, allocated_addresses, and
    // allocate_at_address APIs. Returned addresses must be absolute addresses otherwise possible bugs:
    // - If top-down allocation and offset is larger than the allocation size, subsequent allocations will fail
    //   * First allocation will incorrectly allocate at local address - offset
    //   * Available addresses will incorrectly include top offset-sized gap as available address
    //   * Subsequent allocation will attempt to call allocate_at_address at same allocated address and fail
    // - If bottom-up allocation and offset is larger than the allocation size, subsequent allocations will fail but for
    //   a different reason. If you assume address_limit is same as alloc offset, this is what will happen:
    //   * First allocation will try to allocate at address_limit because of clamping logic so first allocation will be
    //   correct
    //   * Available addresses will include [alloc_size, ) as available address, which will still get clamped to
    //   address_limit
    //   * Subsequent allocation will attempt to call allocate_at_address at same allocated address and fail
    // TLDR: Support for address_limit, alloc_offset, and bottom_up/top_down allocation seems very fragile

    // Two independent node allocators (0 and 1); the lockstep allocator overlaps both

    // Create a BankManager mocking how L1BankingAllocator is setup
    std::unordered_map<uint32_t, int64_t> bank_id_to_offset = {{0, 0}, {1, 0}};
    const uint64_t allocatable_l1_size = 1398720;
    const uint32_t l1_alignment = 16;
    const uint32_t dram_alignment = get_dram_alignment_from_hal();
    const DeviceAddr l1_unreserved_base = 100416;  // offset
    // The offset must be DRAM-aligned so the limit is too: bottom-up allocations below start at the limit.
    ASSERT_EQ(l1_unreserved_base % dram_alignment, 0);
    const DeviceAddr interleaved_address_limit = l1_unreserved_base + dram_alignment;
    // Bottom-up allocations are clamped to the limit only if it is above the offset.
    ASSERT_GT(interleaved_address_limit, l1_unreserved_base);
    const bool disable_interleaved = false;
    BankManager bank_manager(
        BufferType::L1,
        bank_id_to_offset,
        allocatable_l1_size,
        interleaved_address_limit,
        l1_alignment,
        dram_alignment,
        l1_unreserved_base,
        disable_interleaved,
        AllocatorMode::HYBRID);

    // Two consecutive top-down allocations
    const uint32_t alloc_size_4K = 4096;
    // The bugs this test guards against show only when the offset exceeds the allocation size.
    ASSERT_GT(l1_unreserved_base, alloc_size_4K);
    const auto alloc0_addr0 = bank_manager.allocate_buffer(
        alloc_size_4K,
        alloc_size_4K,
        /*bottom_up=*/false,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE0);
    EXPECT_EQ(alloc0_addr0, allocatable_l1_size - alloc_size_4K + l1_unreserved_base);

    const auto alloc0_addr1 = bank_manager.allocate_buffer(
        alloc_size_4K,
        alloc_size_4K,
        /*bottom_up=*/false,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE0);
    EXPECT_EQ(alloc0_addr1, alloc0_addr0 - alloc_size_4K);

    // Two consecutive bottom-up allocations
    const auto alloc0_addr2 = bank_manager.allocate_buffer(
        alloc_size_4K,
        alloc_size_4K,
        /*bottom_up=*/true,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE0);
    // With dependent allocators, the clamping logic will find an address above address limit
    // With independent allocators, regular allocate API will actually fail for this use case
    // - But in practice, we always allocate top-down so it's not an issue
    EXPECT_EQ(alloc0_addr2, interleaved_address_limit);

    const auto alloc0_addr3 = bank_manager.allocate_buffer(
        alloc_size_4K,
        alloc_size_4K,
        /*bottom_up=*/true,
        CoreRangeSet(std::vector<CoreRange>{}),
        std::nullopt,
        NODE0);
    EXPECT_EQ(alloc0_addr3, alloc0_addr2 + alloc_size_4K);
}

// The L1_SMALL out-of-memory hint has to name l1_small_size in both exhausted-region cases and stay
// out of every other buffer type's message.
TEST(OverlappedAllocators, CPU_L1SmallOutOfMemoryHintWhenRegionIsZero) {
    const uint32_t alignment = get_dram_alignment_from_hal();
    BankManager bank_manager(BufferType::L1_SMALL, std::vector<int64_t>{0}, /*size_bytes=*/0, alignment, alignment);
    EXPECT_THAT(
        [&]() {
            bank_manager.allocate_buffer(
                alignment, alignment, /*bottom_up=*/true, CoreRangeSet(std::vector<CoreRange>{}), std::nullopt);
        },
        ::testing::ThrowsMessage<std::runtime_error>(::testing::AllOf(
            ::testing::HasSubstr("Out of Memory: Not enough space to allocate"),
            ::testing::HasSubstr("The L1_SMALL region is 0 B"),
            ::testing::HasSubstr("set l1_small_size"))));
}

TEST(OverlappedAllocators, CPU_L1SmallOutOfMemoryHintWhenRegionIsTooSmall) {
    const uint32_t alignment = get_dram_alignment_from_hal();
    const uint64_t region_size = 1024;
    BankManager bank_manager(BufferType::L1_SMALL, std::vector<int64_t>{0}, region_size, alignment, alignment);
    EXPECT_THAT(
        [&]() {
            bank_manager.allocate_buffer(
                4 * region_size,
                4 * region_size,
                /*bottom_up=*/true,
                CoreRangeSet(std::vector<CoreRange>{}),
                std::nullopt);
        },
        ::testing::ThrowsMessage<std::runtime_error>(::testing::AllOf(
            ::testing::HasSubstr("bank size is 1024 B"), ::testing::HasSubstr("increase l1_small_size"))));
}

TEST(OverlappedAllocators, CPU_NonL1SmallOutOfMemoryHasNoL1SmallHint) {
    const uint64_t region_size = 1024;
    const uint32_t alignment = get_dram_alignment_from_hal();
    BankManager bank_manager(BufferType::DRAM, std::vector<int64_t>{0}, region_size, alignment, alignment);
    EXPECT_THAT(
        [&]() {
            bank_manager.allocate_buffer(
                4 * region_size,
                4 * region_size,
                /*bottom_up=*/true,
                CoreRangeSet(std::vector<CoreRange>{}),
                std::nullopt);
        },
        ::testing::ThrowsMessage<std::runtime_error>(::testing::AllOf(
            ::testing::HasSubstr("Out of Memory: Not enough space to allocate 4096 B DRAM"),
            ::testing::Not(::testing::HasSubstr("l1_small_size")))));
}

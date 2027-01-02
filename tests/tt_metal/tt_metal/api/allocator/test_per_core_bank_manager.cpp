// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Tests for per-core allocation using BankManager's node allocators.
//
// The per-core allocation model uses N+1 allocators inside one BankManager:
//   the lockstep allocator  (same address on all banks/cores)
//   N node allocators       (independent address per bank/core)
//
// The lockstep allocator avoids every node allocator's regions, and each node allocator avoids the
// lockstep regions. Node allocators are independent of each other (separate physical L1s).

#include <gtest/gtest.h>
#include <cstdint>
#include <optional>
#include <vector>

#include <tt-metalium/experimental/per_core_allocation/allocator_mode.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include "tt_metal/impl/allocator/bank_manager.hpp"

namespace per_core_bank_manager_tests {

using namespace tt::tt_metal;
// Helper: create a BankManager with one node allocator per bank.
BankManager make_per_core_bank_manager(uint64_t bank_size, uint32_t alignment, uint32_t num_banks) {
    std::vector<int64_t> bank_offsets(num_banks, 0);
    return BankManager(
        BufferType::DRAM,
        bank_offsets,
        bank_size,
        alignment,
        /*dram_alignment_bytes=*/alignment,
        /*alloc_offset=*/0,
        /*disable_interleaved=*/false,
        AllocatorMode::HYBRID);
}

// node selects a node allocator; std::nullopt selects the lockstep allocator
DeviceAddr alloc(BankManager& bm, uint32_t size, std::optional<uint32_t> node, bool bottom_up = true) {
    return bm.allocate_buffer(size, size, bottom_up, CoreRangeSet(std::vector<CoreRange>{}), std::nullopt, node);
}

void dealloc(BankManager& bm, DeviceAddr addr, std::optional<uint32_t> node) { bm.deallocate_buffer(addr, node); }

constexpr std::optional<uint32_t> LOCKSTEP = std::nullopt;
constexpr std::optional<uint32_t> BANK0 = 0;
constexpr std::optional<uint32_t> BANK1 = 1;

}  // namespace per_core_bank_manager_tests

using namespace per_core_bank_manager_tests;

// Per-bank allocators are independent: different sizes yield different second-alloc offsets.
TEST(PerCoreAllocation, CPU_BanksAllocateDifferentSizes) {
    auto bm = make_per_core_bank_manager(1024 * 1024, 1024, 2);

    auto addr_b0 = alloc(bm, 1024, BANK0);
    auto addr_b1 = alloc(bm, 8192, BANK1);
    EXPECT_EQ(addr_b0, 0u);
    EXPECT_EQ(addr_b1, 0u);

    auto addr_b0_2 = alloc(bm, 1024, BANK0);
    auto addr_b1_2 = alloc(bm, 1024, BANK1);
    EXPECT_EQ(addr_b0_2, 1024u);
    EXPECT_EQ(addr_b1_2, 8192u);
}

// Lockstep allocation must skip regions occupied by any per-bank allocator.
TEST(PerCoreAllocation, CPU_LockstepAvoidsPerBankRegions) {
    auto bm = make_per_core_bank_manager(1024 * 1024, 1024, 2);

    alloc(bm, 4096, BANK0);  // [0, 4096)
    alloc(bm, 2048, BANK1);  // [0, 2048)

    // Lockstep must start after the max per-bank extent
    auto lockstep_addr = alloc(bm, 1024, LOCKSTEP);
    EXPECT_EQ(lockstep_addr, 4096u);
}

// Per-bank allocation must skip regions occupied by the lockstep allocator.
TEST(PerCoreAllocation, CPU_PerBankAvoidsLockstepRegion) {
    auto bm = make_per_core_bank_manager(1024 * 1024, 1024, 2);

    alloc(bm, 4096, LOCKSTEP);  // [0, 4096) on all banks

    auto addr_b0 = alloc(bm, 1024, BANK0);
    auto addr_b1 = alloc(bm, 1024, BANK1);
    EXPECT_EQ(addr_b0, 4096u);
    EXPECT_EQ(addr_b1, 4096u);
}

// Deallocating per-bank regions lets lockstep reuse that space.
TEST(PerCoreAllocation, CPU_DeallocatePerBankFreesForLockstep) {
    auto bm = make_per_core_bank_manager(1024 * 1024, 1024, 2);

    auto b0 = alloc(bm, 4096, BANK0);
    auto b1 = alloc(bm, 4096, BANK1);
    EXPECT_EQ(alloc(bm, 1024, LOCKSTEP), 4096u);

    dealloc(bm, b0, BANK0);
    dealloc(bm, b1, BANK1);

    // Lockstep can now reuse [0, 4096)
    EXPECT_EQ(alloc(bm, 1024, LOCKSTEP), 0u);
}

// Scale test: 110 banks (realistic Blackhole core count).
TEST(PerCoreAllocation, CPU_HundredTenBanksScaling) {
    constexpr uint32_t NUM_BANKS = 110;
    auto bm = make_per_core_bank_manager(1024 * 1024, 1024, NUM_BANKS);
    CoreRangeSet grid(CoreRange(CoreCoord(0, 0), CoreCoord(NUM_BANKS - 1, 0)));

    // Allocate different sizes on each bank
    for (uint32_t i = 0; i < NUM_BANKS; i++) {
        uint32_t size = (i + 1) * 1024;
        auto addr = bm.allocate_buffer(size, size, true, grid, 1, /*node=*/i);
        EXPECT_EQ(addr, 0u);  // All start at 0 (independent)
    }

    // Lockstep must start after the largest per-bank allocation (110KB)
    auto ls = bm.allocate_buffer(1024, 1024, true, grid, std::nullopt, /*node=*/std::nullopt);
    EXPECT_EQ(ls, 110u * 1024);
}

// Guards against a lockstep buffer overlapping a per-bank buffer. The allocator reserves more than requested (the
// size rounded up to its minimum allocation size), so the lockstep placement must fit the reserved size.
TEST(PerCoreAllocation, CPU_LockstepPlacementFitsReservedSize) {
    constexpr uint32_t NUM_BANKS = 2;
    // Buffer alignment finer than the allocator's minimum allocation size, as L1 vs DRAM alignment.
    constexpr uint32_t BUFFER_ALIGNMENT = 16;
    constexpr uint32_t MIN_ALLOCATION_SIZE = 64;
    std::vector<int64_t> bank_offsets(NUM_BANKS, 0);
    BankManager bm(
        BufferType::DRAM,
        bank_offsets,
        /*size_bytes=*/1024,
        BUFFER_ALIGNMENT,
        MIN_ALLOCATION_SIZE,
        /*alloc_offset=*/0,
        /*disable_interleaved=*/false,
        AllocatorMode::HYBRID);

    // BANK0 takes the top of the bank, [960, 1024), so the lockstep buffer must end at or below 960.
    EXPECT_EQ(alloc(bm, MIN_ALLOCATION_SIZE, BANK0, /*bottom_up=*/false), 960u);

    // One 32 B page per bank, which the allocator reserves as 64 B.
    const DeviceAddr lockstep_addr = alloc(bm, 2 * BUFFER_ALIGNMENT, LOCKSTEP, /*bottom_up=*/false);
    // Top-down, the highest start whose 64 B ends at 960 is 896. Placing by the requested 32 B instead would give
    // 928, whose 64 B reservation [928, 992) would overlap BANK0.
    EXPECT_EQ(lockstep_addr, 896u);
}

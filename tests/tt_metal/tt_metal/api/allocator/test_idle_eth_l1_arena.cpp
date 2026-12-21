// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Host-only tests of IdleEthL1Arena, the first-fit allocator for the unreserved L1 of idle Ethernet cores.

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <vector>

#include "tt_metal/impl/buffers/idle_eth_l1_arena.hpp"

namespace tt::tt_metal {
namespace {

constexpr DeviceAddr kArenaBase = 0x20000;
constexpr uint32_t kArenaBytes = 0x1000;
constexpr uint32_t kPage = 64;
constexpr uint32_t kAlignment = 16;
constexpr ChipId kChip = 3;

IdleEthCore core(uint32_t x, ChipId chip = kChip) { return {.chip = chip, .core = {x, 0}}; }

class IdleEthL1ArenaTest : public ::testing::Test {
protected:
    std::shared_ptr<IdleEthL1Arena> arena = std::make_shared<IdleEthL1Arena>(kArenaBase, kArenaBytes);
};

TEST_F(IdleEthL1ArenaTest, CPU_FirstFitReusesFreedGap) {
    auto first = arena->allocate({core(0)}, kPage, kAlignment);
    const auto second = arena->allocate({core(0)}, kPage, kAlignment);
    EXPECT_EQ(first->addr(), kArenaBase);
    EXPECT_EQ(second->addr(), kArenaBase + kPage);
    first.reset();
    const auto half = arena->allocate({core(0)}, kPage / 2, kAlignment);
    EXPECT_EQ(half->addr(), kArenaBase);
    const auto page = arena->allocate({core(0)}, kPage, kAlignment);
    EXPECT_EQ(page->addr(), kArenaBase + 2 * kPage);
}

TEST_F(IdleEthL1ArenaTest, CPU_AlignsSizeAndAddress) {
    const auto small = arena->allocate({core(0)}, 1, kAlignment);
    EXPECT_EQ(small->size(), kAlignment);
    const auto aligned = arena->allocate({core(0)}, 1, kPage);
    EXPECT_EQ(aligned->addr(), kArenaBase + kPage);
    EXPECT_ANY_THROW(arena->allocate({core(0)}, kPage, 3 * kAlignment));
}

TEST_F(IdleEthL1ArenaTest, CPU_SharedAddressIsFreeOnEveryCore) {
    const auto on_first = arena->allocate({core(0)}, kPage, kAlignment);
    const auto on_both = arena->allocate({core(1), core(0), core(1)}, kPage, kAlignment);
    EXPECT_EQ(on_both->addr(), kArenaBase + kPage);
    EXPECT_EQ(on_both->cores().size(), 2u);
    const auto on_second = arena->allocate({core(1)}, kPage, kAlignment);
    EXPECT_EQ(on_second->addr(), kArenaBase);
}

TEST_F(IdleEthL1ArenaTest, CPU_ChipsDoNotConstrainEachOther) {
    const auto on_chip = arena->allocate({core(0)}, kPage, kAlignment);
    const auto on_other_chip = arena->allocate({core(0, kChip + 1)}, kPage, kAlignment);
    EXPECT_EQ(on_other_chip->addr(), kArenaBase);
}

TEST_F(IdleEthL1ArenaTest, CPU_TracksLargestFreeRange) {
    EXPECT_EQ(arena->largest_free_range(core(0)), kArenaBytes);
    auto head = arena->allocate({core(0)}, kArenaBytes / 2, kAlignment);
    const auto tail = arena->allocate({core(0)}, kArenaBytes / 4, kAlignment);
    EXPECT_EQ(arena->largest_free_range(core(0)), kArenaBytes / 4);
    head.reset();
    EXPECT_EQ(arena->largest_free_range(core(0)), kArenaBytes / 2);
    EXPECT_ANY_THROW(arena->allocate({core(0)}, kArenaBytes, kAlignment));
}

TEST_F(IdleEthL1ArenaTest, CPU_ReservationHoldsWholeCore) {
    const auto app = arena->allocate({core(1)}, kPage, kAlignment);
    EXPECT_ANY_THROW(arena->reserve(core(1), "streaming profiler"));
    auto hold = arena->reserve(core(0), "streaming profiler");
    EXPECT_TRUE(arena->is_reserved(core(0)));
    EXPECT_EQ(arena->largest_free_range(core(0)), 0u);
    EXPECT_ANY_THROW(arena->allocate({core(0), core(1)}, kPage, kAlignment));
    hold.reset();
    EXPECT_TRUE(arena->is_free(core(0)));
    EXPECT_FALSE(arena->is_free(core(1)));
}

TEST_F(IdleEthL1ArenaTest, CPU_AllocationOutlivesArena) {
    const auto app = arena->allocate({core(0)}, kPage, kAlignment);
    arena.reset();
    EXPECT_EQ(app->addr(), kArenaBase);
}

}  // namespace
}  // namespace tt::tt_metal

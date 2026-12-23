// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// The allocation policy by itself (graph/slot_policy.hpp), on made-up needs: no router, role, ring or packet size.

#include <gtest/gtest.h>

#include <vector>

#include "tt_metal/fabric/graph/slot_policy.hpp"

namespace tt::tt_fabric::graph {
namespace {

using Slots = std::vector<uint32_t>;
using Needs = std::vector<DepthNeeds>;

TEST(FabricSlotPolicy, SharesInProportionShortOrNot) {
    const Needs needs = {{.full_rate = 20}, {.full_rate = 10}, {.full_rate = 10}};
    EXPECT_EQ(share_slots(needs, 20), (Slots{10, 5, 5}));
    EXPECT_EQ(share_slots(needs, 40), (Slots{20, 10, 10}));
    EXPECT_EQ(share_slots(needs, 80), (Slots{40, 20, 20}));
    EXPECT_EQ(share_slots(needs, 6), (Slots{2, 2, 2}));
    EXPECT_ANY_THROW(share_slots(needs, 5));
    EXPECT_TRUE(share_slots({}, 5).empty());
}

TEST(FabricSlotPolicy, NoneGetsMoreThanItsMost) {
    const DepthNeeds capped{.full_rate = 10, .most = 12};
    EXPECT_EQ(share_slots({capped, {.full_rate = 10}}, 40), (Slots{12, 28}));
    EXPECT_EQ(share_slots({capped, capped}, 40), (Slots{12, 12}));  // the rest stays unused
}

TEST(FabricSlotPolicy, FloorsComeFirstAndRiseTogether) {
    const DepthNeeds floored{.full_rate = 7, .floor = 8, .enough = 8};
    EXPECT_EQ(share_slots({floored, {.full_rate = 20}}, 16), (Slots{8, 8}));
    EXPECT_EQ(share_slots({floored, floored, {.full_rate = 20}}, 13), (Slots{6, 5, 2}));
    // before what is enough for the others
    EXPECT_EQ(share_slots({floored, {.full_rate = 20, .enough = 15}}, 16), (Slots{8, 8}));
}

// In proportion the first would have 10 of 30, 5 under what is enough for it.
TEST(FabricSlotPolicy, EveryChannelGetsEnoughBeforeAnyGetsMore) {
    const Needs needs = {
        {.full_rate = 16, .enough = 15}, {.full_rate = 16, .enough = 5}, {.full_rate = 16, .enough = 5}};
    EXPECT_EQ(share_slots(needs, 30), (Slots{15, 8, 7}));
    EXPECT_EQ(share_slots(needs, 25), (Slots{15, 5, 5}));
}

TEST(FabricSlotPolicy, TooShortForEnoughAllFallShortInProportion) {
    const Needs needs = {
        {.full_rate = 20, .enough = 16}, {.full_rate = 10, .enough = 8}, {.full_rate = 10, .enough = 3}};
    EXPECT_EQ(share_slots(needs, 27), (Slots{16, 8, 3}));
    EXPECT_EQ(share_slots(needs, 21), (Slots{12, 6, 3}));
    EXPECT_EQ(share_slots(needs, 12), (Slots{6, 3, 3}));
}

TEST(FabricSlotPolicy, WhatLimitsAVcIsFilledOnceAllHaveEnoughOrNotAtAll) {
    const DepthNeeds limiting{.full_rate = 16, .enough = 9, .limits_its_vc = true};
    const DepthNeeds other{.full_rate = 16, .enough = 12};
    EXPECT_EQ(share_slots({limiting, other}, 28), (Slots{16, 12}));
    EXPECT_EQ(share_slots({limiting, other}, 27), (Slots{14, 13}));
    // the same for two of them: the first that fits
    EXPECT_EQ(share_slots({limiting, limiting, other}, 37), (Slots{16, 9, 12}));
}

TEST(FabricSlotPolicy, WhatIsNotShortTakesNothingFromTheOthers) {
    const DepthNeeds limiting{.full_rate = 8, .floor = 8, .enough = 8, .limits_its_vc = true};
    const DepthNeeds other{.full_rate = 16, .enough = 8};
    EXPECT_EQ(share_slots({limiting, other, other}, 28), (Slots{8, 10, 10}));
}

}  // namespace
}  // namespace tt::tt_fabric::graph

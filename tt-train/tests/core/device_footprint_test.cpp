// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "core/device_footprint.hpp"

#include <gtest/gtest.h>

using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRange;
using tt::tt_metal::CoreRangeSet;
using ttml::core::DeviceFootprint;
using ttml::core::DeviceResources;

namespace {

CoreRangeSet columns(std::size_t first, std::size_t last) {
    return CoreRangeSet(CoreRange(CoreCoord(first, 0), CoreCoord(last, 9)));
}

DeviceResources dram(uint64_t begin, uint64_t end) {
    DeviceResources resources;
    resources.add_dram(begin, end);
    return resources;
}

DeviceResources l1(const CoreRangeSet& cores) {
    DeviceResources resources;
    resources.add_l1(cores);
    return resources;
}

DeviceResources fabric() {
    DeviceResources resources;
    resources.add_fabric();
    return resources;
}

DeviceFootprint reading(const DeviceResources& resources) {
    return {resources, {}};
}

DeviceFootprint writing(const DeviceResources& resources) {
    return {{}, resources};
}

}  // namespace

TEST(DeviceResourcesTest, DramRangesIntersectOnlyWhenTheyShareAByte) {
    EXPECT_TRUE(dram(100, 200).intersects(dram(150, 250)));
    EXPECT_TRUE(dram(100, 200).intersects(dram(0, 101)));
    EXPECT_TRUE(dram(100, 200).intersects(dram(120, 130)));
    EXPECT_FALSE(dram(100, 200).intersects(dram(200, 300)));
    EXPECT_FALSE(dram(100, 200).intersects(dram(0, 100)));
}

TEST(DeviceResourcesTest, L1IntersectsOnSharedCores) {
    EXPECT_TRUE(l1(columns(0, 8)).intersects(l1(columns(8, 10))));
    EXPECT_FALSE(l1(columns(0, 8)).intersects(l1(columns(9, 10))));
    // DRAM and L1 are different memories.
    EXPECT_FALSE(dram(100, 200).intersects(l1(columns(0, 10))));
}

TEST(DeviceResourcesTest, CollectivesShareTheFabric) {
    EXPECT_TRUE(fabric().intersects(fabric()));
    EXPECT_FALSE(fabric().intersects(dram(0, 100)));
}

TEST(DeviceResourcesTest, EverythingMeetsAnythingButNothing) {
    EXPECT_TRUE(DeviceResources::everything().intersects(dram(0, 1)));
    EXPECT_TRUE(l1(columns(0, 0)).intersects(DeviceResources::everything()));
    EXPECT_FALSE(DeviceResources::everything().intersects(DeviceResources()));
    EXPECT_FALSE(DeviceResources().intersects(DeviceResources::everything()));
}

TEST(DeviceResourcesTest, AUnionKeepsEveryRange) {
    DeviceResources pending;
    pending.add(dram(100, 200));
    pending.add(dram(300, 400));
    pending.add(dram(200, 250));  // touches the first range
    pending.add(l1(columns(0, 3)));
    pending.add(l1(columns(5, 6)));
    EXPECT_TRUE(pending.intersects(dram(240, 260)));
    EXPECT_FALSE(pending.intersects(dram(250, 300)));
    EXPECT_TRUE(pending.intersects(dram(399, 500)));
    EXPECT_TRUE(pending.intersects(l1(columns(6, 7))));
    EXPECT_FALSE(pending.intersects(l1(columns(4, 4))));
}

TEST(DeviceResourcesTest, ARangeAbsorbsTheRangesItCovers) {
    DeviceResources pending;
    pending.add(dram(100, 200));
    pending.add(dram(300, 400));
    pending.add(dram(500, 600));
    pending.add(dram(800, 900));
    pending.add(dram(150, 550));
    EXPECT_TRUE(pending.intersects(dram(250, 260)));
    EXPECT_TRUE(pending.intersects(dram(420, 430)));
    EXPECT_TRUE(pending.intersects(dram(580, 590)));
    EXPECT_FALSE(pending.intersects(dram(600, 800)));
    EXPECT_TRUE(pending.intersects(dram(850, 860)));
    EXPECT_FALSE(pending.intersects(dram(0, 100)));
}

TEST(DeviceResourcesTest, L1KeepsEveryCoreWhateverTheOrder) {
    // A range within another adds nothing, and one around others replaces them.
    DeviceResources inner_first;
    inner_first.add(l1(columns(2, 3)));
    inner_first.add(l1(columns(0, 5)));
    inner_first.add(l1(columns(1, 1)));
    DeviceResources outer_first;
    outer_first.add(l1(columns(0, 5)));
    outer_first.add(l1(columns(2, 3)));
    outer_first.add(l1(columns(1, 1)));
    for (const auto& resources : {inner_first, outer_first}) {
        for (std::size_t column = 0; column <= 5; ++column) {
            EXPECT_TRUE(resources.intersects(l1(columns(column, column)))) << "column " << column;
        }
        EXPECT_FALSE(resources.intersects(l1(columns(6, 10))));
    }
    // Ranges that overlap without one holding the other are both kept.
    DeviceResources overlapping;
    overlapping.add(l1(columns(0, 3)));
    overlapping.add(l1(columns(2, 5)));
    EXPECT_TRUE(overlapping.intersects(l1(columns(0, 0))));
    EXPECT_TRUE(overlapping.intersects(l1(columns(5, 5))));
    EXPECT_FALSE(overlapping.intersects(l1(columns(6, 6))));
}

TEST(DeviceFootprintTest, ProgramsConflictUnlessTheyOnlyShareReads) {
    const auto tensor = dram(0, 1024);
    EXPECT_FALSE(reading(tensor).conflicts_with(reading(tensor)));
    EXPECT_TRUE(reading(tensor).conflicts_with(writing(tensor)));
    EXPECT_TRUE(writing(tensor).conflicts_with(reading(tensor)));
    EXPECT_TRUE(writing(tensor).conflicts_with(writing(tensor)));
    EXPECT_FALSE(writing(tensor).conflicts_with(writing(dram(1024, 2048))));
}

TEST(DeviceFootprintTest, NothingIsKnownAboutEverything) {
    EXPECT_TRUE(DeviceFootprint::everything().conflicts_with(reading(dram(0, 1))));
    EXPECT_TRUE(reading(l1(columns(0, 0))).conflicts_with(DeviceFootprint::everything()));
    EXPECT_FALSE(DeviceFootprint::everything().conflicts_with(DeviceFootprint()));
}

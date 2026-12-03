// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "core/distributed/ccl_resources.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <vector>

#include "autograd/auto_context.hpp"

namespace ttml::core::distributed::tests {

using ::testing::HasSubstr;
using ::testing::ThrowsMessage;

class CCLResourcesTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        autograd::ctx().open_device();
    }

    static void TearDownTestSuite() {
        autograd::ctx().close_device();
    }
};

namespace {

std::vector<tt::tt_metal::DeviceAddr> addresses_of(const std::vector<tt::tt_metal::GlobalSemaphore>& sems) {
    std::vector<tt::tt_metal::DeviceAddr> addrs;
    addrs.reserve(sems.size());
    for (const auto& s : sems) {
        addrs.push_back(s.address());
    }
    return addrs;
}

}  // namespace

// Every cluster axis (and the axis-less 1D pool) must allocate completely disjoint GlobalSemaphores so collectives
// on orthogonal axes (e.g. TP vs DP) never share or reset each other's semaphores.
TEST_F(CCLResourcesTest, DisjointSemaphoresAcrossClusterAxes) {
    auto& device = autograd::ctx().get_device();
    const uint32_t num_axes = static_cast<uint32_t>(device.shape().dims());
    ASSERT_GE(num_axes, 2U);

    CCLResources resources;
    std::vector<std::optional<uint32_t>> axes = {std::nullopt};
    for (uint32_t a = 0; a < num_axes; ++a) {
        axes.push_back(a);
    }

    std::set<tt::tt_metal::DeviceAddr> seen;
    auto record_unique = [&](tt::tt_metal::DeviceAddr addr, const char* what) {
        EXPECT_TRUE(seen.insert(addr).second) << "duplicate semaphore address across pools for " << what;
    };

    // Walk both rotation slots of every pool on every axis: every single address must be unique.
    for (const auto axis : axes) {
        for (int slot = 0; slot < 2; ++slot) {
            record_unique(resources.get_barrier_semaphore(axis).address(), "barrier");
            for (const auto addr : addresses_of(resources.get_all_gather_semaphore(axis))) {
                record_unique(addr, "all_gather");
            }
            for (const auto addr : addresses_of(resources.get_reduce_scatter_semaphores(axis))) {
                record_unique(addr, "reduce_scatter");
            }
            for (const auto addr : addresses_of(resources.get_all_reduce_barrier_semaphores(axis))) {
                record_unique(addr, "all_reduce_barrier");
            }
        }
    }
}

// Rotating one axis's pools must not advance another axis's rotation index, and each pool wraps with period 2.
TEST_F(CCLResourcesTest, IndependentRotationPerAxis) {
    CCLResources resources;

    const auto ax0_slot0 = resources.get_barrier_semaphore(0U).address();
    const auto ax1_slot0 = resources.get_barrier_semaphore(1U).address();
    const auto none_slot0 = resources.get_barrier_semaphore(std::nullopt).address();

    // Advance axis 0 once (to slot 1); axis 1 and axis-less must still return their own slot 1 next, then wrap.
    const auto ax0_slot1 = resources.get_barrier_semaphore(0U).address();
    EXPECT_NE(ax0_slot0, ax0_slot1);
    // Axis 0 wraps back to slot 0 while axis 1 is still at slot 1.
    EXPECT_EQ(resources.get_barrier_semaphore(0U).address(), ax0_slot0);

    const auto ax1_slot1 = resources.get_barrier_semaphore(1U).address();
    EXPECT_NE(ax1_slot0, ax1_slot1);
    EXPECT_EQ(resources.get_barrier_semaphore(1U).address(), ax1_slot0);

    const auto none_slot1 = resources.get_barrier_semaphore(std::nullopt).address();
    EXPECT_NE(none_slot0, none_slot1);
    EXPECT_EQ(resources.get_barrier_semaphore(std::nullopt).address(), none_slot0);

    // Same period-2 wrap check for vector getters on axis 0 vs axis 1.
    const auto ag0_s0 = addresses_of(resources.get_all_gather_semaphore(0U));
    const auto ag0_s1 = addresses_of(resources.get_all_gather_semaphore(0U));
    EXPECT_NE(ag0_s0, ag0_s1);
    EXPECT_EQ(addresses_of(resources.get_all_gather_semaphore(0U)), ag0_s0);

    const auto rs1_s0 = addresses_of(resources.get_reduce_scatter_semaphores(1U));
    const auto rs1_s1 = addresses_of(resources.get_reduce_scatter_semaphores(1U));
    EXPECT_NE(rs1_s0, rs1_s1);
    EXPECT_EQ(addresses_of(resources.get_reduce_scatter_semaphores(1U)), rs1_s0);

    const auto ar1_s0 = addresses_of(resources.get_all_reduce_barrier_semaphores(1U));
    const auto ar1_s1 = addresses_of(resources.get_all_reduce_barrier_semaphores(1U));
    EXPECT_NE(ar1_s0, ar1_s1);
    EXPECT_EQ(addresses_of(resources.get_all_reduce_barrier_semaphores(1U)), ar1_s0);
}

TEST_F(CCLResourcesTest, RejectsOutOfRangeClusterAxis) {
    const uint32_t num_axes = static_cast<uint32_t>(autograd::ctx().get_device().shape().dims());
    CCLResources resources;

    EXPECT_THAT(
        [&]() { (void)resources.get_barrier_semaphore(num_axes); },
        ThrowsMessage<std::out_of_range>(HasSubstr("out of range")));
    EXPECT_THAT(
        [&]() { (void)resources.get_all_gather_semaphore(num_axes); },
        ThrowsMessage<std::out_of_range>(HasSubstr("out of range")));
    EXPECT_THAT(
        [&]() { (void)resources.get_reduce_scatter_semaphores(num_axes); },
        ThrowsMessage<std::out_of_range>(HasSubstr("out of range")));
    EXPECT_THAT(
        [&]() { (void)resources.get_all_reduce_barrier_semaphores(num_axes); },
        ThrowsMessage<std::out_of_range>(HasSubstr("out of range")));
    // Ensure uint32_t max cannot wrap around to index 0.
    EXPECT_THAT(
        [&]() { (void)resources.get_barrier_semaphore(std::numeric_limits<uint32_t>::max()); },
        ThrowsMessage<std::out_of_range>(HasSubstr("out of range")));
}

}  // namespace ttml::core::distributed::tests

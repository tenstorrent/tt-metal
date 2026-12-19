// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Host-only: the bookkeeping on both ends of host_rdma completions. Opens no device.

#include <array>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "tt_metal/fabric/host_rdma/host_rdma_completions.hpp"
#include "tt_metal/tt_fabric/host_rdma_driver/verification.hpp"

namespace tt::tt_fabric::host_rdma {
namespace {

TEST(HostRdmaCompletions, DriverRequiresEveryPlannedSource) {
    const auto local_index = [](uint64_t asic) -> std::optional<size_t> {
        if (asic == 42) {
            return 0;
        }
        return std::nullopt;
    };
    nlohmann::json plan = nlohmann::json::array();
    EXPECT_THROW(driver::resolve_sources(plan, local_index), std::runtime_error);
    plan.push_back({{"src_asic", 42}});
    EXPECT_EQ(driver::resolve_sources(plan, local_index), std::vector<size_t>{0});
    plan.push_back({{"src_asic", 7}});
    EXPECT_THROW(driver::resolve_sources(plan, local_index), std::runtime_error);
}

TEST(HostRdmaCompletions, DriverRequiresExactReferenceData) {
    std::string dir = (std::filesystem::temp_directory_path() / "host_rdma_XXXXXX").string();
    ASSERT_NE(mkdtemp(dir.data()), nullptr);
    const auto path = std::filesystem::path(dir) / "data_0.bin";
    // A missing or short read must not look like a valid zero-filled transfer.
    const std::vector<uint32_t> zeros(2, 0);
    EXPECT_THROW(driver::read_reference(path, 8), std::runtime_error);
    EXPECT_THROW(driver::write_reference(dir, zeros), std::runtime_error);
    driver::write_reference(path, zeros);
    EXPECT_EQ(driver::read_reference(path, 8), zeros);
    EXPECT_THROW(driver::read_reference(path, 12), std::runtime_error);
    EXPECT_THROW(driver::read_reference(path, 4), std::runtime_error);
    std::filesystem::remove_all(dir);
}

TEST(HostRdmaCompletions, DriverRequiresExactCountAcrossWrap) {
    const driver::ExpectedWrites expected{.before = UINT32_MAX, .count = 1};
    EXPECT_FALSE(expected.matches(UINT32_MAX));
    EXPECT_TRUE(expected.matches(0));
    EXPECT_FALSE(expected.matches(1));
}

TEST(HostRdmaCompletions, DriverRejectsInconsistentPlacementWithinDomain) {
    std::map<DomainId, CompletionRegion> regions;
    const ServiceInfo local{.domain = 3, .virtual_core = {17, 12}, .layout_addr = 0x1000};
    ASSERT_TRUE(driver::register_completion_region(regions, local, local.completions()));
    ServiceInfo remote = local;
    remote.node.chip_id = 1;
    EXPECT_TRUE(driver::register_completion_region(regions, remote, remote.completions()));
    remote.virtual_core = {17, 23};
    EXPECT_FALSE(driver::register_completion_region(regions, remote, local.completions()));
    // The remote chip's map is internally consistent, but its seat differs from the source's.
    EXPECT_FALSE(driver::register_completion_region(regions, remote, remote.completions()));
    remote.domain = 4;
    EXPECT_TRUE(driver::register_completion_region(regions, remote, remote.completions()));
}

TEST(HostRdmaCompletions, SlotsKeepOwnDomainAtZero) {
    CompletionSlots slots(/*own=*/7);
    EXPECT_EQ(slots.slot_of(7), OWN_DOMAIN_SLOT);
    EXPECT_EQ(slots.assign(7), OWN_DOMAIN_SLOT);
    const uint32_t a = slots.assign(100);
    const uint32_t b = slots.assign(200);
    EXPECT_NE(a, OWN_DOMAIN_SLOT);
    EXPECT_NE(b, OWN_DOMAIN_SLOT);
    EXPECT_NE(a, b);
    EXPECT_EQ(slots.assign(100), a);
    EXPECT_EQ(slots.source_of(b), 200u);
    EXPECT_EQ(slots.release(100), a);
    EXPECT_FALSE(slots.slot_of(100).has_value());
    EXPECT_EQ(slots.assign(300), a);
    EXPECT_FALSE(slots.release(999).has_value());
}

TEST(HostRdmaCompletions, SlotsRunOut) {
    CompletionSlots slots(0);
    for (uint32_t d = 1; d < MAX_DOMAINS; d++) {
        slots.assign(d);
    }
    EXPECT_ANY_THROW(slots.assign(MAX_DOMAINS));
}

TEST(HostRdmaCompletions, OneTransferPerFlowCompletesWhenItLands) {
    FlowTracker tracker;
    const uint32_t f0 = tracker.pick_flow(/*domain=*/1);
    const auto t0 = tracker.submit(1, f0, /*writes=*/3);
    const uint32_t f1 = tracker.pick_flow(1);
    EXPECT_NE(f0, f1);
    const auto t1 = tracker.submit(1, f1, 2);

    EXPECT_TRUE(tracker.on_landed(1, f0, /*reporter=*/0, 2).empty());
    EXPECT_EQ(tracker.on_landed(1, f1, 0, 2), std::vector<FlowTracker::TransferId>{t1});
    EXPECT_EQ(tracker.on_landed(1, f0, 0, 3), std::vector<FlowTracker::TransferId>{t0});
    EXPECT_EQ(tracker.outstanding(1, f0), 0u);
    // A repeated report completes nothing more.
    EXPECT_TRUE(tracker.on_landed(1, f0, 0, 3).empty());
}

TEST(HostRdmaCompletions, SharedFlowCompletesWhenAllItsWritesLand) {
    FlowTracker tracker(/*first_flow=*/4, /*num_flows=*/1);
    const auto a = tracker.submit(2, 4, 10);
    const auto b = tracker.submit(2, 4, 1);
    // Eleven writes, any ten of them landed: neither transfer is known to be done.
    EXPECT_TRUE(tracker.on_landed(2, 4, 0, 10).empty());
    EXPECT_EQ(tracker.on_landed(2, 4, 0, 11), (std::vector<FlowTracker::TransferId>{a, b}));
}

TEST(HostRdmaCompletions, ReportersOfOneDomainAddUp) {
    FlowTracker tracker;
    const auto t = tracker.submit(3, 0, 6);
    EXPECT_TRUE(tracker.on_landed(3, 0, /*reporter=*/10, 4).empty());
    EXPECT_TRUE(tracker.on_landed(3, 0, /*reporter=*/11, 1).empty());
    EXPECT_EQ(tracker.on_landed(3, 0, 11, 2), std::vector<FlowTracker::TransferId>{t});
}

TEST(HostRdmaCompletions, CountsWrapAcrossTransfers) {
    FlowTracker tracker(0, 1);
    uint32_t landed = 0;
    for (int i = 0; i < 3; i++) {  // 3 * 0x60000000 passes 2^32
        tracker.submit(1, 0, 0x60000000u);
        landed += 0x60000000u;
        EXPECT_EQ(tracker.on_landed(1, 0, 0, landed).size(), 1u);
    }
    const auto t = tracker.submit(1, 0, 0x20);
    EXPECT_TRUE(tracker.on_landed(1, 0, 0, landed + 0x8).empty());
    EXPECT_EQ(tracker.on_landed(1, 0, 0, landed + 0x20), std::vector<FlowTracker::TransferId>{t});
}

TEST(HostRdmaCompletions, NothingLandedCompletesNothing) {
    FlowTracker tracker(0, 1);
    tracker.submit(1, 0, 0x7FFFFFF0u);
    EXPECT_TRUE(tracker.on_landed(1, 0, 0, 0).empty());
    // 2^31 outstanding would read as landed
    EXPECT_ANY_THROW(tracker.submit(1, 0, 0x10));
}

TEST(HostRdmaCompletions, FlowsAreThisHostsOwn) {
    FlowTracker tracker(/*first_flow=*/8, /*num_flows=*/8);
    EXPECT_ANY_THROW(tracker.submit(1, 0, 1));
    EXPECT_ANY_THROW(FlowTracker(30, 4));
    EXPECT_ANY_THROW(FlowTracker(0xFFFFFFFFu, 2));
    EXPECT_ANY_THROW(FlowTracker(0, 0));
    for (uint32_t i = 0; i < 8; i++) {
        const uint32_t f = tracker.pick_flow(1);
        EXPECT_GE(f, 8u);
        EXPECT_LT(f, 16u);
        tracker.submit(1, f, 1);
    }
    // Every flow busy: the least loaded one is reused.
    const uint32_t reused = tracker.pick_flow(1);
    EXPECT_EQ(tracker.outstanding(1, reused), 1u);
    tracker.forget(1);
    EXPECT_EQ(tracker.outstanding(1, reused), 0u);
}

}  // namespace
}  // namespace tt::tt_fabric::host_rdma

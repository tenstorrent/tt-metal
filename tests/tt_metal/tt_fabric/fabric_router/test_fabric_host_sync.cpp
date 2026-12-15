// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <chrono>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>

#include <tt-metalium/mesh/multihost/distributed_context.hpp>
#include "tt_metal/distributed/multihost/single_host_context.hpp"
#include "tt_metal/fabric/fabric_host_sync.hpp"

namespace tt::tt_fabric {
namespace {

using tt::tt_metal::distributed::multihost::ContextPtr;
using tt::tt_metal::distributed::multihost::DistributedContext;
using tt::tt_metal::distributed::multihost::SingleHostContext;
using SteadyClock = std::chrono::steady_clock;

constexpr int kRequiredRanks = 4;

struct ThrowResult {
    bool threw = false;
    std::string message;
    std::chrono::milliseconds elapsed{0};
};

ThrowResult run_expecting_throw(
    const DistributedContext& ctx, std::string_view phase_name, const FabricHostSyncConfig& config) {
    ThrowResult result;
    const auto start = SteadyClock::now();
    try {
        sync_fabric_hosts(ctx, phase_name, config);
    } catch (const std::runtime_error& e) {
        result.threw = true;
        result.message = e.what();
    }
    result.elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(SteadyClock::now() - start);
    return result;
}

TEST(FabricHostSyncTest, SingleHostContextIsNoOp) {
    const SingleHostContext single_host_ctx;
    constexpr FabricHostSyncConfig kConfig{
        .warn_timeout = std::chrono::milliseconds{50},
        .hard_timeout = std::chrono::milliseconds{200},
        .poll_interval = std::chrono::milliseconds{5},
    };
    EXPECT_NO_THROW(sync_fabric_hosts(single_host_ctx, "single-host", kConfig));
}

TEST(FabricHostSyncTest, RejectsInvalidTimeoutsAndPollInterval) {
    const SingleHostContext single_host_ctx;

    EXPECT_NO_THROW(sync_fabric_hosts(
        single_host_ctx,
        "zero-timeouts",
        {.warn_timeout = std::chrono::milliseconds{0},
         .hard_timeout = std::chrono::milliseconds{0},
         .poll_interval = std::chrono::milliseconds{5}}));

    EXPECT_THROW(
        sync_fabric_hosts(
            single_host_ctx,
            "negative-warn-timeout",
            {.warn_timeout = std::chrono::milliseconds{-1},
             .hard_timeout = std::chrono::milliseconds{100},
             .poll_interval = std::chrono::milliseconds{5}}),
        std::runtime_error);

    EXPECT_THROW(
        sync_fabric_hosts(
            single_host_ctx,
            "negative-hard-timeout",
            {.warn_timeout = std::chrono::milliseconds{0},
             .hard_timeout = std::chrono::milliseconds{-1},
             .poll_interval = std::chrono::milliseconds{5}}),
        std::runtime_error);

    EXPECT_THROW(
        sync_fabric_hosts(
            single_host_ctx,
            "zero-poll-interval",
            {.warn_timeout = std::chrono::milliseconds{0},
             .hard_timeout = std::chrono::milliseconds{100},
             .poll_interval = std::chrono::milliseconds{0}}),
        std::runtime_error);

    EXPECT_THROW(
        sync_fabric_hosts(
            single_host_ctx,
            "negative-poll-interval",
            {.warn_timeout = std::chrono::milliseconds{0},
             .hard_timeout = std::chrono::milliseconds{100},
             .poll_interval = std::chrono::milliseconds{-5}}),
        std::runtime_error);
}

TEST(FabricHostSyncTest, AllRanksReady) {
    const ContextPtr& world = DistributedContext::get_current_world();
    if (*world->size() < kRequiredRanks) {
        GTEST_SKIP() << "Requires at least " << kRequiredRanks << " MPI ranks (got " << *world->size() << ")";
    }

    const ContextPtr comm = world->duplicate();
    constexpr FabricHostSyncConfig kConfig{
        .warn_timeout = std::chrono::milliseconds{50},
        .hard_timeout = std::chrono::milliseconds{2000},
        .poll_interval = std::chrono::milliseconds{5},
    };

    world->barrier();
    EXPECT_NO_THROW(sync_fabric_hosts(*comm, "all-ready-1", kConfig));
    // Re-running on the same communicator verifies no stale messages remain from the first barrier.
    EXPECT_NO_THROW(sync_fabric_hosts(*comm, "all-ready-2", kConfig));
    world->barrier();
}

TEST(FabricHostSyncTest, SkewWithinTimeout) {
    const ContextPtr& world = DistributedContext::get_current_world();
    if (*world->size() < kRequiredRanks) {
        GTEST_SKIP() << "Requires at least " << kRequiredRanks << " MPI ranks (got " << *world->size() << ")";
    }

    const ContextPtr comm = world->duplicate();
    const int rank = *comm->rank();
    constexpr auto kSkewDelay = std::chrono::milliseconds{150};
    constexpr FabricHostSyncConfig kConfig{
        .warn_timeout = std::chrono::milliseconds{50},
        .hard_timeout = std::chrono::milliseconds{2000},
        .poll_interval = std::chrono::milliseconds{5},
    };

    world->barrier();
    const auto start = SteadyClock::now();
    if (rank == 3) {
        std::this_thread::sleep_for(kSkewDelay);
    }
    EXPECT_NO_THROW(sync_fabric_hosts(*comm, "skew-within-timeout", kConfig));
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(SteadyClock::now() - start);

    // Every rank must have waited until the slow rank arrived. We allow a 30ms buffer (from 150ms) to account for the
    // variance between rank 0 and the other ranks.
    EXPECT_GE(elapsed.count(), 120) << "rank " << rank << " passed barrier before skewed rank 3 could arrive";
    world->barrier();
}

TEST(FabricHostSyncTest, NonRootRankStuck) {
    const ContextPtr& world = DistributedContext::get_current_world();
    if (*world->size() < kRequiredRanks) {
        GTEST_SKIP() << "Requires at least " << kRequiredRanks << " MPI ranks (got " << *world->size() << ")";
    }

    const ContextPtr comm = world->duplicate();
    const int rank = *comm->rank();
    const int peer_count = *comm->size() - 1;
    constexpr FabricHostSyncConfig kConfig{
        .warn_timeout = std::chrono::milliseconds{50},
        .hard_timeout = std::chrono::milliseconds{250},
        .poll_interval = std::chrono::milliseconds{5},
    };

    world->barrier();
    if (rank != 2) {
        const auto result = run_expecting_throw(*comm, "non-root-stuck", kConfig);
        EXPECT_TRUE(result.threw) << "rank " << rank << " should have timed out";
        EXPECT_GE(result.elapsed.count(), kConfig.hard_timeout.count()) << "rank " << rank << " threw before hard_timeout";
        EXPECT_NE(result.message.find("non-root-stuck"), std::string::npos) << result.message;

        if (rank == 0) {
            const std::string expected_count = "1/" + std::to_string(peer_count) + " peer(s)";
            EXPECT_NE(result.message.find(expected_count), std::string::npos) << result.message;
            EXPECT_NE(result.message.find("rank 2"), std::string::npos) << result.message;
            EXPECT_EQ(result.message.find("rank 1"), std::string::npos) << result.message;
            EXPECT_EQ(result.message.find("rank 3"), std::string::npos) << result.message;
        } else {
            EXPECT_NE(result.message.find("rank 0"), std::string::npos) << result.message;
        }
    }
    world->barrier();
}

TEST(FabricHostSyncTest, MultipleNonRootRanksStuck) {
    const ContextPtr& world = DistributedContext::get_current_world();
    if (*world->size() < kRequiredRanks) {
        GTEST_SKIP() << "Requires at least " << kRequiredRanks << " MPI ranks (got " << *world->size() << ")";
    }

    const ContextPtr comm = world->duplicate();
    const int rank = *comm->rank();
    const int peer_count = *comm->size() - 1;
    constexpr FabricHostSyncConfig kConfig{
        .warn_timeout = std::chrono::milliseconds{50},
        .hard_timeout = std::chrono::milliseconds{250},
        .poll_interval = std::chrono::milliseconds{5},
    };

    world->barrier();
    if (rank != 1 && rank != 3) {
        const auto result = run_expecting_throw(*comm, "multi-non-root-stuck", kConfig);
        EXPECT_TRUE(result.threw) << "rank " << rank << " should have timed out";
        EXPECT_GE(result.elapsed.count(), kConfig.hard_timeout.count()) << "rank " << rank << " threw before hard_timeout";
        EXPECT_NE(result.message.find("multi-non-root-stuck"), std::string::npos) << result.message;

        if (rank == 0) {
            const std::string expected_count = "2/" + std::to_string(peer_count) + " peer(s)";
            EXPECT_NE(result.message.find(expected_count), std::string::npos) << result.message;
            EXPECT_NE(result.message.find("rank 1"), std::string::npos) << result.message;
            EXPECT_NE(result.message.find("rank 3"), std::string::npos) << result.message;
            EXPECT_EQ(result.message.find("rank 2"), std::string::npos) << result.message;
        } else {
            EXPECT_NE(result.message.find("rank 0"), std::string::npos) << result.message;
        }
    }
    world->barrier();
}

TEST(FabricHostSyncTest, RootRankStuck) {
    const ContextPtr& world = DistributedContext::get_current_world();
    if (*world->size() < kRequiredRanks) {
        GTEST_SKIP() << "Requires at least " << kRequiredRanks << " MPI ranks (got " << *world->size() << ")";
    }

    const ContextPtr comm = world->duplicate();
    const int rank = *comm->rank();
    constexpr FabricHostSyncConfig kConfig{
        .warn_timeout = std::chrono::milliseconds{50},
        .hard_timeout = std::chrono::milliseconds{250},
        .poll_interval = std::chrono::milliseconds{5},
    };

    world->barrier();
    // Only run the test for non-root ranks and expect non-root ranks to time out waiting for the root rank.
    if (rank != 0) {
        const auto result = run_expecting_throw(*comm, "root-stuck", kConfig);
        EXPECT_TRUE(result.threw) << "rank " << rank << " should have timed out";
        EXPECT_GE(result.elapsed.count(), kConfig.hard_timeout.count()) << "rank " << rank << " threw before hard_timeout";
        EXPECT_NE(result.message.find("root-stuck"), std::string::npos) << result.message;
        EXPECT_NE(result.message.find("rank 0"), std::string::npos) << result.message;
    }
    world->barrier();
}

}  // namespace
}  // namespace tt::tt_fabric

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/distributed/multihost/run_and_agree.hpp"

#include <algorithm>
#include <array>
#include <barrier>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "tt_metal/distributed/multihost/single_host_context.hpp"

namespace tt::tt_metal::distributed::multihost {
namespace {

using ::testing::HasSubstr;

constexpr int kHosts = 2;

// What the hosts of one mesh share: a rendezvous, and each host's word of the reduction.
struct Rendezvous {
    std::barrier<> barrier{kHosts};
    std::array<std::uint32_t, kHosts> words{};
};

// One of kHosts hosts, each a thread of this process. Only what run_and_agree calls is implemented.
class ThreadHostContext : public SingleHostContext {
public:
    ThreadHostContext(int rank, Rendezvous& rendezvous) : rank_(rank), rendezvous_(rendezvous) {}

    [[nodiscard]] Rank rank() const override { return Rank(rank_); }
    [[nodiscard]] Size size() const override { return Size(kHosts); }

    void all_reduce(
        ttsl::Span<std::byte> send_buf, ttsl::Span<std::byte> recv_buf, ReduceOp op, DType dtype) const override {
        ASSERT_EQ(op, ReduceOp::MAX);
        ASSERT_EQ(dtype, DType::UINT32);
        ASSERT_EQ(send_buf.size(), sizeof(std::uint32_t));
        std::memcpy(&rendezvous_.words[rank_], send_buf.data(), sizeof(std::uint32_t));
        rendezvous_.barrier.arrive_and_wait();
        const std::uint32_t result = *std::ranges::max_element(rendezvous_.words);
        std::memcpy(recv_buf.data(), &result, sizeof(result));
        rendezvous_.barrier.arrive_and_wait();
    }

private:
    int rank_;
    Rendezvous& rendezvous_;
};

// Each host's error from one run_and_agree whose step throws on `failing_rank` (-1: on none); "" where it returned.
std::array<std::string, kHosts> run_hosts(Rendezvous& rendezvous, int failing_rank) {
    std::array<std::string, kHosts> errors;
    std::array<std::thread, kHosts> hosts;
    for (int rank = 0; rank < kHosts; ++rank) {
        hosts[rank] = std::thread([&, rank] {
            const ThreadHostContext context(rank, rendezvous);
            try {
                run_and_agree(context, [&] {
                    if (rank == failing_rank) {
                        throw std::runtime_error("device lost");
                    }
                });
            } catch (const std::exception& e) {
                errors[rank] = e.what();
            }
        });
    }
    for (auto& host : hosts) {
        host.join();
    }
    return errors;
}

TEST(RunAndAgreeTest, ReturnsOnEveryHostWhenNoneFails) {
    Rendezvous rendezvous;
    EXPECT_EQ(run_hosts(rendezvous, -1), (std::array<std::string, kHosts>{"", ""}));
}

TEST(RunAndAgreeTest, ThrowsOnEveryHostWhenOneFails) {
    for (int failing = 0; failing < kHosts; ++failing) {
        Rendezvous rendezvous;
        const auto errors = run_hosts(rendezvous, failing);
        EXPECT_EQ(errors[failing], "device lost");
        EXPECT_THAT(errors[1 - failing], HasSubstr("Host rank " + std::to_string(failing) + " of this mesh failed"));
        // The hosts still meet in the next one.
        EXPECT_EQ(run_hosts(rendezvous, -1), (std::array<std::string, kHosts>{"", ""}));
    }
}

TEST(RunAndAgreeTest, OneHostRunsTheStepAlone) {
    const SingleHostContext context;
    int runs = 0;
    run_and_agree(context, [&] { ++runs; });
    EXPECT_EQ(runs, 1);
    EXPECT_THROW(run_and_agree(context, [] { throw std::runtime_error("device lost"); }), std::runtime_error);
}

}  // namespace
}  // namespace tt::tt_metal::distributed::multihost

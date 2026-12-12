// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// MPI transport, layer 2: tt-metal's DistributedContext, launched by tt-run --transport tcp|roce (README.md next to
// it). Opens no device. Every rank checks every byte it receives, and a test passes only when every rank agrees.

#include <gtest/gtest.h>

#include <cstddef>
#include <numeric>
#include <vector>

#include <tt-metalium/mesh/multihost/distributed_context.hpp>
#include "tests/tt_metal/multihost/common/multihost_test_tools.hpp"

namespace {

using tt::tt_metal::distributed::multihost::DistributedContext;
using tt::tt_metal::distributed::multihost::Rank;
using tt::tt_metal::distributed::multihost::ReduceOp;
using tt::tt_metal::distributed::multihost::Tag;

std::byte pattern(int from, int to, std::size_t n, std::size_t i) {
    return static_cast<std::byte>(
        (static_cast<std::size_t>(from) * 131 + static_cast<std::size_t>(to) * 17 + n * 7 + i * 31) & 0xff);
}

ttsl::Span<std::byte> bytes(std::vector<std::byte>& v) { return {v.data(), v.size()}; }

// true on every rank only when it is true on every rank
bool on_all_ranks(bool ok) {
    const auto& ctx = DistributedContext::get_current_world();
    return multihost::common::all_reduce_value(ok ? 0 : 1, ReduceOp::MAX, ctx) == 0;
}

TEST(MpiTransportDistributedContext, AllGatherCollectsEveryRank) {
    const auto& ctx = DistributedContext::get_current_world();
    const int rank = *ctx->rank();
    const int size = *ctx->size();
    std::vector<int> all(size, -1);
    int mine = rank;
    ctx->all_gather(
        {reinterpret_cast<std::byte*>(&mine), sizeof(mine)},
        {reinterpret_cast<std::byte*>(all.data()), all.size() * sizeof(int)});
    std::vector<int> expected(size);
    std::iota(expected.begin(), expected.end(), 0);
    EXPECT_EQ(all, expected);
}

TEST(MpiTransportDistributedContext, RingSendRecvArrivesIntact) {
    const auto& ctx = DistributedContext::get_current_world();
    const int rank = *ctx->rank();
    const int size = *ctx->size();
    ASSERT_GE(size, 2);
    const int next = (rank + 1) % size;
    const int prev = (rank + size - 1) % size;
    for (std::size_t n = 1; n <= (std::size_t{16} << 20); n *= 8) {
        std::vector<std::byte> out(n);
        std::vector<std::byte> in(n);
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = pattern(rank, next, n, i);
        }
        auto sent = ctx->isend(bytes(out), Rank{next}, Tag{static_cast<int>(n % 997)});
        ctx->recv(bytes(in), Rank{prev}, Tag{static_cast<int>(n % 997)});
        (void)sent->wait();
        bool ok = true;
        for (std::size_t i = 0; i < n && ok; ++i) {
            ok = in[i] == pattern(prev, rank, n, i);
        }
        EXPECT_TRUE(on_all_ranks(ok)) << n << " bytes from rank " << prev << " arrived corrupted on some rank";
    }
}

TEST(MpiTransportDistributedContext, BroadcastReachesEveryRank) {
    const auto& ctx = DistributedContext::get_current_world();
    constexpr std::size_t n = std::size_t{1} << 20;
    std::vector<std::byte> buf(n);
    if (*ctx->rank() == 0) {
        for (std::size_t i = 0; i < n; ++i) {
            buf[i] = pattern(0, 0, n, i);
        }
    }
    ctx->broadcast(bytes(buf), Rank{0});
    bool ok = true;
    for (std::size_t i = 0; i < n && ok; ++i) {
        ok = buf[i] == pattern(0, 0, n, i);
    }
    EXPECT_TRUE(on_all_ranks(ok));
}

TEST(MpiTransportDistributedContext, AllReduceSumsTheRanks) {
    const auto& ctx = DistributedContext::get_current_world();
    const int size = *ctx->size();
    EXPECT_EQ(multihost::common::all_reduce_value(*ctx->rank(), ReduceOp::SUM, ctx), size * (size - 1) / 2);
    ctx->barrier();
}

}  // namespace

// Not multihost_main: that one skips every test when the MPI build has no ULFM, and these need none.
int main(int argc, char** argv) {
    DistributedContext::create(argc, argv);
    if (*DistributedContext::get_current_world()->rank() != 0) {  // one report per job, rank 0's: all ranks agree
        GTEST_FLAG_SET(output, "");
    }
    ::testing::InitGoogleTest(&argc, argv);
    const int rc = RUN_ALL_TESTS();
    return multihost::common::all_reduce_value(rc, ReduceOp::MAX, DistributedContext::get_current_world());
}

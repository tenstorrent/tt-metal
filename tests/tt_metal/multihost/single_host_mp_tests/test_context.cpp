// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/mesh/multihost/distributed_context.hpp>
#include <gtest/gtest.h>
#include <numeric>
#include <stdexcept>
#include <thread>

#include "tt_metal/tt_fabric/inter_domain/domain_traffic.hpp"

namespace {
using Rank = tt::tt_metal::distributed::multihost::Rank;
using Tag = tt::tt_metal::distributed::multihost::Tag;
using Size = tt::tt_metal::distributed::multihost::Size;
using DistributedContext = tt::tt_metal::distributed::multihost::DistributedContext;
using ReduceOp = tt::tt_metal::distributed::multihost::ReduceOp;
using Color = tt::tt_metal::distributed::multihost::Color;
using Key = tt::tt_metal::distributed::multihost::Key;
using RequestPtr = std::shared_ptr<tt::tt_metal::distributed::multihost::Request>;
using ContextPtr = std::shared_ptr<tt::tt_metal::distributed::multihost::DistributedContext>;

ttsl::Span<std::byte> int_to_byte_span(int* val_ptr) {
    return ttsl::Span<std::byte>(reinterpret_cast<std::byte*>(val_ptr), sizeof(int));
}
}  // namespace

TEST(DistributedContextTest, TestSendRecv) {
    // assuming context is already initialized in main with argc, argv
    // in this case we will just get a world context
    const auto& context = tt::tt_metal::distributed::multihost::DistributedContext::get_current_world();

    auto size = context->size();

    ASSERT_TRUE(*size > 1);

    std::vector<std::byte> orig_bytes(10);

    for (int i = 0; i < 10; ++i) {
        orig_bytes[i] = static_cast<std::byte>(i);
    }
    if (*context->rank() == 0) {
        ttsl::Span<std::byte> view(orig_bytes.data(), orig_bytes.size());
        context->send(view, Rank{1}, Tag{0});
    } else if (*context->rank() == 1) {
        std::vector<std::byte> bytes(10);
        ttsl::Span<std::byte> view(bytes.data(), bytes.size());
        context->recv(view, Rank{0}, Tag{0});
        for (int i = 0; i < 10; ++i) {
            EXPECT_EQ(orig_bytes[i], bytes[i]);
        }
    }
}

TEST(DistributedContextTest, AllReduceInt) {
    // assuming context is already initialized in main with argc, argv
    // in this case we will just get a world context
    const auto& context = tt::tt_metal::distributed::multihost::DistributedContext::get_current_world();

    auto size = context->size();

    ASSERT_TRUE(*size > 1);
    std::vector<int> data(10);
    for (int i = 0; i < 10; ++i) {
        data[i] = *context->rank() + i;
    }
    std::vector<int> result(10);
    ttsl::Span<int> view(data.data(), data.size());
    ttsl::Span<int> result_view(result.data(), result.size());
    context->all_reduce(view, result_view, tt::tt_metal::distributed::multihost::ReduceOp::SUM);
    for (int i = 0; i < 10; ++i) {
        int expected = 0;
        for (int j = 0; j < *size; ++j) {
            expected += j + i;
        }
        EXPECT_EQ(expected, result[i]);
    }
}

// -----------------------------------------------------------------------------
// Basic synchronisation --------------------------------------------------------
// -----------------------------------------------------------------------------
TEST(DistributedContextExtraTest, BarrierSynchronisation) {
    const auto& ctx = DistributedContext::get_current_world();
    ASSERT_TRUE(*ctx->size() > 1);
    // Rank 0 sleeps for a short time; others hit barrier immediately.
    if (*ctx->rank() == 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    ctx->barrier();  // should return roughly at the same time for all ranks.
    SUCCEED();       // absence of dead‑lock == pass.
}

// -----------------------------------------------------------------------------
// Broadcast --------------------------------------------------------------------
// -----------------------------------------------------------------------------
TEST(DistributedContextExtraTest, BroadcastVectorInt) {
    const auto& ctx = DistributedContext::get_current_world();
    ASSERT_TRUE(*ctx->size() > 1);

    std::vector<int> buffer(8);
    if (*ctx->rank() == 0) {
        std::iota(buffer.begin(), buffer.end(), 42);  // 42,43,…
    }
    auto span_bytes = ttsl::as_writable_bytes(ttsl::Span<int>{buffer.data(), buffer.size()});
    ctx->broadcast(span_bytes, Rank{0});

    for (std::size_t i = 0; i < buffer.size(); ++i) {
        EXPECT_EQ(buffer[i], 42 + static_cast<int>(i));
    }
}

// -----------------------------------------------------------------------------
// Gather / Scatter -------------------------------------------------------------
// -----------------------------------------------------------------------------
TEST(DistributedContextExtraTest, GatherIntToRoot) {
    const auto& ctx = DistributedContext::get_current_world();
    auto world_size = *ctx->size();
    ASSERT_GT(world_size, 1);

    int send_val = static_cast<int>(*ctx->rank());
    std::vector<int> recv_buf(world_size, -1);

    auto send_span = int_to_byte_span(&send_val);
    auto recv_span = ttsl::as_writable_bytes(ttsl::Span<int>{recv_buf.data(), recv_buf.size()});

    ctx->gather(send_span, recv_span, Rank{0});

    if (*ctx->rank() == 0) {
        for (int r = 0; r < world_size; ++r) {
            EXPECT_EQ(recv_buf[r], r);
        }
    }
}

TEST(DistributedContextExtraTest, ScatterIntFromRoot) {
    const auto& ctx = DistributedContext::get_current_world();
    auto world_size = *ctx->size();
    ASSERT_GT(world_size, 1);

    std::vector<int> send_vec;  // valid only on root
    int recv_val = -1;
    if (*ctx->rank() == 0) {
        send_vec.resize(world_size);
        std::iota(send_vec.begin(), send_vec.end(), 100);  // 100,101,…
    }
    auto send_span = *ctx->rank() == 0
                         ? ttsl::as_writable_bytes(ttsl::Span<int>{send_vec.data(), send_vec.size()})
                         : ttsl::Span<std::byte>{};
    auto recv_span = int_to_byte_span(&recv_val);

    ctx->scatter(send_span, recv_span, Rank{0});
    EXPECT_EQ(recv_val, 100 + *ctx->rank());
}

// -----------------------------------------------------------------------------
// All‑gather / All‑to‑all -------------------------------------------------------
// -----------------------------------------------------------------------------
TEST(DistributedContextExtraTest, AllGatherRankInt) {
    const auto& ctx = DistributedContext::get_current_world();
    int world_size = *ctx->size();
    ASSERT_GT(world_size, 1);

    int send_val = *ctx->rank();
    std::vector<int> recv_buf(world_size);

    ctx->all_gather(
        int_to_byte_span(&send_val), ttsl::as_writable_bytes(ttsl::Span<int>{recv_buf.data(), recv_buf.size()}));

    for (int r = 0; r < world_size; ++r) {
        EXPECT_EQ(recv_buf[r], r);
    }
}

TEST(DistributedContextExtraTest, AllToAllInt) {
    const auto& ctx = DistributedContext::get_current_world();
    int world_size = *ctx->size();
    ASSERT_GT(world_size, 1);

    // Each rank prepares vector [rank*100 + 0, rank*100 + 1, …]
    std::vector<int> send_buf(world_size);
    std::vector<int> recv_buf(world_size, -1);
    for (int i = 0; i < world_size; ++i) {
        send_buf[i] = *ctx->rank() * 100 + i;
    }

    ctx->all_to_all(
        ttsl::as_writable_bytes(ttsl::Span<int>{send_buf.data(), send_buf.size()}),
        ttsl::as_writable_bytes(ttsl::Span<int>{recv_buf.data(), recv_buf.size()}));

    for (int i = 0; i < world_size; ++i) {
        EXPECT_EQ(recv_buf[i], i * 100 + *ctx->rank());
    }
}

// -----------------------------------------------------------------------------
// Reduce / Reduce‑scatter / Scan (typed wrappers) ------------------------------
// -----------------------------------------------------------------------------
TEST(DistributedContextExtraTest, ReduceSumIntToRoot) {
    const auto& ctx = DistributedContext::get_current_world();
    int world_size = *ctx->size();
    ASSERT_GT(world_size, 1);

    int send_val = *ctx->rank() + 1;  // 1..N
    int recv_val = 0;

    ctx->reduce<int>({&send_val, 1}, {&recv_val, 1}, ReduceOp::SUM, Rank{0});

    if (*ctx->rank() == 0) {
        EXPECT_EQ(recv_val, world_size * (world_size + 1) / 2);
    }
}

TEST(DistributedContextExtraTest, ReduceScatterSumInt) {
    const auto& ctx = DistributedContext::get_current_world();
    int world_size = *ctx->size();
    ASSERT_GT(world_size, 1);

    // Each rank contributes vector [rank, rank, …]
    std::vector<int> send_buf(world_size, *ctx->rank());
    int recv_val = -1;

    ctx->reduce_scatter<int>({send_buf.data(), send_buf.size()}, {&recv_val, 1}, ReduceOp::SUM);

    // Expected: sum over ranks of value at index == rank
    int expected = world_size * (world_size - 1) / 2;  // 0+1+…
    EXPECT_EQ(recv_val, expected);
}

TEST(DistributedContextExtraTest, PrefixScanSumInt) {
    const auto& ctx = DistributedContext::get_current_world();
    int world_size = *ctx->size();
    ASSERT_GT(world_size, 1);

    int send_val = 1;  // everyone contributes 1
    int recv_val = 0;

    ctx->scan<int>({&send_val, 1}, {&recv_val, 1}, ReduceOp::SUM);

    // Rank r should get r+1 (1‑based scan)
    EXPECT_EQ(recv_val, *ctx->rank() + 1);
}

// -----------------------------------------------------------------------------
// Non‑blocking P2P -------------------------------------------------------------
// -----------------------------------------------------------------------------
TEST(DistributedContextExtraTest, IsendIrecvWait) {
    const auto& ctx = DistributedContext::get_current_world();
    ASSERT_TRUE(*ctx->size() > 1);

    std::array<int, 4> buf_send{};
    std::array<int, 4> buf_recv{};
    for (int i = 0; i < 4; ++i) {
        buf_send[i] = i + (*ctx->rank() * 10);
    }

    if (*ctx->rank() == 0) {
        auto req = ctx->isend(
            ttsl::as_writable_bytes(ttsl::Span<int>{buf_send.data(), buf_send.size()}), Rank{1}, Tag{7});
        [[maybe_unused]] auto status = req->wait();
        // EXPECT_EQ(status.count, buf_send.size());
    } else if (*ctx->rank() == 1) {
        auto req = ctx->irecv(
            ttsl::as_writable_bytes(ttsl::Span<int>{buf_recv.data(), buf_recv.size()}), Rank{0}, Tag{7});
        [[maybe_unused]] auto status = req->wait();
        // EXPECT_EQ(status.count, buf_send.size());
        for (int i = 0; i < 4; ++i) {
            EXPECT_EQ(buf_recv[i], i);
        }
    }
}

TEST(DistributedContextExtraTest, IsendIrecvTestPolling) {
    const auto& ctx = DistributedContext::get_current_world();
    ASSERT_TRUE(*ctx->size() > 1);

    int send_val = 1234;
    int recv_val = 0;

    if (*ctx->rank() == 0) {
        auto req = ctx->isend(int_to_byte_span(&send_val), Rank{1}, Tag{8});
        // Busy‑poll until completed.
        while (!req->test()) {
            std::this_thread::yield();
        }
    } else if (*ctx->rank() == 1) {
        auto req = ctx->irecv(int_to_byte_span(&recv_val), Rank{0}, Tag{8});
        while (!req->test()) {
            std::this_thread::yield();
        }
        EXPECT_EQ(recv_val, 1234);
    }
}

TEST(DistributedContextExtraTest, CancelOrCompleteReceive) {
    const auto& ctx = DistributedContext::get_current_world();
    ASSERT_GT(*ctx->size(), 1);
    const Tag tag{10};
    int value = 0;
    RequestPtr recv;
    if (*ctx->rank() == 1) {
        recv = ctx->irecv(int_to_byte_span(&value), Rank{0}, tag);
        EXPECT_FALSE(recv->cancel_or_complete());
        EXPECT_FALSE(recv->active());
        recv = ctx->irecv(int_to_byte_span(&value), Rank{0}, tag);
    }
    ctx->barrier();

    // A synchronous send must match the posted receive before rank 0 enters the barrier.
    if (*ctx->rank() == 0) {
        value = 42;
        ctx->ssend(int_to_byte_span(&value), Rank{1}, tag);
    }
    ctx->barrier();
    if (*ctx->rank() == 1) {
        EXPECT_TRUE(recv->cancel_or_complete());
        EXPECT_FALSE(recv->active());
        EXPECT_EQ(value, 42);
    }
}

TEST(DistributedContextExtraTest, ReceiveRacingCancellationPreservesSequence) {
    const auto& ctx = DistributedContext::get_current_world();
    ASSERT_GT(*ctx->size(), 1);
    const Tag tag{11};
    for (int sequence = 1; sequence <= 128; ++sequence) {
        int value = 0;
        RequestPtr recv;
        if (*ctx->rank() == 1) {
            recv = ctx->irecv(int_to_byte_span(&value), Rank{0}, tag);
        }
        ctx->barrier();
        if (*ctx->rank() == 0) {
            ctx->send(int_to_byte_span(&sequence), Rank{1}, tag);
        } else if (*ctx->rank() == 1) {
            if (!recv->cancel_or_complete()) {
                ctx->recv(int_to_byte_span(&value), Rank{0}, tag);
            }
            EXPECT_FALSE(recv->active());
            EXPECT_EQ(value, sequence);
        }
    }
}

namespace tt::tt_fabric::inter_domain_test {
namespace {

// Split a host job into two contiguous domains with both meshes at epoch one.
DomainProtocol split_domains(const ContextPtr& world, int first_size) {
    const int rank = *world->rank();
    const int domain = rank < first_size ? 0 : 1;
    return DomainProtocol{
        .world = world,
        .local = world->split(Color{domain}, Key{rank}),
        .peer_leader = Rank{domain == 0 ? first_size : 0},
        .domain = static_cast<uint32_t>(domain),
        .epoch = 1};
}

TEST(InterDomainProtocol, ExchangeByDomain) {
    const auto& world = DistributedContext::get_current_world();
    const int size = *world->size();
    ASSERT_GE(size, 2);
    for (int first_size = 1; first_size < size; ++first_size) {
        SCOPED_TRACE(first_size);
        auto protocol = split_domains(world, first_size);
        protocol.begin_attempt();
        protocol.announce(Lifecycle::Up);
        const auto empty = protocol.all_gather_by_domain<int>(RecordKind::Ports, {});
        EXPECT_TRUE(empty.first.empty());
        EXPECT_TRUE(empty.second.empty());

        const int rank = *world->rank();
        const std::vector<int> mine(rank + 1, rank);
        std::array<std::vector<int>, 2> expected;
        for (int r = 0; r < size; ++r) {
            auto& records = expected[r >= first_size];
            records.insert(records.end(), r + 1, r);
        }
        const auto [local, peer] = protocol.all_gather_by_domain<int>(RecordKind::Receivers, mine);
        EXPECT_EQ(local, expected[protocol.domain]);
        EXPECT_EQ(peer, expected[1 - protocol.domain]);
        protocol.announce(Lifecycle::Disconnected);

        protocol.begin_attempt();
        if (protocol.domain == 0) {
            ++protocol.epoch;
            protocol.announce(Lifecycle::Up, Reply::None);
        } else {
            ++protocol.peer_epoch;
            EXPECT_TRUE(protocol.await(Lifecycle::Up));
        }
        const auto rejoined = protocol.all_gather_by_domain<int>(
            RecordKind::Ports, protocol.domain == 0 ? ttsl::Span<const int>{} : ttsl::Span<const int>{mine});
        if (protocol.domain == 0) {
            EXPECT_TRUE(rejoined.first.empty());
            EXPECT_EQ(rejoined.second, peer);
        } else {
            EXPECT_EQ(rejoined.first, local);
            EXPECT_TRUE(rejoined.second.empty());
        }
        bool connected = true;
        protocol.announce(Lifecycle::Connected, Reply::Required, &connected);
        EXPECT_TRUE(connected);
    }
}

TEST(InterDomainProtocol, ReconnectOnUnchangedMeshes) {
    const auto& world = DistributedContext::get_current_world();
    ASSERT_GE(*world->size(), 2);
    auto protocol = split_domains(world, *world->size() / 2);
    for (uint32_t sequence = 1; sequence <= 3; ++sequence) {
        protocol.begin_attempt();
        if (sequence == 1) {
            protocol.announce(Lifecycle::Up);
        }
        EXPECT_EQ(protocol.sequence, sequence);
        const std::vector<SentRecord> mine{{static_cast<uint64_t>(*world->rank()), 1, 2}};
        const auto plan = protocol.all_gather_by_domain<SentRecord>(RecordKind::Planned, mine).second;
        bool connected = true;
        protocol.announce(Lifecycle::Connected, Reply::Required, &connected);
        EXPECT_TRUE(connected);
        auto sent = protocol.all_gather_by_domain<SentRecord>(RecordKind::Sent, mine).second;
        const std::set<SentRecord> expected(plan.begin(), plan.end());
        EXPECT_NO_THROW(check_submissions(expected, sent));
        ASSERT_FALSE(sent.empty());
        sent.pop_back();
        EXPECT_THROW(check_submissions(expected, sent), std::runtime_error);
        protocol.announce(Lifecycle::Finished);
        protocol.announce(Lifecycle::Drained);
        protocol.announce(Lifecycle::Disconnected);
    }
}

TEST(InterDomainProtocol, RejectReplayedPayload) {
    DomainProtocol sender{.epoch = 2};
    sender.begin_attempt();
    DomainProtocol receiver{.domain = 1, .epoch = 1, .peer_epoch = 2};
    receiver.begin_attempt();
    auto payload = [](const DomainProtocol& protocol, uint32_t round, uint64_t from = 123, uint64_t to = 456) {
        std::array<uint32_t, 256> words{};
        for (uint32_t i = 0; i < words.size(); ++i) {
            words[i] = pattern(protocol, 0, from, to, round, i);
        }
        return words;
    };
    const auto first = payload(sender, 0);
    EXPECT_EQ(first, payload(receiver, 0));
    EXPECT_NE(first, payload(receiver, 4096));
    EXPECT_NE(first, payload(receiver, 0, 123 + (1ULL << 32)));
    EXPECT_NE(first, payload(receiver, 0, 123, 456 + (1ULL << 32)));
    ++receiver.epoch;
    EXPECT_NE(first, payload(receiver, 0));
    --receiver.epoch;
    ++receiver.peer_epoch;
    EXPECT_NE(first, payload(receiver, 0));
    --receiver.peer_epoch;
    receiver.begin_attempt();
    EXPECT_NE(first, payload(receiver, 0));
}

TEST(InterDomainProtocol, RetainIdleCountsUntilClose) {
    std::optional<CableFlowSnapshot> idle;
    const CableFlowSnapshot first{{{123, 4}, {7, 8}}};
    check_idle_cables(idle, first);
    EXPECT_THROW(check_idle_cables(idle, {{{123, 4}, {7, 9}}}), std::runtime_error);
    EXPECT_THROW(check_idle_cables(idle, {{{123, 5}, {7, 8}}}), std::runtime_error);
    EXPECT_THROW(check_idle_cables(idle, {}), std::runtime_error);
    EXPECT_NO_THROW(check_idle_cables(idle, first));
    idle.reset();
    EXPECT_NO_THROW(check_idle_cables(idle, {{{123, 4}, {7, 9}}}));
}

TEST(InterDomainProtocol, AdmissionRequiresEveryRank) {
    const auto& world = DistributedContext::get_current_world();
    ASSERT_GE(*world->size(), 2);
    auto protocol = split_domains(world, *world->size() / 2);
    for (int failed = 0; failed < *world->size(); ++failed) {
        protocol.begin_attempt();
        bool connected = *world->rank() != failed;
        protocol.announce(Lifecycle::Connected, Reply::Required, &connected);
        EXPECT_FALSE(connected) << "rank " << failed << " failed the connection";
        protocol.announce(Lifecycle::Cleaned);
    }

    protocol.begin_attempt();
    bool connected = true;
    protocol.announce(Lifecycle::Connected, Reply::Required, &connected);
    EXPECT_TRUE(connected);
}

TEST(InterDomainProtocol, DrainLateEventBeforeTagReuse) {
    const auto& world = DistributedContext::get_current_world();
    ASSERT_GE(*world->size(), 2);
    auto protocol = split_domains(world, 1);
    protocol.begin_attempt();
    if (protocol.domain == 1) {
        auto expired = protocol;
        expired.timeout = std::chrono::seconds::zero();
        EXPECT_FALSE(expired.await(Lifecycle::Leaving));
    }
    world->barrier();
    if (protocol.domain == 0) {
        protocol.announce(Lifecycle::Leaving, Reply::None);
    } else {
        EXPECT_TRUE(protocol.await(Lifecycle::Leaving));
    }
    world->barrier();

    for (uint32_t sequence = 2; sequence <= 32; ++sequence) {
        protocol.begin_attempt();
        EXPECT_EQ(protocol.sequence, sequence);
        if (protocol.domain == 0) {
            protocol.announce(Lifecycle::Leaving, Reply::None);
        } else {
            auto racing = protocol;
            racing.timeout = std::chrono::seconds::zero();
            if (!racing.await(Lifecycle::Leaving)) {
                EXPECT_TRUE(protocol.await(Lifecycle::Leaving));
            }
        }
        protocol.announce(Lifecycle::Disconnected);
    }
}

TEST(InterDomainProtocol, RejectShortEvents) {
    const auto& world = DistributedContext::get_current_world();
    ASSERT_GE(*world->size(), 2);
    auto protocol = split_domains(world, 1);
    protocol.begin_attempt();
    std::array<uint32_t, 2> event{1, 1};
    auto bytes = ttsl::as_writable_bytes(ttsl::make_span(event));
    for (size_t n = 0; n < bytes.size(); ++n) {
        if (protocol.domain == 0) {
            world->send(bytes.first(n), protocol.peer_leader, Tag{static_cast<int>(Lifecycle::Up)});
        } else {
            EXPECT_THROW((void)protocol.await(Lifecycle::Up), std::runtime_error) << "accepted " << n << " bytes";
        }
    }
    protocol.announce(Lifecycle::Up);
}

TEST(InterDomainProtocol, RejectMismatchedIdentities) {
    const auto& world = DistributedContext::get_current_world();
    ASSERT_GE(*world->size(), 2);
    auto protocol = split_domains(world, 1);
    protocol.begin_attempt();
    protocol.begin_attempt();
    for (auto [sequence, epoch] : {std::pair{1u, 1u}, {3u, 1u}, {2u, 2u}}) {
        auto mismatch = protocol;
        if (protocol.domain == 0) {
            mismatch.sequence = sequence;
            mismatch.epoch = epoch;
            mismatch.announce(Lifecycle::Up, Reply::None);
        } else {
            EXPECT_THROW((void)mismatch.await(Lifecycle::Up), std::runtime_error);
        }
        EXPECT_THROW(mismatch.all_gather_by_domain<int>(RecordKind::Ports, {}), std::runtime_error);
    }
    auto wrong_second_epoch = protocol;
    if (protocol.domain == 1) {
        ++wrong_second_epoch.epoch;
    }
    EXPECT_THROW(wrong_second_epoch.all_gather_by_domain<int>(RecordKind::Ports, {}), std::runtime_error);

    const auto kind = protocol.domain == 0 ? RecordKind::Ports : RecordKind::Receivers;
    EXPECT_THROW(protocol.all_gather_by_domain<int>(kind, {}), std::runtime_error);

    protocol.begin_attempt();
    protocol.announce(Lifecycle::Up);
    EXPECT_NO_THROW(protocol.all_gather_by_domain<int>(RecordKind::Ports, {}));
}

}  // namespace
}  // namespace tt::tt_fabric::inter_domain_test

// -----------------------------------------------------------------------------
// Communicator management ------------------------------------------------------
// -----------------------------------------------------------------------------

TEST(DistributedContextExtraTest, DuplicateCommunicator) {
    const auto& world = DistributedContext::get_current_world();
    auto dup = world->duplicate();

    EXPECT_EQ(*world->size(), *dup->size());
    EXPECT_EQ(*world->rank(), *dup->rank());

    // Simple send/recv inside duplicate to ensure it is functional.
    int send_val = *dup->rank();
    int recv_val = 0;
    if (*dup->rank() == 0) {
        dup->send(int_to_byte_span(&send_val), Rank{1}, Tag{9});
    } else if (*dup->rank() == 1) {
        dup->recv(int_to_byte_span(&recv_val), Rank{0}, Tag{9});
        EXPECT_EQ(recv_val, 0);
    }
}

TEST(DistributedContextExtraTest, SplitCommunicatorEvenOdd) {
    const auto& world = DistributedContext::get_current_world();
    int color = *world->rank() % 2;  // 0 = even, 1 = odd
    auto sub = world->split(Color{color}, Key{0});

    // Each sub‑comm should have roughly half the size (±1).
    int expected = (*world->size() + 1 - color) / 2;  // ceil or floor
    EXPECT_EQ(*sub->size(), expected);
}

TEST(DistributedContextExtraTest, CreateSubContextTranslateRanks) {
    const auto& world = DistributedContext::get_current_world();
    int world_size = *world->size();
    int world_rank = *world->rank();
    ASSERT_GT(world_size, 2);

    // Sub‑context containing ranks 0,1,2 (or all if smaller)
    std::array<int, 3> group = {0, 1, 2};
    if (world_rank > 2) {
        // skiping this test for ranks which are not in the group
        SUCCEED();
        return;
    }
    auto sub = world->create_sub_context({group.data(), 3});

    // Translate sub ranks back to world.
    std::array<int, 3> translated = {-1, -1, -1};
    sub->translate_ranks_to_other_ctx({group.data(), 3}, world, {translated.data(), 3});

    for (int i = 0; i < 3; ++i) {
        EXPECT_EQ(translated[i], group[i]);
    }
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "domain_traffic.hpp"
#include <hostdevcommon/fabric_common.h>

namespace tt::tt_fabric::inter_domain_test {
namespace {

using tt_metal::distributed::multihost::Color;
using tt_metal::distributed::multihost::Key;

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
    if (size < 2) {
        GTEST_SKIP() << "requires at least two MPI ranks";
    }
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
        if (protocol.domain == 0) {
            protocol.announce(Lifecycle::Down, Reply::None);
            protocol.await(Lifecycle::Resume);
        } else {
            protocol.await(Lifecycle::Down);
            protocol.announce(Lifecycle::Resume, Reply::None);
        }

        protocol.begin_attempt();
        if (protocol.domain == 0) {
            ++protocol.epoch;
            protocol.announce(Lifecycle::Up, Reply::None);
        } else {
            ++protocol.peer_epoch;
            protocol.await(Lifecycle::Up);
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

TEST(InterDomainProtocol, ExchangeNamedSteps) {
    const auto& world = DistributedContext::get_current_world();
    if (*world->size() < 2) {
        GTEST_SKIP() << "requires at least two MPI ranks";
    }
    auto protocol = split_domains(world, 1);
    const auto value = [](uint32_t domain) { return domain == 0 ? 0u : std::numeric_limits<uint32_t>::max(); };
    const std::string longest_name(64, 'x');

    protocol.begin_attempt();
    EXPECT_EQ(protocol.step("ready", value(protocol.domain)), value(1 - protocol.domain));
    EXPECT_EQ(protocol.step("ready", value(1 - protocol.domain)), value(protocol.domain));
    EXPECT_EQ(protocol.step(longest_name), 0u);

    protocol.begin_attempt();
    if (protocol.domain == 0) {
        ++protocol.epoch;
    } else {
        ++protocol.peer_epoch;
    }
    EXPECT_EQ(protocol.step("ready", value(protocol.domain)), value(1 - protocol.domain));
}

TEST(InterDomainProtocol, RejectMismatchedNamedSteps) {
    const auto& world = DistributedContext::get_current_world();
    if (*world->size() < 2) {
        GTEST_SKIP() << "requires at least two MPI ranks";
    }
    auto protocol = split_domains(world, 1);
    protocol.begin_attempt();
    EXPECT_THROW(protocol.step(protocol.domain == 0 ? "ready" : "ready-again"), std::runtime_error);

    auto earlier = protocol;
    EXPECT_EQ(protocol.step("ready"), 0u);
    auto& unequal_ordinal = protocol.domain == 0 ? earlier : protocol;
    EXPECT_THROW(unequal_ordinal.step("ready"), std::runtime_error);

    protocol.begin_attempt();
    auto unequal_sequence = protocol;
    if (protocol.domain == 0) {
        unequal_sequence.begin_attempt();
    }
    EXPECT_THROW(unequal_sequence.step("ready"), std::runtime_error);

    auto unequal_epoch = protocol;
    if (protocol.domain == 1) {
        ++unequal_epoch.peer_epoch;
    }
    EXPECT_THROW(unequal_epoch.step("ready"), std::runtime_error);

    EXPECT_EQ(protocol.step("ready"), 0u);
}

TEST(InterDomainProtocol, ReconnectOnUnchangedMeshes) {
    const auto& world = DistributedContext::get_current_world();
    if (*world->size() < 2) {
        GTEST_SKIP() << "requires at least two MPI ranks";
    }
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

TEST(InterDomainProtocol, RejectStaleConnectionId) {
    constexpr uint32_t old_id = 1;
    constexpr uint32_t connection_id = 0x10000;
    volatile uint32_t mailbox = old_id;
    const auto committed = [] { return true; };
    EXPECT_FALSE(inter_domain_connection_id_landed(&mailbox, connection_id, committed));
    mailbox = 0;
    EXPECT_FALSE(inter_domain_connection_id_landed(&mailbox, 0, committed));
}

TEST(InterDomainProtocol, AcceptEarlyConnectionIdsOnBothQueues) {
    constexpr uint32_t connection_id = std::numeric_limits<uint32_t>::max();
    volatile InterDomainRouterControl control{};
    control.peer_connection_id = connection_id;
    control.peer_flag = connection_id;

    const auto committed = [] { return true; };
    const auto outstanding = [] { return false; };
    EXPECT_TRUE(inter_domain_connection_id_landed(&control.peer_connection_id, connection_id, committed));
    EXPECT_FALSE(inter_domain_connection_id_landed(&control.peer_flag, connection_id, outstanding));
    EXPECT_TRUE(inter_domain_connection_id_landed(&control.peer_flag, connection_id, committed));
}

TEST(InterDomainProtocol, RecheckConnectionIdAfterQueueCommit) {
    constexpr uint32_t connection_id = 7;
    volatile uint32_t mailbox = connection_id;
    EXPECT_FALSE(inter_domain_connection_id_landed(&mailbox, connection_id, [&] {
        mailbox = 6;
        return true;
    }));
}

TEST(InterDomainProtocol, SourceDropStaysOpenUntilItsEndIsFinished) {
    uint32_t finished = 0;
    EXPECT_FALSE(inter_domain_source_drop_open(0, finished)) << "a launched router drops nothing";

    const uint32_t drop = next_inter_domain_request(0, InterDomainCommand::DROP_SOURCE);
    EXPECT_EQ(inter_domain_command_of(drop), InterDomainCommand::DROP_SOURCE);
    EXPECT_TRUE(inter_domain_source_drop_open(drop, finished));
    finished = drop;
    EXPECT_TRUE(inter_domain_source_drop_open(drop, finished)) << "it drops until it is told to end";

    const uint32_t again = next_inter_domain_request(drop, InterDomainCommand::DROP_SOURCE);
    EXPECT_NE(again, drop);
    EXPECT_TRUE(inter_domain_request_pending(again, finished)) << "the first answer must not count for the second call";

    const uint32_t end = next_inter_domain_request(again, InterDomainCommand::NONE);
    EXPECT_TRUE(inter_domain_source_drop_open(end, finished)) << "the router has not seen the end";
    EXPECT_FALSE(inter_domain_source_drop_open(end, end));
}

// A ring filled and freed in every order of up to 14 steps, from every starting fill, against a list of its slots.
TEST(InterDomainProtocol, EarlierSlotsAreFreedExactlyWhenNoneIsLeft) {
    constexpr uint32_t slots = 3;
    constexpr uint32_t steps = 14;
    for (uint32_t earlier = 0; earlier <= slots; ++earlier) {
        for (uint32_t order = 0; order < (1u << steps); ++order) {
            uint32_t old_taken = earlier;
            uint32_t new_taken = 0;
            uint32_t filled = 0;
            for (uint32_t step = 0; step < steps; ++step) {
                const uint32_t free_slots = slots - old_taken - new_taken;
                ASSERT_EQ(inter_domain_earlier_slots_freed(free_slots, filled, slots), old_taken == 0)
                    << earlier << " earlier, order " << order << ", step " << step;
                if (((order >> step) & 1u) != 0) {
                    if (free_slots != 0) {
                        ++new_taken;
                        ++filled;
                    }
                } else if (old_taken != 0) {
                    --old_taken;
                } else if (new_taken != 0) {
                    --new_taken;
                }
            }
        }
    }
    // a count that wraps can only delay the answer
    EXPECT_FALSE(inter_domain_earlier_slots_freed(1, std::numeric_limits<uint32_t>::max(), slots));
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
    if (*world->size() < 2) {
        GTEST_SKIP() << "requires at least two MPI ranks";
    }
    auto protocol = split_domains(world, *world->size() / 2);
    for (int failed = 0; failed < *world->size(); ++failed) {
        protocol.begin_attempt();
        bool connected = *world->rank() != failed;
        protocol.announce(Lifecycle::Connected, Reply::Required, &connected);
        EXPECT_FALSE(connected) << "rank " << failed << " failed the connection";
    }

    protocol.begin_attempt();
    bool connected = true;
    protocol.announce(Lifecycle::Connected, Reply::Required, &connected);
    EXPECT_TRUE(connected);
}

TEST(InterDomainProtocol, RejectShortEvents) {
    const auto& world = DistributedContext::get_current_world();
    if (*world->size() < 2) {
        GTEST_SKIP() << "requires at least two MPI ranks";
    }
    auto protocol = split_domains(world, 1);
    protocol.begin_attempt();
    std::array<uint32_t, 2> event{1, 1};
    auto bytes = ttsl::as_writable_bytes(ttsl::make_span(event));
    for (size_t n = 0; n < bytes.size(); ++n) {
        if (protocol.domain == 0) {
            world->send(bytes.first(n), protocol.peer_leader, Tag{static_cast<int>(Lifecycle::Up)});
        } else {
            EXPECT_THROW(protocol.await(Lifecycle::Up), std::runtime_error) << "accepted " << n << " bytes";
        }
    }
    protocol.announce(Lifecycle::Up);
}

TEST(InterDomainProtocol, RejectMismatchedIdentities) {
    const auto& world = DistributedContext::get_current_world();
    if (*world->size() < 2) {
        GTEST_SKIP() << "requires at least two MPI ranks";
    }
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
            EXPECT_THROW(mismatch.await(Lifecycle::Up), std::runtime_error);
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

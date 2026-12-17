// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <deque>
#include <optional>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

#include "domain_traffic.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_handshake_types.hpp"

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

namespace handshake = erisc::datamover::handshake;

TEST(InterDomainProtocol, DrainUntilPeerEchoesCurrentAttempt) {
    for (bool initiator : {false, true}) {
        for (bool credit_first : {false, true}) {
            SCOPED_TRACE(initiator);
            SCOPED_TRACE(credit_first);
            constexpr uint32_t old_packet = 0x1234;
            constexpr uint32_t new_packet = 0x5678;
            struct Frame {
                uint32_t attempt;
                uint32_t echo;
                uint32_t packet;
            };
            std::deque<Frame> sender{{1, 1, 0}, {0, 0, old_packet}, {1, 2, 0}};
            struct CreditFrame {
                uint32_t flag;
                uint32_t outstanding_writes;
            };
            std::deque<CreditFrame> credits{{handshake::flag_word(1, 1), 0}, {handshake::flag_word(2, 1), 1}};
            handshake::handshake_info_t info{};
            std::vector<uint32_t> echoes;
            std::vector<uint32_t> dropped;
            std::vector<uint32_t> delivered;
            CreditFrame credit{};
            bool sender_committed = true;
            const auto receive = [&](auto& packets) {
                const auto frame = sender.front();
                sender.pop_front();
                if (frame.packet != 0) {
                    packets.push_back(frame.packet);
                } else {
                    info.local_value = handshake::MAGIC_HANDSHAKE_VALUE;
                    info.padding[0] = frame.attempt;
                    info.padding[1] = frame.echo;
                }
            };
            const auto receive_flag = [&] {
                credit = credits.front();
                credits.pop_front();
            };
            const auto send = [&](uint32_t echo) {
                echoes.push_back(echo);
                return true;
            };
            bool first_poll = true;
            const auto poll = [&] {
                if (std::exchange(first_poll, false)) {
                    return true;
                }
                if (!sender_committed) {
                    sender_committed = true;
                    return true;
                }
                if (sender.empty()) {
                    return false;
                }
                if (sender.size() == 3) {
                    EXPECT_EQ(echoes.size(), initiator ? 1u : 0u);
                    receive_flag();
                }
                if (sender.front().echo == 2) {
                    EXPECT_TRUE(!echoes.empty() && echoes.back() == 1u);
                    if (credit_first) {
                        receive_flag();
                    }
                }
                receive(dropped);
                sender_committed = !sender.empty();
                return true;
            };
            const uint32_t peer =
                handshake::exchange_attempts(&info, 2, initiator, send, [&] { return sender_committed; }, poll);
            ASSERT_EQ(peer, 1u);
            EXPECT_TRUE(sender_committed);
            ASSERT_FALSE(echoes.empty());
            EXPECT_EQ(echoes.back(), 1u);
            EXPECT_EQ(dropped, std::vector{old_packet});

            const auto ready = [&] {
                return handshake::flag_landed(
                    &info, &credit.flag, 2, peer, [&] { return credit.outstanding_writes == 0; });
            };
            if (!credit_first) {
                EXPECT_FALSE(ready());
                receive_flag();
            }
            EXPECT_FALSE(ready());
            credit.outstanding_writes = 0;
            ASSERT_TRUE(ready());
            ASSERT_TRUE(credits.empty());
            sender.push_back({0, 0, new_packet});
            while (!sender.empty()) {
                receive(delivered);
            }
            EXPECT_EQ(delivered, std::vector{new_packet});
        }
    }
}

TEST(InterDomainProtocol, CancelAndRetrySenderHandshake) {
    for (bool initiator : {false, true}) {
        handshake::handshake_info_t info{};
        info.local_value = handshake::MAGIC_HANDSHAKE_VALUE;
        info.padding[0] = 1;
        info.padding[1] = 1;
        bool pending = true;
        auto poll = [&] { return std::exchange(pending, false); };
        const auto committed = [] { return true; };
        const auto send = [](uint32_t echo) { return echo == 1; };
        EXPECT_EQ(handshake::exchange_attempts(&info, 2, initiator, send, committed, poll), 0u);
        info.padding[1] = 2;
        pending = true;
        EXPECT_EQ(
            handshake::exchange_attempts(&info, 2, initiator, [](uint32_t) { return false; }, committed, poll), 0u);
        pending = true;
        EXPECT_EQ(handshake::exchange_attempts(&info, 3, initiator, send, committed, poll), 0u);
        info.padding[1] = 3;
        pending = true;
        EXPECT_EQ(handshake::exchange_attempts(&info, 3, initiator, send, committed, poll), 1u);

        uint32_t flag = handshake::flag_word(3, 1);
        info.padding[0] = 2;
        EXPECT_FALSE(handshake::flag_landed(&info, &flag, 3, 1, committed));
    }
}

TEST(InterDomainProtocol, SimultaneousRestartCanReuseBothEchoes) {
    handshake::handshake_info_t delayed{};
    delayed.local_value = handshake::MAGIC_HANDSHAKE_VALUE;
    delayed.padding[0] = 1;
    delayed.padding[1] = 1;
    uint32_t delayed_flag = handshake::flag_word(1, 1);
    for (bool initiator : {false, true}) {
        bool pending = true;
        const auto committed = [] { return true; };
        const auto peer = handshake::exchange_attempts(
            &delayed,
            1,
            initiator,
            [](uint32_t echo) { return echo == 1; },
            committed,
            [&] { return std::exchange(pending, false); });
        ASSERT_EQ(peer, 1u);
        EXPECT_TRUE(handshake::flag_landed(&delayed, &delayed_flag, 1, peer, committed));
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

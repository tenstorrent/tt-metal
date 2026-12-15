// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include <enchantum/enchantum.hpp>
#include <tt-metalium/mesh/multihost/distributed_context.hpp>
#include <tt_stl/assert.hpp>
#include <tt_stl/span.hpp>

namespace tt::tt_fabric::inter_domain_test {

using tt_metal::distributed::multihost::ContextPtr;
using tt_metal::distributed::multihost::DistributedContext;
using tt_metal::distributed::multihost::Rank;
using tt_metal::distributed::multihost::RequestPtr;
using tt_metal::distributed::multihost::Tag;

enum class Lifecycle : int {
    Up = 100,
    Connected,
    Finished,
    Drained,
    Leaving,
    Disconnected,
    Down,
    Resume,
    Cleaned,
    BothClean,
    Checked,
    Cleared,
    Connecting,
    Disconnecting,
    Done,
    Forced,
    Hung,
    Parked,
    Received,
    Reconfirmed,
    Resumed,
    Sent,
    Stale,
    TimedOut,
    Written
};
enum class Reply { Required, None };
enum class RecordKind : uint32_t { Ports, Receivers, Sent, RoutedPorts, Streams, Planned, FailedDomain, PacketCount };

// All-gathers variable-length record spans across `world`, returning one vector per world rank.
// Collective: every rank of `world` calls it in the same order with the same T (no padding bytes).
template <class T>
    requires std::has_unique_object_representations_v<T> && std::is_default_constructible_v<T>
std::vector<std::vector<T>> all_gather_by_rank(const DistributedContext& world, ttsl::Span<const T> mine) {
    const int n_ranks = *world.size();
    TT_FATAL(n_ranks > 0, "MPI gather needs a nonempty context, got {} ranks", n_ranks);
    TT_FATAL(
        mine.size_bytes() <= std::numeric_limits<int>::max(), "MPI record span too large: {} bytes", mine.size_bytes());
    int my_count = static_cast<int>(mine.size());
    std::vector<int> counts(n_ranks, 0);
    world.all_gather(
        ttsl::as_writable_bytes(ttsl::Span<int>(&my_count, 1)),
        ttsl::as_writable_bytes(ttsl::Span<int>(counts.data(), counts.size())));
    constexpr size_t max_records = std::numeric_limits<int>::max() / sizeof(T);
    size_t total = 0;
    for (int count : counts) {
        TT_FATAL(
            count >= 0 && static_cast<size_t>(count) <= max_records - total,
            "MPI record count {} after {} records exceeds range 0..{}",
            count,
            total,
            max_records);
        total += count;
    }
    const int max_count = *std::ranges::max_element(counts);
    std::vector<std::vector<T>> out(n_ranks);
    if (max_count == 0) {
        return out;
    }
    const size_t stride = static_cast<size_t>(max_count) * sizeof(T);
    std::vector<std::byte> send_buf(stride, std::byte{0});
    if (!mine.empty()) {
        std::memcpy(send_buf.data(), mine.data(), mine.size_bytes());
    }
    std::vector<std::byte> recv_buf(static_cast<size_t>(n_ranks) * stride, std::byte{0});
    world.all_gather(ttsl::Span<std::byte>(send_buf), ttsl::Span<std::byte>(recv_buf));
    for (int r = 0; r < n_ranks; ++r) {
        out[r].resize(counts[r]);
        if (counts[r] > 0) {
            std::memcpy(out[r].data(), recv_buf.data() + static_cast<size_t>(r) * stride, counts[r] * sizeof(T));
        }
    }
    return out;
}

// One instance per rank. Both domains serialize exchanges on the same contexts for the whole case.
struct DomainProtocol {
    ContextPtr world;
    ContextPtr local;
    Rank peer_leader{0};
    uint32_t domain = 0;
    std::chrono::seconds timeout{30};
    uint32_t sequence = 0;
    uint32_t epoch = 0;
    uint32_t peer_epoch = 1;

    // Consume a sequence before any messages for a connection, including a retry on unchanged meshes.
    void begin_attempt() {
        TT_FATAL(domain < 2, "Domain {} outside the pair", domain);
        TT_FATAL(sequence < std::numeric_limits<uint32_t>::max(), "Domain {} exhausted sequence {}", domain, sequence);
        ++sequence;
    }

    // Collective locally. Two-way peers post both sends before receiving. All sends complete before return.
    // Connected replaces each rank's success flag with the conjunction over both domains.
    void announce(Lifecycle event, Reply reply = Reply::Required, bool* connected = nullptr) const {
        TT_FATAL(
            (event == Lifecycle::Connected) == (connected != nullptr) && (!connected || reply == Reply::Required),
            "Domain {} {} requires a two-way result only for Connected",
            domain,
            enchantum::to_string(event));
        local->barrier();
        Event message{sequence, epoch, 0};
        if (connected) {
            uint32_t success = *connected;
            local->all_reduce<uint32_t>(
                {&success, 1}, {&message.success, 1}, tt_metal::distributed::multihost::ReduceOp::LAND);
            *connected = message.success != 0;
        }
        RequestPtr send;
        if (*local->rank() == 0) {
            send = world->isend(message.bytes(event), peer_leader, Tag{static_cast<int>(event)});
        }
        if (reply == Reply::Required) {
            TT_FATAL(
                await(event, send, connected),
                "Domain {} timed out waiting for {} at sequence {}, local epoch {}, peer epoch {}",
                domain,
                enchantum::to_string(event),
                sequence,
                epoch,
                peer_epoch);
            if (event == Lifecycle::Connected || event == Lifecycle::Disconnected || event == Lifecycle::Cleaned) {
                // An eager send can complete even if the peer cancelled its receive. Only validated ranks acknowledge.
                local->barrier();
                std::array<uint32_t, 2> ack{sequence, static_cast<uint32_t>(event)};
                std::array<uint32_t, 2> peer_ack{};
                exchange_bytes(
                    ttsl::as_writable_bytes(ttsl::make_span(ack)),
                    ttsl::as_writable_bytes(ttsl::make_span(peer_ack)),
                    Tag{201});
                TT_FATAL(
                    peer_ack == ack,
                    "Domain {} expected acknowledgement ({}, {}), received ({}, {})",
                    domain,
                    sequence,
                    ack[1],
                    peer_ack[0],
                    peer_ack[1]);
            }
        } else if (send) {
            [[maybe_unused]] auto status = send->wait();
        }
    }

    // Collective locally. False means cancellation won. A matched event with the wrong identity throws.
    // Complete the leader's concurrent announcement before reporting any identity error.
    [[nodiscard]] bool await(Lifecycle event, const RequestPtr& send = {}, bool* connected = nullptr) const {
        struct {
            Event message;
            uint32_t delivered;
        } result{};
        if (*local->rank() == 0) {
            const auto deadline = std::chrono::steady_clock::now() + timeout;
            // cancel_or_complete reports a match without a byte count. A short prefix must leave an invalid suffix.
            result.message.epoch = ~peer_epoch;
            result.message.success = std::numeric_limits<uint32_t>::max();
            auto recv = world->irecv(result.message.bytes(event), peer_leader, Tag{static_cast<int>(event)});
            result.delivered = 1;
            while (!recv->test()) {
                if (std::chrono::steady_clock::now() >= deadline) {
                    result.delivered = recv->cancel_or_complete();
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            if (send) {
                [[maybe_unused]] auto status = send->wait();
            }
            if (connected && result.delivered && result.message.success <= 1) {
                result.message.success &= static_cast<uint32_t>(*connected);
            }
        }
        local->broadcast(ttsl::as_writable_bytes(ttsl::Span(&result, 1)), Rank{0});
        if (!result.delivered) {
            return false;
        }
        TT_FATAL(
            result.message.sequence == sequence && result.message.epoch == peer_epoch,
            "Domain {} {}: expected sequence {}, peer epoch {} (local epoch {}), received sequence {}, epoch {}",
            domain,
            enchantum::to_string(event),
            sequence,
            peer_epoch,
            epoch,
            result.message.sequence,
            result.message.epoch);
        if (connected) {
            TT_FATAL(
                result.message.success <= 1,
                "Domain {} sequence {} received invalid Connected result {}",
                domain,
                sequence,
                result.message.success);
            *connected = result.message.success != 0;
        }
        return true;
    }

    // Collective on both domains. Validate the session and count before receiving records in domain rank order.
    template <class T>
        requires std::has_unique_object_representations_v<T> && std::is_default_constructible_v<T>
    std::pair<std::vector<T>, std::vector<T>> all_gather_by_domain(RecordKind kind, ttsl::Span<const T> mine) const {
        std::vector<T> records;
        for (const auto& rank_records : all_gather_by_rank<T>(*local, mine)) {
            records.insert(records.end(), rank_records.begin(), rank_records.end());
        }

        Header outgoing{sequence, {}, kind, records.size()};
        outgoing.epochs[domain] = epoch;
        outgoing.epochs[1 - domain] = peer_epoch;
        Header incoming{};
        exchange_bytes(
            ttsl::as_writable_bytes(ttsl::Span(&outgoing, 1)), ttsl::as_writable_bytes(ttsl::Span(&incoming, 1)));
        TT_FATAL(
            incoming.sequence == sequence && incoming.epochs == outgoing.epochs && incoming.kind == kind,
            "Domain {} expected sequence {}, epochs ({}, {}), kind {}, received sequence {}, epochs ({}, {}), kind {}",
            domain,
            sequence,
            outgoing.epochs[0],
            outgoing.epochs[1],
            static_cast<uint32_t>(kind),
            incoming.sequence,
            incoming.epochs[0],
            incoming.epochs[1],
            static_cast<uint32_t>(incoming.kind));
        constexpr size_t max_records = std::numeric_limits<int>::max() / sizeof(T);
        TT_FATAL(
            incoming.count <= max_records,
            "Domain {} sequence {} peer MPI record count {} exceeds {}",
            domain,
            sequence,
            incoming.count,
            max_records);
        std::vector<T> peer(incoming.count);
        exchange_bytes(ttsl::as_writable_bytes(ttsl::Span(records)), ttsl::as_writable_bytes(ttsl::Span(peer)));
        return {std::move(records), std::move(peer)};
    }

private:
    struct Event {
        uint32_t sequence;
        uint32_t epoch;
        uint32_t success;

        // The returned view borrows this message. Only Connected carries a success flag.
        ttsl::Span<std::byte> bytes(Lifecycle event) {
            auto data = ttsl::as_writable_bytes(ttsl::Span(this, 1));
            return event == Lifecycle::Connected ? data : data.first(offsetof(Event, success));
        }
    };
    struct Header {
        uint32_t sequence;
        std::array<uint32_t, 2> epochs;
        RecordKind kind;
        uint64_t count;
    };
    static_assert(sizeof(Event) == 12 && sizeof(Header) == 24);

    // Collective within each domain. Leaders swap the two spans in matching order, including empty records.
    void exchange_bytes(ttsl::Span<std::byte> outgoing, ttsl::Span<std::byte> incoming, Tag tag = Tag{200}) const {
        if (*local->rank() == 0) {
            auto send = world->isend(outgoing, peer_leader, tag);
            const auto received = world->irecv(incoming, peer_leader, tag)->wait();
            [[maybe_unused]] auto status = send->wait();
            TT_FATAL(
                received.count == static_cast<int>(incoming.size()),
                "Domain {} sequence {} expected {} bytes, received {}",
                domain,
                sequence,
                incoming.size(),
                received.count);
        }
        local->broadcast(incoming, Rank{0});
    }
};

}  // namespace tt::tt_fabric::inter_domain_test

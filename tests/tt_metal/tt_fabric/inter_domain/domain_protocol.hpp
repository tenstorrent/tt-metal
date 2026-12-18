// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <optional>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include <enchantum/enchantum.hpp>
#include <fmt/format.h>
#include <tt-metalium/mesh/multihost/distributed_context.hpp>
#include <tt_stl/assert.hpp>
#include <tt_stl/span.hpp>

namespace tt::tt_fabric::inter_domain_test {

using tt_metal::distributed::multihost::ContextPtr;
using tt_metal::distributed::multihost::DistributedContext;
using tt_metal::distributed::multihost::Rank;
using tt_metal::distributed::multihost::RequestPtr;
using tt_metal::distributed::multihost::SubcontextId;
using tt_metal::distributed::multihost::Tag;

enum class Lifecycle : int { Up = 100, Connected, Finished, Drained, Leaving, Disconnected, Down, Resume };
enum class Reply { Required, None };
enum class RecordKind : uint32_t { Ports, Receivers, Sent, RoutedPorts, Streams, Planned };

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
    uint32_t step_ordinal = 0;

    // Use the current rank's tt-run sub-context as its domain and share ownership of both contexts.
    // Requires exactly two sub-contexts in world and throws on an inconsistent rank mapping. No MPI communication.
    static DomainProtocol from_world(const ContextPtr& world) {
        TT_FATAL(world, "Domain protocol needs an MPI world context");
        TT_FATAL(world->subcontext_count() == 2, "Expected two MPI sub-contexts, got {}", world->subcontext_count());
        const auto sub_id = world->subcontext_id();
        TT_FATAL(sub_id.has_value(), "MPI world rank {} has no sub-context ID", *world->rank());
        const int domain = **sub_id;
        TT_FATAL(domain == 0 || domain == 1, "MPI sub-context {} outside the domain pair", domain);
        auto local = DistributedContext::get_current_world();
        TT_FATAL(
            world->local_to_world_rank(*sub_id, local->rank()) == world->rank(),
            "MPI sub-context {} rank {} does not map to world rank {}",
            domain,
            *local->rank(),
            *world->rank());
        const auto peer_leader = world->local_to_world_rank(SubcontextId{1 - domain}, Rank{0});
        return {
            .world = world,
            .local = std::move(local),
            .peer_leader = peer_leader,
            .domain = static_cast<uint32_t>(domain)};
    }

    // Consume a sequence and reset the step ordinal before any messages for a connection, including a retry.
    // Returns the new sequence.
    uint32_t begin_attempt() {
        TT_FATAL(domain < 2, "Domain {} outside the pair", domain);
        TT_FATAL(sequence < std::numeric_limits<uint32_t>::max(), "Domain {} exhausted sequence {}", domain, sequence);
        ++sequence;
        step_ordinal = 0;
        return sequence;
    }

    // Collective on both domains. Call after begin_attempt, with the same name (1 to 64 non-NUL bytes) on all ranks
    // and the same value within each domain. Returns the peer value. Mismatches throw. A deadline aborts the job.
    uint32_t step(std::string_view name, uint32_t value = 0) {
        Step outgoing{.session = identity(), .ordinal = step_ordinal, .value = value, .name = {}};
        TT_FATAL(
            !name.empty() && name.size() <= outgoing.name.size() && name.find('\0') == std::string_view::npos,
            "Domain {} step name must contain 1 to {} non-NUL bytes, got {} bytes",
            domain,
            outgoing.name.size(),
            name.size());
        TT_FATAL(sequence != 0, "Domain {} must begin an attempt before step {}", domain, name);
        TT_FATAL(
            step_ordinal < std::numeric_limits<uint32_t>::max(),
            "Domain {} sequence {} exhausted step ordinals at {}",
            domain,
            sequence,
            name);
        ++step_ordinal;
        std::ranges::copy(name, outgoing.name.begin());
        Step incoming{};
        const auto operation = fmt::format("step {} ({})", outgoing.ordinal, name);
        exchange_bytes(
            ttsl::as_writable_bytes(ttsl::Span(&outgoing, 1)),
            ttsl::as_writable_bytes(ttsl::Span(&incoming, 1)),
            operation,
            Tag{202});
        check_identity(outgoing.session, incoming.session, operation);
        const std::string_view received_name{incoming.name.data(), incoming.name.size()};
        const auto peer_name = received_name.substr(0, received_name.find('\0'));
        TT_FATAL(
            incoming.ordinal == outgoing.ordinal && incoming.name == outgoing.name,
            "Domain {} sequence {} expected {}, received step {} ({})",
            domain,
            sequence,
            operation,
            incoming.ordinal,
            peer_name);
        return incoming.value;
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
            await(event, send, connected);
            if (event == Lifecycle::Connected || event == Lifecycle::Disconnected) {
                // Eager send completion does not prove the peer validated the event.
                local->barrier();
                std::array<uint32_t, 2> ack{sequence, static_cast<uint32_t>(event)};
                std::array<uint32_t, 2> peer_ack{};
                exchange_bytes(
                    ttsl::as_writable_bytes(ttsl::make_span(ack)),
                    ttsl::as_writable_bytes(ttsl::make_span(peer_ack)),
                    "lifecycle acknowledgement",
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
            complete_exchange(send, Tag{static_cast<int>(event)}, enchantum::to_string(event));
        }
    }

    // Collective locally. Complete the matching send before reporting malformed events.
    // A timeout terminates the job while MPI still owns the message buffers.
    void await(Lifecycle event, const RequestPtr& send = {}, bool* connected = nullptr) const {
        struct {
            Event message;
            int count;
        } result{};
        auto bytes = result.message.bytes(event);
        if (*local->rank() == 0) {
            result.count = complete_exchange(send, Tag{static_cast<int>(event)}, enchantum::to_string(event), bytes);
            if (connected && result.message.success <= 1) {
                result.message.success &= static_cast<uint32_t>(*connected);
            }
        }
        local->broadcast(ttsl::as_writable_bytes(ttsl::Span(&result, 1)), Rank{0});
        TT_FATAL(
            result.count == static_cast<int>(bytes.size()),
            "Domain {} sequence {} expected {} bytes for {}, received {}",
            domain,
            sequence,
            bytes.size(),
            enchantum::to_string(event),
            result.count);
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
    }

    // Collective on both domains. Validate the session and count before receiving records in domain rank order.
    template <class T>
        requires std::has_unique_object_representations_v<T> && std::is_default_constructible_v<T>
    std::pair<std::vector<T>, std::vector<T>> all_gather_by_domain(RecordKind kind, ttsl::Span<const T> mine) const {
        const auto session = identity();
        std::vector<T> records;
        for (const auto& rank_records : all_gather_by_rank<T>(*local, mine)) {
            records.insert(records.end(), rank_records.begin(), rank_records.end());
        }

        Header outgoing{session, kind, records.size()};
        Header incoming{};
        const auto operation = enchantum::to_string(kind);
        exchange_bytes(
            ttsl::as_writable_bytes(ttsl::Span(&outgoing, 1)),
            ttsl::as_writable_bytes(ttsl::Span(&incoming, 1)),
            operation,
            Tag{200});
        check_identity(session, incoming.session, operation);
        TT_FATAL(
            incoming.kind == kind,
            "Domain {} sequence {} expected record kind {}, received {}",
            domain,
            sequence,
            static_cast<uint32_t>(kind),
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
        exchange_bytes(
            ttsl::as_writable_bytes(ttsl::Span(records)),
            ttsl::as_writable_bytes(ttsl::Span(peer)),
            operation,
            Tag{200});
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
    struct SessionIdentity {
        uint32_t sequence;
        std::array<uint32_t, 2> epochs;

        bool operator==(const SessionIdentity&) const = default;
    };
    struct Header {
        SessionIdentity session;
        RecordKind kind;
        uint64_t count;
    };
    struct Step {
        SessionIdentity session;
        uint32_t ordinal;
        uint32_t value;
        std::array<char, 64> name;
    };
    static_assert(sizeof(Event) == 12 && sizeof(Header) == 24 && sizeof(Step) == 84);

    // The attempt sequence and epochs in domain order. Throws if this domain is outside the pair.
    SessionIdentity identity() const {
        TT_FATAL(domain < 2, "Domain {} outside the pair", domain);
        SessionIdentity session{sequence, {}};
        session.epochs[domain] = epoch;
        session.epochs[1 - domain] = peer_epoch;
        return session;
    }

    // Throws if the received sequence or either epoch differs from the expected identity.
    void check_identity(SessionIdentity expected, SessionIdentity received, std::string_view operation) const {
        TT_FATAL(
            expected == received,
            "Domain {} {} expected sequence {}, epochs ({}, {}), received sequence {}, epochs ({}, {})",
            domain,
            operation,
            expected.sequence,
            expected.epochs[0],
            expected.epochs[1],
            received.sequence,
            received.epochs[0],
            received.epochs[1]);
    }

    // Ends the MPI job without unwinding buffers that may still belong to an outstanding request.
    [[noreturn]] void abort_exchange(Tag tag, std::string_view operation, std::string_view error) const {
        fmt::print(
            stderr,
            "Domain {} {} with leader {} (tag {}, sequence {}, local epoch {}, peer epoch {}): {}\n",
            domain,
            operation,
            *peer_leader,
            *tag,
            sequence,
            epoch,
            peer_epoch,
            error);
        std::fflush(stderr);
        world->abort(EXIT_FAILURE);
        std::abort();
    }

    // Leader only. Optionally post a receive, then poll both requests within timeout. Returns bytes received, or zero
    // for a send-only event. A timeout or transport error aborts before MPI can outlive the caller's buffers.
    int complete_exchange(
        const RequestPtr& send,
        Tag tag,
        std::string_view operation,
        std::optional<ttsl::Span<std::byte>> incoming = std::nullopt) const {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        try {
            auto recv = incoming ? world->irecv(*incoming, peer_leader, tag) : RequestPtr{};
            bool sent = !send;
            bool received = !recv;
            int count = 0;
            for (;;) {
                if (!received) {
                    if (const auto status = recv->test()) {
                        count = status->count;
                        received = true;
                    }
                }
                if (!sent) {
                    sent = send->test().has_value();
                }
                if (sent && received) {
                    return count;
                }
                if (std::chrono::steady_clock::now() >= deadline) {
                    abort_exchange(tag, operation, received ? "send timed out" : "receive timed out");
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        } catch (const std::exception& error) {
            abort_exchange(tag, operation, error.what());
        }
    }

    // Collective within each domain. Leaders swap spans, including empty records, within timeout. Every local rank
    // receives the peer bytes after validating the size. A size mismatch throws.
    void exchange_bytes(
        ttsl::Span<std::byte> outgoing, ttsl::Span<std::byte> incoming, std::string_view operation, Tag tag) const {
        int count = 0;
        if (*local->rank() == 0) {
            auto send = world->isend(outgoing, peer_leader, tag);
            count = complete_exchange(send, tag, operation, incoming);
        }
        local->broadcast(ttsl::as_writable_bytes(ttsl::Span(&count, 1)), Rank{0});
        TT_FATAL(
            count == static_cast<int>(incoming.size()),
            "Domain {} sequence {} {} expected {} bytes, received {}",
            domain,
            sequence,
            operation,
            incoming.size(),
            count);
        local->broadcast(incoming, Rank{0});
    }
};

}  // namespace tt::tt_fabric::inter_domain_test

// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#include "timed_barrier.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <string>
#include <thread>
#include <vector>

#include <fmt/format.h>
#include <tt_stl/assert.hpp>
#include <tt_stl/span.hpp>

#include "api/tt-metalium/mesh/multihost/distributed_exception.hpp"

namespace tt::tt_metal::distributed::multihost {

namespace {

using Clock = std::chrono::steady_clock;

constexpr std::byte ARRIVED{0xB1};
constexpr std::byte PROCEED{0xB2};
constexpr std::byte TIMED_OUT{0xB3};

// Two tags per barrier, below every MPI's tag upper bound (at least 32767).
constexpr unsigned TAG_SPACE = 16384;
int arrival_tag(unsigned sequence) { return static_cast<int>(2 * (sequence % TAG_SPACE)); }
int verdict_tag(unsigned sequence) { return arrival_tag(sequence) + 1; }

// Rank 0 has every verdict to deliver before it can report. A verdict is a short message that the transport
// takes locally; this bounds a transport that cannot take it (a peer gone with its wrapper).
constexpr auto VERDICT_SEND_GRACE = std::chrono::seconds{2};

// The pause between polls: a short spin for a barrier that completes at once, then a sleep that grows to a
// millisecond, so a long wait costs no core (the curve of the MPI wait).
class Backoff {
public:
    void pause() {
        using namespace std::chrono_literals;
        if (Clock::now() - start_ < 200us) {
            std::this_thread::yield();
        } else {
            std::this_thread::sleep_for(delay_);
            delay_ = std::min(delay_ * 2, std::chrono::microseconds{1000});
        }
    }

private:
    Clock::time_point start_ = Clock::now();
    std::chrono::microseconds delay_{20};
};

std::string rank_list(const std::vector<Rank>& ranks) {
    std::string out = ranks.size() == 1 ? "rank " : "ranks ";
    for (std::size_t i = 0; i < ranks.size(); ++i) {
        out += (i > 0 ? ", " : "") + std::to_string(*ranks[i]);
    }
    return out;
}

// Cancels every request still active when the barrier leaves early (a deadline or an interruption), so no
// buffer of this call stays with the transport.
class CancelPending {
public:
    explicit CancelPending(std::vector<RequestPtr>& requests) : requests_(requests) {}
    CancelPending(const CancelPending&) = delete;
    CancelPending& operator=(const CancelPending&) = delete;
    ~CancelPending() {
        for (auto& request : requests_) {
            if (request && request->active()) {
                try {
                    request->cancel();
                } catch (...) {  // NOLINT(bugprone-empty-catch): already leaving on an error or a deadline
                }
            }
        }
    }

private:
    std::vector<RequestPtr>& requests_;
};

// Polls until every request completes or `deadline` passes. A backend interruption (a stop, a peer exit)
// propagates out of test().
bool complete_all(std::vector<RequestPtr>& requests, Clock::time_point deadline) {
    Backoff backoff;
    for (;;) {
        bool all_done = true;
        for (auto& request : requests) {
            if (request && request->active() && !request->test().has_value()) {
                all_done = false;
            }
        }
        if (all_done) {
            return true;
        }
        if (Clock::now() >= deadline) {
            return false;
        }
        backoff.pause();
    }
}

[[noreturn]] void throw_timeout(
    Rank rank, std::vector<Rank> missing, std::chrono::duration<double> timeout, const std::string& detail) {
    std::string message = fmt::format(
        "barrier did not complete within {} s: {} never arrived{}", timeout.count(), rank_list(missing), detail);
    throw BarrierTimeoutError(rank, std::move(missing), std::move(message));
}

void gather_and_decide(
    const DistributedContext& channel, int size, std::chrono::duration<double> timeout, unsigned sequence) {
    const auto deadline = Clock::now() + std::chrono::duration_cast<Clock::duration>(timeout);

    // One arrival per rank, posted before anyone can have sent it late.
    std::vector<std::byte> arrivals(static_cast<std::size_t>(size), std::byte{0});
    std::vector<RequestPtr> receives(static_cast<std::size_t>(size));
    CancelPending receive_guard{receives};
    for (int peer = 1; peer < size; ++peer) {
        receives[peer] =
            channel.irecv(ttsl::Span<std::byte>{&arrivals[peer], 1}, Rank{peer}, Tag{arrival_tag(sequence)});
    }
    const bool all_arrived = complete_all(receives, deadline);

    std::vector<Rank> missing;
    for (int peer = 1; peer < size; ++peer) {
        if (receives[peer]->active()) {
            missing.push_back(Rank{peer});
        } else {
            TT_FATAL(
                arrivals[peer] == ARRIVED,
                "timed barrier: rank 0 received byte 0x{:02x} instead of an arrival from rank {}",
                std::to_integer<unsigned>(arrivals[peer]),
                peer);
        }
    }

    // The verdict: proceed, or one flag per rank still missing. Only the ranks that arrived are waiting for it.
    std::vector<std::byte> verdict(1 + static_cast<std::size_t>(size), std::byte{0});
    verdict[0] = all_arrived ? PROCEED : TIMED_OUT;
    for (const auto rank : missing) {
        verdict[1 + static_cast<std::size_t>(*rank)] = std::byte{1};
    }
    std::vector<RequestPtr> sends;
    CancelPending send_guard{sends};
    for (int peer = 1; peer < size; ++peer) {
        if (!receives[peer]->active()) {
            sends.push_back(channel.isend(verdict, Rank{peer}, Tag{verdict_tag(sequence)}));
        }
    }
    (void)complete_all(sends, Clock::now() + VERDICT_SEND_GRACE);

    if (!all_arrived) {
        throw_timeout(Rank{0}, std::move(missing), timeout, "");
    }
}

void arrive_and_await_verdict(
    const DistributedContext& channel, int rank, int size, std::chrono::duration<double> timeout, unsigned sequence) {
    // Rank 0 reports at most a timeout after it arrives, and it may arrive up to a timeout after this rank.
    const auto verdict_wait = 2 * timeout;
    const auto deadline = Clock::now() + std::chrono::duration_cast<Clock::duration>(verdict_wait);

    std::vector<std::byte> verdict(1 + static_cast<std::size_t>(size), std::byte{0});
    std::byte arrived = ARRIVED;
    std::vector<RequestPtr> requests(2);
    CancelPending guard{requests};
    // The verdict's receive is posted first, so it is ready before rank 0 can answer the arrival.
    requests[0] = channel.irecv(verdict, Rank{0}, Tag{verdict_tag(sequence)});
    requests[1] = channel.isend(ttsl::Span<std::byte>{&arrived, 1}, Rank{0}, Tag{arrival_tag(sequence)});

    if (!complete_all(requests, deadline)) {
        throw_timeout(
            Rank{rank}, {Rank{0}}, timeout, fmt::format(" (no verdict from rank 0 within {} s)", verdict_wait.count()));
    }
    if (verdict[0] == PROCEED) {
        return;
    }
    TT_FATAL(
        verdict[0] == TIMED_OUT,
        "timed barrier: rank {} received byte 0x{:02x} instead of a verdict from rank 0",
        rank,
        std::to_integer<unsigned>(verdict[0]));
    std::vector<Rank> missing;
    for (int peer = 1; peer < size; ++peer) {
        if (verdict[1 + static_cast<std::size_t>(peer)] != std::byte{0}) {
            missing.push_back(Rank{peer});
        }
    }
    throw_timeout(Rank{rank}, std::move(missing), timeout, "");
}

}  // namespace

void timed_barrier(const DistributedContext& channel, std::chrono::duration<double> timeout, unsigned sequence) {
    const int size = *channel.size();
    if (size <= 1) {
        return;
    }
    const int rank = *channel.rank();
    if (rank == 0) {
        gather_and_decide(channel, size, timeout, sequence);
    } else {
        arrive_and_await_verdict(channel, rank, size, timeout, sequence);
    }
}

}  // namespace tt::tt_metal::distributed::multihost

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/fabric_host_sync.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <fmt/format.h>
#include <tt-logger/tt-logger.hpp>
#include <tt_stl/assert.hpp>
#include <tt_stl/span.hpp>

namespace tt::tt_fabric {

namespace {

using tt::tt_metal::distributed::multihost::DistributedContext;
using tt::tt_metal::distributed::multihost::Rank;
using tt::tt_metal::distributed::multihost::RequestPtr;
using tt::tt_metal::distributed::multihost::Tag;

using SteadyClock = std::chrono::steady_clock;

// Fabric host-sync MPI tags
constexpr int kGatherTag = 31000;
constexpr int kReleaseTag = 31001;

// Send payloads
std::byte kReadyByte{0xA1};
std::byte kProceedByte{0xA2};

std::chrono::milliseconds elapsed_ms_since(SteadyClock::time_point start) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(SteadyClock::now() - start);
}

std::string format_rank_list(std::span<const int> ranks) {
    std::string out;
    for (std::size_t i = 0; i < ranks.size(); ++i) {
        if (i > 0) {
            out += ", ";
        }
        out += fmt::format("rank {}", ranks[i]);
    }
    return out;
}

void cancel_best_effort(const RequestPtr& req) noexcept {
    // No need to do anything for inactive requests
    if (!req || !req->active()) {
        return;
    }
    try {
        req->cancel();
    } catch (const std::exception& e) {
        log_warning(tt::LogFabric, "Fabric host sync: failed to cancel pending MPI request: {}", e.what());
    } catch (...) {
        log_warning(tt::LogFabric, "Fabric host sync: failed to cancel pending MPI request (unknown exception)");
    }
}

// Cancels any still-active requests on scope exit. Declare after the buffers those requests reference
// so irecv buffers are guaranteed detached (via MPI_Cancel + MPI_Wait) before destruction.
struct CancelOnExit {
    explicit CancelOnExit(std::span<const RequestPtr> reqs) : reqs(reqs) {}
    CancelOnExit(const CancelOnExit&) = delete;
    CancelOnExit& operator=(const CancelOnExit&) = delete;
    ~CancelOnExit() {
        for (const auto& req : reqs) {
            cancel_best_effort(req);
        }
    }
    std::span<const RequestPtr> reqs;
};

std::string format_hard_timeout(std::chrono::milliseconds hard_timeout) {
    if (hard_timeout > std::chrono::milliseconds{0}) {
        return fmt::format("{} ms", hard_timeout.count());
    }
    return "none";
}

std::optional<SteadyClock::time_point> compute_deadline(
    SteadyClock::time_point start, const FabricHostSyncConfig& config) {
    if (config.hard_timeout > std::chrono::milliseconds{0}) {
        return start + config.hard_timeout;
    }
    return std::nullopt;
}

std::optional<SteadyClock::time_point> compute_warn_time(
    SteadyClock::time_point start, const FabricHostSyncConfig& config) {
    if (config.warn_timeout <= std::chrono::milliseconds{0}) {
        return std::nullopt;
    }
    if (config.hard_timeout > std::chrono::milliseconds{0} && config.warn_timeout >= config.hard_timeout) {
        return std::nullopt;
    }
    return start + config.warn_timeout;
}

// Polls all requests until every one completes or `deadline` (if set) is reached. Returns true if all completed.
// Invokes `on_warn()` once if `warn_at` is set and reached before `deadline`.
template <typename OnWarn>
bool poll_all_requests(
    std::span<const RequestPtr> reqs,
    std::optional<SteadyClock::time_point> deadline,
    std::optional<SteadyClock::time_point> warn_at,
    std::chrono::milliseconds poll_interval,
    OnWarn&& on_warn) {
    bool warned = false;

    while (true) {
        // Check if all requests are done, and return true if so
        bool all_done = true;
        for (const auto& req : reqs) {
            if (req && req->active() && !req->test().has_value()) {
                all_done = false;
            }
        }
        if (all_done) {
            return true;
        }

        // Exit if the deadline has been reached
        const auto now = SteadyClock::now();
        if (deadline.has_value() && now >= *deadline) {
            return false;
        }

        // Invoke the warning callback if the warning time has been reached and we have not yet warned
        if (warn_at.has_value() && !warned && now >= *warn_at) {
            on_warn();
            warned = true;
        }

        // Sleep for the poll interval, or the remaining time until deadline if shorter
        const auto next_wake =
            deadline.has_value() ? std::min(now + poll_interval, *deadline) : (now + poll_interval);
        std::this_thread::sleep_until(next_wake);
    }
}

void sync_as_root(
    const DistributedContext& ctx, int world_size, std::string_view phase_name, const FabricHostSyncConfig& config) {
    const auto start = SteadyClock::now();
    const auto deadline = compute_deadline(start, config);
    const auto warn_at = compute_warn_time(start, config);
    const int peer_count = world_size - 1;

    // Create recv requests for all peers to notify the root that they have arrived at the barrier
    std::vector<std::byte> recv_bufs(static_cast<std::size_t>(peer_count), std::byte{0});
    std::vector<RequestPtr> recv_reqs(static_cast<std::size_t>(peer_count));
    CancelOnExit recv_guard{recv_reqs};
    for (int i = 0; i < peer_count; ++i) {
        recv_reqs[i] = ctx.irecv(ttsl::Span<std::byte>{&recv_bufs[i], 1}, Rank{i + 1}, Tag{kGatherTag});
    }

    // Poll all recv requests until all peers have arrived at the barrier or the deadline is reached
    const bool all_arrived = poll_all_requests(recv_reqs, deadline, warn_at, config.poll_interval, [&] {
        std::vector<int> missing;
        for (int i = 0; i < peer_count; ++i) {
            if (recv_reqs[i]->active()) {
                missing.push_back(i + 1);
            }
        }
        log_warning(
            tt::LogFabric,
            "Fabric host sync ({}): still waiting after {} ms for {}/{} peer(s): {} (hard timeout: {})",
            phase_name,
            elapsed_ms_since(start).count(),
            missing.size(),
            peer_count,
            format_rank_list(missing),
            format_hard_timeout(config.hard_timeout));
    });

    // If not all peers have arrived at the barrier, throw and report the missing ranks
    if (!all_arrived) {
        std::vector<int> missing_ranks;
        for (int i = 0; i < peer_count; ++i) {
            if (recv_reqs[i]->active()) {
                missing_ranks.push_back(i + 1);
            }
        }

        TT_THROW(
            "Fabric host sync ({}): timed out after {} ms waiting for {}/{} peer(s): {}",
            phase_name,
            elapsed_ms_since(start).count(),
            missing_ranks.size(),
            peer_count,
            format_rank_list(missing_ranks));
    }

    // Verify that all peers have sent the arrival byte
    for (int i = 0; i < peer_count; ++i) {
        TT_FATAL(
            recv_bufs[i] == kReadyByte,
            "Fabric host sync ({}): rank 0 received unexpected arrival byte 0x{:02x} from rank {} "
            "(possible MPI tag collision on tag {})",
            phase_name,
            std::to_integer<std::uint8_t>(recv_bufs[i]),
            i + 1,
            kGatherTag);
    }

    // Create send requests for all peers to send the proceed byte
    std::vector<RequestPtr> send_reqs(static_cast<std::size_t>(peer_count));
    CancelOnExit send_guard{send_reqs};
    for (int i = 0; i < peer_count; ++i) {
        send_reqs[i] = ctx.isend(ttsl::Span<std::byte>{&kProceedByte, 1}, Rank{i + 1}, Tag{kReleaseTag});
    }

    // Poll all send requests until all peers have sent the proceed byte or the deadline is reached. Throw on timeout.
    if (!poll_all_requests(send_reqs, deadline, std::nullopt, config.poll_interval, [] {})) {
        std::vector<int> stuck_ranks;
        for (int i = 0; i < peer_count; ++i) {
            if (send_reqs[i]->active()) {
                stuck_ranks.push_back(i + 1);
            }
        }
        TT_THROW(
            "Fabric host sync ({}): rank 0 timed out after {} ms sending release to {}/{} peer(s): {}",
            phase_name,
            elapsed_ms_since(start).count(),
            stuck_ranks.size(),
            peer_count,
            format_rank_list(stuck_ranks));
    }
}

void sync_as_peer(
    const DistributedContext& ctx, int my_rank, std::string_view phase_name, const FabricHostSyncConfig& config) {
    const auto start = SteadyClock::now();
    const auto deadline = compute_deadline(start, config);
    const auto warn_at = compute_warn_time(start, config);

    // Create recv and send requests. Post the receive before the send so the release buffer is ready before rank 0 can
    // reply.
    std::byte recv_byte{0};
    std::array<RequestPtr, 2> reqs{};
    CancelOnExit guard{reqs};
    reqs[0] = ctx.irecv(ttsl::Span<std::byte>{&recv_byte, 1}, Rank{0}, Tag{kReleaseTag});
    reqs[1] = ctx.isend(ttsl::Span<std::byte>{&kReadyByte, 1}, Rank{0}, Tag{kGatherTag});

    // Poll all requests until all requests are done or the deadline is reached
    (void)poll_all_requests(reqs, deadline, warn_at, config.poll_interval, [&] {
        log_warning(
            tt::LogFabric,
            "Fabric host sync ({}): rank {} still waiting after {} ms for release from rank 0 "
            "(either rank 0 has not arrived or is waiting on another peer; hard timeout: {})",
            phase_name,
            my_rank,
            elapsed_ms_since(start).count(),
            format_hard_timeout(config.hard_timeout));
    });

    // If the receive request is still active, we have not heard back from rank 0 in time so we throw.
    if (reqs[0]->active()) {
        TT_THROW(
            "Fabric host sync ({}): rank {} timed out after {} ms waiting for release from rank 0 "
            "(either rank 0 has not arrived or is waiting on another peer; check rank 0 log for missing ranks)",
            phase_name,
            my_rank,
            elapsed_ms_since(start).count());
    }

    // Verify that the receive byte is the proceed byte. If so, we have successfully heard back from rank 0 and can
    // proceed past the barrier.
    TT_FATAL(
        recv_byte == kProceedByte,
        "Fabric host sync ({}): rank {} received unexpected release byte 0x{:02x} from rank 0 "
        "(possible MPI tag collision on tag {})",
        phase_name,
        my_rank,
        std::to_integer<std::uint8_t>(recv_byte),
        kReleaseTag);
}

}  // namespace

void sync_fabric_hosts(
    const DistributedContext& ctx, std::string_view phase_name, const FabricHostSyncConfig& config) {
    TT_FATAL(
        config.warn_timeout >= std::chrono::milliseconds{0},
        "Fabric host sync ({}): warn_timeout ({} ms) must be non-negative",
        phase_name,
        config.warn_timeout.count());
    TT_FATAL(
        config.hard_timeout >= std::chrono::milliseconds{0},
        "Fabric host sync ({}): hard_timeout ({} ms) must be non-negative",
        phase_name,
        config.hard_timeout.count());
    TT_FATAL(
        config.poll_interval > std::chrono::milliseconds{0},
        "Fabric host sync ({}): poll_interval ({} ms) must be positive",
        phase_name,
        config.poll_interval.count());

    // Barriers only make sense for more than one rank
    const int world_size = *ctx.size();
    if (world_size <= 1) {
        return;
    }
    const int my_rank = *ctx.rank();
    log_debug(tt::LogFabric, "Fabric host sync ({}): rank {}/{} entering barrier", phase_name, my_rank, world_size);

    // Enter the barrier as root or peer
    if (my_rank == 0) {
        sync_as_root(ctx, world_size, phase_name, config);
    } else {
        sync_as_peer(ctx, my_rank, phase_name, config);
    }

    log_debug(tt::LogFabric, "Fabric host sync ({}): rank {}/{} passed barrier", phase_name, my_rank, world_size);
}

}  // namespace tt::tt_fabric

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <chrono>
#include <string_view>

#include "tt-metalium/mesh/multihost/distributed_context.hpp"

namespace tt::tt_fabric {

// Default durations for FabricHostSyncConfig.
inline constexpr std::chrono::milliseconds DEFAULT_FABRIC_HOST_SYNC_WARN_TIMEOUT{std::chrono::seconds{120}};
inline constexpr std::chrono::milliseconds DEFAULT_FABRIC_HOST_SYNC_HARD_TIMEOUT{std::chrono::seconds{300}};
inline constexpr std::chrono::milliseconds DEFAULT_FABRIC_HOST_SYNC_POLL_INTERVAL{10};

struct FabricHostSyncConfig {
    // 0 disables the corresponding timeout (hard_timeout == 0 waits indefinitely).
    std::chrono::milliseconds warn_timeout{DEFAULT_FABRIC_HOST_SYNC_WARN_TIMEOUT};
    std::chrono::milliseconds hard_timeout{DEFAULT_FABRIC_HOST_SYNC_HARD_TIMEOUT};
    std::chrono::milliseconds poll_interval{DEFAULT_FABRIC_HOST_SYNC_POLL_INTERVAL};
};

// Synchronizes all ranks in `ctx`, creating a barrier that all ranks must pass through before proceeding.
// We use this over a simple barrier (MPI_Barrier) because it allows us to log the faulty ranks that do not
// pass through the barrier by the configured timeout.
//
// Uses a two-phase star barrier routed through rank 0 over non-blocking point-to-point
// messages (isend/irecv) polled at `config.poll_interval`:
//
//     Phase 1 (gather)                  Phase 2 (release)
//     rank 1 --Ready-->\                /--> Proceed --> rank 1
//     rank 2 --Ready---+--> rank 0 ----+---> Proceed --> rank 2
//     rank N --Ready-->/  (waits for    \--> Proceed --> rank N
//                          all peers)
//
// - If `config.warn_timeout > 0` and elapses while waiting (before `hard_timeout`, if set),
//   logs a warning (rank 0 lists the missing peers; non-root ranks report waiting on rank 0).
// - If `config.hard_timeout > 0` and elapses, cancels pending requests and throws (rank 0 names
//   the missing peers). A `hard_timeout` of 0 disables the hard timeout (waits indefinitely).
// - No-op when `ctx.size() <= 1`.
void sync_fabric_hosts(
    const tt::tt_metal::distributed::multihost::DistributedContext& ctx,
    std::string_view phase_name,
    const FabricHostSyncConfig& config = {});
}  // namespace tt::tt_fabric

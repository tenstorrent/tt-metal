// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/mesh/multihost/distributed_exception.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tt::tt_metal::distributed::multihost {

/// Thrown by a context wait when another rank exited and the job goes on (tt-run-rank --on-peer-exit notify).
class PeerExitError : public DistributedException {
public:
    PeerExitError(Rank rank, int peer_rank, int peer_code, std::string msg) :
        rank_(rank), peer_rank_(peer_rank), peer_code_(peer_code), message_(std::move(msg)) {}
    Rank rank() const noexcept override { return rank_; }
    int error_code() const noexcept override { return peer_code_; }
    const std::string& message() const noexcept override { return message_; }
    const std::string& error_string() const noexcept override { return message_; }
    int peer_rank() const noexcept { return peer_rank_; }

private:
    Rank rank_;
    int peer_rank_;
    int peer_code_;
    std::string message_;
};

namespace rank_control {
enum class CheckpointState : int {
    REACHED = 0,
    ENTERED = 1,
    COMPLETED = 2,
};

/// A runtime milestone the launcher recognizes.
enum class RuntimeCheckpoint { MPI_INITIALIZATION };

/// A stable milestone identifier assigned by the workload.
enum class ApplicationCheckpointId : std::uint32_t {};

/// Returns true when the report was written to the local wrapper pipe.
bool checkpoint(RuntimeCheckpoint milestone, CheckpointState state, std::string_view detail = {});
bool checkpoint(
    ApplicationCheckpointId id, CheckpointState state = CheckpointState::REACHED, std::string_view detail = {});

/// Record the first local failure and report it if wrapped. Returns false after a failure or STOP.
bool fail(int code, const std::string& reason);

struct PeerExit {
    int rank;
    int exit_code;
    int signal;
    std::string reason;
    std::string describe() const;
};

/// For standalone ranks. MPIContext installs its own callback; the first callback installed is retained.
void install_stop_handler(void (*on_stop)());

/// Snapshot of all peer exits reported to this process, in arrival order.
std::vector<PeerExit> peer_exits();

/// Independent, nonblocking reader of the same history. A new cursor starts at the first event.
class PeerExitCursor {
public:
    std::optional<PeerExit> next();

private:
    std::size_t next_index_ = 0;
};

}  // namespace rank_control

// Runtime teardown and wait polling read the same process-wide state as the workload.
namespace job_stop {
bool stop_signal_seen() noexcept;

// Whether this rank runs inside tt-run-rank (TT_RUN_RANK_FD set): the wrapper then ends the job for a rank that
// fails; without one, the launcher's own abort is the only way to end the job.
bool in_rank_wrapper();

struct RankFailure {
    int code;
    std::string reason;
};
bool is_terminating() noexcept;
std::optional<RankFailure> rank_failure();
}  // namespace job_stop

}  // namespace tt::tt_metal::distributed::multihost

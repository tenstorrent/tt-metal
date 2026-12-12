// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/mesh/multihost/distributed_exception.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace tt::tt_metal::distributed::multihost {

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

/// Ask the wrapper to stop the job and preserve the first local failure for teardown.
void request_job_stop(const std::string& reason);

struct PeerExit {
    int rank;
    int exit_code;
    int signal;
    std::string reason;
    std::string describe() const;
};

/// Install the process-wide STOP receiver. Reinstalling preserves the first callback.
void install_stop_handler(void (*on_stop)(), bool receive_peer_exits = true);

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
bool has_local_failure() noexcept;
bool is_terminating() noexcept;
/// For a terminating rank, use the first local failure or the status of the received STOP.
RankFailure teardown_outcome();
}  // namespace job_stop

namespace rank_process {
// The STOP worker lets an interruptible main-thread wait unwind and claim cleanup.
// Python can also claim cleanup when it installs its signal handler.
extern std::atomic<unsigned> interruptible_waits;
extern std::atomic<bool> owner_handles_stop;

// Runs on the rank-control worker after SIGTERM.
void on_stop();
void report_uncaught_exception(bool launched_multi_rank);
void set_world_rank(Rank rank);  // Cache MPI_COMM_WORLD rank for diagnostics during shutdown.
enum class ExitMode { ExitImmediately, FinishExitHandlers };
// FinishExitHandlers is for the process exit hook when the rank is already exiting with its interrupt status.
void teardown(ExitMode mode = ExitMode::ExitImmediately);
}  // namespace rank_process

}  // namespace tt::tt_metal::distributed::multihost

namespace tt::tt_metal::internal {

// MetalContext installs each group when its owning runtime reaches the corresponding startup stage.
enum class RankSignals { StopOnly, StopAndNotify };
struct MpiExitHandlers {
    void (*on_process_exit)(int, void*);
    std::terminate_handler on_terminate;
};
struct HandlerRegistration {
    bool device_cleanup = false;
    std::optional<RankSignals> rank_signals = std::nullopt;
    bool owner_handles_stop = false;
    std::optional<MpiExitHandlers> mpi_exit = std::nullopt;
};
void register_handlers(const HandlerRegistration& registration);

}  // namespace tt::tt_metal::internal

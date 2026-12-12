// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/mesh/multihost/distributed_exception.hpp>

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

// A rank's side of the tt-run-rank protocol, and what a process does with a stop when no wrapper is there.
//
// Reports go to the wrapper on TT_RUN_RANK_FD (a failure, a stop request, a checkpoint) and are no-ops without it.
// The wrapper's one signal is SIGTERM, written up on TT_RUN_RANK_EVENTS_FD first: an "exit <rank> <code> <signal>
// <reason>" line is a notification that a peer ended (a finalizing peer has code 0), a "stop <signal>" line, or no
// line at all (a launcher, a kill from a terminal), is a stop. A stop is claimed once, by whoever unwinds first: a
// wait that throws, the Python handler that raises, fail() or stop_job(). A process with nothing to unwind (C++
// outside any wait) is exited by the stop thread 1 s later with its teardown line, so the launcher never has to
// force it. Every function here works the same without a wrapper, where every report is a no-op and a signal is
// always a stop.
namespace tt::tt_metal::distributed::multihost {

namespace rank_control {
enum class CheckpointState : int {
    REACHED = 0,
    ENTERED = 1,
    COMPLETED = 2,
};

/// A runtime milestone the launcher recognizes.
enum class RuntimeCheckpoint { MPI_INITIALIZATION, MPI_FINALIZATION };

/// A stable milestone identifier assigned by the workload.
enum class ApplicationCheckpointId : std::uint32_t {};

/// Returns true when the report was written to the local wrapper pipe.
bool checkpoint(RuntimeCheckpoint milestone, CheckpointState state, std::string_view detail = {});
bool checkpoint(
    ApplicationCheckpointId id, CheckpointState state = CheckpointState::REACHED, std::string_view detail = {});

/// Record the first local failure and report it if wrapped; claims the stop that comes back. Returns false after a
/// failure or a stop.
bool fail(int code, const std::string& reason);

/// Ask the wrapper to stop the job (a failure of this rank with code 1 unless one is recorded); claims the stop.
void stop_job(const std::string& reason);

struct PeerExit {
    int rank;
    int exit_code;
    int signal;
    std::string reason;
    std::string describe() const;
};

/// Every peer exit the wrapper reported so far, in arrival order. A finalizing peer has exit_code 0.
std::vector<PeerExit> peer_exits();

/// A stop reached this process and nobody has claimed it yet.
bool stop_requested() noexcept;

/// Take the stop: true once, for the caller that will unwind and exit. The stop thread then stands down.
bool claim_stop() noexcept;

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
/// For a terminating rank, use the first local failure or the status of the received stop.
RankFailure teardown_outcome();
}  // namespace job_stop

namespace rank_process {
// Install the stop handler (SIGTERM, and SIGINT while its disposition is the default) and start the stop thread.
// With self_exit the thread exits a process that has not claimed a stop 1 s after it arrived. Skipped under
// TT_METAL_SIMULATOR, which owns these signals. Reinstalling preserves the first installation.
void attach(Rank rank, bool self_exit);
// Before attach: the stop thread must not exit this process, its runtime (an interpreter) unwinds on its own.
void hold_self_exit();
// Let the stop thread exit this process after all (the interpreter is gone), and reinstall the handler if the
// interpreter replaced it.
void allow_self_exit();
void report_uncaught_exception(bool launched_multi_rank);
void log_teardown_once(const job_stop::RankFailure& outcome);
[[noreturn]] void exit_rank_immediately();
}  // namespace rank_process

}  // namespace tt::tt_metal::distributed::multihost

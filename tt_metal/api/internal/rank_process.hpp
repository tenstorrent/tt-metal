// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <tt-metalium/mesh/multihost/distributed_exception.hpp>

namespace tt::tt_metal::distributed::multihost::rank_process {

// The STOP worker lets an interruptible main-thread wait unwind and claim cleanup.
// Python can also claim cleanup when it installs its signal handler.
inline std::atomic<unsigned> interruptible_waits{0};
inline std::atomic<bool> owner_handles_stop{false};

enum class Signals { StopOnly, StopAndNotify };
// Reattach the native receiver after Python sets or releases its own handlers.
void reattach_python_handlers(bool python_handles_stop);
void report_uncaught_exception(bool launched_multi_rank);
void set_world_rank(Rank rank);  // Cache MPI_COMM_WORLD rank for diagnostics during shutdown.
enum class ExitMode { ExitImmediately, FinishExitHandlers };
// FinishExitHandlers is for the process exit hook when the rank is already exiting with its interrupt status.
void teardown(ExitMode mode = ExitMode::ExitImmediately);
}  // namespace tt::tt_metal::distributed::multihost::rank_process

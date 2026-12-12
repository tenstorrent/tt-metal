// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <exception>

namespace tt::tt_metal::internal {

// Process-wide registrations live beside the device exit hooks in impl/context/metal_context.cpp.
// STOP is available during MPI startup. An initialized rank can also accept peer-exit notifications.
enum class RankSignals { StopOnly, StopAndNotify };
void register_rank_handlers(RankSignals signals, bool owner_handles_stop = false);

using ProcessExitHandler = void (*)(int status, void* argument);
// Called once when TT-Metal starts MPI and takes ownership of finalization.
void register_mpi_exit_handlers(ProcessExitHandler on_process_exit, std::terminate_handler on_terminate);

}  // namespace tt::tt_metal::internal

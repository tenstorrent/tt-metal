// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <string>

namespace tt::tt_metal::distributed::multihost::rank_process {
// Set from MPI_COMM_WORLD after initialization. The stop dispatcher can read it without calling MPI.
extern std::atomic<int> world_rank;
void install_termination_handler();
[[noreturn]] void teardown(const std::string& reason);

// Terminate and reap helpers left behind by this launched rank.
void cleanup_children();
}  // namespace tt::tt_metal::distributed::multihost::rank_process

// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>

namespace tt::tt_metal::distributed::multihost {
void initialize_rank_teardown(int job_rank);
void install_termination_handler();
void cleanup_rank_children();
[[noreturn]] void teardown_rank(const std::string& reason);
}  // namespace tt::tt_metal::distributed::multihost

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "tt_run/mpi_rank_control.hpp"

#include <optional>
#include <string>
#include <string_view>

namespace tt::tt_metal::distributed::multihost {

// What a rank's tt-run-rank reports: its stop line's E<code>, and the report the guard passes to tt-run. Stable wire
// identifiers, grouped by their hundreds digit (1 RoCE, 2 TCP, 3 system, 4 dependency, 5 program, 6 launch,
// 7 checkpoint). Python mirrors these definitions in ttrun.py (ReportCode); test_ttrun.py fails when the two differ.
enum class RankReportCode : int {
    NONE = 0,
    ROCE_NO_RDMA_PORT = 101,
    ROCE_NO_UCX = 102,
    ROCE_NO_UCX_PML = 103,
    PROGRAM_FAILED = 501,
    PROGRAM_SIGNALED = 502,
    RANK_NEVER_CHECKED = 601,
    LAUNCH_TIMEOUT = 602,
    MPI_INIT_TIMEOUT = 603,
    PROGRAM_STARTED = 701,
    MPI_INITIALIZATION = 702,
    APPLICATION_CHECKPOINT = 703,
};

constexpr bool is_rank_checkpoint(RankReportCode code) { return static_cast<int>(code) / 100 == 7; }

struct RankReport {
    RankReportCode code = RankReportCode::NONE;
    std::string host;
    std::string detail;
    int rank = -1;
    int exit_code = 1;
    int signal = 0;
    std::string message;
    std::optional<rank_control::CheckpointState> checkpoint_state;
    std::optional<rank_control::ApplicationCheckpointId> checkpoint_id;
};

std::string encode_rank_report(const RankReport& report);
std::optional<RankReport> decode_rank_report(std::string_view line);

// Write a complete rank message in one atomic pipe write.
bool write_rank_line(int fd, std::string_view line);

}  // namespace tt::tt_metal::distributed::multihost

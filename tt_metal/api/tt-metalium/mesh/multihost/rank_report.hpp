// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>
#include <string_view>

namespace tt::tt_metal::distributed::multihost {

// What a rank's tt-run-rank reports: its stop line's E<code>, and the report the guard passes to tt-run. Stable wire
// identifiers, grouped by their hundreds digit (1 RoCE, 2 TCP, 3 system, 4 dependency, 5 program, 6 launch). Python
// mirrors these definitions in ttrun.py (ReportCode); test_ttrun.py fails when the two differ.
#define TT_RANK_REPORT_CODES(X)                                                              \
    X(101, ROCE_NO_RDMA_PORT, "no ACTIVE RDMA port with its verbs device (/dev/infiniband)") \
    X(102, ROCE_NO_UCX, "UCX (libucp.so.0) cannot be loaded")                                \
    X(501, PROGRAM_FAILED, "the program failed")                                             \
    X(502, PROGRAM_SIGNALED, "the program was killed by a signal")                           \
    X(601, RANK_NEVER_CHECKED, "the rank never reported its host checks")                    \
    X(602, LAUNCH_TIMEOUT, "the launch did not complete before the startup deadline")         \
    X(603, MPI_INIT_TIMEOUT, "MPI initialization did not complete before the startup deadline")

enum class RankReportCode : int {
    NONE = 0,
#define TT_RANK_REPORT_ENUM(code, name, description) name = (code),
    TT_RANK_REPORT_CODES(TT_RANK_REPORT_ENUM)
#undef TT_RANK_REPORT_ENUM
};

struct RankReportCodeInfo {
    RankReportCode code;
    std::string_view name;
    std::string_view description;
};

inline constexpr RankReportCodeInfo rank_report_codes[] = {
#define TT_RANK_REPORT_INFO(code, name, description) {RankReportCode::name, #name, description},
    TT_RANK_REPORT_CODES(TT_RANK_REPORT_INFO)
#undef TT_RANK_REPORT_INFO
};
#undef TT_RANK_REPORT_CODES

struct RankReport {
    RankReportCode code = RankReportCode::NONE;
    std::string host;
    std::string detail;
    int rank = -1;
    int exit_code = 1;
    int signal = 0;
    std::string message;
};

}  // namespace tt::tt_metal::distributed::multihost

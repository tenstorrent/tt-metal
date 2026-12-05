// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>

#include <nlohmann/json.hpp>
#include <tt-metalium/mesh/multihost/rank_report.hpp>

namespace tt::tt_metal::distributed::multihost {

// One JSON object per report: what tt-run-rank sends with its PMIx event and its guard writes for tt-run (ttrun.py
// RankReport.from_json).
inline std::string encode_rank_report(const RankReport& report) {
    nlohmann::json object = {
        {"version", 1},
        {"code", static_cast<int>(report.code)},
        {"rank", report.rank},
        {"host", report.host},
        {"exit_code", report.exit_code},
        {"signal", report.signal},
        {"detail", report.detail},
        {"message", report.message},
    };
    return object.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

}  // namespace tt::tt_metal::distributed::multihost

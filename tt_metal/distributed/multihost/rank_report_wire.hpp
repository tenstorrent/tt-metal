// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>

#include <nlohmann/json.hpp>
#include <tt-metalium/mesh/multihost/rank_report.hpp>

namespace tt::tt_metal::distributed::multihost {

// One JSON object per report: what tt-run-rank sends with its PMIx event and its guard writes for tt-run (ttrun.py
// RankReport.from_json), and what a rank writes to its wrapper (TT_RUN_RANK_FD).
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
    if (report.checkpoint_state) {
        object["checkpoint_state"] = static_cast<int>(*report.checkpoint_state);
    }
    return object.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

inline std::optional<RankReport> decode_rank_report(std::string_view line) {
    try {
        const auto object = nlohmann::json::parse(line, nullptr, false);
        if (!object.is_object() || object.value("version", 1) != 1 || !object.contains("code") ||
            !object["code"].is_number_integer()) {
            return std::nullopt;
        }
        RankReport report;
        report.code = static_cast<RankReportCode>(object["code"].get<int>());
        report.rank = object.value("rank", -1);
        report.host = object.value("host", std::string{});
        report.exit_code = object.value("exit_code", 1);
        report.signal = object.value("signal", 0);
        report.detail = object.value("detail", std::string{});
        report.message = object.value("message", std::string{});
        if (is_rank_checkpoint(report.code)) {
            if (!object.contains("checkpoint_state") || !object["checkpoint_state"].is_number_integer()) {
                return std::nullopt;
            }
            const int state = object["checkpoint_state"].get<int>();
            if (state < static_cast<int>(RankCheckpointState::REACHED) ||
                state > static_cast<int>(RankCheckpointState::COMPLETED)) {
                return std::nullopt;
            }
            report.checkpoint_state = static_cast<RankCheckpointState>(state);
        }
        return report;
    } catch (const nlohmann::json::exception&) {
        return std::nullopt;
    }
}

}  // namespace tt::tt_metal::distributed::multihost

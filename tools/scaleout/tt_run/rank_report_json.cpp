// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "tt_run/mpi_rank_report.hpp"

#include <cerrno>
#include <climits>
#include <unistd.h>
#include <limits>

#include <nlohmann/json.hpp>

namespace tt::tt_metal::distributed::multihost {

// Each line fits in one atomic pipe write, including when multiple workload threads report.
bool write_rank_line(int fd, std::string_view line) {
    if (line.size() > PIPE_BUF) {
        return false;
    }
    ssize_t written;
    do {
        written = ::write(fd, line.data(), line.size());
    } while (written < 0 && errno == EINTR);
    return written == static_cast<ssize_t>(line.size());
}

// One JSON object per report: what tt-run-rank sends with its PMIx event and its guard writes for tt-run (ttrun.py
// RankReport.from_json), and what a rank writes to its wrapper (TT_RUN_RANK_FD).
std::string encode_rank_report(const RankReport& report) {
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
    if (report.checkpoint_id) {
        object["checkpoint_id"] = static_cast<std::uint32_t>(*report.checkpoint_id);
    }
    return object.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

std::optional<RankReport> decode_rank_report(std::string_view line) {
    try {
        const auto object = nlohmann::json::parse(line, nullptr, false);
        // The same rule as the Python reader: a numeric field is an integer or the frame is malformed (nlohmann
        // would otherwise truncate 3.5 to 3 where Python rejects it).
        const auto integer_or_absent = [&](const char* key) {
            const auto field = object.is_object() ? object.find(key) : object.end();
            return field == object.end() || field->is_number_integer();
        };
        if (!object.is_object() || !integer_or_absent("version") || object.value("version", 1) != 1 ||
            !object.contains("code") || !object["code"].is_number_integer() || !integer_or_absent("rank") ||
            !integer_or_absent("exit_code") || !integer_or_absent("signal")) {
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
            if (state < static_cast<int>(rank_control::CheckpointState::REACHED) ||
                state > static_cast<int>(rank_control::CheckpointState::COMPLETED)) {
                return std::nullopt;
            }
            report.checkpoint_state = static_cast<rank_control::CheckpointState>(state);
        }
        if (auto id = object.find("checkpoint_id"); id != object.end()) {
            if (report.code != RankReportCode::APPLICATION_CHECKPOINT || !id->is_number_unsigned() ||
                id->get<std::uint64_t>() > std::numeric_limits<std::uint32_t>::max()) {
                return std::nullopt;
            }
            report.checkpoint_id = rank_control::ApplicationCheckpointId{id->get<std::uint32_t>()};
        }
        return report;
    } catch (const nlohmann::json::exception&) {
        return std::nullopt;
    }
}

}  // namespace tt::tt_metal::distributed::multihost

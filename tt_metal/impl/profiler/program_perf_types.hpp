// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace tt::tt_metal {

static constexpr uint64_t INVALID_NUM_PROGRAM_EXECUTION_UID = (1LL << 63);

struct ProgramExecutionUID {
    uint64_t runtime_id = INVALID_NUM_PROGRAM_EXECUTION_UID;
    uint64_t trace_id = INVALID_NUM_PROGRAM_EXECUTION_UID;
    uint64_t trace_id_counter = INVALID_NUM_PROGRAM_EXECUTION_UID;

    bool operator==(const ProgramExecutionUID& other) const;

    bool operator<(const ProgramExecutionUID& other) const;
};

struct ProgramSingleAnalysisResult {
    uint64_t start_timestamp = UINT64_MAX;
    uint64_t end_timestamp = 0;
    uint64_t duration = 0;

    bool operator==(const ProgramSingleAnalysisResult& other) const;

    bool operator!=(const ProgramSingleAnalysisResult& other) const;

    bool operator<(const ProgramSingleAnalysisResult& other) const;
};

struct DurationHistogram {
    uint64_t min_ns = 0;
    uint64_t max_ns = 0;
    uint32_t num_buckets = 0;

    // Uniform bucket edges in nanoseconds. Size is num_buckets + 1.
    std::vector<uint64_t> bucket_edges_ns;

    // Bucket counts. Size is num_buckets.
    std::vector<uint64_t> bucket_counts;

    uint64_t underflow = 0;  // samples < histogram start
    uint64_t overflow = 0;   // samples >= histogram end
};

}  // namespace tt::tt_metal

namespace std {
template <>
struct hash<tt::tt_metal::ProgramExecutionUID> {
    std::size_t operator()(const tt::tt_metal::ProgramExecutionUID& id) const;
};
}  // namespace std

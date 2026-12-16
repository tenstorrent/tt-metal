// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <fstream>

#include <tt-metalium/observability/memory_reporter.hpp>
#include "impl/context/context_types.hpp"

namespace tt::tt_metal {
class AllocatorImpl;
}  // namespace tt::tt_metal

namespace tt::tt_metal::detail {

class MemoryReporter {
public:
    MemoryReporter& operator=(const MemoryReporter&) = delete;
    MemoryReporter& operator=(MemoryReporter&& other) noexcept = delete;
    MemoryReporter(const MemoryReporter&) = delete;
    MemoryReporter(MemoryReporter&& other) noexcept = delete;

    // Appends the state of `allocator` (the allocator of the device or mesh `program_id` was compiled for) to the
    // reports, which are created under the logs dir of `context_id` on first use.
    void flush_program_memory_usage(uint64_t program_id, ContextId context_id, const AllocatorImpl& allocator);

    static void toggle(bool state);
    static MemoryReporter& inst();
    static bool enabled();

private:
    MemoryReporter() = default;
    ~MemoryReporter();
    void init_reports(ContextId context_id);
    static std::atomic<bool> is_enabled_;
    std::ofstream program_l1_usage_summary_report_;
    std::ofstream program_memory_usage_summary_report_;
    std::ofstream program_detailed_memory_usage_report_;
};

}  // namespace tt::tt_metal::detail

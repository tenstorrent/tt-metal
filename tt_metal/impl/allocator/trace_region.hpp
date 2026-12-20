// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>

#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>

#include "impl/trace/trace_buffer.hpp"

namespace tt::tt_metal {

/// Bytes each bank reserves for trace buffers, given the trace budget summed over num_banks banks. Rounded up to
/// whole trace buffer pages; 0 for a zero budget.
constexpr DeviceAddr trace_region_size_per_bank(size_t trace_region_size, size_t num_banks) {
    if (trace_region_size == 0) {
        return 0;
    }
    // Trace buffers are interleaved evenly across banks, so each bank reserves ceil(trace_region_size / num_banks).
    // This is rounded up to a whole multiple of the max trace buffer page size (rather than just the alignment) so
    // that the per-bank reservation always holds a whole number of trace pages: a trace whose total size fits the
    // budget but whose pages skew onto a subset of banks (interleaving biases the leading pages toward the low banks)
    // still fits per-bank. The aggregate reserved capacity (per-bank size * num_banks) is therefore >=
    // trace_region_size.
    return round_up(div_up(trace_region_size, num_banks), kMaxTraceBufPageSize);
}

}  // namespace tt::tt_metal

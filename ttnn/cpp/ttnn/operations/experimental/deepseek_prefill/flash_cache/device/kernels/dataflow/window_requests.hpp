// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

namespace flash_window {
constexpr uint32_t invalid = ~0u;
constexpr uint32_t stripe = 160, chunk = 5120, depth = chunk + 128, past = 2 * chunk;
constexpr uint32_t queries = 287, snapshot = 128, commit = queries + snapshot;
constexpr uint32_t requests = commit + 2 * stripe + 1;

// The first 287 entries cover this chip's consecutive queries. The next 128
// keep the exported snapshot replicated, and the next stripe commits this
// chip's canonical history. Padding queries use the final (start) entry.
inline uint32_t position(uint32_t entry, uint32_t chip, uint32_t start, uint32_t end) {
    if (entry < queries) {
        const uint32_t shifted = start + chip * stripe + entry;
        if (shifted < 127 || shifted - 127 >= end) {
            return invalid;
        }
        return shifted - 127;
    }
    if (entry < commit) {
        const uint32_t shifted = end + entry - queries;
        return shifted < snapshot ? invalid : shifted - snapshot;
    }
    if (entry < requests - 1) {
        const uint32_t local = entry - commit;
        const uint32_t residue = (local / stripe) * chunk + chip * stripe + local % stripe;
        if (residue >= depth) {
            return invalid;
        }
        const uint32_t pos = start + (depth + residue - start % depth) % depth;
        return pos < end ? pos : invalid;
    }
    return start;
}
}  // namespace flash_window

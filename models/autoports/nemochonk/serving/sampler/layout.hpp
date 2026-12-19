// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

namespace sample {
constexpr uint32_t workers = 64, tp = 4, columns = 1024, rows = 16;
constexpr uint32_t line = rows * 8;
constexpr uint32_t payload = workers * line;
constexpr uint32_t slots = payload + 2 * line;
constexpr uint32_t tokens = slots + 2 * tp * line;
constexpr uint32_t positions = tokens + 128;
constexpr uint32_t policy = positions + 128;
constexpr uint32_t control = policy + rows * 16;
constexpr uint32_t control_size = rows * 20;
static_assert(control + control_size <= 16384);
constexpr uint32_t lists_sem = 0, payload_sem = 1, control_sem = 2;

// Spread low vocabulary IDs across the grid when several rows share a
// processor. XOR is its own inverse. Groups of eight contiguous blocks
// retain their order, and the physical DRAM bank of every read is unchanged.
constexpr uint32_t page_owner(uint32_t index, uint32_t row) {
#ifdef NEMO_SAMPLE_ROTATE
    static_assert(workers == 64 && rows <= 16);
    return index ^ ((row / 2) * 8);
#else
    return index;
#endif
}
}  // namespace sample

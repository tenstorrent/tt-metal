// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

// Four cold prompts occupy independent 128-row segments. Cache population
// stripes physical rows over all 64 cores. Attention instead assigns a
// consecutive eight-row group to each core, never crossing a segment.
namespace pf::cold {
constexpr uint32_t width = 128, group = 8, block = 32;
constexpr uint32_t segment(uint32_t row) { return row / width; }
constexpr uint32_t position(uint32_t row) { return row % width; }
constexpr uint32_t pages(uint32_t worker) { return segment(worker * group) * (width / block); }
constexpr uint32_t queries(uint32_t worker, uint32_t length) {
    const auto start = position(worker * group);
    return length <= start ? 0 : length - start < group ? length - start : group;
}
constexpr uint32_t causal(uint32_t exclusive_end) { return position(exclusive_end - 1) + 1; }
}  // namespace pf::cold

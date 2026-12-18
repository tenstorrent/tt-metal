// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../layout.hpp"

namespace ink::moe::prefill::resident {
static_assert(group_size == 16 && input_tiles == 1 && activation_tiles == 1);
constexpr uint32_t x_pages = 132;
constexpr uint32_t output_pages = x_pages / 2;
constexpr uint32_t compact_pages = 12;
constexpr uint32_t experts_per_row = capacity / 8;
constexpr uint32_t factors_flags = 768;

// Every worker needs token IDs for the final scatter. Only its own
// contiguous span needs route weights for the gate and up projection.
#ifdef INK_MOE_PACKED
template <uint32_t WeightBlocks>
struct Packed {
    uint32_t waves;
    uint32_t pad[15];
    uint8_t expert[capacity];
    uint8_t length[capacity];
    uint16_t token[capacity][group_size];
    uint32_t weight[WeightBlocks][group_size];
};
using Full = Packed<capacity>;
using Compact = Packed<experts_per_row>;
constexpr uint32_t header_bytes = 64 + 2 * capacity;
constexpr uint32_t token_bytes = group_size * sizeof(uint16_t);
constexpr uint32_t weight_bytes = group_size * sizeof(uint32_t);
constexpr uint32_t prefix_bytes = header_bytes + capacity * token_bytes;
static_assert(sizeof(Full) == prefix_bytes + capacity * weight_bytes);
static_assert(sizeof(Full) <= plan_pages * 4096);
#else
using Full = Plan;
struct Compact {
    uint32_t waves;
    uint8_t expert[capacity];
    uint8_t length[capacity];
    uint16_t token[capacity][group_size];
    uint32_t weight[experts_per_row][group_size];
};
#endif
static_assert(sizeof(Compact) <= compact_pages * 4096);
static_assert(29 * 2 * 4608 <= x_pages * 2048);
}  // namespace ink::moe::prefill::resident

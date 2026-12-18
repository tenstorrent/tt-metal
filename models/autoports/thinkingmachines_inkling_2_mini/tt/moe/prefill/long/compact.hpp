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
struct Compact {
    uint32_t waves;
    uint8_t expert[capacity];
    uint8_t length[capacity];
    uint16_t token[capacity][group_size];
    uint32_t weight[experts_per_row][group_size];
};
static_assert(sizeof(Compact) <= compact_pages * 4096);
static_assert(29 * 2 * 4608 <= x_pages * 2048);
}  // namespace ink::moe::prefill::resident

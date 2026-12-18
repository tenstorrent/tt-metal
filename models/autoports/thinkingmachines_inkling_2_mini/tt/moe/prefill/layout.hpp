// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace ink::moe::prefill {
// At most 2048*8 assignments. Rounding each of 128 expert lists to 32
// tokens adds <128 blocks. Round the final group to eight slots.
struct Entry {
    uint32_t token;
    uint32_t weight;
};
struct Plan {
    uint32_t waves;
    uint32_t expert[640];
    uint32_t length[640];
    Entry items[640][32];
};
constexpr uint32_t plan_pages = 42;
static_assert(sizeof(Plan) <= plan_pages * 4096);
}  // namespace ink::moe::prefill

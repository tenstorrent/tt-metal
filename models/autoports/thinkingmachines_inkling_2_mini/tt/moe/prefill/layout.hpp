// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace ink::moe::prefill {
// At most 2048*8 assignments. Rounding each of 128 expert lists to a multiple of
// group_size adds <128 blocks. Round the final group to eight slots.
#if defined(INK_MOE_PAIRED) && defined(INK_MOE_LOW_X)
constexpr uint32_t group_size = 32;
#elif defined(INK_MOE_PAIRED)
constexpr uint32_t group_size = 64;
#elif defined(INK_MOE_LOW_X) || defined(INK_MOE_LOW_A)
constexpr uint32_t group_size = 16;
#else
constexpr uint32_t group_size = 32;
#endif
#ifdef INK_MOE_LOW_A
constexpr uint32_t terms = 2;
#else
constexpr uint32_t terms = 1;
#endif
#ifdef INK_MOE_STAGED
constexpr uint32_t max_rows = 1024;
#else
constexpr uint32_t max_rows = 2048;
#endif
constexpr uint32_t capacity = max_rows * 8 / group_size + 128;
struct Entry {
    uint32_t token;
    uint32_t weight;
};
struct Plan {
    uint32_t waves;
    uint32_t expert[capacity];
    uint32_t length[capacity];
    Entry items[capacity][group_size];
};
constexpr uint32_t plan_pages = max_rows == 1024 ? 25 : group_size == 64 ? 49 : 42;
constexpr uint32_t row_tiles = group_size == 64 ? 2 : 1;
constexpr uint32_t active_rows = group_size == 16 ? 16 : 32;
#if defined(INK_MOE_LOW_X) || defined(INK_MOE_LOW_A)
constexpr uint32_t router_step = 16;
#else
constexpr uint32_t router_step = 32;
#endif
#ifdef INK_MOE_PAIRED
constexpr uint32_t input_tiles = 2;
constexpr uint32_t activation_tiles = row_tiles * terms;
constexpr uint32_t router_input = 54;
#else
constexpr uint32_t input_tiles = 1;
constexpr uint32_t activation_tiles = 1;
constexpr uint32_t router_input = 0;
#endif
#ifdef INK_MOE_ROUTE_GROUP
constexpr uint32_t router_rows = router_step;
#else
constexpr uint32_t router_rows = 32;
#endif
static_assert(sizeof(Plan) <= plan_pages * 4096);
}  // namespace ink::moe::prefill

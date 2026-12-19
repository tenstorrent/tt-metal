// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace ink::moe::prefill {
// At most 2048*8 assignments. Rounding each of 128 expert lists to a multiple of
// group_size adds <128 blocks. Round the final group to eight slots.
#if defined(INK_MOE_LOW_X) || defined(INK_MOE_LOW_A)
constexpr uint32_t group_size = 16;
#else
constexpr uint32_t group_size = 32;
#endif
#ifdef INK_MOE_LOW_A
constexpr uint32_t terms = 2;
#else
constexpr uint32_t terms = 1;
#endif
#ifdef INK_MOE_ROUTE_QUARTERS
// Each worker projects one of four columns. Stream its weights through
// CB6 so all workers still enter shared expert reads with CB1 at zero.
constexpr uint32_t router_parts = 4;
constexpr uint32_t router_weights = 6;
constexpr uint32_t router_burst = 24;
constexpr uint32_t max_rows = 256;
#else
#ifdef INK_MOE_SHORT_COLUMNS
constexpr uint32_t router_parts = INK_MOE_SHORT_COLUMNS;
#else
constexpr uint32_t router_parts = 1;
#endif
constexpr uint32_t router_weights = 1;
constexpr uint32_t router_burst = 8;
constexpr uint32_t max_rows = 2048;
#endif
constexpr uint32_t router_columns = 4 / router_parts;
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
constexpr uint32_t plan_pages = max_rows == 256 ? 9 : 42;
constexpr uint32_t row_tiles = group_size == 64 ? 2 : 1;
constexpr uint32_t active_rows = group_size == 16 ? 16 : 32;
#if (defined(INK_MOE_LOW_X) || defined(INK_MOE_LOW_A)) && !defined(INK_MOE_ROUTER_PAIR)
constexpr uint32_t router_step = 16;
#else
constexpr uint32_t router_step = 32;
#endif
constexpr uint32_t input_tiles = 1;
constexpr uint32_t activation_tiles = 1;
constexpr uint32_t router_input = 0;
#if defined(INK_MOE_ROUTE_GROUP) || defined(INK_MOE_SHORT_COLUMNS)
constexpr uint32_t router_rows = router_step;
#else
constexpr uint32_t router_rows = 32;
#endif
static_assert(sizeof(Plan) <= plan_pages * 4096);
}  // namespace ink::moe::prefill

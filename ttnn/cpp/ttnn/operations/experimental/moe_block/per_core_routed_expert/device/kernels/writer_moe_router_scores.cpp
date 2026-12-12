// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// moe_router scores, writer: per unit (h, g, r) (reader_moe_router_scores.cpp's deal) the group's score and biased
// score tiles, page (h * row_tiles + r) * expert_tiles + g * group_tiles + e of [H, T, E].

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t cb_scores = get_named_compile_time_arg_val("cb_scores");
    constexpr uint32_t cb_biased = get_named_compile_time_arg_val("cb_biased");
    constexpr uint32_t expert_tiles = get_named_compile_time_arg_val("expert_tiles");
    constexpr uint32_t group_tiles = get_named_compile_time_arg_val("group_tiles");
    constexpr uint32_t row_tiles = get_named_compile_time_arg_val("row_tiles");
    constexpr uint32_t num_units = get_named_compile_time_arg_val("num_units");
    constexpr uint32_t num_cores = get_named_compile_time_arg_val("num_cores");
    constexpr uint32_t grid_y = get_named_compile_time_arg_val("grid_y");

    constexpr auto scores_args = TensorAccessorArgs<0>();
    constexpr auto biased_args = TensorAccessorArgs<scores_args.next_compile_time_args_offset()>();
    constexpr uint32_t groups = expert_tiles / group_tiles;

    Noc noc;
    CircularBuffer cbo(cb_scores), cbo2(cb_biased);
    const uint32_t page = cbo.get_tile_size();
    const auto scores_acc = TensorAccessor(scores_args, get_common_arg_val<uint32_t>(0), page);
    const auto biased_acc = TensorAccessor(biased_args, get_common_arg_val<uint32_t>(1), page);

    const uint32_t me = get_absolute_logical_x() * grid_y + get_absolute_logical_y();
    constexpr uint32_t BASE = num_units / num_cores, REM = num_units % num_cores;
    const uint32_t count = BASE + (me < REM ? 1 : 0);
    const uint32_t start = me * BASE + (me < REM ? me : REM);

    for (uint32_t u = start; u < start + count; ++u) {
        const uint32_t key = u / row_tiles;
        const uint32_t r = u - key * row_tiles;
        const uint32_t h = key / groups;
        const uint32_t g = key - h * groups;
        const uint32_t first = (h * row_tiles + r) * expert_tiles + g * group_tiles;
        cbo.wait_front(group_tiles);
        cbo2.wait_front(group_tiles);
        for (uint32_t e = 0; e < group_tiles; ++e) {
            noc.async_write(cbo, scores_acc, page, {.offset_bytes = e * page}, {.page_id = first + e});
            noc.async_write(cbo2, biased_acc, page, {.offset_bytes = e * page}, {.page_id = first + e});
        }
        noc.async_write_barrier();
        cbo.pop_front(group_tiles);
        cbo2.pop_front(group_tiles);
    }
}

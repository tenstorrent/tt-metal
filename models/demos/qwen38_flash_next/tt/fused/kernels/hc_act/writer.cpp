// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Hyper-connection activation (tt/fused/hc_act.py), writer: unit u's tile (tile row u / di_tiles, column
// u % di_tiles) -> act page lowrank_tiles * row + column for a low-rank column, gains page `row` for the inject column.
// Named compile-time args: cb_act, cb_gain, di_tiles, lowrank_tiles, grid_y.
// Compile-time args: TensorAccessorArgs of act, gains, chained from 0 (gains: act's again without inject).
// Common runtime args: 0 act addr, 1 gains addr, 2 units per core, 3 cores with one more.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t act_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t gains_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t units_base = get_common_arg_val<uint32_t>(2);
    const uint32_t units_extra = get_common_arg_val<uint32_t>(3);
    constexpr uint32_t cb_act = get_named_compile_time_arg_val("cb_act");
    constexpr uint32_t cb_gain = get_named_compile_time_arg_val("cb_gain");
    constexpr uint32_t di_tiles = get_named_compile_time_arg_val("di_tiles");
    constexpr uint32_t lowrank_tiles = get_named_compile_time_arg_val("lowrank_tiles");
    constexpr uint32_t grid_y = get_named_compile_time_arg_val("grid_y");
    constexpr auto act_args = TensorAccessorArgs<0>();
    constexpr auto gains_args = TensorAccessorArgs<act_args.next_compile_time_args_offset()>();

    const uint32_t core_index = get_absolute_logical_x() * grid_y + get_absolute_logical_y();
    const uint32_t first_unit = core_index * units_base + (core_index < units_extra ? core_index : units_extra);
    const uint32_t end = first_unit + units_base + (core_index < units_extra ? 1 : 0);

    const auto act = TensorAccessor(act_args, act_addr);
    const auto gains = TensorAccessor(gains_args, gains_addr);
    const uint32_t tile_bytes = get_tile_size(cb_act);
    const Noc noc;
    DataflowBuffer act_tile(cb_act);
    DataflowBuffer gain_tile(cb_gain);
    for (uint32_t u = first_unit; u < end; ++u) {
        const uint32_t row = u / di_tiles;
        const uint32_t column = u % di_tiles;
        if (column < lowrank_tiles) {
            act_tile.wait_front(1);
            noc.async_write(act_tile, act, tile_bytes, {.offset_bytes = 0}, {.page_id = lowrank_tiles * row + column});
            noc.async_write_barrier();
            act_tile.pop_front(1);
        } else {
            gain_tile.wait_front(1);
            noc.async_write(gain_tile, gains, tile_bytes, {.offset_bytes = 0}, {.page_id = row});
            noc.async_write_barrier();
            gain_tile.pop_front(1);
        }
    }
}

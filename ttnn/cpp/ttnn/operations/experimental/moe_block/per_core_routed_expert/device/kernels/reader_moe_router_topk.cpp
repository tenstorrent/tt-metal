// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// moe_router top-k, reader. The core's units (half row tiles, moe_router_topk_select.hpp) alternate between this RISC
// (even positions) and the writer (odd): per own unit the rows' top_k experts, the ids handed on to the writer
// (cb_ids) and the selected unbiased scores to the compute kernel (cb_selected: top_k fp32 tiles, choice j of row i
// in tile j, row i, column 0).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "moe_router_topk_select.hpp"

void kernel_main() {
    constexpr uint32_t cb_tiles = get_named_compile_time_arg_val("cb_tiles");
    constexpr uint32_t cb_selected = get_named_compile_time_arg_val("cb_selected");
    constexpr uint32_t cb_ids = get_named_compile_time_arg_val("cb_ids");
    constexpr uint32_t num_experts = get_named_compile_time_arg_val("num_experts");
    constexpr uint32_t top_k = get_named_compile_time_arg_val("top_k");
    constexpr uint32_t row_tiles = get_named_compile_time_arg_val("row_tiles");
    constexpr uint32_t num_units = get_named_compile_time_arg_val("num_units");
    constexpr uint32_t num_cores = get_named_compile_time_arg_val("num_cores");
    constexpr uint32_t grid_y = get_named_compile_time_arg_val("grid_y");
    constexpr uint32_t ids_row_words = get_named_compile_time_arg_val("ids_row_words");

    constexpr auto scores_args = TensorAccessorArgs<0>();
    constexpr auto topk_ids_args = TensorAccessorArgs<scores_args.next_compile_time_args_offset()>();
    constexpr auto topk_values_args = TensorAccessorArgs<topk_ids_args.next_compile_time_args_offset()>();
    constexpr auto biased_args = TensorAccessorArgs<topk_values_args.next_compile_time_args_offset()>();

    constexpr uint32_t ET = num_experts / 32;
    constexpr uint32_t TILE_BYTES = 32 * 32 * 4;
    const auto scores_acc = TensorAccessor(scores_args, get_common_arg_val<uint32_t>(0), TILE_BYTES);
    const auto topk_ids_acc = TensorAccessor(topk_ids_args, get_common_arg_val<uint32_t>(1), TILE_BYTES);
    const auto topk_values_acc = TensorAccessor(topk_values_args, get_common_arg_val<uint32_t>(2), TILE_BYTES);
    const auto biased_acc = TensorAccessor(biased_args, get_common_arg_val<uint32_t>(3), TILE_BYTES);

    Noc noc;
    CircularBuffer cbt(cb_tiles), cbsel(cb_selected), cbids(cb_ids);
    const uint32_t tiles_l1 = cbt.get_write_ptr();  // this RISC's half of the CB: the unit's half tiles

    const uint32_t me = get_absolute_logical_x() * grid_y + get_absolute_logical_y();
    constexpr uint32_t BASE = num_units / num_cores, REM = num_units % num_cores;
    const uint32_t count = BASE + (me < REM ? 1 : 0);
    const uint32_t start = me * BASE + (me < REM ? me : REM);

    for (uint32_t p = 0; p < count; p += 2) {
        const auto unit = moe_topk::unit_of<row_tiles>(start + p);
        moe_topk::read_unit<ET>(
            noc, scores_acc, topk_ids_acc, topk_values_acc, unit.head * row_tiles + unit.row_tile, unit.half, tiles_l1);
        cbsel.reserve_back(top_k);
        cbids.reserve_back(1);
        moe_topk::select_unit<ET, top_k>(
            noc,
            biased_acc,
            unit.head * row_tiles + unit.row_tile,
            tiles_l1,
            unit.half,
            unit.head * num_experts,
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbsel.get_write_ptr()),
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbids.get_write_ptr()),
            ids_row_words);
        asm volatile("fence" ::: "memory");  // the stores reach L1 before the pages are handed on
        cbsel.push_back(top_k);
        cbids.push_back(1);
    }
}

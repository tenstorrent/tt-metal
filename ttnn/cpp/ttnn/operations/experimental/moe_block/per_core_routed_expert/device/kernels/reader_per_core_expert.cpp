// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Per-core routed experts, reader. Reads the routing (counts, local -> global expert ids, region offsets), deals the
// row tiles over the cores (expert_plan.hpp) and writes this core's units into the plan page the compute and writer
// kernels read. Then per unit (local expert e, output rows first ... first + rows - 1): the first gate / up block, the
// unit's x rows (one tile-row of 32 rows per push; row r of the unit is x row x_row_index[first + r], or x row
// first + r; each page of x holds x_page_rows rows), then the other gate / up blocks of the hidden slice. A gate / up
// block is block_tiles hidden tiles: per k tile [gate h0, up h0, gate h1, up h1, ...], read from gate_proj / up_proj
// ([E, d, H] or blocked [E, H / B, d, B]). The down blocks are the writer's.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "api/debug/assert.h"
#include "expert_plan.hpp"

void kernel_main() {
    constexpr uint32_t cb_x_rm = get_named_compile_time_arg_val("cb_x_rm");
    constexpr uint32_t cb_gate_up = get_named_compile_time_arg_val("cb_gate_up");
    constexpr uint32_t cb_plan = get_named_compile_time_arg_val("cb_plan");
    constexpr uint32_t cb_routing = get_named_compile_time_arg_val("cb_routing");
    constexpr uint32_t cb_row_ids = get_named_compile_time_arg_val("cb_row_ids");
    constexpr uint32_t num_experts = get_named_compile_time_arg_val("num_experts");
    constexpr uint32_t num_global_experts = get_named_compile_time_arg_val("num_global_experts");
    constexpr uint32_t d_tiles = get_named_compile_time_arg_val("d_tiles");
    constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
    constexpr uint32_t block_tiles = get_named_compile_time_arg_val("block_tiles");
    constexpr bool blocked_gate_up = get_named_compile_time_arg_val("blocked_gate_up") != 0;
    constexpr uint32_t unit_tiles = get_named_compile_time_arg_val("unit_tiles");
    constexpr uint32_t num_cores = get_named_compile_time_arg_val("num_cores");
    constexpr uint32_t grid_y = get_named_compile_time_arg_val("grid_y");
    constexpr uint32_t plan_capacity = get_named_compile_time_arg_val("plan_capacity");
    constexpr uint32_t max_rows = get_named_compile_time_arg_val("max_rows");
    constexpr uint32_t x_rows = get_named_compile_time_arg_val("x_rows");
    constexpr uint32_t x_head_rows = get_named_compile_time_arg_val("x_head_rows");  // rows in x; the rest: x_tail
    constexpr uint32_t x_page_rows = get_named_compile_time_arg_val("x_page_rows");  // rows per page of x
    constexpr bool x_indexed = get_named_compile_time_arg_val("x_indexed") != 0;
    constexpr uint32_t row_index_bytes = get_named_compile_time_arg_val("row_index_bytes");
    constexpr uint32_t weight_tile_bytes = get_named_compile_time_arg_val("weight_tile_bytes");
    constexpr uint32_t routing_stride = get_named_compile_time_arg_val("routing_stride");  // bytes per table
    constexpr uint32_t weight_cost = get_named_compile_time_arg_val("weight_cost");        // expert_plan.hpp

    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto counts_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto idx_args = TensorAccessorArgs<counts_args.next_compile_time_args_offset()>();
    constexpr auto offsets_args = TensorAccessorArgs<idx_args.next_compile_time_args_offset()>();
    constexpr auto gate_args = TensorAccessorArgs<offsets_args.next_compile_time_args_offset()>();
    constexpr auto up_args = TensorAccessorArgs<gate_args.next_compile_time_args_offset()>();
    constexpr auto row_index_args = TensorAccessorArgs<up_args.next_compile_time_args_offset()>();
    constexpr auto x_tail_args = TensorAccessorArgs<row_index_args.next_compile_time_args_offset()>();

    constexpr uint32_t ROW_BYTES = d_tiles * 32 * 2;  // one bf16 row of x
    constexpr uint32_t GU_WIDTH = 2 * block_tiles;
    constexpr uint32_t GU_TILES = d_tiles * GU_WIDTH;
    constexpr uint32_t FIRST_BLOCK = get_named_compile_time_arg_val("first_block");
    constexpr uint32_t NUM_BLOCKS = get_named_compile_time_arg_val("num_blocks");

    const auto x_acc = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0), x_page_rows * ROW_BYTES);
    const auto counts_acc = TensorAccessor(counts_args, get_common_arg_val<uint32_t>(1), num_global_experts * 4);
    const auto idx_acc = TensorAccessor(idx_args, get_common_arg_val<uint32_t>(2), num_experts * 4);
    const auto offsets_acc = TensorAccessor(offsets_args, get_common_arg_val<uint32_t>(3), num_global_experts * 4);
    const auto gate_acc = TensorAccessor(gate_args, get_common_arg_val<uint32_t>(4), weight_tile_bytes);
    const auto up_acc = TensorAccessor(up_args, get_common_arg_val<uint32_t>(5), weight_tile_bytes);
    const auto row_index_acc = TensorAccessor(row_index_args, get_common_arg_val<uint32_t>(6), row_index_bytes);
    const auto x_tail_acc = TensorAccessor(x_tail_args, get_common_arg_val<uint32_t>(7), x_page_rows * ROW_BYTES);

    Noc noc;
    CircularBuffer cbx(cb_x_rm), cbgu(cb_gate_up), cbplan(cb_plan), cbrouting(cb_routing), cbids(cb_row_ids);

    // routing tables: counts [G], offsets [G], local -> global ids [E]; then per local expert rows, first row, tiles
    cbrouting.reserve_back(1);
    const uint32_t routing_l1 = cbrouting.get_write_ptr();
    const auto table = [&](uint32_t i) {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(routing_l1 + i * routing_stride);
    };
    noc.async_read(counts_acc, CoreLocalMem<uint32_t>(routing_l1), num_global_experts * 4, {.page_id = 0}, {});
    noc.async_read(
        offsets_acc, CoreLocalMem<uint32_t>(routing_l1 + routing_stride), num_global_experts * 4, {.page_id = 0}, {});
    noc.async_read(
        idx_acc, CoreLocalMem<uint32_t>(routing_l1 + 2 * routing_stride), num_experts * 4, {.page_id = 0}, {});
    noc.async_read_barrier();
    // Blackhole: this RISC's L1 cache may hold these addresses from an earlier kernel; the NoC does not update it.
    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* counts = table(0);
    volatile tt_l1_ptr uint32_t* offsets = table(1);
    volatile tt_l1_ptr uint32_t* global_id = table(2);
    uint32_t* expert_rows = reinterpret_cast<uint32_t*>(routing_l1 + 3 * routing_stride);
    uint32_t* expert_first = reinterpret_cast<uint32_t*>(routing_l1 + 4 * routing_stride);
    uint32_t* expert_tiles = reinterpret_cast<uint32_t*>(routing_l1 + 5 * routing_stride);
    for (uint32_t e = 0; e < num_experts; ++e) {
        const uint32_t g = global_id[e];
        const uint32_t c = g < num_global_experts ? counts[g] : 0;
        const uint32_t rows = c < max_rows ? c : max_rows;
        expert_rows[e] = rows;
        expert_first[e] = g < num_global_experts ? offsets[g] : 0;
        expert_tiles[e] = (rows + 31) >> 5;
    }
    const expert_plan::Experts experts{
        .rows = expert_rows, .first = expert_first, .tiles = expert_tiles, .count = num_experts};

    const uint32_t me = get_absolute_logical_x() * grid_y + get_absolute_logical_y();
    cbplan.reserve_back(1);
    volatile tt_l1_ptr uint32_t* plan = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbplan.get_write_ptr());
    const uint32_t units = expert_plan::make_plan<unit_tiles>(experts, weight_cost, num_cores, me, plan + 1);
    ASSERT(units <= plan_capacity);
    plan[0] = units;
    asm volatile("fence" ::: "memory");  // the plan's stores reach L1 before the page is handed on
    cbplan.push_back(1);

    cbids.reserve_back(1);
    const uint32_t ids_l1 = cbids.get_write_ptr();

    const auto read_gate_up = [&](uint32_t e, uint32_t j) {
        cbgu.reserve_back(GU_TILES);
        // gate's tiles, then up's: consecutive reads go to consecutive pages (DRAM banks) of one tensor
        const auto read_half = [&](const auto& acc, uint32_t u) {
            for (uint32_t k = 0; k < d_tiles; ++k) {
                // [E, d, H]: a block's k rows are hidden_tiles apart; blocked [E, H / B, d, B]: the block is contiguous
                const uint32_t page = blocked_gate_up
                                          ? ((e * (hidden_tiles / block_tiles) + j) * d_tiles + k) * block_tiles
                                          : (e * d_tiles + k) * hidden_tiles + j * block_tiles;
                for (uint32_t h = 0; h < block_tiles; ++h) {
                    const uint32_t slot = (k * GU_WIDTH + 2 * h + u) * weight_tile_bytes;
                    noc.async_read(acc, cbgu, weight_tile_bytes, {.page_id = page + h}, {.offset_bytes = slot});
                }
            }
        };
        read_half(gate_acc, 0);
        read_half(up_acc, 1);
        noc.async_read_barrier();
        cbgu.push_back(GU_TILES);
    };

    for (uint32_t u = 0; u < units; ++u) {
        volatile tt_l1_ptr uint32_t* unit = plan + 1 + u * expert_plan::kUnitWords;
        const uint32_t e = unit[0], first = unit[1], mt = unit[2], rows = unit[3];
        read_gate_up(e, FIRST_BLOCK);
        volatile tt_l1_ptr uint32_t* ids = nullptr;
        if constexpr (x_indexed) {
            // the unit's x row ids x_row_index[first ...], read from a 64-byte aligned start
            const uint32_t first_byte = first * 4;
            const uint32_t start = first_byte & ~63u;
            uint32_t nbytes = (first_byte - start + rows * 4 + 63) & ~63u;
            nbytes = start + nbytes > row_index_bytes ? row_index_bytes - start : nbytes;
            noc.async_read(
                row_index_acc, CoreLocalMem<uint32_t>(ids_l1), nbytes, {.page_id = 0, .offset_bytes = start}, {});
            noc.async_read_barrier();
            invalidate_l1_cache();
            ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ids_l1 + (first_byte - start));
        }
        for (uint32_t m = 0; m < mt; ++m) {
            cbx.reserve_back(d_tiles);
            const uint32_t l1 = cbx.get_write_ptr();
            const uint32_t left = rows - m * 32;
            const uint32_t valid = left < 32 ? left : 32;
            for (uint32_t r = 0; r < valid; ++r) {
                const uint32_t id = x_indexed ? ids[m * 32 + r] : first + m * 32 + r;
                if (id >= x_rows) {  // out-of-range row id: not read (its output row is garbage)
                    continue;
                }
                if (x_head_rows >= x_rows || id < x_head_rows) {
                    noc.async_read(
                        x_acc,
                        CoreLocalMem<uint32_t>(l1 + r * ROW_BYTES),
                        ROW_BYTES,
                        {.page_id = id / x_page_rows, .offset_bytes = (id % x_page_rows) * ROW_BYTES},
                        {});
                } else {
                    const uint32_t tail_id = id - x_head_rows;
                    noc.async_read(
                        x_tail_acc,
                        CoreLocalMem<uint32_t>(l1 + r * ROW_BYTES),
                        ROW_BYTES,
                        {.page_id = tail_id / x_page_rows, .offset_bytes = (tail_id % x_page_rows) * ROW_BYTES},
                        {});
                }
            }
            noc.async_read_barrier();
            cbx.push_back(d_tiles);
        }
        for (uint32_t j = 1; j < NUM_BLOCKS; ++j) {
            read_gate_up(e, FIRST_BLOCK + j);
        }
    }
}

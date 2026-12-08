// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// moe_router top-k, writer. The core's units (half row tiles, moe_router_topk_select.hpp) alternate between the reader
// (even positions) and this RISC (odd): it selects its own units' experts (selected scores to cb_selected_odd, ids kept
// here), and writes every unit's routing in order: the rows t = 32 r + 16 half + i < rows_per_head, their ids (from
// the reader, or its own) and weights (column 0 of the compute kernel's top_k weight tiles). Written as [H, T, top_k]
// ROW_MAJOR weights and ids (page h * T + t), or packed: one [H, T, 2 top_k] UINT32 TILE, ids in columns [0, top_k)
// and the weights' fp32 bits in [top_k, 2 top_k), a unit as the two faces of its rows (rows past T: id 0xFFFFFFFF,
// weight 0).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "moe_router_topk_select.hpp"

void kernel_main() {
    constexpr uint32_t cb_tiles = get_named_compile_time_arg_val("cb_tiles");
    constexpr uint32_t cb_selected_odd = get_named_compile_time_arg_val("cb_selected_odd");
    constexpr uint32_t cb_ids = get_named_compile_time_arg_val("cb_ids");
    constexpr uint32_t cb_weights = get_named_compile_time_arg_val("cb_weights");
    constexpr uint32_t cb_rows = get_named_compile_time_arg_val("cb_rows");
    constexpr uint32_t num_experts = get_named_compile_time_arg_val("num_experts");
    constexpr uint32_t top_k = get_named_compile_time_arg_val("top_k");
    constexpr uint32_t row_tiles = get_named_compile_time_arg_val("row_tiles");
    constexpr uint32_t rows_per_head = get_named_compile_time_arg_val("rows_per_head");
    constexpr uint32_t num_units = get_named_compile_time_arg_val("num_units");
    constexpr uint32_t num_cores = get_named_compile_time_arg_val("num_cores");
    constexpr uint32_t grid_y = get_named_compile_time_arg_val("grid_y");
    constexpr uint32_t ids_row_words = get_named_compile_time_arg_val("ids_row_words");
    constexpr bool packed = get_named_compile_time_arg_val("packed") != 0;

    constexpr auto scores_args = TensorAccessorArgs<0>();
    constexpr auto biased_args = TensorAccessorArgs<scores_args.next_compile_time_args_offset()>();
    constexpr auto weights_args = TensorAccessorArgs<biased_args.next_compile_time_args_offset()>();
    constexpr auto indices_args = TensorAccessorArgs<weights_args.next_compile_time_args_offset()>();
    constexpr uint32_t ET = num_experts / 32;
    constexpr uint32_t ROW_BYTES = top_k * 4;
    constexpr uint32_t PAGE_BYTES = get_named_compile_time_arg_val("page_bytes");  // aligned row page
    constexpr uint32_t TILE_BYTES = 4096;
    const auto scores_acc = TensorAccessor(scores_args, get_common_arg_val<uint32_t>(0), TILE_BYTES);
    const auto biased_acc = TensorAccessor(biased_args, get_common_arg_val<uint32_t>(1), TILE_BYTES);
    const auto weights_acc =
        TensorAccessor(weights_args, get_common_arg_val<uint32_t>(2), packed ? TILE_BYTES : PAGE_BYTES);
    const auto indices_acc = TensorAccessor(indices_args, get_common_arg_val<uint32_t>(3), PAGE_BYTES);

    Noc noc;
    CircularBuffer cbt(cb_tiles), cbsel(cb_selected_odd), cbids(cb_ids), cbw(cb_weights), cbrows(cb_rows);
    // this RISC's half of cb_tiles; cb_rows (this kernel's own): the output staging, then its own units' ids
    const uint32_t tiles_l1 = cbt.get_write_ptr() + 2 * ET * moe_topk::HALF_TILE_BYTES;
    const uint32_t rows_l1 = cbrows.get_write_ptr();
    const uint32_t own_ids_l1 = rows_l1 + moe_topk::HALF_TILE_BYTES;
    volatile tt_l1_ptr uint32_t* rows = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rows_l1);
    if constexpr (packed) {
        for (uint32_t i = 0; i < moe_topk::HALF_TILE_WORDS; ++i) {
            rows[i] = 0;  // the unused columns
        }
    }

    const uint32_t me = get_absolute_logical_x() * grid_y + get_absolute_logical_y();
    constexpr uint32_t BASE = num_units / num_cores, REM = num_units % num_cores;
    const uint32_t count = BASE + (me < REM ? 1 : 0);
    const uint32_t start = me * BASE + (me < REM ? me : REM);

    const auto write_unit = [&](uint32_t u, uint32_t ids_l1) {
        const auto unit = moe_topk::unit_of<row_tiles>(u);
        const uint32_t t0 = unit.row_tile * 32 + unit.half * 16;
        const uint32_t valid = rows_per_head <= t0 ? 0 : (rows_per_head - t0 < 16 ? rows_per_head - t0 : 16);
        cbw.wait_front(top_k);
        asm volatile("fence" ::: "memory");  // Blackhole: drop stale L1 cache lines of the pages
        const volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbw.get_read_ptr());
        const volatile tt_l1_ptr uint32_t* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ids_l1);
        const auto weight = [&](uint32_t i, uint32_t j) { return w[j * 1024 + unit.half * 512 + i * 16]; };
        if constexpr (packed) {
            // the unit's rows i of the tile: column c at face (c / 16) of the two, word i * 16 + c % 16
            const auto at = [](uint32_t i, uint32_t c) { return (c >> 4) * 256 + i * 16 + (c & 15); };
            for (uint32_t i = 0; i < 16; ++i) {
                for (uint32_t j = 0; j < top_k; ++j) {
                    rows[at(i, j)] = i < valid ? ids[i * ids_row_words + j] : 0xFFFFFFFFu;
                    rows[at(i, top_k + j)] = i < valid ? weight(i, j) : 0;
                }
            }
            asm volatile("fence" ::: "memory");
            noc.async_write(
                CoreLocalMem<uint32_t>(rows_l1),
                weights_acc,
                moe_topk::HALF_TILE_BYTES,
                {},
                {.page_id = unit.head * row_tiles + unit.row_tile,
                 .offset_bytes = unit.half * moe_topk::HALF_TILE_BYTES});
        } else {
            for (uint32_t i = 0; i < valid; ++i) {
                for (uint32_t j = 0; j < top_k; ++j) {
                    rows[i * ids_row_words + j] = weight(i, j);
                }
            }
            asm volatile("fence" ::: "memory");
            for (uint32_t i = 0; i < valid; ++i) {
                const uint32_t page = unit.head * rows_per_head + t0 + i;
                noc.async_write(
                    CoreLocalMem<uint32_t>(rows_l1 + i * ids_row_words * 4),
                    weights_acc,
                    ROW_BYTES,
                    {},
                    {.page_id = page});
                noc.async_write(
                    CoreLocalMem<uint32_t>(ids_l1 + i * ids_row_words * 4),
                    indices_acc,
                    ROW_BYTES,
                    {},
                    {.page_id = page});
            }
        }
        noc.async_write_barrier();
        cbw.pop_front(top_k);
    };

    for (uint32_t p = 0; p < count; p += 2) {
        const bool own = p + 1 < count;
        if (own) {
            const auto unit = moe_topk::unit_of<row_tiles>(start + p + 1);
            moe_topk::read_unit<ET>(
                noc, scores_acc, biased_acc, unit.head * row_tiles + unit.row_tile, unit.half, tiles_l1);
            cbsel.reserve_back(top_k);
            moe_topk::select_unit<ET, top_k>(
                tiles_l1,
                unit.half,
                unit.head * num_experts,
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbsel.get_write_ptr()),
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(own_ids_l1),
                ids_row_words);
            asm volatile("fence" ::: "memory");
            cbsel.push_back(top_k);
        }
        cbids.wait_front(1);
        asm volatile("fence" ::: "memory");
        write_unit(start + p, cbids.get_read_ptr());
        cbids.pop_front(1);
        if (own) {
            write_unit(start + p + 1, own_ids_l1);
        }
    }
}

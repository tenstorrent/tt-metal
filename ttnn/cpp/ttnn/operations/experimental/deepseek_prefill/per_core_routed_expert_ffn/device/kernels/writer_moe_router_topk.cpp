// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// moe_router top-k, writer: per row tile (head h, row tile r) the rows t = 32 r + i < rows_per_head of the routing:
// the ids (from the reader) and the weights (column 0 of the compute kernel's top_k weight tiles, gathered here).
// Written as [H, T, top_k] ROW_MAJOR weights and ids (page h * T + t), or packed: one [H, T, 2 top_k] UINT32 TILE,
// ids in columns [0, top_k) and the weights' fp32 bits in [top_k, 2 top_k), one tile per row tile (rows past T: id
// 0xFFFFFFFF, weight 0).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t cb_ids = get_named_compile_time_arg_val("cb_ids");
    constexpr uint32_t cb_weights = get_named_compile_time_arg_val("cb_weights");
    constexpr uint32_t cb_rows = get_named_compile_time_arg_val("cb_rows");
    constexpr uint32_t top_k = get_named_compile_time_arg_val("top_k");
    constexpr uint32_t row_tiles = get_named_compile_time_arg_val("row_tiles");
    constexpr uint32_t rows_per_head = get_named_compile_time_arg_val("rows_per_head");
    constexpr uint32_t num_units = get_named_compile_time_arg_val("num_units");
    constexpr uint32_t num_cores = get_named_compile_time_arg_val("num_cores");
    constexpr uint32_t grid_y = get_named_compile_time_arg_val("grid_y");
    constexpr uint32_t ids_row_words = get_named_compile_time_arg_val("ids_row_words");
    constexpr bool packed = get_named_compile_time_arg_val("packed") != 0;

    constexpr auto weights_args = TensorAccessorArgs<0>();
    constexpr auto indices_args = TensorAccessorArgs<weights_args.next_compile_time_args_offset()>();
    constexpr uint32_t ROW_BYTES = top_k * 4;
    constexpr uint32_t PAGE_BYTES = get_named_compile_time_arg_val("page_bytes");  // aligned row page
    constexpr uint32_t TILE_BYTES = 4096;
    const auto weights_acc =
        TensorAccessor(weights_args, get_common_arg_val<uint32_t>(0), packed ? TILE_BYTES : PAGE_BYTES);
    const auto indices_acc = TensorAccessor(indices_args, get_common_arg_val<uint32_t>(1), PAGE_BYTES);

    Noc noc;
    CircularBuffer cbids(cb_ids), cbw(cb_weights), cbrows(cb_rows);
    cbrows.reserve_back(1);  // this kernel's own: the weight rows
    const uint32_t rows_l1 = cbrows.get_write_ptr();
    volatile tt_l1_ptr uint32_t* rows = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rows_l1);

    if constexpr (packed) {
        for (uint32_t i = 0; i < TILE_BYTES / 4; ++i) {
            rows[i] = 0;  // the unused columns
        }
    }

    const uint32_t me = get_absolute_logical_x() * grid_y + get_absolute_logical_y();
    constexpr uint32_t BASE = num_units / num_cores, REM = num_units % num_cores;
    const uint32_t count = BASE + (me < REM ? 1 : 0);
    const uint32_t start = me * BASE + (me < REM ? me : REM);

    for (uint32_t u = start; u < start + count; ++u) {
        const uint32_t h = u / row_tiles;
        const uint32_t t0 = (u - h * row_tiles) * 32;
        const uint32_t valid = rows_per_head - t0 < 32 ? rows_per_head - t0 : 32;
        cbids.wait_front(1);
        cbw.wait_front(top_k);
        asm volatile("fence" ::: "memory");  // Blackhole: drop stale L1 cache lines of the pages
        const uint32_t ids_l1 = cbids.get_read_ptr();
        volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbw.get_read_ptr());
        if constexpr (packed) {
            // tile [32 rows, 32 columns] of uint32: row i, column c at face (i / 16) * 2 + c / 16, word
            // (i % 16) * 16 + c % 16 of the face (256 words each)
            const auto at = [](uint32_t i, uint32_t c) {
                return ((i >> 4) * 2 + (c >> 4)) * 256 + (i & 15) * 16 + (c & 15);
            };
            const volatile tt_l1_ptr uint32_t* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ids_l1);
            for (uint32_t i = 0; i < 32; ++i) {
                for (uint32_t j = 0; j < top_k; ++j) {
                    rows[at(i, j)] = i < valid ? ids[i * ids_row_words + j] : 0xFFFFFFFFu;
                    rows[at(i, top_k + j)] = i < valid ? w[j * 1024 + (i >> 4) * 512 + (i & 15) * 16] : 0;
                }
            }
            asm volatile("fence" ::: "memory");
            noc.async_write(CoreLocalMem<uint32_t>(rows_l1), weights_acc, TILE_BYTES, {}, {.page_id = u});
            noc.async_write_barrier();
            cbids.pop_front(1);
            cbw.pop_front(top_k);
            continue;
        }
        for (uint32_t i = 0; i < valid; ++i) {
            for (uint32_t j = 0; j < top_k; ++j) {
                rows[i * ids_row_words + j] = w[j * 1024 + (i >> 4) * 512 + (i & 15) * 16];
            }
        }
        asm volatile("fence" ::: "memory");
        for (uint32_t i = 0; i < valid; ++i) {
            const uint32_t page = h * rows_per_head + t0 + i;
            noc.async_write(
                CoreLocalMem<uint32_t>(rows_l1 + i * ids_row_words * 4), weights_acc, ROW_BYTES, {}, {.page_id = page});
            noc.async_write(
                CoreLocalMem<uint32_t>(ids_l1 + i * ids_row_words * 4), indices_acc, ROW_BYTES, {}, {.page_id = page});
        }
        noc.async_write_barrier();
        cbids.pop_front(1);
        cbw.pop_front(top_k);
    }
}

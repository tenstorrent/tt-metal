// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Untilize of the rows IN USE of a sliced MoE layer's expert output (tt/hy4/shared_experts.py), reader. No fabric.
//
// The routed-expert op writes each local expert's rows into its region of a [cap, hidden] tile tensor; the regions
// are packed from row 0 (offset_cumsum), so the rows in use are [0, end of the last region). This kernel reads the
// chip's counts and region offsets, takes the tile rows in use U, splits every tile row into `tiles_per_row / block`
// column blocks of `block` tiles (a unit: one tile row's column block), gives this core the units
// [core * units / cores, (core + 1) * units / cores), tells the compute kernel (the unit count) and the writer (the
// first unit and the count) how many (one page each, pushed before any tile), and feeds the tiles `batch` at a time
// (one barrier a batch). With USE_COUNTS 0 the tile rows are all of them (cap_tile_rows).
//
// A page p of a DRAM-interleaved tensor is in bank p % 8 at (p / 8) * page.
//
// compile-time args: [cb_in, cb_param_compute, cb_param_writer, cb_scratch, tiles_per_row, batch, tile_bytes,
//                     cap_tile_rows, num_cores, local, experts_page, USE_COUNTS, block]
// runtime arg (per core): [core index];  common runtime args: [input, counts, region offsets, expert table] addresses

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_param_compute = get_compile_time_arg_val(1);
    constexpr uint32_t cb_param_writer = get_compile_time_arg_val(2);
    constexpr uint32_t cb_scratch = get_compile_time_arg_val(3);
    constexpr uint32_t tiles_per_row = get_compile_time_arg_val(4);
    constexpr uint32_t batch = get_compile_time_arg_val(5);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(6);
    constexpr uint32_t cap_tile_rows = get_compile_time_arg_val(7);
    constexpr uint32_t num_cores = get_compile_time_arg_val(8);
    constexpr uint32_t local = get_compile_time_arg_val(9);
    constexpr uint32_t experts_page = get_compile_time_arg_val(10);
    constexpr bool use_counts = get_compile_time_arg_val(11) != 0;
    constexpr uint32_t block = get_compile_time_arg_val(12);
    constexpr uint32_t blocks = tiles_per_row / block;
    constexpr uint32_t BANKS = 8;
    static_assert(block > 0 && tiles_per_row % block == 0 && block % batch == 0);
    static_assert(tile_bytes % 64 == 0 && experts_page % 64 == 0);

    const uint32_t core = get_arg_val<uint32_t>(0);
    const uint32_t in_addr = get_common_arg_val<uint32_t>(0);

    uint32_t tile_rows = cap_tile_rows;
    if constexpr (use_counts) {
        const uint32_t counts_addr = get_common_arg_val<uint32_t>(1);
        const uint32_t regions_addr = get_common_arg_val<uint32_t>(2);
        const uint32_t table_addr = get_common_arg_val<uint32_t>(3);
        // L1 scratch, 64-byte aligned: [counts page][region offsets page][expert table, first 64 bytes]
        const uint32_t l1 = (get_write_ptr(cb_scratch) + 63) & ~63u;
        noc_async_read(get_noc_addr_from_bank_id<true>(0, counts_addr), l1, experts_page);
        noc_async_read(get_noc_addr_from_bank_id<true>(0, regions_addr), l1 + experts_page, experts_page);
        noc_async_read(get_noc_addr_from_bank_id<true>(0, table_addr), l1 + 2 * experts_page, 64);
        noc_async_read_barrier();
        volatile tt_l1_ptr uint32_t* counts = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
        volatile tt_l1_ptr uint32_t* regions = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1 + experts_page);
        const uint32_t base = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1 + 2 * experts_page);
        uint32_t used = 0;  // rows
        if (base + local <= experts_page / 4) {
            for (uint32_t e = base; e < base + local; ++e) {
                const uint32_t n = counts[e];
                if (n != 0) {
                    const uint32_t end = regions[e] + ((n + 31) & ~31u);
                    if (end > used) {
                        used = end;
                    }
                }
            }
        }
        tile_rows = (used + 31) / 32;
        if (tile_rows > cap_tile_rows) {
            tile_rows = cap_tile_rows;
        }
    }
    const uint32_t units = tile_rows * blocks;
    const uint32_t u0 = core * units / num_cores;
    const uint32_t u1 = (core + 1) * units / num_cores;

    // the parameters, before any tile: the compute kernel and the writer wait for them first
    cb_reserve_back(cb_param_compute, 1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_param_compute)) = u1 - u0;
    cb_push_back(cb_param_compute, 1);
    cb_reserve_back(cb_param_writer, 1);
    volatile tt_l1_ptr uint32_t* pw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_param_writer));
    pw[0] = u0;
    pw[1] = u1 - u0;
    cb_push_back(cb_param_writer, 1);

    for (uint32_t u = u0; u < u1; ++u) {
        const uint32_t p0 = (u / blocks) * tiles_per_row + (u % blocks) * block;
        for (uint32_t first = 0; first < block; first += batch) {
            cb_reserve_back(cb_in, batch);
            const uint32_t l1 = get_write_ptr(cb_in);
            for (uint32_t j = 0; j < batch; ++j) {
                const uint32_t p = p0 + first + j;
                noc_async_read(
                    get_noc_addr_from_bank_id<true>(p % BANKS, in_addr + (p / BANKS) * tile_bytes),
                    l1 + j * tile_bytes,
                    tile_bytes);
            }
            noc_async_read_barrier();
            cb_push_back(cb_in, batch);
        }
    }
}

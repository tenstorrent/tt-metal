// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Outer-axis TILE repeat: each source tile is read once and written to every copy.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/core_local_mem.h"
#include "api/scratchpad.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    const uint32_t start_page = get_arg(args::start_page);
    const uint32_t num_pages = get_arg(args::num_pages);
    const uint32_t repetitions = get_arg(args::repetitions);

    constexpr uint32_t page_bytes = get_arg(args::page_bytes);
    constexpr uint32_t lower_pages = get_arg(args::lower_pages);
    constexpr uint32_t rep_dim_pages = get_arg(args::rep_dim_pages);
    constexpr uint32_t repeated_block = lower_pages * rep_dim_pages;

    const auto src = TensorAccessor(tensor::src);
    const auto dst = TensorAccessor(tensor::dst);

    Noc noc;
    // Same raw L1 view of the staging slot that main used, so the per-page NoC calls compile as on main.
    const CoreLocalMem<uint32_t> local = Scratchpad<uint32_t>(scratch::staging).local_mem();

    const uint32_t end_page = start_page + num_pages;
    for (uint32_t page = start_page; page < end_page; ++page) {
        noc.async_read(src, local, page_bytes, {.page_id = page, .offset_bytes = 0}, {.offset_bytes = 0});
        noc.async_read_barrier();

        const uint32_t higher = page / repeated_block;
        const uint32_t within = page - higher * repeated_block;
        const uint32_t output_base = higher * repeated_block * repetitions + within;
        for (uint32_t copy = 0; copy < repetitions; ++copy) {
            noc.async_write(
                local,
                dst,
                page_bytes,
                {.offset_bytes = 0},
                {.page_id = output_base + copy * repeated_block, .offset_bytes = 0});
        }
        // The next read overwrites the slot, so the writes must have left it, but need not have landed.
        noc.async_writes_flushed();
    }
    noc.async_write_barrier();
}

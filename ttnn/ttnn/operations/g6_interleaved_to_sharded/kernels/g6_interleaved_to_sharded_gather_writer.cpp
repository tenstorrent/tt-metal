// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Gather path, writer half: drains this core's input pages from cb_pages (the reader's CB, or the
// compute kernel's converted tiles) block by block and writes each into the sharded output through
// the output's TensorAccessor, which maps an output page id to its shard core (L1) or DRAM bank.
//
// Input page u becomes output pages u * chunks_per_page + j, j < chunks_per_page:
//   - TILE, and ROW_MAJOR height shards: one chunk, the whole page;
//   - ROW_MAJOR width/block shards: the stick is cut into shard-width chunks (the output page is the
//     shard-width stick), the last chunk holding the rest of the row.
// When a chunk's offset inside the stick is not congruent with the destination's alignment, the
// chunk is first moved to an aligned staging slot (cb_staging), so source and destination agree.
//
// Raw NoC writes instead of a kernel_lib helper: no dataflow helper writes CB pages to a sharded
// TensorAccessor with a page split.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_pages = get_compile_time_arg_val(0);
    constexpr uint32_t slot_bytes = get_compile_time_arg_val(1);  // CB slot stride (one input page)
    constexpr uint32_t block_pages = get_compile_time_arg_val(2);
    constexpr uint32_t chunks_per_page = get_compile_time_arg_val(3);
    constexpr uint32_t chunk_bytes = get_compile_time_arg_val(4);       // bytes written per full chunk
    constexpr uint32_t last_chunk_bytes = get_compile_time_arg_val(5);  // bytes written for the last chunk
    constexpr uint32_t out_page_bytes = get_compile_time_arg_val(6);    // aligned output page
    constexpr uint32_t cb_staging = get_compile_time_arg_val(7);
    constexpr uint32_t staging = get_compile_time_arg_val(8);  // 1: realign chunks through cb_staging
    constexpr auto output_args = TensorAccessorArgs<9>();

    const uint32_t output_base = get_common_arg_val<uint32_t>(0);
    const uint32_t first_page = get_arg_val<uint32_t>(0);
    const uint32_t num_pages = get_arg_val<uint32_t>(1);

    const auto output = TensorAccessor(output_args, output_base, out_page_bytes);

    [[maybe_unused]] uint32_t staging_addr = 0;
    if constexpr (staging) {
        cb_reserve_back(cb_staging, 1);
        staging_addr = get_write_ptr(cb_staging);
    }

    uint32_t page = first_page;
    const uint32_t end_page = first_page + num_pages;
    while (page < end_page) {
        const uint32_t pages = (end_page - page < block_pages) ? end_page - page : block_pages;
        cb_wait_front(cb_pages, pages);
        uint32_t slot_addr = get_read_ptr(cb_pages);
        for (uint32_t k = 0; k < pages; ++k) {
            uint32_t out_page = (page + k) * chunks_per_page;
            uint32_t src = slot_addr;
            for (uint32_t j = 0; j < chunks_per_page; ++j) {
                const uint32_t bytes = (j + 1 == chunks_per_page) ? last_chunk_bytes : chunk_bytes;
                if constexpr (staging) {
                    // Byte copy of one shard-width chunk into an aligned slot; only for strides the
                    // destination alignment does not divide, never on the TILE path.
                    noc_async_write_barrier();
                    volatile tt_l1_ptr uint8_t* from = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(src);
                    volatile tt_l1_ptr uint8_t* to = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(staging_addr);
                    for (uint32_t b = 0; b < bytes; ++b) {
                        to[b] = from[b];
                    }
                    noc_async_write(staging_addr, output.get_noc_addr(out_page), bytes);
                } else {
                    noc_async_write(src, output.get_noc_addr(out_page), bytes);
                }
                src += chunk_bytes;
                ++out_page;
            }
            slot_addr += slot_bytes;
        }
        // The slots are reused by the producer after the pop: every write must have left L1.
        noc_async_writes_flushed();
        cb_pop_front(cb_pages, pages);
        page += pages;
    }
    noc_async_write_barrier();
}

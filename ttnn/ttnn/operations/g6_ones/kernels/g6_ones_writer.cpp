// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_ones writer (BRISC / NoC1) — the op's only kernel.
//
//   make_ones_source():  fill cb_ones_source (source_pages * source_bytes) with one_word, once.
//   store_block(b):      write block_pages consecutive output pages from that source,
//                        one noc_async_write_barrier per block.
//
// cb_ones_source is a writer-private scratch region: produced (RISC stores) and consumed
// (NoC write source) by this kernel only; no reserve/push/wait/pop.
// store_block uses the raw dataflow API: no kernel_lib helper writes pages to DRAM.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"

void kernel_main() {
    constexpr uint32_t cb_ones_source = get_compile_time_arg_val(0);
    constexpr uint32_t one_word = get_compile_time_arg_val(1);
    constexpr uint32_t page_size_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t source_bytes = get_compile_time_arg_val(3);
    constexpr uint32_t source_pages = get_compile_time_arg_val(4);
    constexpr auto out_args = TensorAccessorArgs<5>();

    const uint32_t dst_addr = get_arg_val<uint32_t>(0);
    const uint32_t start_page = get_arg_val<uint32_t>(1);
    const uint32_t block_pages = get_arg_val<uint32_t>(2);
    const uint32_t num_blocks_this_core = get_arg_val<uint32_t>(3);
    const uint32_t last_block_pages = get_arg_val<uint32_t>(4);

    // Address with the aligned slot stride (source_bytes): an RM row page may be shorter than its
    // bank slot, so the logical page size is only the write length, never the stride.
    const auto out_accessor = TensorAccessor(out_args, dst_addr, source_bytes);

    // ---- make_ones_source ----
    const uint32_t src_addr = get_write_ptr(cb_ones_source);
    constexpr uint32_t fill_bytes = source_pages * source_bytes;
    dataflow_kernel_lib::fill_l1_range<4>(src_addr, fill_bytes, one_word);
    // Read back the last stored word through a volatile pointer so the RISC stores have
    // landed in L1 before the NoC engine reads the region (design risk K2).
    {
        volatile tt_l1_ptr uint32_t* last =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src_addr + fill_bytes - sizeof(uint32_t));
        while (*last != one_word) {
        }
    }

    // ---- store_block × num_blocks_this_core ----
    uint32_t page_id = start_page;
    for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {
        const uint32_t pages_this_block = (block_idx + 1 == num_blocks_this_core) ? last_block_pages : block_pages;
        for (uint32_t p = 0; p < pages_this_block; ++p) {
            noc_async_write_page(page_id, out_accessor, src_addr, page_size_bytes);
            ++page_id;
        }
        noc_async_write_barrier();
    }
}

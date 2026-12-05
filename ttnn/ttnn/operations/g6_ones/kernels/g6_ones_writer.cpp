// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_ones writer (BRISC / NoC1) — the op's only kernel.
//
//   make_ones_source():  fill cb_ones_source with one_word, once: write_chunk_bytes when the
//                        chunk is smaller than a page slot, else source_pages * source_bytes.
//   store_block(b):      write block_pages output pages (the core's contiguous range, optionally
//                        rotated by bank_stagger); each page is ceil(page / write_chunk) NoC
//                        writes from the same source. One completion barrier per block (ack
//                        barrier, or posted flush with posted_writes).
//
// cb_ones_source is a writer-private scratch region: produced (RISC stores) and consumed
// (NoC write source) by this kernel only; no reserve/push/wait/pop.
// store_block uses the raw dataflow API: no kernel_lib helper writes pages to DRAM.
//
// Helper substitution: the fill uses a local 8-way unrolled store loop instead of
// dataflow_kernel_lib::fill_l1_range<4>. The helper issues one volatile store per loop iteration
// with no unrolling; on c3 (1-2 pages per core) that fill sits on the critical path ahead of every
// write and measured ~0.2-0.4 us slower per 4 KB than the unrolled loop. The unrolled loop needs
// n_bytes % 32 == 0, which the DRAM-aligned slot / chunk sizes guarantee (static_assert below).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

FORCE_INLINE void fill_words_unrolled8(uint32_t addr, uint32_t n_bytes, uint32_t word) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    volatile tt_l1_ptr uint32_t* const end = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr + n_bytes);
    for (; p < end; p += 8) {
        p[0] = word;
        p[1] = word;
        p[2] = word;
        p[3] = word;
        p[4] = word;
        p[5] = word;
        p[6] = word;
        p[7] = word;
    }
}

void kernel_main() {
    constexpr uint32_t cb_ones_source = get_compile_time_arg_val(0);
    constexpr uint32_t one_word = get_compile_time_arg_val(1);
    constexpr uint32_t page_size_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t source_bytes = get_compile_time_arg_val(3);
    constexpr uint32_t source_pages = get_compile_time_arg_val(4);
    constexpr uint32_t write_chunk_bytes = get_compile_time_arg_val(5);
    constexpr bool posted_writes = get_compile_time_arg_val(6) != 0;
    constexpr bool bank_stagger = get_compile_time_arg_val(7) != 0;
    constexpr auto out_args = TensorAccessorArgs<8>();

    const uint32_t dst_addr = get_arg_val<uint32_t>(0);
    const uint32_t start_page = get_arg_val<uint32_t>(1);
    const uint32_t block_pages = get_arg_val<uint32_t>(2);
    const uint32_t num_blocks_this_core = get_arg_val<uint32_t>(3);
    const uint32_t last_block_pages = get_arg_val<uint32_t>(4);
    const uint32_t core_idx = get_arg_val<uint32_t>(5);

    // Address with the aligned slot stride (source_bytes): an RM row page may be shorter than its
    // bank slot, so the logical page size is only the write length, never the stride.
    const auto out_accessor = TensorAccessor(out_args, dst_addr, source_bytes);

    // ---- make_ones_source ----
    const uint32_t src_addr = get_write_ptr(cb_ones_source);
    constexpr uint32_t fill_bytes =
        (write_chunk_bytes < source_bytes) ? write_chunk_bytes : source_pages * source_bytes;
    static_assert(fill_bytes % 32 == 0, "fill must be whole 32 B groups (DRAM-aligned slot/chunk)");
    fill_words_unrolled8(src_addr, fill_bytes, one_word);
    // Read back the last stored word through a volatile pointer so the RISC stores have
    // landed in L1 before the NoC engine reads the region (design risk K2).
    {
        volatile tt_l1_ptr uint32_t* last =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src_addr + fill_bytes - sizeof(uint32_t));
        while (*last != one_word) {
        }
    }

    // ---- store_block × num_blocks_this_core ----
    // Walk index w in [0, core_pages) maps to page start_page + (w + rotation) % core_pages.
    const uint32_t core_pages = (num_blocks_this_core - 1) * block_pages + last_block_pages;
    uint32_t offset = bank_stagger ? (core_idx % core_pages) : 0;
    for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {
        const uint32_t pages_this_block = (block_idx + 1 == num_blocks_this_core) ? last_block_pages : block_pages;
        for (uint32_t p = 0; p < pages_this_block; ++p) {
            const uint32_t page_id = start_page + offset;
            // One write when write_chunk_bytes >= page_size_bytes (compile-time single iteration).
            for (uint32_t byte_off = 0; byte_off < page_size_bytes; byte_off += write_chunk_bytes) {
                const uint32_t remaining = page_size_bytes - byte_off;
                noc_async_write_page<decltype(out_accessor), true, posted_writes>(
                    page_id,
                    out_accessor,
                    src_addr,
                    remaining < write_chunk_bytes ? remaining : write_chunk_bytes,
                    byte_off);
            }
            if (++offset == core_pages) {
                offset = 0;
            }
        }
        // Completion point per block (BB-03): every write acked; with posted writes, every
        // write has departed this core's NoC interface.
        if constexpr (posted_writes) {
            noc_async_posted_writes_flushed();
        } else {
            noc_async_write_barrier();
        }
    }
}

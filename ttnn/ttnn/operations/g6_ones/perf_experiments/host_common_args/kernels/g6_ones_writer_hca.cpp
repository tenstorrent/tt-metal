// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// host_common_args experiment copy (perf_experiments/host_common_args): dst_addr is a common
// runtime arg; with derive_in_kernel the per-core work range comes from the core's relative
// logical coordinates and compile-time split constants, so the program has no per-core runtime
// args and a program-cache hit patches one value per kernel on the host.
//
// g6_ones writer — the op's only kernel source. One instance per data-movement RISC in use:
// writer 0 on BRISC / NoC1 always; writer 1 on NCRISC / NoC0 when num_writers == 2.
//
//   make_ones_source():  fill this writer's private region of cb_ones_source (fill_bytes of
//                        one_word, at writer_id * fill_bytes), once.
//   store_block(b):      write the writer's share of the core's walk (block_pages pages per block).
//                        The core's work is core_pages pages x units_per_page write units of
//                        unit_bytes; writer w owns the contiguous unit range
//                        [w * U / num_writers, (w + 1) * U / num_writers). Consecutive units that
//                        are contiguous in DRAM (same page, or the next page of the walk is the
//                        next row of the same bank: page + NUM_DRAM_BANKS, page == slot) are
//                        coalesced into one NoC write of up to fill_bytes (the source size).
//                        One completion barrier per block.
//
// Walk order: walk index w -> page. Linear (bank_major = 0): start_page + (w + rotation) % core_pages.
// Bank-major (R-bankrun): the walk index q = start_page + w enumerates pages bank by bank
// (bank 0 rows 0.., bank 1 rows 0.., ...), so a core's range is long runs of same-bank pages that
// are contiguous in that bank and go out as single long writes.
//
// cb_ones_source is a writer-private scratch region: produced (RISC stores) and consumed (NoC
// write source) by the same kernel instance; the two instances use disjoint regions; no
// reserve/push/wait/pop. Writes use the raw dataflow API: no kernel_lib helper writes pages to DRAM.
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

// Bank-major walk index q -> page id. Banks 0..rem-1 hold full+1 pages, the rest hold full.
template <uint32_t num_pages_total>
FORCE_INLINE uint32_t bank_major_page(uint32_t q) {
    constexpr uint32_t full = num_pages_total / NUM_DRAM_BANKS;
    constexpr uint32_t rem = num_pages_total % NUM_DRAM_BANKS;
    constexpr uint32_t big = rem * (full + 1);
    uint32_t bank, row;
    if (q < big) {
        bank = q / (full + 1);
        row = q - bank * (full + 1);
    } else {
        const uint32_t q2 = q - big;
        bank = rem + q2 / full;
        row = q2 - (bank - rem) * full;
    }
    return row * NUM_DRAM_BANKS + bank;
}

void kernel_main() {
    constexpr uint32_t cb_ones_source = get_compile_time_arg_val(0);
    constexpr uint32_t one_word = get_compile_time_arg_val(1);
    constexpr uint32_t page_size_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t source_bytes = get_compile_time_arg_val(3);  // bank-slot stride of one page
    constexpr uint32_t fill_bytes = get_compile_time_arg_val(4);    // this writer's source region
    constexpr uint32_t unit_bytes = get_compile_time_arg_val(5);    // write unit (chunk, <= page)
    constexpr bool posted_writes = get_compile_time_arg_val(6) != 0;
    constexpr bool bank_stagger = get_compile_time_arg_val(7) != 0;
    constexpr bool bank_major = get_compile_time_arg_val(8) != 0;
    constexpr uint32_t num_pages_total = get_compile_time_arg_val(9);
    constexpr uint32_t writer_id = get_compile_time_arg_val(10);
    constexpr uint32_t num_writers = get_compile_time_arg_val(11);
    // host_common_args: per-core work derived in-kernel (derive_in_kernel) or read from per-core args.
    constexpr bool derive_in_kernel = get_compile_time_arg_val(12) != 0;
    constexpr uint32_t grid_x = get_compile_time_arg_val(13);
    constexpr uint32_t n_g1 = get_compile_time_arg_val(14);  // first n_g1 row-major cores own pages_g1
    constexpr uint32_t pages_g1 = get_compile_time_arg_val(15);
    constexpr uint32_t pages_g2 = get_compile_time_arg_val(16);         // the remaining cores own pages_g2
    constexpr uint32_t max_block_pages = get_compile_time_arg_val(17);  // 0 = whole core range
    constexpr auto out_args = TensorAccessorArgs<18>();

    constexpr uint32_t units_per_page = (page_size_bytes + unit_bytes - 1) / unit_bytes;
    // Pages of the walk may merge into one write only if a page fills its whole bank slot.
    constexpr bool pages_can_merge = page_size_bytes == source_bytes && fill_bytes > page_size_bytes;
    static_assert(fill_bytes % 32 == 0, "fill must be whole 32 B groups (DRAM-aligned slot/chunk)");
    static_assert(fill_bytes >= unit_bytes, "source must hold one write unit");

    // dst_addr is the only per-call value: one common runtime arg shared by every core.
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(0);
    uint32_t start_page, block_pages, num_blocks_this_core, last_block_pages, core_idx;
    if constexpr (derive_in_kernel) {
        // Same split as ttnn.split_work_to_cores(num_cores_to_corerangeset(n, grid, row_wise=True)):
        // core index = row-major position from (0, 0); the first n_g1 cores take pages_g1 pages.
        core_idx = static_cast<uint32_t>(get_relative_logical_y()) * grid_x + get_relative_logical_x();
        uint32_t core_pages;
        if (core_idx < n_g1) {
            core_pages = pages_g1;
            start_page = core_idx * pages_g1;
        } else {
            core_pages = pages_g2;
            start_page = n_g1 * pages_g1 + (core_idx - n_g1) * pages_g2;
        }
        if constexpr (max_block_pages == 0) {
            block_pages = core_pages;
            num_blocks_this_core = 1;
            last_block_pages = core_pages;
        } else {
            block_pages = max_block_pages > core_pages ? core_pages : max_block_pages;
            num_blocks_this_core = (core_pages + block_pages - 1) / block_pages;
            last_block_pages = core_pages - (num_blocks_this_core - 1) * block_pages;
        }
    } else {
        start_page = get_arg_val<uint32_t>(0);
        block_pages = get_arg_val<uint32_t>(1);
        num_blocks_this_core = get_arg_val<uint32_t>(2);
        last_block_pages = get_arg_val<uint32_t>(3);
        core_idx = get_arg_val<uint32_t>(4);
    }

    // Address with the aligned slot stride (source_bytes): an RM row page may be shorter than its
    // bank slot, so the logical page size is only the write length, never the stride.
    const auto out_accessor = TensorAccessor(out_args, dst_addr, source_bytes);

    // ---- make_ones_source ----
    const uint32_t src_addr = get_write_ptr(cb_ones_source) + writer_id * fill_bytes;
    {
        DeviceZoneScopedN("writer_fill");
        fill_words_unrolled8(src_addr, fill_bytes, one_word);
        // Read back the last stored word through a volatile pointer so the RISC stores have
        // landed in L1 before the NoC engine reads the region (design risk K2).
        volatile tt_l1_ptr uint32_t* last =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src_addr + fill_bytes - sizeof(uint32_t));
        while (*last != one_word) {
        }
    }

    // ---- store_block over this writer's unit range ----
    DeviceZoneScopedN("writer_write");
    const uint32_t core_pages = (num_blocks_this_core - 1) * block_pages + last_block_pages;
    const uint32_t rotation = (bank_stagger && !bank_major) ? (core_idx % core_pages) : 0;
    auto page_of = [&](uint32_t w) -> uint32_t {
        if constexpr (bank_major) {
            return bank_major_page<num_pages_total>(start_page + w);
        } else {
            uint32_t r = w + rotation;
            return start_page + (r >= core_pages ? r - core_pages : r);
        }
    };
    const uint32_t core_units = core_pages * units_per_page;
    const uint32_t block_units = block_pages * units_per_page;
    const uint32_t u_end = (writer_id + 1) * core_units / num_writers;
    uint32_t u = writer_id * core_units / num_writers;
    uint32_t w = u / units_per_page;
    uint32_t c = u - w * units_per_page;
    uint32_t page = page_of(w);
    while (u < u_end) {
        const uint32_t off = c * unit_bytes;
        const uint64_t dst = out_accessor.get_noc_addr(page, off);
        uint32_t bytes = (page_size_bytes - off < unit_bytes) ? page_size_bytes - off : unit_bytes;
        // advance one unit
        ++u;
        if (++c == units_per_page) {
            c = 0;
            ++w;
            if (u < u_end) {
                const uint32_t next = page_of(w);
                if constexpr (pages_can_merge) {
                    // coalesce whole following pages while bank-contiguous and the source holds them
                    uint32_t cur = page;
                    uint32_t nxt = next;
                    while (nxt == cur + NUM_DRAM_BANKS && bytes + page_size_bytes <= fill_bytes && u < u_end &&
                           (u % block_units) != 0 && units_per_page == 1) {
                        bytes += page_size_bytes;
                        ++u;
                        ++w;
                        cur = nxt;
                        nxt = (u < u_end) ? page_of(w) : 0;
                    }
                    page = nxt;
                } else {
                    page = next;
                }
            }
        }
        noc_async_write<NOC_MAX_BURST_SIZE + 1, true, posted_writes>(src_addr, dst, bytes);
        // Completion point per block (BB-03): every write acked; with posted writes, every
        // write has departed this core's NoC interface.
        if (u == u_end || (u % block_units) == 0) {
            DeviceZoneScopedN("writer_barrier");
            if constexpr (posted_writes) {
                noc_async_posted_writes_flushed();
            } else {
                noc_async_write_barrier();
            }
        }
    }
}

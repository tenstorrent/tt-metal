// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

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
// Address modes (Refinement 5): the "page" of the walk is mapped to a destination by addr_mode:
//   0 (interleaved, DRAM or L1): page id -> TensorAccessor (bank-interleaved), work split over the grid.
//   1 (DRAM-sharded / ND-sharded DRAM): the buffer is region_pages slots of stride_bytes at dst_addr in
//     each DRAM bank of the shard grid; walk page p -> bank bank_ids[p / region_pages], slot
//     p % region_pages. Every slot of each bank's allocation is filled (shard padding included).
//   2 (L1-sharded / ND-sharded L1): each core of the shard grid fills its own resident region
//     (region_pages slots at dst_addr in its own L1) — no work split, no remote bank.
// Pattern: every slot is head_bytes of head_word followed by one_word (head_bytes = 64 B of shared
// exponents for bfloat8_b / bfloat4_b tiles, 0 otherwise).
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
// n_bytes % 4 == 0; a tail shorter than 32 B is stored word by word.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

FORCE_INLINE void fill_words_unrolled8(uint32_t addr, uint32_t n_bytes, uint32_t word) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    volatile tt_l1_ptr uint32_t* const end8 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr + (n_bytes & ~31u));
    volatile tt_l1_ptr uint32_t* const end = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr + n_bytes);
    for (; p < end8; p += 8) {
        p[0] = word;
        p[1] = word;
        p[2] = word;
        p[3] = word;
        p[4] = word;
        p[5] = word;
        p[6] = word;
        p[7] = word;
    }
    for (; p < end; ++p) {
        *p = word;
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

constexpr uint32_t ADDR_ACCESSOR = 0;
constexpr uint32_t ADDR_DRAM_REGION = 1;
constexpr uint32_t ADDR_LOCAL_REGION = 2;

void kernel_main() {
    constexpr uint32_t cb_ones_source = get_compile_time_arg_val(0);
    constexpr uint32_t one_word = get_compile_time_arg_val(1);
    constexpr uint32_t head_bytes = get_compile_time_arg_val(2);  // per slot (bfp exponent section)
    constexpr uint32_t head_word = get_compile_time_arg_val(3);
    constexpr uint32_t page_size_bytes = get_compile_time_arg_val(4);  // write length of one page
    constexpr uint32_t stride_bytes = get_compile_time_arg_val(5);     // address stride of one page
    constexpr uint32_t fill_bytes = get_compile_time_arg_val(6);       // this writer's source region
    constexpr uint32_t unit_bytes = get_compile_time_arg_val(7);       // write unit (chunk, <= page)
    constexpr bool posted_writes = get_compile_time_arg_val(8) != 0;
    constexpr bool bank_stagger = get_compile_time_arg_val(9) != 0;
    constexpr bool bank_major = get_compile_time_arg_val(10) != 0;
    constexpr uint32_t num_pages_total = get_compile_time_arg_val(11);
    constexpr uint32_t writer_id = get_compile_time_arg_val(12);
    constexpr uint32_t num_writers = get_compile_time_arg_val(13);
    // Work split (no per-core runtime args): every core derives its page range from its logical
    // coordinates and these constants of ttnn.split_work_to_cores(row_wise=True).
    constexpr uint32_t grid_x = get_compile_time_arg_val(14);
    constexpr uint32_t n_g1 = get_compile_time_arg_val(15);  // first n_g1 row-major cores own pages_g1
    constexpr uint32_t pages_g1 = get_compile_time_arg_val(16);
    constexpr uint32_t pages_g2 = get_compile_time_arg_val(17);         // the remaining cores own pages_g2
    constexpr uint32_t max_block_pages = get_compile_time_arg_val(18);  // 0 = whole core range
    constexpr uint32_t addr_mode = get_compile_time_arg_val(19);
    constexpr uint32_t merge_kind = get_compile_time_arg_val(20);    // 0 none, 1 DRAM-interleaved rows, 2 region
    constexpr uint32_t region_pages = get_compile_time_arg_val(21);  // slots per bank region (modes 1, 2)
    constexpr uint32_t num_region_banks = get_compile_time_arg_val(22);
    constexpr uint32_t bank_ids_offset = 23;  // num_region_banks DRAM bank ids (mode 1)
    constexpr auto out_args = TensorAccessorArgs<bank_ids_offset + num_region_banks>();

    constexpr uint32_t units_per_page = (page_size_bytes + unit_bytes - 1) / unit_bytes;
    // Pages of the walk may merge into one write only if a page fills its whole stride.
    constexpr bool pages_can_merge = merge_kind != 0 && page_size_bytes == stride_bytes && fill_bytes > page_size_bytes;
    static_assert(fill_bytes % 4 == 0, "fill must be whole words");
    static_assert(fill_bytes >= unit_bytes, "source must hold one write unit");
    static_assert(head_bytes == 0 || fill_bytes % stride_bytes == 0, "patterned source must be whole slots");

    // dst_addr is the only per-call value: one common runtime arg shared by every core.
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(0);
    uint32_t start_page, core_pages;
    uint32_t core_idx = 0;
    if constexpr (addr_mode == ADDR_LOCAL_REGION) {
        // Every shard core fills its own whole resident region.
        start_page = 0;
        core_pages = region_pages;
    } else {
        // Same split as ttnn.split_work_to_cores(num_cores_to_corerangeset(n, grid, row_wise=True)):
        // core index = row-major position from (0, 0); the first n_g1 cores take pages_g1 pages each.
        core_idx = static_cast<uint32_t>(get_relative_logical_y()) * grid_x + get_relative_logical_x();
        if (core_idx < n_g1) {
            core_pages = pages_g1;
            start_page = core_idx * pages_g1;
        } else {
            core_pages = pages_g2;
            start_page = n_g1 * pages_g1 + (core_idx - n_g1) * pages_g2;
        }
    }
    uint32_t block_pages = core_pages;
    if constexpr (max_block_pages != 0) {
        block_pages = max_block_pages > core_pages ? core_pages : max_block_pages;
    }

    // Address with the aligned stride: an RM row page may be shorter than its bank slot, so the
    // logical page size is only the write length, never the stride.
    const auto out_accessor = TensorAccessor(out_args, dst_addr, stride_bytes);
    auto dst_of = [&](uint32_t page, uint32_t off) -> uint64_t {
        if constexpr (addr_mode == ADDR_ACCESSOR) {
            return out_accessor.get_noc_addr(page, off);
        } else if constexpr (addr_mode == ADDR_DRAM_REGION) {
            const uint32_t b = page / region_pages;
            const uint32_t slot = page - b * region_pages;
            return get_noc_addr_from_bank_id<true>(
                kernel_compile_time_args[bank_ids_offset + b], dst_addr + slot * stride_bytes + off);
        } else {
            return get_noc_addr(dst_addr + page * stride_bytes + off);
        }
    };
    // nxt directly follows cur in the destination address space.
    auto contiguous = [&](uint32_t cur, uint32_t nxt) -> bool {
        if constexpr (merge_kind == 1) {
            return nxt == cur + NUM_DRAM_BANKS;
        } else if constexpr (merge_kind == 2) {
            return nxt == cur + 1 && (nxt % region_pages) != 0;
        } else {
            return false;
        }
    };

    // ---- make_ones_source ----
    const uint32_t src_addr = get_write_ptr(cb_ones_source) + writer_id * fill_bytes;
    {
        DeviceZoneScopedN("writer_fill");
        if constexpr (head_bytes == 0) {
            fill_words_unrolled8(src_addr, fill_bytes, one_word);
        } else {
            for (uint32_t slot = src_addr; slot < src_addr + fill_bytes; slot += stride_bytes) {
                fill_words_unrolled8(slot, head_bytes, head_word);
                fill_words_unrolled8(slot + head_bytes, stride_bytes - head_bytes, one_word);
            }
        }
        // Read back the last stored word through a volatile pointer so the RISC stores have
        // landed in L1 before the NoC engine reads the region (design risk K2).
        volatile tt_l1_ptr uint32_t* last =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src_addr + fill_bytes - sizeof(uint32_t));
        while (*last != one_word) {
        }
    }

    // ---- store_block over this writer's unit range ----
    DeviceZoneScopedN("writer_write");
    const uint32_t rotation = (bank_stagger && !bank_major && addr_mode == ADDR_ACCESSOR) ? (core_idx % core_pages) : 0;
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
        const uint64_t dst = dst_of(page, off);
        uint32_t bytes = (page_size_bytes - off < unit_bytes) ? page_size_bytes - off : unit_bytes;
        // advance one unit
        ++u;
        if (++c == units_per_page) {
            c = 0;
            ++w;
            if (u < u_end) {
                const uint32_t next = page_of(w);
                if constexpr (pages_can_merge) {
                    // coalesce whole following pages while contiguous and the source holds them
                    uint32_t cur = page;
                    uint32_t nxt = next;
                    while (contiguous(cur, nxt) && bytes + page_size_bytes <= fill_bytes && u < u_end &&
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

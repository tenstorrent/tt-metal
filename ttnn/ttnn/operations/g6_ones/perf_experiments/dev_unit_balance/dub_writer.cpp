// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// dev_unit_balance experiment: g6_ones writer with a UNIT-granular work split.
//
// The output is T = num_pages * units_per_page write units of unit_bytes (the last unit of a page
// is page_size - off bytes, so RM pages shorter than their slot are written at logical length).
// Core k (row-wise logical index y * grid_x + x, derived in-kernel: no per-core table) owns
//   order 0 (contiguous): units [k*T/N, (k+1)*T/N)           -- ranges may cross page boundaries
//   order 1 (strided):    units k, k+N, k+2N, ...             -- concurrent writes sweep all banks
//   order 3 (page split, heavy cores first = split_work_to_cores), order 4 (page split, floor(k*P/N)),
//   order 5 (order 3 with core index reversed: heavy cores on the last rows)
//   order 2 (noc parity): writer w writes only pages of parity w^flip, unit-split over the N cores
// and writer w (0 = BRISC/NoC1, 1 = NCRISC/NoC0) takes the contiguous half [w*C/W, (w+1)*C/W) of the
// core's C units. Every unit belongs to exactly one (core, writer) -> every byte written once.
// One write barrier at the end. Only RT arg: dst_addr.
//
// No kernel_lib helper writes pages to DRAM (raw noc_async_write, as in the op). The fill uses the
// op's 8-way unrolled store loop instead of dataflow_kernel_lib::fill_l1_range<4> (same reason as
// the op: helper is one store per iteration, measured slower on the critical path).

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
    constexpr uint32_t source_bytes = get_compile_time_arg_val(3);  // bank-slot stride of one page
    constexpr uint32_t fill_bytes = get_compile_time_arg_val(4);    // this writer's source region
    constexpr uint32_t unit_bytes = get_compile_time_arg_val(5);    // write unit (<= page slot)
    constexpr uint32_t num_pages_total = get_compile_time_arg_val(6);
    constexpr uint32_t writer_id = get_compile_time_arg_val(7);
    constexpr uint32_t num_writers = get_compile_time_arg_val(8);
    constexpr uint32_t num_cores = get_compile_time_arg_val(9);
    constexpr uint32_t grid_x = get_compile_time_arg_val(10);
    constexpr uint32_t order = get_compile_time_arg_val(11);
    constexpr uint32_t parity_flip = get_compile_time_arg_val(12);
    constexpr auto out_args = TensorAccessorArgs<13>();

    constexpr uint32_t units_per_page = (page_size_bytes + unit_bytes - 1) / unit_bytes;
    constexpr uint64_t total_units = (uint64_t)num_pages_total * units_per_page;
    static_assert(fill_bytes % 32 == 0, "fill must be whole 32 B groups");
    static_assert(fill_bytes >= unit_bytes, "source must hold one write unit");

    const uint32_t dst_addr = get_arg_val<uint32_t>(0);
    const uint32_t k = (uint32_t)get_absolute_logical_y() * grid_x + (uint32_t)get_absolute_logical_x();

    const auto out_accessor = TensorAccessor(out_args, dst_addr, source_bytes);

    // ---- make_ones_source ----
    const uint32_t src_addr = get_write_ptr(cb_ones_source) + writer_id * fill_bytes;
    {
        DeviceZoneScopedN("writer_fill");
        fill_words_unrolled8(src_addr, fill_bytes, one_word);
        volatile tt_l1_ptr uint32_t* last =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src_addr + fill_bytes - sizeof(uint32_t));
        while (*last != one_word) {
        }
    }

    DeviceZoneScopedN("writer_write");
    const uint32_t k_core = k;
    if constexpr (order == 0 || order == 3 || order == 4 || order == 5) {
        uint32_t core_lo, core_hi;
        if constexpr (order == 0) {  // unit-granular, even
            core_lo = (uint32_t)((uint64_t)k * total_units / num_cores);
            core_hi = (uint32_t)((uint64_t)(k + 1) * total_units / num_cores);
        } else if constexpr (order == 3 || order == 5) {  // page-granular, heavy cores first (= split_work_to_cores)
            constexpr uint32_t q = num_pages_total / num_cores;
            constexpr uint32_t rem = num_pages_total % num_cores;
            const uint32_t k = (order == 5) ? num_cores - 1 - k_core : k_core;  // 5: heavy cores last (reversed)
            const uint32_t p0 = (k < rem) ? k * (q + 1) : rem * (q + 1) + (k - rem) * q;
            const uint32_t pc = (k < rem) ? q + 1 : q;
            core_lo = p0 * units_per_page;
            core_hi = (p0 + pc) * units_per_page;
        } else {  // page-granular, heavy cores spread (floor(k*P/N))
            core_lo = (uint32_t)((uint64_t)k * num_pages_total / num_cores) * units_per_page;
            core_hi = (uint32_t)((uint64_t)(k + 1) * num_pages_total / num_cores) * units_per_page;
        }
        const uint32_t cnt = core_hi - core_lo;
        uint32_t u = core_lo + writer_id * cnt / num_writers;
        const uint32_t u_end = core_lo + (writer_id + 1) * cnt / num_writers;
        if (u < u_end) {
            uint32_t page = u / units_per_page;
            uint32_t off = (u - page * units_per_page) * unit_bytes;
            for (; u < u_end; ++u) {
                const uint32_t bytes = (page_size_bytes - off < unit_bytes) ? page_size_bytes - off : unit_bytes;
                noc_async_write<NOC_MAX_BURST_SIZE + 1, true, false>(
                    src_addr, out_accessor.get_noc_addr(page, off), bytes);
                off += unit_bytes;
                if (off >= page_size_bytes) {
                    off = 0;
                    ++page;
                }
            }
        }
    } else if constexpr (order == 2) {
        // NoC-parity: writer w owns the pages p with p % 2 == (w ^ parity_flip), p = 2*i + par; their
        // units are split contiguously over the N cores' writer-w lanes.
        constexpr uint32_t par = writer_id ^ parity_flip;
        constexpr uint32_t my_pages = (num_pages_total + 1 - par) / 2;
        constexpr uint64_t my_units = (uint64_t)my_pages * units_per_page;
        uint32_t v = (uint32_t)((uint64_t)k * my_units / num_cores);
        const uint32_t v_end = (uint32_t)((uint64_t)(k + 1) * my_units / num_cores);
        if (v < v_end) {
            uint32_t i = v / units_per_page;
            uint32_t off = (v - i * units_per_page) * unit_bytes;
            for (; v < v_end; ++v) {
                const uint32_t bytes = (page_size_bytes - off < unit_bytes) ? page_size_bytes - off : unit_bytes;
                noc_async_write<NOC_MAX_BURST_SIZE + 1, true, false>(
                    src_addr, out_accessor.get_noc_addr(2 * i + par, off), bytes);
                off += unit_bytes;
                if (off >= page_size_bytes) {
                    off = 0;
                    ++i;
                }
            }
        }
    } else {
        // strided: unit indices k + j*N, j in [0, cnt)
        const uint32_t cnt = (k < total_units) ? (uint32_t)((total_units - k + num_cores - 1) / num_cores) : 0;
        const uint32_t j_end = (writer_id + 1) * cnt / num_writers;
        for (uint32_t j = writer_id * cnt / num_writers; j < j_end; ++j) {
            const uint32_t u = k + j * num_cores;
            const uint32_t page = u / units_per_page;
            const uint32_t off = (u - page * units_per_page) * unit_bytes;
            const uint32_t bytes = (page_size_bytes - off < unit_bytes) ? page_size_bytes - off : unit_bytes;
            noc_async_write<NOC_MAX_BURST_SIZE + 1, true, false>(src_addr, out_accessor.get_noc_addr(page, off), bytes);
        }
    }
    {
        DeviceZoneScopedN("writer_barrier");
        noc_async_write_barrier();
    }
}

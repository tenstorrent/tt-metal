// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_repeat page_replicate regime, reader half (NCRISC).
//
// Every out page is a copy of one x page (TILE: a whole tile, when no repeated dim of the
// tile grid carries tile padding; ROW_MAJOR: one stick, widened rep_w times along the last
// dim). Work units are (x page, repetition) pairs, x-page-major; a core's contiguous unit
// range touches a contiguous x-page range, which this kernel reads ONCE per page:
//   per block of up to block_pages x pages:
//     cb_reserve_back(block)  ->  one read per page into its slot  ->  read barrier
//     (ROW_MAJOR, rep_w > 1)  widen each stick in place: copies 1..rep_w-1 of the stick
//     cb_push_back(block)
// The writer then stores each slot to every out page that repeats it.
//
// Raw-API entries (page reads, barriers) have no kernel_lib helper: kernel_lib has no
// TensorAccessor page-streaming helper. The widen step uses self-aimed NoC reads when the stick
// keeps the L1 NoC alignment, else a RISC copy (a stick of a few bytes cannot be NoC-copied
// to an unaligned offset).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_pages = get_compile_time_arg_val(0);
    constexpr uint32_t block_pages = get_compile_time_arg_val(1);
    constexpr uint32_t x_page_size = get_compile_time_arg_val(2);   // aligned page stride of x
    constexpr uint32_t x_page_bytes = get_compile_time_arg_val(3);  // bytes of one x page that are read
    constexpr uint32_t slot_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t rep_w = get_compile_time_arg_val(5);         // ROW_MAJOR stick widening, 1 for TILE
    constexpr uint32_t widen_by_noc = get_compile_time_arg_val(6);  // x_page_bytes keeps the L1 NoC alignment
    constexpr auto x_args = TensorAccessorArgs<7>();

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t page_first = get_arg_val<uint32_t>(0);
    const uint32_t page_count = get_arg_val<uint32_t>(1);

    const auto x_accessor = TensorAccessor(x_args, x_addr, x_page_size);

    for (uint32_t done = 0; done < page_count; done += block_pages) {
        const uint32_t left = page_count - done;
        const uint32_t n = left < block_pages ? left : block_pages;

        cb_reserve_back(cb_pages, n);
        const uint32_t base = get_write_ptr(cb_pages);
        {
            DeviceZoneScopedN("read_block");
            uint32_t slot = base;
            for (uint32_t k = 0; k < n; ++k) {
                noc_async_read(x_accessor.get_noc_addr(page_first + done + k), slot, x_page_bytes);
                slot += slot_bytes;
            }
            noc_async_read_barrier();
        }

        if constexpr (rep_w > 1) {
            DeviceZoneScopedN("widen_block");
            uint32_t slot = base;
            if constexpr (widen_by_noc) {
                for (uint32_t k = 0; k < n; ++k) {
                    const uint64_t src = get_noc_addr(slot);
                    for (uint32_t c = 1; c < rep_w; ++c) {
                        noc_async_read(src, slot + c * x_page_bytes, x_page_bytes);
                    }
                    slot += slot_bytes;
                }
                noc_async_read_barrier();
            } else {
                // The NoC wrote the sticks: drop any stale cached line before the RISC reads them.
                invalidate_l1_cache();
                for (uint32_t k = 0; k < n; ++k) {
                    if constexpr (x_page_bytes % 4 == 0) {
                        constexpr uint32_t words = x_page_bytes / 4;
                        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot);
                        for (uint32_t c = 1; c < rep_w; ++c) {
                            for (uint32_t e = 0; e < words; ++e) {
                                p[c * words + e] = p[e];
                            }
                        }
                    } else {
                        constexpr uint32_t halves = x_page_bytes / 2;
                        volatile tt_l1_ptr uint16_t* p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(slot);
                        for (uint32_t c = 1; c < rep_w; ++c) {
                            for (uint32_t e = 0; e < halves; ++e) {
                                p[c * halves + e] = p[e];
                            }
                        }
                    }
                    slot += slot_bytes;
                }
                // The RISC stores must reach L1 before the writer's NoC reads the slots.
                invalidate_l1_cache();
            }
        }

        cb_push_back(cb_pages, n);
    }
}

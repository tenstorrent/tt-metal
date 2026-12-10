// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_repeat page_replicate regime, reader half (NCRISC).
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
// Coalesced reads (Perf 1): a sharded x whose page runs are unit-stride (height shards) and slots packed at
// the x page stride (no widening, no row segments) reads a block with ONE noc_async_read per run of pages
// contiguous in one bank (TensorAccessor::num_contiguous_pages) instead of one per page. Measured on the
// 110-core split of x height-sharded on 8 cores: r2 3.84 -> 3.67 us alone, 2.09 us with the host's
// column-major core order. Interleaved x has no unit-stride runs and keeps the per-page reads.
//
// A ROW_MAJOR tensor sharded across its width stores a row as x_row_pages pages of x_seg_bytes
// (the shard width; the last one partial). Each is read into its own aligned sub-slot, then the
// row is compacted on the RISC when the segment is not a multiple of the alignment. The out row is
// spread the other way (segments of out_seg_bytes moved to an out_seg_stride pitch) so that the
// writer stores every out page from an aligned L1 address. With one page per row both are no-ops.
//
// Raw-API entries (page reads, barriers) have no kernel_lib helper: kernel_lib has no
// TensorAccessor page-streaming helper. The widen step uses self-aimed NoC reads when the stick
// keeps the L1 NoC alignment, else a RISC copy (a stick of a few bytes cannot be NoC-copied
// to an unaligned offset).

// EXPERIMENT sharded_out_ingress_split: GR_RNOC_RT reads on the NoC of runtime arg 2 (DM_DYNAMIC_NOC);
// GR_RALT alternates the NoC per read (dynamic mode). Barriers cover both NoCs in dynamic mode.

#include <cstdint>
#include <type_traits>

#include "api/dataflow/dataflow_api.h"
#include "gen_repeat_zones.hpp"

// Bytes of segment j of a row of row_bytes cut into pages of seg_bytes (the last one partial).
template <uint32_t seg_bytes, uint32_t row_bytes>
inline uint32_t seg_len(uint32_t j) {
    const uint32_t left = row_bytes - j * seg_bytes;
    return left < seg_bytes ? left : seg_bytes;
}

// memmove of bytes (even) between L1 addresses, by halfwords; direction picked for overlap.
inline void move_halves(uint32_t dst, uint32_t src, uint32_t bytes) {
    volatile uint16_t* d = reinterpret_cast<volatile uint16_t*>(dst);
    volatile uint16_t* s = reinterpret_cast<volatile uint16_t*>(src);
    const uint32_t halves = bytes / 2;
    if (dst < src) {
        for (uint32_t e = 0; e < halves; ++e) {
            d[e] = s[e];
        }
    } else {
        for (uint32_t e = halves; e > 0; --e) {
            d[e - 1] = s[e - 1];
        }
    }
}

void kernel_main() {
    constexpr uint32_t cb_pages = get_compile_time_arg_val(0);
    constexpr uint32_t block_pages = get_compile_time_arg_val(1);
    constexpr uint32_t x_page_size = get_compile_time_arg_val(2);   // aligned page stride of x
    constexpr uint32_t x_page_bytes = get_compile_time_arg_val(3);  // bytes of one x page that are read
    constexpr uint32_t slot_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t rep_w = get_compile_time_arg_val(5);         // ROW_MAJOR stick widening, 1 for TILE
    constexpr uint32_t widen_by_noc = get_compile_time_arg_val(6);  // x_page_bytes keeps the L1 NoC alignment
    constexpr uint32_t x_row_pages = get_compile_time_arg_val(7);   // pages per x row (sharded width), 1 else
    constexpr uint32_t x_seg_bytes = get_compile_time_arg_val(8);   // bytes of a full x page of a row
    constexpr uint32_t x_seg_stride = get_compile_time_arg_val(9);  // aligned sub-slot pitch of the x pages
    constexpr uint32_t out_row_pages = get_compile_time_arg_val(10);
    constexpr uint32_t out_seg_bytes = get_compile_time_arg_val(11);
    constexpr uint32_t out_seg_stride = get_compile_time_arg_val(12);
    constexpr auto x_args = TensorAccessorArgs<13>();
    constexpr bool coalesce_layout = x_row_pages == 1 && slot_bytes == x_page_size && x_page_bytes == x_page_size;
    constexpr uint32_t out_row_bytes = x_page_bytes * rep_w;  // bytes of one out row
    constexpr bool compact_x = x_row_pages > 1 && x_seg_stride != x_seg_bytes;
    constexpr bool spread_out = out_row_pages > 1 && out_seg_stride != out_seg_bytes;

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t page_first = get_arg_val<uint32_t>(0);
    const uint32_t page_count = get_arg_val<uint32_t>(1);

    const auto x_accessor = TensorAccessor(x_args, x_addr, x_page_size);
#ifdef GR_RNOC_RT
    const uint8_t rnoc0 = static_cast<uint8_t>(get_arg_val<uint32_t>(2));
    if constexpr (noc_mode == DM_DEDICATED_NOC) {
        if (rnoc0 != noc_index) {
            noc_local_state_init(rnoc0);
        }
    }
#else
    const uint8_t rnoc0 = noc_index;
#endif
    uint8_t rn = rnoc0;
    constexpr bool both_nocs = noc_mode == DM_DYNAMIC_NOC;
    auto barrier = [&]() {
        noc_async_read_barrier(rnoc0);
        if constexpr (both_nocs) {
            noc_async_read_barrier(rnoc0 ^ 1);
        }
    };
#ifdef GR_RALT
    auto next = [&]() { rn ^= 1; };
#else
    auto next = [&]() {};
#endif
    using XAcc = std::remove_cv_t<decltype(x_accessor)>;
    constexpr bool coalesce = coalesce_layout && !XAcc::DSpec::is_interleaved;
    bool unit_runs = false;
    if constexpr (coalesce) {
        unit_runs = x_accessor.contiguous_page_stride() == 1;
    }

    for (uint32_t done = 0; done < page_count; done += block_pages) {
        const uint32_t left = page_count - done;
        const uint32_t n = left < block_pages ? left : block_pages;

        {
            GEN_REPEAT_ZONE("reserve_wait");
            cb_reserve_back(cb_pages, n);
        }
        const uint32_t base = get_write_ptr(cb_pages);
        {
            GEN_REPEAT_ZONE("read_block");
            uint32_t slot = base;
            if (coalesce && unit_runs) {
                // One read per bank-contiguous run of the block's pages (slots are packed at the page stride).
                uint32_t page = page_first + done;
                const uint32_t end = page + n;
                while (page < end) {
                    uint32_t run = 1;
                    if constexpr (coalesce) {
                        run = x_accessor.num_contiguous_pages(page, end);
                    }
                    noc_async_read(x_accessor.get_noc_addr(page, 0, rn), slot, run * x_page_size, rn);
                    next();
                    slot += run * x_page_size;
                    page += run;
                }
            } else {
                for (uint32_t k = 0; k < n; ++k) {
                    if constexpr (x_row_pages == 1) {
                        noc_async_read(x_accessor.get_noc_addr(page_first + done + k, 0, rn), slot, x_page_bytes, rn);
                        next();
                    } else {
                        const uint32_t first = (page_first + done + k) * x_row_pages;
                        for (uint32_t j = 0; j < x_row_pages; ++j) {
                            noc_async_read(
                                x_accessor.get_noc_addr(first + j, 0, rn),
                                slot + j * x_seg_stride,
                                seg_len<x_seg_bytes, x_page_bytes>(j),
                                rn);
                        }
                    }
                    slot += slot_bytes;
                }
            }
            barrier();
        }

        if constexpr (compact_x) {
            GEN_REPEAT_ZONE("compact_block");
            invalidate_l1_cache();
            uint32_t slot = base;
            for (uint32_t k = 0; k < n; ++k) {
                for (uint32_t j = 1; j < x_row_pages; ++j) {
                    move_halves(slot + j * x_seg_bytes, slot + j * x_seg_stride, seg_len<x_seg_bytes, x_page_bytes>(j));
                }
                slot += slot_bytes;
            }
            invalidate_l1_cache();
        }

        if constexpr (rep_w > 1) {
            GEN_REPEAT_ZONE("widen_block");
            uint32_t slot = base;
            if constexpr (widen_by_noc) {
                for (uint32_t k = 0; k < n; ++k) {
                    const uint64_t src = get_noc_addr(slot, rn);
                    for (uint32_t c = 1; c < rep_w; ++c) {
                        noc_async_read(src, slot + c * x_page_bytes, x_page_bytes, rn);
                    }
                    slot += slot_bytes;
                }
                barrier();
            } else {
                // The NoC wrote the sticks: drop any stale cached line before the RISC reads them.
                invalidate_l1_cache();
                for (uint32_t k = 0; k < n; ++k) {
                    if constexpr (x_page_bytes % 4 == 0) {
                        constexpr uint32_t words = x_page_bytes / 4;
                        uint32_t* p = reinterpret_cast<uint32_t*>(slot);
                        for (uint32_t c = 1; c < rep_w; ++c) {
                            for (uint32_t e = 0; e < words; ++e) {
                                p[c * words + e] = p[e];
                            }
                        }
                    } else {
                        constexpr uint32_t halves = x_page_bytes / 2;
                        uint16_t* p = reinterpret_cast<uint16_t*>(slot);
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

        if constexpr (spread_out) {
            GEN_REPEAT_ZONE("spread_block");
            invalidate_l1_cache();
            uint32_t slot = base;
            for (uint32_t k = 0; k < n; ++k) {
                for (uint32_t j = out_row_pages - 1; j > 0; --j) {
                    move_halves(
                        slot + j * out_seg_stride, slot + j * out_seg_bytes, seg_len<out_seg_bytes, out_row_bytes>(j));
                }
                slot += slot_bytes;
            }
            invalidate_l1_cache();
        }

        cb_push_back(cb_pages, n);
    }
}

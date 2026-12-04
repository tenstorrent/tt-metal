// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Dual-engine copy (perf experiment dual_engine): page_copy and page_copy_row_major on cores whose
// whole range is one block. NCRISC (NOC0) and BRISC (NOC1) each run this kernel as an independent
// copy engine on a disjoint share of the core's bytes:
//     read its share -> read barrier -> write its share -> write barrier,
// on its own NoC. There is no CB handoff between the RISCs: cb_output_pages is plain L1 scratch, and
// each engine touches only the bytes of its own share.
//
// Share of an engine (runtime arg `part`):
//   PART_WHOLE: whole pages [start_page, start_page + num_pages) (pages split between the engines,
//               or the solo engine of DUAL_SOLO).
//   PART_LO / PART_HI: every page of the range, its first / second part only:
//     - trimmed tile page (v <= trim_rows_max, v < 32): face column 0 / face column 1, rows [0, v);
//     - whole page: bytes [0, split_bytes) / [split_bytes, page_bytes), split_bytes = page_bytes / 2
//       rounded down to the DRAM read alignment (host). A tile page splits at its face halves (rows
//       0-15 / 16-31), a stick at its middle.
//   Source and destination offsets inside a page are identical and multiples of 64 B, so every read
//   stays legal for the 64 B DRAM / 16 B L1 read alignment.
//
// NoCs (CT arg cross_noc): 0 = each engine uses its own RISC's NoC for both directions (dedicated
// mode: NCRISC NOC0, BRISC NOC1). 1 = both engines run in DM_DYNAMIC_NOC mode and every engine reads
// on NOC0 and writes on NOC1, the baseline's direction per traffic type; a barrier then waits for
// both engines' transactions on that NoC (the hardware counter is per core).
//
// Bypassed helpers: no kernel_lib helper copies pages without DEST (same as the page reader), and the
// CB producer/consumer protocol is dropped on purpose: each RISC is its own producer and consumer, so
// there is nothing to hand off. That handoff (push -> wait poll) is the mechanism this kernel removes.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "g6_concat_input_placement.hpp"
#include "g6_concat_page_sweep.hpp"
#include "g6_concat_tile_rows.hpp"
#include "g6_concat_zones.hpp"

namespace {

// Common runtime args; layout mirrors _dual_common_args() / DUAL_COMMON_* in
// g6_concat_program_descriptor.py.
constexpr uint32_t CRTA_OUT_WT = 0;
constexpr uint32_t CRTA_OUT_HT = 1;
constexpr uint32_t CRTA_LAST_ROW_VALID_ROWS = 2;
constexpr uint32_t CRTA_NUM_INPUTS = 3;
constexpr uint32_t CRTA_OUTPUT_BASE = 4;
constexpr uint32_t CRTA_FIRST_INPUT = 5;
constexpr uint32_t CRTA_WORDS_PER_INPUT = 2;  // base address, pages of the input per outer slice

constexpr uint32_t PART_WHOLE = 0;
constexpr uint32_t PART_LO = 1;
constexpr uint32_t PART_HI = 2;

FORCE_INLINE uint32_t input_base_address(uint32_t input_idx) {
    return get_common_arg_val<uint32_t>(CRTA_FIRST_INPUT + input_idx * CRTA_WORDS_PER_INPUT);
}

FORCE_INLINE uint32_t input_pages_per_slice(uint32_t input_idx) {
    return get_common_arg_val<uint32_t>(CRTA_FIRST_INPUT + input_idx * CRTA_WORDS_PER_INPUT + 1);
}

// Calls f(j, offset_bytes, size_bytes) for every transfer of this engine's share of a run of n pages.
// PART_WHOLE keeps the page reader's / writer's sweep order exactly.
template <
    uint32_t page_bytes,
    uint32_t transfer_bytes,
    uint32_t face_row_bytes,
    uint32_t trim_rows_max,
    uint32_t split_bytes,
    typename F>
FORCE_INLINE void for_each_share_piece(uint32_t n, uint32_t part, g6_concat::OutputRowCursor& rows, F&& f) {
    if (part == PART_WHOLE) {
        g6_concat::sweep_run<page_bytes, transfer_bytes, trim_rows_max, false>(
            n,
            0,
            rows,
            [&](uint32_t j, uint32_t offset_bytes, uint32_t size_bytes) { f(j, offset_bytes, size_bytes); },
            [&](uint32_t j, uint32_t valid_rows) {
                g6_concat::for_each_valid_row_piece<face_row_bytes>(
                    valid_rows, [&](uint32_t offset_bytes, uint32_t size_bytes) { f(j, offset_bytes, size_bytes); });
            });
        return;
    }
    const bool hi = part == PART_HI;
    for (uint32_t j = 0; j < n; ++j) {
        const uint32_t valid_rows = rows.valid_rows();
        if (g6_concat::is_trimmed<trim_rows_max>(valid_rows)) {
            // v <= 16: one face row block per face column.
            f(j, hi ? g6_concat::FACE_ROWS * face_row_bytes : 0, valid_rows * face_row_bytes);
        } else if (hi) {
            if constexpr (split_bytes < page_bytes) {
                f(j, split_bytes, page_bytes - split_bytes);
            }
        } else {
            f(j, 0, split_bytes);
        }
        rows.advance();
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t cb_scratch = get_compile_time_arg_val(0);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t face_row_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t trim_rows_max = get_compile_time_arg_val(3);
    constexpr uint32_t transfer_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t split_bytes = get_compile_time_arg_val(5);
    constexpr bool cross_noc = get_compile_time_arg_val(6) != 0;
    constexpr uint32_t input_l1_mask_lo = get_compile_time_arg_val(7);
    constexpr uint32_t input_l1_mask_hi = get_compile_time_arg_val(8);
    using DramInputArgs = TensorAccessorArgs<9>;
    using L1InputArgs = TensorAccessorArgs<DramInputArgs::next_compile_time_args_offset()>;
    constexpr auto output_args = TensorAccessorArgs<L1InputArgs::next_compile_time_args_offset()>();
    using Inputs = g6_concat::InputPlacement<input_l1_mask_lo, input_l1_mask_hi, DramInputArgs, L1InputArgs>;
    static_assert(split_bytes > 0 && split_bytes <= page_bytes, "split inside the page");
    static_assert(!cross_noc || noc_mode == DM_DYNAMIC_NOC, "cross_noc needs DM_DYNAMIC_NOC");
    constexpr uint8_t read_noc = cross_noc ? 0 : noc_index;
    constexpr uint8_t write_noc = cross_noc ? 1 : noc_index;

    const uint32_t start_page = get_arg_val<uint32_t>(0);
    const uint32_t num_pages = get_arg_val<uint32_t>(1);
    if (num_pages == 0) {
        return;
    }
    uint32_t slice = get_arg_val<uint32_t>(2);
    uint32_t input_idx = get_arg_val<uint32_t>(3);
    uint32_t page_in_slice = get_arg_val<uint32_t>(4);
    const uint32_t part = get_arg_val<uint32_t>(5);
    const uint32_t slot0 = get_arg_val<uint32_t>(6);

    const uint32_t num_inputs = get_common_arg_val<uint32_t>(CRTA_NUM_INPUTS);
    const g6_concat::OutputRowCursor first_rows(
        start_page,
        get_common_arg_val<uint32_t>(CRTA_OUT_WT),
        get_common_arg_val<uint32_t>(CRTA_OUT_HT),
        get_common_arg_val<uint32_t>(CRTA_LAST_ROW_VALID_ROWS));
    const uint32_t scratch = get_write_ptr(cb_scratch) + slot0 * page_bytes;

    {
        G6C_ZONE("G6C-D-READ");
        g6_concat::OutputRowCursor rows = first_rows;
        uint32_t base_address = input_base_address(input_idx);
        uint32_t pages_per_slice = input_pages_per_slice(input_idx);
        uint32_t input_page = slice * pages_per_slice + page_in_slice;
        uint32_t slot_addr = scratch;
        for (uint32_t page = 0; page < num_pages;) {
            const uint32_t left_in_input = pages_per_slice - page_in_slice;
            const uint32_t run_pages = num_pages - page < left_in_input ? num_pages - page : left_in_input;
            Inputs::with_accessor(input_idx, base_address, page_bytes, [&](const auto& input) {
                for_each_share_piece<page_bytes, transfer_bytes, face_row_bytes, trim_rows_max, split_bytes>(
                    run_pages, part, rows, [&](uint32_t j, uint32_t offset_bytes, uint32_t size_bytes) {
                        const uint32_t dst = slot_addr + j * page_bytes;
                        if (size_bytes == page_bytes) {
                            noc_async_read_page(input_page + j, input, dst, 0, read_noc);
                        } else {
                            noc_async_read(
                                input.get_noc_addr(input_page + j, offset_bytes, read_noc),
                                dst + offset_bytes,
                                size_bytes,
                                read_noc);
                        }
                    });
            });
            slot_addr += run_pages * page_bytes;
            page += run_pages;
            input_page += run_pages;
            page_in_slice += run_pages;
            if (page_in_slice == pages_per_slice) {
                page_in_slice = 0;
                if (++input_idx == num_inputs) {
                    input_idx = 0;
                    ++slice;
                }
                base_address = input_base_address(input_idx);
                pages_per_slice = input_pages_per_slice(input_idx);
                input_page = slice * pages_per_slice;
            }
        }
        noc_async_read_barrier(read_noc);
    }
    {
        G6C_ZONE("G6C-D-WRITE");
        const auto output = TensorAccessor(output_args, get_common_arg_val<uint32_t>(CRTA_OUTPUT_BASE), page_bytes);
        g6_concat::OutputRowCursor rows = first_rows;
        for_each_share_piece<page_bytes, transfer_bytes, face_row_bytes, trim_rows_max, split_bytes>(
            num_pages, part, rows, [&](uint32_t j, uint32_t offset_bytes, uint32_t size_bytes) {
                const uint32_t src = scratch + j * page_bytes;
                if (size_bytes == page_bytes) {
                    noc_async_write_page(start_page + j, output, src, 0, 0, write_noc);
                } else {
                    noc_async_write_page(
                        start_page + j, output, src + offset_bytes, size_bytes, offset_bytes, write_noc);
                }
            });
        noc_async_write_barrier(write_noc);
    }
}

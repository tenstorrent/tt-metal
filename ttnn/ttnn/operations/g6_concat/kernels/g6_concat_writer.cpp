// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Shared writer of every regime (BRISC, NOC1): stores this core's contiguous output page range (tiles,
// or sticks for ROW_MAJOR) from cb_output_pages, a block of block_pages at a time.
//
// Short critical path: while a block is still in flight, the writer looks up the block's first
// transfer and programs the write command buffer for it (coordinate, size, command:
// noc_async_write_one_packet_set_state), so once cb_wait_front returns only the addresses and the
// send are written (noc_async_write_one_packet_with_state); the sweep then skips that transfer. A
// later transfer to the same page with the same size as the one before it (the command buffer still
// holds that page's coordinate and size) reuses the state too. A trimmed page moves as one span
// transfer (trimmed_span_bytes). Raw NoC calls: no kernel_lib helper stores pages without DEST.
// Measured: the state prep alone is -25 ns on qw157 (changelog.md, Perf 1).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "g6_concat_page_sweep.hpp"
#include "g6_concat_tile_rows.hpp"
#include "g6_concat_zones.hpp"

namespace {

// Common runtime args; layout mirrors _writer_common_args() / WRITER_COMMON_OUTPUT_BASE in
// g6_concat_program_descriptor.py.
constexpr uint32_t CRTA_OUTPUT_BASE = 0;
constexpr uint32_t CRTA_BLOCK_PAGES = 1;
constexpr uint32_t CRTA_OUT_WT = 2;
constexpr uint32_t CRTA_OUT_HT = 3;
constexpr uint32_t CRTA_LAST_ROW_VALID_ROWS = 4;

}  // namespace

void kernel_main() {
    constexpr uint32_t cb_output_pages = get_compile_time_arg_val(0);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t face_row_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t trim_rows_max = get_compile_time_arg_val(3);
    constexpr uint32_t transfer_bytes = get_compile_time_arg_val(4);
    constexpr bool bank_stagger = get_compile_time_arg_val(5) != 0;
    constexpr auto output_args = TensorAccessorArgs<6>();
    static_assert(trim_rows_max <= g6_concat::FACE_ROWS, "a trimmed span covers the top face pair only");
    // Command buffer state is one packet; a stick above NOC_MAX_BURST_SIZE takes plain writes.
    constexpr bool one_packet = transfer_bytes <= NOC_MAX_BURST_SIZE;

    const uint32_t start_page = get_arg_val<uint32_t>(0);
    const uint32_t core_pages = get_arg_val<uint32_t>(1);
    const uint32_t stagger = get_arg_val<uint32_t>(2);

    const auto output = TensorAccessor(output_args, get_common_arg_val<uint32_t>(CRTA_OUTPUT_BASE), page_bytes);
    const uint32_t block_pages = get_common_arg_val<uint32_t>(CRTA_BLOCK_PAGES);
    g6_concat::OutputRowCursor rows(
        start_page,
        get_common_arg_val<uint32_t>(CRTA_OUT_WT),
        get_common_arg_val<uint32_t>(CRTA_OUT_HT),
        get_common_arg_val<uint32_t>(CRTA_LAST_ROW_VALID_ROWS));

    uint32_t output_page = start_page;
    const uint32_t num_blocks_this_core = (core_pages + block_pages - 1) / block_pages;
    for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {
        const bool last_block = block_idx + 1 == num_blocks_this_core;
        const uint32_t block_extent = last_block ? core_pages - block_idx * block_pages : block_pages;

        // The command buffer holds page state_page (in-block index) at state_size bytes, from
        // state_lo on; state_page == block_extent: nothing usable.
        uint32_t state_page = block_extent;
        uint32_t state_size = 0;
        uint32_t state_lo = 0;
        if constexpr (one_packet) {
            // The block's first transfer in sweep order: page `rotation`, piece 0 (whole) or its span.
            const uint32_t j0 = bank_stagger ? stagger % block_extent : 0;
            g6_concat::OutputRowCursor at = rows;
            for (uint32_t j = 0; j < j0; ++j) {
                at.advance();
            }
            const uint32_t v = at.valid_rows();
            const uint32_t size0 = g6_concat::is_trimmed<trim_rows_max>(v)
                                       ? g6_concat::trimmed_span_bytes<face_row_bytes>(v)
                                       : transfer_bytes;
            const uint64_t dst0 = output.get_noc_addr(output_page + j0);
            noc_async_write_one_packet_set_state(dst0, size0);
            state_page = j0;
            state_size = size0;
            state_lo = (uint32_t)dst0;
        }
        {
            G6C_ZONE("G6C-W-WAIT");
            cb_wait_front(cb_output_pages, block_pages);
        }
        {
            G6C_ZONE("G6C-W-ISSUE");
            // store_block, in sweep_run order.
            const uint32_t slot_addr = get_read_ptr(cb_output_pages);
            bool skip_first = false;
            if constexpr (one_packet) {
                // The programmed first transfer goes out the moment the block lands.
                noc_async_write_one_packet_with_state(slot_addr + state_page * page_bytes, state_lo);
                skip_first = true;
            }
            auto store = [&](uint32_t j, uint32_t offset_bytes, uint32_t size_bytes) {
                const uint32_t src = slot_addr + j * page_bytes + offset_bytes;
                if constexpr (one_packet) {
                    if (skip_first) {
                        skip_first = false;
                    } else if (j == state_page && size_bytes == state_size) {
                        noc_async_write_one_packet_with_state(src, state_lo + offset_bytes);
                    } else {
                        const uint64_t dst = output.get_noc_addr(output_page + j);
                        noc_async_write_one_packet(src, dst + offset_bytes, size_bytes);
                        // A plain write leaves the command buffer programmed for this page and size.
                        state_page = j;
                        state_size = size_bytes;
                        state_lo = (uint32_t)dst;
                    }
                } else {
                    noc_async_write<transfer_bytes>(
                        src, output.get_noc_addr(output_page + j, offset_bytes), size_bytes);
                }
            };
            g6_concat::sweep_run<page_bytes, transfer_bytes, trim_rows_max, bank_stagger>(
                block_extent,
                stagger,
                rows,
                [&](uint32_t j, uint32_t offset_bytes, uint32_t size_bytes) { store(j, offset_bytes, size_bytes); },
                [&](uint32_t j, uint32_t valid_rows) {
                    store(j, 0, g6_concat::trimmed_span_bytes<face_row_bytes>(valid_rows));
                });
            output_page += block_extent;
            noc_async_writes_flushed();
        }
        // Nominal count on the ragged last block keeps the ring cycle closed.
        cb_pop_front(cb_output_pages, block_pages);
    }
    {
        G6C_ZONE("G6C-W-DRAIN");
        noc_async_write_barrier();
    }
}

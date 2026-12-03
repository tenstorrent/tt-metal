// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Shared writer of every regime (BRISC, NOC1): stores this core's contiguous output page range (tiles,
// or sticks for ROW_MAJOR) from cb_output_pages, a block of block_pages at a time.
//
// short_path experiment switches (host knobs SP_*, see g6_concat_program_descriptor.py):
//   SP_HOST_ARGS     start cursor, block count and last-block extent come from the host (no division).
//   SP_LEAN_ISSUE    one bank lookup per page; every transfer is a one-packet write.
//   SP_TRIM_SPAN     a trimmed page moves as one span transfer instead of two pieces.
//   SP_WRITER_STATE  the first transfer of a block is looked up and its NoC state (coordinate, size,
//                    command) programmed before cb_wait_front, so only the issue follows the data. A
//                    transfer to the same page with the same size as the previous one reuses the state.
//                    Raw noc_async_write_one_packet_set_state / _with_state: no kernel_lib helper
//                    stores pages without DEST.
//   SP_SKIP_LAST_FLUSH  the last block is not flushed before its pop: the final write barrier covers it.
//   SP_PEEL          (with SP_WRITER_STATE) the programmed first transfer of a block is issued straight
//                    after cb_wait_front, ahead of the sweep, which skips it.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "g6_concat_page_sweep.hpp"
#include "g6_concat_tile_rows.hpp"
#include "g6_concat_zones.hpp"

#ifndef SP_HOST_ARGS
#define SP_HOST_ARGS 0
#endif
#ifndef SP_LEAN_ISSUE
#define SP_LEAN_ISSUE 0
#endif
#ifndef SP_TRIM_SPAN
#define SP_TRIM_SPAN 0
#endif
#ifndef SP_WRITER_STATE
#define SP_WRITER_STATE 0
#endif
#ifndef SP_SKIP_LAST_FLUSH
#define SP_SKIP_LAST_FLUSH 0
#endif
#ifndef SP_PEEL
#define SP_PEEL 0
#endif

namespace {

// Common runtime args; layout mirrors _writer_common_args() / WRITER_COMMON_OUTPUT_BASE in
// g6_concat_program_descriptor.py.
constexpr uint32_t CRTA_OUTPUT_BASE = 0;
constexpr uint32_t CRTA_BLOCK_PAGES = 1;
constexpr uint32_t CRTA_OUT_WT = 2;
constexpr uint32_t CRTA_OUT_HT = 3;
constexpr uint32_t CRTA_LAST_ROW_VALID_ROWS = 4;

template <uint32_t max_bytes>
FORCE_INLINE void write_transfer(uint32_t src, uint64_t dst, uint32_t size) {
    if constexpr (max_bytes <= NOC_MAX_BURST_SIZE) {
        noc_async_write_one_packet(src, dst, size);
    } else {
        noc_async_write<max_bytes>(src, dst, size);
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t cb_output_pages = get_compile_time_arg_val(0);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t face_row_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t trim_rows_max = get_compile_time_arg_val(3);
    constexpr uint32_t transfer_bytes = get_compile_time_arg_val(4);
    constexpr bool bank_stagger = get_compile_time_arg_val(5) != 0;
    constexpr auto output_args = TensorAccessorArgs<6>();
    static_assert(!SP_TRIM_SPAN || trim_rows_max <= g6_concat::FACE_ROWS, "a span covers the top face pair only");
    static_assert(!SP_WRITER_STATE || SP_LEAN_ISSUE, "state reuse rides on the lean issue path");
    // State reuse needs one-packet transfers (a stick above NOC_MAX_BURST_SIZE keeps the plain path).
    constexpr bool use_state = SP_WRITER_STATE != 0 && transfer_bytes <= NOC_MAX_BURST_SIZE;

    const uint32_t start_page = get_arg_val<uint32_t>(0);
    const uint32_t core_pages = get_arg_val<uint32_t>(1);
    const uint32_t stagger = get_arg_val<uint32_t>(2);

    const auto output = TensorAccessor(output_args, get_common_arg_val<uint32_t>(CRTA_OUTPUT_BASE), page_bytes);
    const uint32_t block_pages = get_common_arg_val<uint32_t>(CRTA_BLOCK_PAGES);
#if SP_HOST_ARGS
    // [3] blocks of this core, [4] pages of its last block, [5] col and [6] tile row of start_page.
    const uint32_t num_blocks_this_core = get_arg_val<uint32_t>(3);
    const uint32_t last_block_pages = get_arg_val<uint32_t>(4);
    g6_concat::OutputRowCursor rows(
        g6_concat::OutputRowCursor::At{},
        get_arg_val<uint32_t>(5),
        get_arg_val<uint32_t>(6),
        get_common_arg_val<uint32_t>(CRTA_OUT_WT),
        get_common_arg_val<uint32_t>(CRTA_OUT_HT),
        get_common_arg_val<uint32_t>(CRTA_LAST_ROW_VALID_ROWS));
    (void)core_pages;
#else
    g6_concat::OutputRowCursor rows(
        start_page,
        get_common_arg_val<uint32_t>(CRTA_OUT_WT),
        get_common_arg_val<uint32_t>(CRTA_OUT_HT),
        get_common_arg_val<uint32_t>(CRTA_LAST_ROW_VALID_ROWS));
    const uint32_t num_blocks_this_core = (core_pages + block_pages - 1) / block_pages;
#endif

    uint32_t output_page = start_page;
    // Page (in-block index) and size the write command buffer is programmed for; ~0u: none.
    uint32_t state_page = ~0u;
    uint32_t state_size = 0;
    uint32_t state_lo = 0;
    for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {
        const bool last_block = block_idx + 1 == num_blocks_this_core;
#if SP_HOST_ARGS
        const uint32_t block_extent = last_block ? last_block_pages : block_pages;
#else
        const uint32_t block_extent = last_block ? core_pages - block_idx * block_pages : block_pages;
#endif

        // First transfer of the block in sweep order: page j0 (the rotation), piece 0.
        const uint32_t j0 = bank_stagger ? stagger % block_extent : 0;
        if constexpr (use_state) {
            // Program the block's first transfer while the data is in flight.
            g6_concat::OutputRowCursor at = rows;
            for (uint32_t j = 0; j < j0; ++j) {
                at.advance();
            }
            const uint32_t v = at.valid_rows();
            uint32_t size0 = transfer_bytes;
            if (g6_concat::is_trimmed<trim_rows_max>(v)) {
                bool first = true;
                g6_concat::for_each_trimmed_transfer<face_row_bytes, SP_TRIM_SPAN != 0>(
                    v, [&](uint32_t, uint32_t size_bytes) {
                        if (first) {
                            size0 = size_bytes;
                            first = false;
                        }
                    });
            }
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
#if SP_LEAN_ISSUE
            if constexpr (use_state) {
                // SP_PEEL: the programmed first transfer goes out the moment the block lands; the sweep
                // below then skips it (it is the sweep's first transfer by construction).
                bool skip_first = SP_PEEL != 0;
                if constexpr (SP_PEEL != 0) {
                    noc_async_write_one_packet_with_state(slot_addr + j0 * page_bytes, state_lo);
                }
                // Same page and size as the command buffer holds: only addresses and the send move.
                auto store = [&](uint32_t j, uint32_t offset_bytes, uint32_t size_bytes, uint32_t src) {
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
                };
                g6_concat::sweep_run<page_bytes, transfer_bytes, trim_rows_max, bank_stagger>(
                    block_extent,
                    stagger,
                    rows,
                    [&](uint32_t j, uint32_t offset_bytes, uint32_t size_bytes) {
                        store(j, offset_bytes, size_bytes, slot_addr + j * page_bytes + offset_bytes);
                    },
                    [&](uint32_t j, uint32_t valid_rows) {
                        const uint32_t src = slot_addr + j * page_bytes;
                        g6_concat::for_each_trimmed_transfer<face_row_bytes, SP_TRIM_SPAN != 0>(
                            valid_rows, [&](uint32_t offset_bytes, uint32_t size_bytes) {
                                store(j, offset_bytes, size_bytes, src + offset_bytes);
                            });
                    });
                // The next block's pages are other pages: its first transfer is programmed afresh.
                state_page = ~0u;
            } else {
                g6_concat::sweep_run<page_bytes, transfer_bytes, trim_rows_max, bank_stagger>(
                    block_extent,
                    stagger,
                    rows,
                    [&](uint32_t j, uint32_t offset_bytes, uint32_t size_bytes) {
                        write_transfer<transfer_bytes>(
                            slot_addr + j * page_bytes + offset_bytes,
                            output.get_noc_addr(output_page + j, offset_bytes),
                            size_bytes);
                    },
                    [&](uint32_t j, uint32_t valid_rows) {
                        const uint32_t src = slot_addr + j * page_bytes;
                        const uint64_t dst = output.get_noc_addr(output_page + j);
                        g6_concat::for_each_trimmed_transfer<face_row_bytes, SP_TRIM_SPAN != 0>(
                            valid_rows, [&](uint32_t offset_bytes, uint32_t size_bytes) {
                                noc_async_write_one_packet(src + offset_bytes, dst + offset_bytes, size_bytes);
                            });
                    });
            }
#else
            g6_concat::sweep_run<page_bytes, transfer_bytes, trim_rows_max, bank_stagger>(
                block_extent,
                stagger,
                rows,
                [&](uint32_t j, uint32_t offset_bytes, uint32_t size_bytes) {
                    const uint32_t src = slot_addr + j * page_bytes;
                    if (size_bytes == page_bytes) {
                        noc_async_write_page(output_page + j, output, src);
                    } else {
                        noc_async_write_page(output_page + j, output, src + offset_bytes, size_bytes, offset_bytes);
                    }
                },
                [&](uint32_t j, uint32_t valid_rows) {
                    const uint32_t src = slot_addr + j * page_bytes;
                    g6_concat::for_each_trimmed_transfer<face_row_bytes, SP_TRIM_SPAN != 0>(
                        valid_rows, [&](uint32_t offset_bytes, uint32_t size_bytes) {
                            noc_async_write_page(output_page + j, output, src + offset_bytes, size_bytes, offset_bytes);
                        });
                });
#endif
            output_page += block_extent;
#if SP_SKIP_LAST_FLUSH
            if (!last_block)
#endif
            {
                noc_async_writes_flushed();
            }
        }
        // Nominal count on the ragged last block keeps the ring cycle closed.
        cb_pop_front(cb_output_pages, block_pages);
    }
    {
        G6C_ZONE("G6C-W-DRAIN");
        noc_async_write_barrier();
    }
}

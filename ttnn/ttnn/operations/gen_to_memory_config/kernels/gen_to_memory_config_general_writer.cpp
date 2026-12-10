// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// gen_to_memory_config general path, writer (gen_to_memory_config_general.hpp): drains cb_write block by block,
// one NoC write per output page (or page piece) to its place under the target placement, write_block_pages writes per
// flush.
// No kernel_lib helper applies: pages are moved as bytes.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "gen_to_memory_config_general.hpp"

namespace {
constexpr uint32_t write_slot_bytes =
    ((g6g::segmented ? g6g::piece_units * g6g::unit_bytes : g6g::out_page_bytes) + g6g::align - 1) / g6g::align *
    g6g::align;
}  // namespace

void kernel_main() {
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    const uint32_t run_len = get_arg_val<uint32_t>(2);
    const uint32_t run_stride = get_arg_val<uint32_t>(3);
    const uint32_t dst_base = get_common_arg_val<uint32_t>(1);
    const uint32_t dst_page_stride = get_common_arg_val<uint32_t>(3);
    const auto dst = TensorAccessor(g6g::dst_args, dst_base, dst_page_stride);

    g6g::RunCursor cursor(first, run_len, run_stride);
    uint32_t mapped_row = 0xFFFFFFFF;
    uint32_t out_row_page = 0;
    for (uint32_t done = 0; done < count;) {
        const uint32_t n = count - done < g6g::write_block_pages ? count - done : g6g::write_block_pages;
        cb_wait_front(g6g::cb_write, n);
        uint32_t slot = get_read_ptr(g6g::cb_write);
        for (uint32_t i = 0; i < n; ++i) {
            if (cursor.row != mapped_row) {
                mapped_row = cursor.row;
                out_row_page = g6g::out_row_of(cursor.row) * g6g::out_pages_per_row;
            }
            if constexpr (g6g::segmented) {
                // One piece: its byte offset in the page is a multiple of align (host piece_units), so the slot and
                // the target stay congruent.
                const uint32_t offset = cursor.piece * g6g::piece_units * g6g::unit_bytes;
                noc_async_write(
                    slot,
                    dst.get_noc_addr(out_row_page + cursor.col, offset),
                    (cursor.end() - cursor.begin()) * g6g::unit_bytes);
            } else {
                noc_async_write(slot, dst.get_noc_addr(out_row_page + cursor.col), g6g::out_page_bytes);
            }
            slot += write_slot_bytes;
            cursor.step();
        }
        noc_async_writes_flushed();
        cb_pop_front(g6g::cb_write, n);
        done += n;
    }
    noc_async_write_barrier();
}

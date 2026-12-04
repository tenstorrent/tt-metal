// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer of the assemble regime (BRISC, NOC1): stores this core's output pages from cb_output_pages, a
// block of block_pages at a time. Page mode: work item q is output page q (slot_bytes each). Segment
// mode (row-major last-dim joins of many inputs): work item q is column segment q / rows of row q % rows,
// written at its byte offset in the row (segments start at multiples of the write alignment).
// Raw NoC calls: no kernel_lib helper stores pages without DEST.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace {

// Common runtime args; mirror ASSEMBLE_WRITER_COMMON_* in g6_concat_assemble.py.
constexpr uint32_t CRTA_OUTPUT_BASE = 0;
constexpr uint32_t CRTA_BLOCK_PAGES = 1;
constexpr uint32_t CRTA_ROWS = 2;
constexpr uint32_t CRTA_SEGMENT_BYTES = 3;
constexpr uint32_t CRTA_ROW_BYTES = 4;

}  // namespace

void kernel_main() {
    constexpr uint32_t cb_output_pages = get_compile_time_arg_val(0);
    constexpr uint32_t slot_bytes = get_compile_time_arg_val(1);
    constexpr bool segment_major = get_compile_time_arg_val(2) != 0;
    constexpr uint32_t out_page_bytes = get_compile_time_arg_val(3);
    constexpr auto output_args = TensorAccessorArgs<4>();

    const uint32_t start = get_arg_val<uint32_t>(0);
    const uint32_t core_pages = get_arg_val<uint32_t>(1);

    const auto output = TensorAccessor(output_args, get_common_arg_val<uint32_t>(CRTA_OUTPUT_BASE), out_page_bytes);
    const uint32_t block_pages = get_common_arg_val<uint32_t>(CRTA_BLOCK_PAGES);
    const uint32_t rows = get_common_arg_val<uint32_t>(CRTA_ROWS);
    const uint32_t segment_bytes = get_common_arg_val<uint32_t>(CRTA_SEGMENT_BYTES);
    const uint32_t row_bytes = get_common_arg_val<uint32_t>(CRTA_ROW_BYTES);

    uint32_t q = start;
    const uint32_t num_blocks = (core_pages + block_pages - 1) / block_pages;
    for (uint32_t block = 0; block < num_blocks; ++block) {
        const uint32_t extent = block + 1 == num_blocks ? core_pages - block * block_pages : block_pages;
        cb_wait_front(cb_output_pages, block_pages);
        const uint32_t slots = get_read_ptr(cb_output_pages);
        for (uint32_t j = 0; j < extent; ++j, ++q) {
            if constexpr (segment_major) {
                const uint32_t seg = q / rows;
                const uint32_t offset = seg * segment_bytes;
                const uint32_t size = row_bytes - offset < segment_bytes ? row_bytes - offset : segment_bytes;
                noc_async_write(slots + j * slot_bytes, output.get_noc_addr(q % rows, offset), size);
            } else {
                noc_async_write(slots + j * slot_bytes, output.get_noc_addr(q), slot_bytes);
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_output_pages, block_pages);
    }
    noc_async_write_barrier();
}

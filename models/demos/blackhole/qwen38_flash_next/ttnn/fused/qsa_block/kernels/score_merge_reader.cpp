// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// score_merge reader: the zero tile, then per chunk of this core and per row the SCORE_MERGE_DEVICES devices' 2 KB
// chunks of the gathered score rows and the mask chunk.  CBs: 0 device chunks (bf16, devices), 1 zero (bf16, 1), 2 mask
// (bf16, 1). Compile-time args: TensorAccessorArgs gathered (ROW_MAJOR), mask ([1, 1, rows, W]); named noc_fill.
// Runtime args: 0 gathered, 1 mask addresses, 2 rows, 3 first chunk, 4 chunks on this core, 5 total chunks, 6 live
// rows, 7 chunks per gathered page (1: device d row r chunk c at page (d * live_rows + r) * total + c; total: at page
// d * live_rows + r, offset c * 2 KB).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "tile_rows.h"

void kernel_main() {
    const uint32_t gathered_addr = get_arg_val<uint32_t>(0);
    const uint32_t mask_addr = get_arg_val<uint32_t>(1);
    const uint32_t rows = get_arg_val<uint32_t>(2);
    const uint32_t first_chunk = get_arg_val<uint32_t>(3);
    const uint32_t chunks = get_arg_val<uint32_t>(4);
    const uint32_t total_chunks = get_arg_val<uint32_t>(5);  // 2 KB chunks per device row in the gathered tensor
    // gathered rows per device: <= rows.  Rows past it (the verify tile's dead rows) re-read row 0's chunks, so they
    // hold finite, deterministic merged scores plus their own mask row.
    const uint32_t live_rows = get_arg_val<uint32_t>(6);
    const uint32_t chunks_per_page = get_arg_val<uint32_t>(7);
    const uint32_t pages_per_row = total_chunks / chunks_per_page;
    constexpr uint32_t cb_in = 0, cb_zero = 1, cb_mask = 2, devices = SCORE_MERGE_DEVICES,
                       chunk_bytes = tile_rows::tile_bytes;
    constexpr auto gathered_args = TensorAccessorArgs<0>();
    constexpr auto mask_args = TensorAccessorArgs<gathered_args.next_compile_time_args_offset()>();
    const auto gathered = TensorAccessor(gathered_args, gathered_addr);
    const auto mask = TensorAccessor(mask_args, mask_addr);
    const Noc noc;

    CircularBuffer(cb_zero).reserve_back(1);
    if constexpr (get_named_compile_time_arg_val("noc_fill") != 0) {
        // the zero tile by reads of the core's zero region (word stores take ~5 cycles each)
        const uint32_t zero = CircularBuffer(cb_zero).get_write_ptr();
        for (uint32_t done = 0; done < chunk_bytes; done += MEM_ZEROS_SIZE) {
            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), zero + done, MEM_ZEROS_SIZE);
        }
        noc_async_read_barrier();
    } else {
        tile_rows::fill_words(CircularBuffer(cb_zero).get_write_ptr(), chunk_bytes / 4, 0);
    }
    CircularBuffer(cb_zero).push_back(1);
#ifdef QSA_LIVE
    // QSA_LIVE: args 3, 4 = first item and item count; item i = (chunk i / live_rows, row i % live_rows), live rows
    // only
    for (uint32_t item = first_chunk; item < first_chunk + chunks; ++item) {
        {
            const uint32_t chunk = item / live_rows;
            const uint32_t r = item - chunk * live_rows;
#else
    for (uint32_t chunk = first_chunk; chunk < first_chunk + chunks; ++chunk) {
        for (uint32_t r = 0; r < rows; ++r) {
#endif
            CircularBuffer(cb_in).reserve_back(devices);
            CircularBuffer(cb_mask).reserve_back(1);
            const uint32_t src_row = r < live_rows ? r : 0;
            for (uint32_t d = 0; d < devices; ++d) {
                noc.async_read(  // device d's row r, chunk c
                    gathered,
                    CircularBuffer(cb_in),
                    chunk_bytes,
                    {.page_id = (d * live_rows + src_row) * pages_per_row + chunk / chunks_per_page,
                     .offset_bytes = (chunk % chunks_per_page) * chunk_bytes},
                    {.offset_bytes = d * chunk_bytes});
            }
            noc.async_read(
                mask, CircularBuffer(cb_mask), chunk_bytes, {.page_id = r, .offset_bytes = chunk * chunk_bytes}, {});
            noc.async_read_barrier();
            CircularBuffer(cb_in).push_back(devices);
            CircularBuffer(cb_mask).push_back(1);
        }
    }
}

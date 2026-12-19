// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Writer of a row-major copy in which one tensor row is one page of the source and one page of the destination.
// It drains the ring copy_whole_rows_batched_reader.cpp fills, a batch per wait, write barrier and pop, and walks
// a batch by stepping one address from the ring's read pointer, which the whole-batch ring size makes contiguous.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    const uint32_t start_row = get_arg(args::start_row);
    const uint32_t num_rows_to_process = get_arg(args::num_rows_to_process);
    constexpr uint32_t rows_per_batch = get_arg(args::rows_per_batch);
    constexpr uint32_t bytes_per_row = get_arg(args::bytes_per_row);

    Noc noc;
    DataflowBuffer dfb_rows(dfb::rows);
    const uint32_t entry_bytes = dfb_rows.get_entry_size();
    ASSERT(dfb_rows.get_total_num_entries() % rows_per_batch == 0);

    const auto dst = TensorAccessor(tensor::dst);

    uint32_t row = start_row;
    for (uint32_t left = num_rows_to_process; left != 0;) {
        const uint32_t n = left < rows_per_batch ? left : rows_per_batch;
        dfb_rows.wait_front(n);
        uint32_t l1_read_addr = dfb_rows.get_read_ptr();
        for (uint32_t t = 0; t < n; ++t) {
            CoreLocalMem<uint32_t> src(l1_read_addr);
            noc.async_write(src, dst, bytes_per_row, {.offset_bytes = 0}, {.page_id = row + t, .offset_bytes = 0});
            l1_read_addr += entry_bytes;
        }
        noc.async_write_barrier();
        dfb_rows.pop_front(n);
        row += n;
        left -= n;
    }
}

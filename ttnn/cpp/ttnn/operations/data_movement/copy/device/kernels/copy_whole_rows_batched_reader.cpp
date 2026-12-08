// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Reader of a row-major copy in which one tensor row is one page of the source and one page of the destination.
// Rows are read straight into the ring the writer drains, a batch per reserve, read barrier and push. A batch is
// laid out by stepping one address from the ring's write pointer, so the host sizes the ring as a whole number of
// batches; only the last batch of this reader's row range may be short.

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

    const auto src = TensorAccessor(tensor::src);

    uint32_t row = start_row;
    for (uint32_t left = num_rows_to_process; left != 0;) {
        const uint32_t n = left < rows_per_batch ? left : rows_per_batch;
        dfb_rows.reserve_back(n);
        uint32_t l1_write_addr = dfb_rows.get_write_ptr();
        for (uint32_t t = 0; t < n; ++t) {
            CoreLocalMem<uint32_t> dst(l1_write_addr);
            noc.async_read(src, dst, bytes_per_row, {.page_id = row + t, .offset_bytes = 0}, {.offset_bytes = 0});
            l1_write_addr += entry_bytes;
        }
        noc.async_read_barrier();
        dfb_rows.push_back(n);
        row += n;
        left -= n;
    }
}

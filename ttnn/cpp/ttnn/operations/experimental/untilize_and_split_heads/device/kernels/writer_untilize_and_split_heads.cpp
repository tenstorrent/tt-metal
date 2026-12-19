// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Stores each untilized block as one output page.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

constexpr uint32_t TILES_PER_PAGE = get_arg(args::tiles_per_page);
constexpr uint32_t PAGE_NBYTES = get_arg(args::page_nbytes);  // 32 * D * 2

void kernel_main() {
    const uint32_t first_page = get_arg(args::first_page);
    const uint32_t num_pages = get_arg(args::num_pages);

    const auto out_acc = TensorAccessor(tensor::output);
    Noc noc;
    DataflowBuffer out_cb(dfb::out);

    for (uint32_t p = first_page; p < first_page + num_pages; ++p) {
        out_cb.wait_front(TILES_PER_PAGE);
        noc.async_write(
            CoreLocalMem<uint32_t>(out_cb.get_read_ptr()),
            out_acc,
            PAGE_NBYTES,
            {.offset_bytes = 0},
            {.page_id = p, .offset_bytes = 0});
        noc.async_writes_flushed();
        out_cb.pop_front(TILES_PER_PAGE);
    }
    noc.async_write_barrier();
}

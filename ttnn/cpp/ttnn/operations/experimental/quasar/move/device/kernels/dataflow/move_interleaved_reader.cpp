// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 reader for the MULTI_CORE interleaved move: streams this core's pages from src into the staging DFB
// one page at a time. Works for tiles and row-major sticks alike, since a page of an interleaved tensor is a tile
// or a stick. With backwards set (dst above an overlapping src), pages are walked from start_id downwards.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    const uint32_t start_id = get_arg(args::start_id);
    const uint32_t num_pages = get_arg(args::num_pages);

    constexpr uint32_t page_size = get_arg(args::page_size);
    constexpr bool backwards = get_arg(args::backwards) == 1;

    Noc noc;
    DataflowBuffer dfb(dfb::staging);
    const auto src = TensorAccessor(tensor::input);

    for (uint32_t n = 0; n < num_pages; ++n) {
        const uint32_t page_id = backwards ? start_id - n : start_id + n;
        dfb.reserve_back(1);
        noc.async_read(src, dfb, page_size, {.page_id = page_id, .offset_bytes = 0}, {.offset_bytes = 0});
        noc.async_read_barrier();
        dfb.push_back(1);
    }
}

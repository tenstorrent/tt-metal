// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 writer for the MULTI_CORE interleaved move: drains the staging DFB to dst one page at a time, in the
// same page order as move_interleaved_reader.cpp.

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
    const auto dst = TensorAccessor(tensor::output);

    for (uint32_t n = 0; n < num_pages; ++n) {
        const uint32_t page_id = backwards ? start_id - n : start_id + n;
        dfb.wait_front(1);
        noc.async_write(dfb, dst, page_size, {.offset_bytes = 0}, {.page_id = page_id, .offset_bytes = 0});
        noc.async_write_barrier();
        dfb.pop_front(1);
    }
}

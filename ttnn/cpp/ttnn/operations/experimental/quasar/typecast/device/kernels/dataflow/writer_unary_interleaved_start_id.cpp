// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    const uint32_t num_pages = get_arg(args::num_pages);
    const uint32_t start_id = get_arg(args::start_id);

    Noc noc;
    // dfb holds the tiles/sticks to drain to the destination tensor; the host binds this kernel as
    // its consumer.
    DataflowBuffer dfb(dfb::out);

#ifdef ENTRIES_PER_PAGE
    // The op sets these when a page spans several DFB entries, or is shorter than one.
    constexpr uint32_t onepage = ENTRIES_PER_PAGE;
    constexpr uint32_t page_bytes = PAGE_BYTES;
#else
    // One page per DFB entry (works for both TILE and ROW_MAJOR layouts)
    constexpr uint32_t onepage = 1;
    const uint32_t page_bytes = dfb.get_entry_size();
#endif

#ifdef OUT_SHARDED
    // Output is sharded in place; the wait is only a readiness handshake. Pop to
    // leave the DFB balanced.
    dfb.wait_front(num_pages * onepage);
    dfb.pop_front(num_pages * onepage);
#else

    const auto s = TensorAccessor(tensor::dst);

#ifdef BACKWARDS
    uint32_t end_id = start_id - num_pages;
    for (uint32_t i = start_id; i != end_id; --i) {
#else
    uint32_t end_id = start_id + num_pages;
    for (uint32_t i = start_id; i < end_id; ++i) {
#endif
        dfb.wait_front(onepage);
        noc.async_write(dfb, s, page_bytes, {}, {.page_id = i});
        noc.async_writes_flushed();
        dfb.pop_front(onepage);
    }
    noc.async_write_barrier();
#endif
}

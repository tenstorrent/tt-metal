// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

// Reads num_pages output pages of a ROW_MAJOR slice whose output pages are a range of the input's,
// starting at input page start_id, into the bound Dataflow Buffer. Each output page is the entry's
// size of its input page, from offset_bytes on, so a slice of the last dim reads that dim's range.
void kernel_main() {
    const uint32_t num_pages = get_arg(args::num_pages);
    const uint32_t start_id = get_arg(args::start_id);
    const uint32_t offset_bytes = get_arg(args::offset_bytes);

    Noc noc;
    DataflowBuffer dfb(dfb::in);
    const uint32_t page_bytes = dfb.get_entry_size();
    const auto s = TensorAccessor(tensor::src);

    for (uint32_t i = start_id; i < start_id + num_pages; ++i) {
        dfb.reserve_back(1);
        noc.async_read(s, dfb, page_bytes, {.page_id = i, .offset_bytes = offset_bytes}, {.offset_bytes = 0});
        noc.async_read_barrier();
        dfb.push_back(1);
    }
}

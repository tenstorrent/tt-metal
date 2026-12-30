// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

// Reads num_pages output pages of a ROW_MAJOR slice, starting at output page start_id, into the
// bound Dataflow Buffer. The output pages are indexed by four dims [d0, d1, d2, d3]: the output's
// dims except the last, padded with leading 1s. Output page (i0, i1, i2, i3) is input page
// in_start + i0 * step0 + i1 * step1 + i2 * step2 + i3 * step3. Each read takes the entry size,
// starting at offset_bytes into the input page.
//
// Runtime args: num_pages and start_id. Common runtime args, the same on every core: d1, d2, d3,
// in_start, step0 to step3 (in input pages) and offset_bytes.
void kernel_main() {
    const uint32_t num_pages = get_arg(args::num_pages);
    const uint32_t start_id = get_arg(args::start_id);
    const uint32_t d1 = get_arg(args::d1);
    const uint32_t d2 = get_arg(args::d2);
    const uint32_t d3 = get_arg(args::d3);
    const uint32_t step0 = get_arg(args::step0);
    const uint32_t step1 = get_arg(args::step1);
    const uint32_t step2 = get_arg(args::step2);
    const uint32_t step3 = get_arg(args::step3);
    const uint32_t offset_bytes = get_arg(args::offset_bytes);

    Noc noc;
    DataflowBuffer dfb(dfb::in);
    const uint32_t page_bytes = dfb.get_entry_size();
    const auto s = TensorAccessor(tensor::src);

    if (num_pages == 0) {
        return;
    }
    uint32_t i3 = start_id % d3;
    uint32_t i2 = (start_id / d3) % d2;
    uint32_t i1 = (start_id / (d3 * d2)) % d1;
    const uint32_t i0 = start_id / (d3 * d2 * d1);
    // The carries below can wrap around as unsigned values. That cancels out, because every page
    // they reach is in range.
    uint32_t page = get_arg(args::in_start) + i0 * step0 + i1 * step1 + i2 * step2 + i3 * step3;
    for (uint32_t n = 0; n < num_pages; ++n) {
        dfb.reserve_back(1);
        noc.async_read(s, dfb, page_bytes, {.page_id = page, .offset_bytes = offset_bytes}, {.offset_bytes = 0});
        noc.async_read_barrier();
        dfb.push_back(1);

        page += step3;
        if (++i3 == d3) {
            i3 = 0;
            page += step2 - d3 * step3;
            if (++i2 == d2) {
                i2 = 0;
                page += step1 - d2 * step2;
                if (++i1 == d1) {
                    i1 = 0;
                    page += step0 - d1 * step1;
                }
            }
        }
    }
}

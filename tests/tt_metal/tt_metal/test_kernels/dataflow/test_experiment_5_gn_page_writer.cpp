// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr std::uint32_t num_pages = get_arg(args::num_pages);
    const std::uint32_t first_page = get_arg(args::first_page);

    const auto out_accessor = TensorAccessor(tensor::out);
    DataflowBuffer dfb_out(dfb::out);
    Noc noc;

    for (std::uint32_t page = 0; page < num_pages; ++page) {
        noc.async_write<NocOptions::TXN_ID>(dfb_out, out_accessor, {}, {.page_id = first_page + page});
    }

    dfb_out.finish();
    dfb_out.write_barrier(noc);
}

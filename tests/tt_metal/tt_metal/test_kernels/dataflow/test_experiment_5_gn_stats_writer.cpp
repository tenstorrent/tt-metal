// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr std::uint32_t tile_cols = get_arg(args::tile_cols);
    constexpr std::uint32_t num_neos = get_arg(args::num_neos);
    constexpr std::uint32_t num_stats = get_arg(args::num_stats);

    const auto out_accessor = TensorAccessor(tensor::out);
    DataflowBuffer dfb_out(dfb::out);
    Noc noc;

    // STRIDED round-robins over the Neos, so consecutive pages cycle through the Neos for each sums tile.
    for (std::uint32_t page = 0; page < num_stats * tile_cols * num_neos; ++page) {
        noc.async_write<NocOptions::TXN_ID>(dfb_out, out_accessor, {}, {.page_id = page});
    }

    dfb_out.finish();
    dfb_out.write_barrier(noc);
}

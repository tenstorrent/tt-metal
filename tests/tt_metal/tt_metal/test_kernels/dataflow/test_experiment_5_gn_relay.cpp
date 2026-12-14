// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr std::uint32_t num_tiles = get_arg(args::num_tiles);

    DataflowBuffer dfb_src(dfb::src);
    DataflowBuffer dfb_dst(dfb::dst);
    Noc noc;
    UnicastEndpoint self;

    // Forward every tile, in arrival order, from a Neo-produced DFB to a DFB the Neos read.
    for (std::uint32_t i = 0; i < num_tiles; ++i) {
        dfb_src.wait_front(1);
        dfb_dst.reserve_back(1);
        noc.async_write(
            dfb_src,
            self,
            dfb_src.get_entry_size(),
            {},
            {.noc_x = my_x[noc.get_noc_id()], .noc_y = my_y[noc.get_noc_id()], .addr = dfb_dst.get_write_ptr()});
        noc.async_write_barrier();
        dfb_dst.push_back(1);
        dfb_src.pop_front(1);
    }
}

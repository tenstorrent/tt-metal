// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer kernel for register-based argmax over a non-HW dim (NC-style).
// Writes UINT32 output tiles produced by the compute kernel from dfb::out0 to
// the interleaved output buffer (DRAM or L1).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    // Runtime args
    const uint32_t num_output_tiles = get_arg(args::num_output_tiles);
    const uint32_t start_id = get_arg(args::start_id);

    constexpr uint32_t onetile = 1;

    const auto s0 = TensorAccessor(tensor::output);

    const Noc noc;
    DataflowBuffer dfb(dfb::out0);
    const uint32_t tile_bytes = dfb.get_tile_size();

    for (uint32_t out_i = 0; out_i < num_output_tiles; ++out_i) {
        const uint32_t write_tile_id = start_id + out_i;
        dfb.wait_front(onetile);
        noc.async_write(dfb, s0, tile_bytes, {.offset_bytes = 0}, {.page_id = write_tile_id});
        noc.async_write_barrier();
        dfb.pop_front(onetile);
    }
}

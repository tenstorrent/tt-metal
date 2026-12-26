// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer for the output-stationary embedding backward: every work unit's finished tiles are written once.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "api/core_local_mem.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    const uint32_t first_unit = get_arg(args::first_unit);
    const uint32_t unit_stride = get_arg(args::unit_stride);
    const uint32_t total_units = get_arg(args::total_units);

    constexpr uint32_t hidden_tiles = get_arg(args::hidden_tiles);
    constexpr uint32_t tiles = get_arg(args::chunk_tiles);
    constexpr uint32_t num_chunks = get_arg(args::num_chunks);

    const auto out_s = TensorAccessor(tensor::output);
    Noc noc;
    DataflowBuffer dfb_out(dfb::out);
    constexpr uint32_t out_tile_bytes = get_tile_size(dfb::out);

    for (uint32_t u = first_unit; u < total_units; u += unit_stride) {
        const uint32_t r = u / num_chunks;
        const uint32_t c = u % num_chunks;
        const uint32_t first_tile = c * tiles;

        dfb_out.wait_front(tiles);
        uint32_t l1 = dfb_out.get_read_ptr();
        for (uint32_t t = 0; t < tiles; ++t) {
            noc.async_write(
                CoreLocalMem<uint32_t>(l1), out_s, out_tile_bytes, {}, {.page_id = r * hidden_tiles + first_tile + t});
            l1 += out_tile_bytes;
        }
        noc.async_writes_flushed();
        dfb_out.pop_front(tiles);
    }
    noc.async_write_barrier();
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

/*
 * Reads LayerNorm inputs from interleaved DRAM for Welford pre-allgather.
 * LayerNorm only; non-sharded; no 2D variants.
 */

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "api/debug/assert.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    const uint32_t NCHt = get_arg(args::NCHt);                // Number of NCH tiles
    const uint32_t Wt = get_arg(args::Wt);                    // Width in tiles
    const uint32_t tile_offset = get_arg(args::tile_offset);  // Tile offset for this core

    const Noc noc;
    DataflowBuffer dfb_inp(dfb::inp);

    const uint32_t src0_tile_bytes = dfb_inp.get_tile_size();

    constexpr uint32_t input_block_size = get_arg(args::input_block_size);

    const auto src_a = TensorAccessor(tensor::src);

    uint32_t inp_tile_idx = tile_offset;

    for (uint32_t ncht = 0; ncht < NCHt; ncht++) {
        for (uint32_t wt = 0; wt < Wt; wt += input_block_size) {
            dfb_inp.reserve_back(input_block_size);
            uint32_t inp_wr_offset = 0;
            for (uint32_t r = 0; r < input_block_size && wt + r < Wt; r++) {
                noc.async_read(
                    src_a,
                    dfb_inp,
                    src_a.get_aligned_page_size(),
                    {.page_id = inp_tile_idx},
                    {.offset_bytes = inp_wr_offset});
                inp_wr_offset += src0_tile_bytes;
                inp_tile_idx++;
            }
            noc.async_read_barrier();
            dfb_inp.push_back(input_block_size);
        }
    }
}

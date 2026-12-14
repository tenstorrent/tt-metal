// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

/*
 * Writes tiles from output buffer to interleaved DRAM.
 * Kept simple for DIT LayerNorm pre/post all-gather.
 */

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t Wt = get_arg(args::Wt);
    constexpr uint32_t block_size = get_arg(args::block_size);

    const uint32_t tile_row_start = get_arg(args::tile_row_start);
    const uint32_t tile_row_end = get_arg(args::tile_row_end);

    const Noc noc;
    DataflowBuffer dfb_out(dfb::out);
    const uint32_t tile_bytes = dfb_out.get_tile_size();

    const auto s = TensorAccessor(tensor::dst);

    uint32_t output_tile_idx = tile_row_start * Wt;
    for (uint32_t tile_row = tile_row_start; tile_row < tile_row_end; tile_row++) {
        for (uint32_t col_tile = 0; col_tile < Wt; col_tile += block_size) {
            dfb_out.wait_front(block_size);
            uint32_t l1_read_offset = 0;
            for (uint32_t i = 0; i < block_size && col_tile + i < Wt; i++) {
                noc.async_write(
                    dfb_out,
                    s,
                    s.get_aligned_page_size(),
                    {.offset_bytes = l1_read_offset},
                    {.page_id = output_tile_idx});
                output_tile_idx++;
                l1_read_offset += tile_bytes;
            }
            noc.async_writes_flushed();
            dfb_out.pop_front(block_size);
        }
    }
    noc.async_write_barrier();
}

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
    const uint32_t num_rows = get_arg(args::num_rows);
    const uint32_t tile_offset = get_arg(args::tile_offset);

    constexpr uint32_t output_block_size = get_arg(args::output_block_size);

    const Noc noc;
    DataflowBuffer dfb_out(dfb::out);
    const uint32_t tile_bytes = dfb_out.get_tile_size();

    const auto s = TensorAccessor(tensor::dst);

    uint32_t tile_id = tile_offset;
    for (uint32_t i = 0; i < num_rows; i++) {
        dfb_out.wait_front(output_block_size);
        uint32_t l1_read_offset = 0;
        for (uint32_t j = 0; j < output_block_size; j++) {
            noc.async_write(
                dfb_out, s, s.get_aligned_page_size(), {.offset_bytes = l1_read_offset}, {.page_id = tile_id});
            tile_id++;
            l1_read_offset += tile_bytes;
        }
        noc.async_writes_flushed();
        dfb_out.pop_front(output_block_size);
    }
    noc.async_write_barrier();
}

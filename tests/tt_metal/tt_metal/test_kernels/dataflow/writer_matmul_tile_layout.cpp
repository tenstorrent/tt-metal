// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0: named runtime args, a DataflowBuffer binding "in" (consumer) and a tensor binding "out_tensor" (one tile
// per page).

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    // out tensor args
    uint32_t out_tensor_start_tile_id = get_arg(args::out_tensor_start_tile_id);
    uint32_t out_tensor_stride_w = get_arg(args::out_tensor_stride_w);
    uint32_t out_tensor_stride_h = get_arg(args::out_tensor_stride_h);
    uint32_t out_tensor_next_subblock_stride_w = get_arg(args::out_tensor_next_subblock_stride_w);
    uint32_t out_tensor_next_subblock_stride_h = get_arg(args::out_tensor_next_subblock_stride_h);

    // out subblock args
    uint32_t out_subblock_w = get_arg(args::out_subblock_w);
    uint32_t out_subblock_h = get_arg(args::out_subblock_h);
    uint32_t out_subblock_tile_count = get_arg(args::out_subblock_tile_count);
    uint32_t out_num_subblocks_w = get_arg(args::out_num_subblocks_w);
    uint32_t out_num_subblocks_h = get_arg(args::out_num_subblocks_h);

    Noc noc;
    DataflowBuffer dfb_in(dfb::in);

    // single-tile
    uint32_t single_tile_size_bytes = dfb_in.get_entry_size();

    const auto s = TensorAccessor(tensor::out_tensor);

    uint32_t out_tensor_sbh_start_tile_id = out_tensor_start_tile_id;
    for (uint32_t sbh = 0; sbh < out_num_subblocks_h; sbh++) {
        uint32_t out_tensor_sbw_start_tile_id = out_tensor_sbh_start_tile_id;
        for (uint32_t sbw = 0; sbw < out_num_subblocks_w; sbw++) {
            uint32_t out_tensor_sb_row_start_tile_id = out_tensor_sbw_start_tile_id;

            dfb_in.wait_front(out_subblock_tile_count);

            for (uint32_t h = 0; h < out_subblock_h; h++) {
                uint32_t out_tensor_tile_id = out_tensor_sb_row_start_tile_id;
                for (uint32_t w = 0; w < out_subblock_w; w++) {
                    noc.async_write(
                        dfb_in,
                        s,
                        single_tile_size_bytes,
                        {.offset_bytes = ((h * out_subblock_w + w) * single_tile_size_bytes)},
                        {.page_id = out_tensor_tile_id});

                    out_tensor_tile_id += out_tensor_stride_w;
                }
                out_tensor_sb_row_start_tile_id += out_tensor_stride_h;
            }

            noc.async_write_barrier();
            dfb_in.pop_front(out_subblock_tile_count);
            out_tensor_sbw_start_tile_id += out_tensor_next_subblock_stride_w;
        }
        out_tensor_sbh_start_tile_id += out_tensor_next_subblock_stride_h;
    }
}

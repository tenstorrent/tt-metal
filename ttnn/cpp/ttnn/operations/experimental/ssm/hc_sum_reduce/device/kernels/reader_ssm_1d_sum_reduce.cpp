// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"

void kernel_main() {
    Noc noc;

    uint32_t input_num_blocks_w_per_core = get_arg(args::input_num_blocks_w_per_core);
    uint32_t start_id = get_arg(args::start_id);
    uint32_t input_num_blocks_h = get_arg(args::input_num_blocks_h);
    uint32_t input_total_blocks_w = get_arg(args::input_total_blocks_w);

    DataflowBuffer scalar_dfb(dfb::scalar);
    dataflow_kernel_lib::
        calculate_and_prepare_reduce_scaler<dfb::scalar, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_COL>(
            scalar_dfb);

    DataflowBuffer input_dfb(dfb::input);
    const uint32_t input_tile_bytes = input_dfb.get_tile_size();

    // ublocks size defined in tiles
    constexpr uint32_t onetile = 1;
    const auto s = TensorAccessor(tensor::input);

    // read a ublock of tiles from src to CB, and then push the ublock to unpacker
    for (uint32_t block_h_id = 0; block_h_id < input_num_blocks_h; block_h_id++) {
        uint32_t end_id = start_id + input_num_blocks_w_per_core;
        for (uint32_t i = start_id; i < end_id; i++) {
            input_dfb.reserve_back(onetile);
            noc.async_read(
                s,
                input_dfb,
                input_tile_bytes,
                {.page_id = (block_h_id * input_total_blocks_w) + i},
                {.offset_bytes = 0});
            noc.async_read_barrier();
            input_dfb.push_back(onetile);
        }
    }
}

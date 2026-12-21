// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// tests/ttnn/unit_tests/operations/debug/kernels/program_spec_mul/reader.cpp with a third input: reads tiles
// start_id .. start_id + num_tiles - 1 of tensors a, b and c into dataflow buffers in0, in1 and in2, one tile of
// each at a time.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    const uint32_t num_tiles = get_arg(args::num_tiles);
    const uint32_t start_id = get_arg(args::start_id);

    DataflowBuffer dfb_a(dfb::in0);
    DataflowBuffer dfb_b(dfb::in1);
    DataflowBuffer dfb_c(dfb::in2);
    Noc noc;
    const auto tensor_a = TensorAccessor(tensor::a);
    const auto tensor_b = TensorAccessor(tensor::b);
    const auto tensor_c = TensorAccessor(tensor::c);
    const uint32_t tile_bytes = dfb_a.get_tile_size();

    for (uint32_t i = start_id; i < start_id + num_tiles; ++i) {
        dfb_a.reserve_back(1);
        dfb_b.reserve_back(1);
        dfb_c.reserve_back(1);
        noc.async_read(tensor_a, dfb_a, tile_bytes, {.page_id = i}, {.offset_bytes = 0});
        noc.async_read(tensor_b, dfb_b, tile_bytes, {.page_id = i}, {.offset_bytes = 0});
        noc.async_read(tensor_c, dfb_c, tile_bytes, {.page_id = i}, {.offset_bytes = 0});
        noc.async_read_barrier();
        dfb_a.push_back(1);
        dfb_b.push_back(1);
        dfb_c.push_back(1);
    }
}

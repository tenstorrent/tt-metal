// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include <api/debug/dprint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/local_tensor_accessor.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t input0_num_tiles_height = get_arg(args::input0_num_tiles_height);
    constexpr uint32_t input0_num_tiles_width = get_arg(args::input0_num_tiles_width);
    constexpr uint32_t input1_num_tiles_height = get_arg(args::input1_num_tiles_height);
    constexpr uint32_t input1_num_tiles_width = get_arg(args::input1_num_tiles_width);

    constexpr uint32_t tile_size = get_arg(args::tile_size);
    constexpr uint32_t groups = get_arg(args::groups);

    constexpr uint32_t input0_stride = tile_size * input0_num_tiles_width / groups;
    constexpr uint32_t input1_stride = tile_size * input1_num_tiles_width / groups;

    constexpr uint32_t width_len_bytes = tile_size * (input0_num_tiles_width + input1_num_tiles_width);

    Noc noc;
    // The output shard is in this core's L1 and nothing downstream drains it, so it is reached as
    // node-local tensor memory rather than through a dataflow buffer.
    const LocalTensorAccessor<uint32_t> output(tensor::output);
    DataflowBuffer output_transpose_dfb(dfb::output_transpose);

    uint32_t write_offset = 0;
    for (uint32_t i = 0; i < input0_num_tiles_height; i++) {
        output_transpose_dfb.wait_front(input0_num_tiles_width + input1_num_tiles_width);

        const uint32_t base_l1_read_addr_0 = output_transpose_dfb.get_read_ptr();
        noc.async_read(
            UnicastEndpoint{},
            output,
            width_len_bytes,
            {.noc_x = (uint32_t)my_x[noc.get_noc_id()],
             .noc_y = (uint32_t)my_y[noc.get_noc_id()],
             .addr = base_l1_read_addr_0},
            {.offset_bytes = write_offset});
        write_offset += width_len_bytes;

        noc.async_read_barrier();

        output_transpose_dfb.pop_front(input0_num_tiles_width + input1_num_tiles_width);
    }
}

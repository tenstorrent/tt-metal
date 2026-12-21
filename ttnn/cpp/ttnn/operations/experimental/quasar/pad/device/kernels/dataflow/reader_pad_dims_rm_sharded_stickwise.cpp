// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 port of the width-only (stickwise) sharded pad reader (private to
// PadRmShardedWidthOnlyProgramFactory). Device-side logic is unchanged; resource access moves to the
// Metal 2.0 named handles (dfb::/tensor::/args::):
//   - The input and output shards are reached in place through tensor::input / tensor::output, as in the
//     height-only reader: their local L1 bases come from noc_address_backend::extract_local_address(
//     s.get_noc_addr(0)). (The input shard is no longer a borrowed self-loop DFB, which Gen2 rejects.)
//   - c_16 output shard -> dfb::cb_output_shard (borrowed-from-output; writer PRODUCER, reader CONSUMER):
//     it orders the reader's patch of each padded stick after the writer's padding.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "ttnn/operations/data_movement/common/kernels/common.hpp"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t unpadded_stick_bytes = get_arg(args::unpadded_stick_bytes);
    constexpr uint32_t unpadded_shard_height = get_arg(args::unpadded_shard_height);
    constexpr uint32_t W_front_pad_bytes = get_arg(args::W_front_pad_bytes);
    constexpr uint32_t unpadded_stick_step = get_arg(args::unpadded_stick_step);
    constexpr uint32_t padded_stick_step = get_arg(args::padded_stick_step);

    DataflowBuffer cb_output_shard(dfb::cb_output_shard);

    const auto s_in = TensorAccessor(tensor::input);
    const auto s_out = TensorAccessor(tensor::output);
    uint32_t input_stick_addr = noc_address_backend::extract_local_address(s_in.get_noc_addr(0));
    uint32_t output_stick_addr = noc_address_backend::extract_local_address(s_out.get_noc_addr(0));

    // fill the sticks that aren't entirely padding with data from the input tensor
    for (uint32_t h = 0; h < unpadded_shard_height; h++) {
        cb_output_shard.wait_front(1);  // wait for the writer to fill this stick with padding

        // Copy the input stick into the padded output stick after the front padding. The shared CPU copy: on
        // Quasar DM it reads and writes through the uncached L1 alias (the writer's NoC write just filled this
        // stick) and fences the stores; on WH/BH it is memmove plus a store drain.
        tt::data_movement::common::copy_via_memmove<false>(
            output_stick_addr + W_front_pad_bytes, input_stick_addr, unpadded_stick_bytes);

        cb_output_shard.pop_front(1);

        input_stick_addr += unpadded_stick_step;
        output_stick_addr += padded_stick_step;
    }
}

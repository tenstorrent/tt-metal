// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Quasar output writer for the bilinear grid_sample and rotate factories (compute built with PACK_TO_STAGE).
//
// The compute kernel packs each interpolated point as full 32x32 untilized tiles into one dfb::stage entry; row 0
// of that entry is the point's channels, contiguous. An output stick holds entries_per_stick points side by side
// (grid_sample's batch_output_channels; otherwise 1), so entry k of stick s goes to byte k * entry_nbytes of it:
//   - interleaved output: page start_stick_id + s, through tensor::output;
//   - OUTPUT_SHARDED:      stick s of this core's output shard (tensor::output read as local L1).

#include <stdint.h>
#include <api/dataflow/dataflow_api.h>
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#ifdef OUTPUT_SHARDED
#include "api/tensor/local_tensor_accessor.h"
#endif

void kernel_main() {
    const uint32_t num_sticks_to_write = get_arg(args::num_sticks_to_write);
    constexpr uint32_t entries_per_stick = get_arg(args::entries_per_stick);
    constexpr uint32_t entry_nbytes = get_arg(args::entry_nbytes);

    DataflowBuffer stage_dfb(dfb::stage);
    Noc noc;

#ifdef OUTPUT_SHARDED
    constexpr uint32_t output_stick_stride = get_arg(args::output_stick_stride);
    const LocalTensorAccessor<uint32_t> output(tensor::output);
#else
    const uint32_t start_stick_id = get_arg(args::start_stick_id);
    const auto output = TensorAccessor(tensor::output);
#endif

    for (uint32_t s = 0; s < num_sticks_to_write; s++) {
        for (uint32_t k = 0; k < entries_per_stick; k++) {
            stage_dfb.wait_front(1);
#ifdef OUTPUT_SHARDED
            noc.async_write(
                stage_dfb, output, entry_nbytes, {}, {.offset_bytes = s * output_stick_stride + k * entry_nbytes});
#else
            noc.async_write(
                stage_dfb, output, entry_nbytes, {}, {.page_id = start_stick_id + s, .offset_bytes = k * entry_nbytes});
#endif
            noc.async_write_barrier();
            stage_dfb.pop_front(1);
        }
    }
}

// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    uint32_t stick_size = get_arg(args::stick_size);
    uint32_t num_sticks = get_arg(args::num_sticks);
    uint32_t start_id = get_arg(args::start_id);
    uint32_t num_shards = get_arg(args::num_shards);

    DataflowBuffer dfb_out0(dfb::out0);

    Noc noc;
    const auto s0 = TensorAccessor(tensor::dst);

#ifdef BACKWARDS
    uint32_t end_id = start_id - num_sticks;
    for (uint32_t i = start_id; i != end_id; --i) {
        for (uint32_t k = num_shards; k > 0; --k) {
            uint32_t shard_idx = k - 1;
#else
    uint32_t end_id = start_id + num_sticks;
    for (uint32_t i = start_id; i < end_id; ++i) {
        for (uint32_t k = 0; k < num_shards; k++) {
            uint32_t shard_idx = k;
#endif
            uint32_t stick_index = i * num_shards + shard_idx;
            dfb_out0.wait_front(1);
            noc.async_write(dfb_out0, s0, stick_size, {.offset_bytes = 0}, {.page_id = stick_index, .offset_bytes = 0});
            noc.async_write_barrier();
            dfb_out0.pop_front(1);
        }
    }
}

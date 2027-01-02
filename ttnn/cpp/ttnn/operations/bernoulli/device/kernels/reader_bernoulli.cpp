// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    uint32_t start_id = get_arg(args::start_id);
    uint32_t num_tiles = get_arg(args::num_tiles);
    uint32_t end_id = start_id + num_tiles;

    const auto input_addrg = TensorAccessor(tensor::input);

    Noc noc;
    DataflowBuffer in_dfb(dfb::in);

    const uint32_t page_bytes = in_dfb.get_entry_size();

    for (uint32_t i = start_id; i < end_id; ++i) {
        in_dfb.reserve_back(1);
        noc.async_read(input_addrg, in_dfb, page_bytes, {.page_id = i}, {.offset_bytes = 0});
        noc.async_read_barrier();
        in_dfb.push_back(1);
    }
}

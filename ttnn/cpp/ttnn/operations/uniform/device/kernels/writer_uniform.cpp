// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    std::uint32_t start_id = get_arg(args::start_id);
    std::uint32_t num_tiles = get_arg(args::num_tiles);
    std::uint32_t end_id = start_id + num_tiles;

    const auto output_addrg = TensorAccessor(tensor::output);

    Noc noc;
    DataflowBuffer output_dfb(dfb::out);

    const std::uint32_t page_bytes = output_dfb.get_entry_size();

    for (std::uint32_t i = start_id; i < end_id; ++i) {
        output_dfb.wait_front(1);
        std::uint32_t output_dfb_read_ptr = output_dfb.get_read_ptr();
        noc.async_write(CoreLocalMem<std::uint32_t>(output_dfb_read_ptr), output_addrg, page_bytes, {}, {.page_id = i});
        noc.async_writes_flushed();
        output_dfb.pop_front(1);
    }
    noc.async_write_barrier();
}

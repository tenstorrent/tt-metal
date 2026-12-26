// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t output_page_size = get_arg(args::output_page_size);

    // This core's share of the tensor
    const uint32_t start_page_index = get_arg(args::page_start_offset);
    const uint32_t end_page_index = start_page_index + get_arg(args::num_pages);

    const auto output = TensorAccessor(tensor::output);

    Noc noc;
    DataflowBuffer scratch(dfb::scratch);

    for (uint32_t page_index = start_page_index; page_index < end_page_index; ++page_index) {
        scratch.wait_front(1);
        noc.async_write(scratch, output, output_page_size, {}, {.page_id = page_index});
        noc.async_writes_flushed();
        scratch.pop_front(1);
    }
    noc.async_write_barrier();
}

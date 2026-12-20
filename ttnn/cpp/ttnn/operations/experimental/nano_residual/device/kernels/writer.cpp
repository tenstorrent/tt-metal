// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t output_addr = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    const uint32_t start_tile = get_arg_val<uint32_t>(2);
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr auto output_args = TensorAccessorArgs<1>();
    const auto output = TensorAccessor(output_args, output_addr);
    const uint32_t page_bytes = get_local_cb_interface(cb_out).fifo_page_size;
    Noc noc;
    DataflowBuffer output_buffer(cb_out);
    for (uint32_t tile = 0; tile < num_tiles; ++tile) {
        output_buffer.wait_front(1);
        noc.async_write(output_buffer, output, page_bytes, {}, {.page_id = start_tile + tile});
        noc.async_writes_flushed();
        output_buffer.pop_front(1);
    }
    noc.async_write_barrier();
}

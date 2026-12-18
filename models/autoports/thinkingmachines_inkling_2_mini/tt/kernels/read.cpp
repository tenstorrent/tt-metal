// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

// A reader owns an aligned stripe plus its core index to phase the banks.
void kernel_main() {
    constexpr auto args = TensorAccessorArgs<0>();
    const auto weights = TensorAccessor(args, get_arg_val<uint32_t>(0));
    uint32_t start = get_arg_val<uint32_t>(1);
    uint32_t count = get_arg_val<uint32_t>(2);
    uint32_t batch = get_arg_val<uint32_t>(3);
    const Noc noc;
    DataflowBuffer buf(0);
    buf.reserve_back(16);
    for (uint32_t tile = start; tile < start + count; tile += batch) {
        for (uint32_t k = 0; k < batch; ++k) {
            noc.async_read(weights, buf, 2048, {.page_id = tile + k}, {.offset_bytes = 2048 * k});
        }
        noc.async_read_barrier();
    }
    constexpr auto out_args = TensorAccessorArgs<args.next_compile_time_args_offset()>();
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(4));
    buf.push_back(16);
    buf.wait_front(16);
    noc.async_write(buf, out, 32, {.offset_bytes = 0}, {.page_id = get_arg_val<uint32_t>(5)});
    noc.async_write_barrier();
    buf.pop_front(16);
}

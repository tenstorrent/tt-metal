// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// lane_ccl reduce-scatter, a summing core, writer: the group's sums to the output pages, then the core's call count.
// Compile-time args: TensorAccessorArgs output. Runtime args: 0 rank, 1 group, 2 output address, 3 the call count.
#include "api/dataflow/dataflow_api.h"
#include "groups.h"

void kernel_main() {
    const uint32_t group = get_arg_val<uint32_t>(1), tiles = group_size(group);
    constexpr uint32_t half_bytes = 1024;
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(2));
    cb_wait_front(cb_out, tiles);
    const uint32_t from = get_read_ptr(cb_out);
    for (uint32_t t = 0; t < tiles; ++t) {
        noc_async_write(from + t * half_bytes, out.get_noc_addr(group_first(group) + t), half_bytes);
    }
    noc_async_write_barrier();
    volatile tt_l1_ptr uint32_t* calls = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(3));
    *calls = *calls + 1;  // the reader has read it: the sums follow its tiles
}

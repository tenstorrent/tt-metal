// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// For steps sampled on the host: a stream core's raw logits from L1 to pages first.. of a DRAM tensor (page = tile column).
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t src = get_arg_val<uint32_t>(0), dst = get_arg_val<uint32_t>(1), first = get_arg_val<uint32_t>(2);
    const uint32_t n = get_arg_val<uint32_t>(3), bytes = get_arg_val<uint32_t>(4);
    const auto t = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), dst, bytes);
    for (uint32_t i = 0; i < n; ++i) {
        noc_async_write(src + i * bytes, t.get_noc_addr(first + i), bytes);
    }
    noc_async_write_barrier();
}

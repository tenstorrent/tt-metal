// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Tests: a piece of this core's L1 to one page of a row-major DRAM tensor.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t src = get_arg_val<uint32_t>(0), dst = get_arg_val<uint32_t>(1), page = get_arg_val<uint32_t>(2), n = get_arg_val<uint32_t>(3);
    const auto t = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), dst, n);
    for (uint32_t o = 0; o < n; o += 8192) {
        noc_async_write(src + o, t.get_noc_addr(page) + o, n - o < 8192 ? n - o : 8192);
    }
    noc_async_write_barrier();
}

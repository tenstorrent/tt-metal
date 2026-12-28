// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const auto output = TensorAccessor(TensorAccessorArgs<0>(), get_arg_val<uint32_t>(0), 2048);
    const auto first = get_arg_val<uint32_t>(1);
    for (uint32_t n = 0; n < 17; ++n) {
        cb_wait_front(16, 1);
        if (first + n < 2008) {
            noc_async_write(get_read_ptr(16), output.get_noc_addr(first + n), 2048);
            noc_async_write_barrier();
        }
        cb_pop_front(16, 1);
    }
}

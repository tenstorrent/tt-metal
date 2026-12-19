// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const auto dst = TensorAccessor(TensorAccessorArgs<0>(), get_arg_val<uint32_t>(0), 4608);
    const auto off = get_arg_val<uint32_t>(1) * 192;
    for (uint32_t p = 0; p < 6; ++p) {
        cb_wait_front(16, 6);
        for (uint32_t i = 0; i < 64; ++i) {
            noc_async_write(get_read_ptr(16) + i * 192, dst.get_noc_addr(64 * p + i) + off, 192);
        }
        noc_async_write_barrier();
        cb_pop_front(16, 6);
    }
}

// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto args = TensorAccessorArgs<0>();
    const auto source = TensorAccessor(args, get_arg_val<uint32_t>(0), 2048);
    const uint32_t start = get_arg_val<uint32_t>(1);
    const uint32_t count = get_arg_val<uint32_t>(2);
    const uint32_t depth = get_arg_val<uint32_t>(3);
    cb_reserve_back(0, 32);
    const uint32_t buf = get_write_ptr(0);
    for (uint32_t i = 0; i < count; i += depth) {
        for (uint32_t j = 0; j < depth; ++j) {
            noc_async_read_tile(start + i + j, source, buf + j * 2048);
        }
        noc_async_read_barrier();
    }
}

// SPDX-License-Identifier: Apache-2.0
#include "../projection/sync.hpp"

void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    const auto partial = TensorAccessor(a, get_arg_val<uint32_t>(0), 6144);
    uint32_t rows = get_arg_val<uint32_t>(1);
    await_input(2);
    for (uint32_t i = 0; i < rows; ++i) {
        cb_reserve_back(15, 3);
        noc_async_read(partial.get_noc_addr(i), get_write_ptr(15), 6144);
        noc_async_read_barrier();
        cb_push_back(15, 3);
    }
}

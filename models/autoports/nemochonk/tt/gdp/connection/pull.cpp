// SPDX-License-Identifier: Apache-2.0
#include "../projection/sync.hpp"

void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    const auto partial = TensorAccessor(a, get_arg_val<uint32_t>(0), 6144);
    uint32_t rows = get_arg_val<uint32_t>(1);
    uint32_t link = get_arg_val<uint32_t>(2), links = get_arg_val<uint32_t>(3);
    await_input(4);
    for (uint32_t i = link; i < rows; i += links) {
        cb_reserve_back(15, 3);
        noc_async_read(partial.get_noc_addr(i), get_write_ptr(15), 6144);
        noc_async_read_barrier();
        cb_push_back(15, 3);
    }
}

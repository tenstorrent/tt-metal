// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t workers = get_compile_time_arg_val(0);
    constexpr auto args = TensorAccessorArgs<1>();
    const auto dst = TensorAccessor(args, get_arg_val<uint32_t>(0), 6144);
    const auto rows = get_arg_val<uint32_t>(1), first = get_arg_val<uint32_t>(2);
    const auto x = get_arg_val<uint32_t>(3), y = get_arg_val<uint32_t>(4);
    const auto offset = get_arg_val<uint32_t>(5);
    noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(0)), 1);
    noc_async_atomic_barrier();
    auto ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    noc_semaphore_wait(ready, 4 * ((rows + workers - first - 1) / workers));
    uint32_t src = get_write_ptr(4);
    for (uint32_t r = first; r < rows; r += workers) {
        for (uint32_t j = 0; j < 3; ++j) {
            noc_async_write(src, dst.get_noc_addr((offset + r) * 3 + j), 6144);
        }
        src += 6144;
    }
    noc_async_write_barrier();
}

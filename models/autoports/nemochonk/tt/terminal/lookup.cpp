// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t batch = get_compile_time_arg_val(0);
    constexpr auto t_args = TensorAccessorArgs<1>();
    constexpr auto w_args = TensorAccessorArgs<t_args.next_compile_time_args_offset()>();
    const auto tokens = TensorAccessor(t_args, get_arg_val<uint32_t>(0), 128);
    const auto table = TensorAccessor(w_args, get_arg_val<uint32_t>(1), 6144);
    const auto res = get_arg_val<uint32_t>(2);
    const auto scratch = get_write_ptr(0);
    noc_async_read(tokens.get_noc_addr(0), scratch, 128);
    noc_async_read_barrier();
    auto ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    for (uint32_t r = 0; r < batch; ++r) {
        const auto token = ids[r];
        noc_async_read(table.get_noc_addr(token < 262144 ? token : 0), res + 18432 * r, 6144);
    }
    noc_async_read_barrier();
    for (uint32_t r = 0; r < batch; ++r) {
        const auto src = res + 18432 * r;
        noc_async_write(src, get_noc_addr(src + 6144), 6144);
        noc_async_write(src, get_noc_addr(src + 12288), 6144);
    }
    noc_async_write_barrier();
}

// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto t_args = TensorAccessorArgs<0>();
    constexpr auto w_args = TensorAccessorArgs<t_args.next_compile_time_args_offset()>();
    const auto tokens = TensorAccessor(t_args, get_arg_val<uint32_t>(0), 128);
    const auto rows = get_arg_val<uint32_t>(1);
    const auto first = get_arg_val<uint32_t>(2);
    const auto scratch = get_write_ptr(0);
    for (uint32_t page = 0; page * 32 < rows; ++page) {
        noc_async_read(tokens.get_noc_addr(first + page), scratch + 128 * page, 128);
    }
    noc_async_read_barrier();
    auto ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    // Prefetch eight stripes at a time and overlap the next batch with transmission.
    for (uint32_t i = 0; i < rows; i += 8) {
        cb_reserve_back(15, 8);
        for (uint32_t j = 0; j < 8 && i + j < rows; ++j) {
            const uint32_t token = ids[i + j] < 262144 ? ids[i + j] : 0;
            const auto table = TensorAccessor(w_args, get_arg_val<uint32_t>(3 + (token >> 14)), 1536);
            noc_async_read(table.get_noc_addr(token & 16383), get_write_ptr(15) + j * 2048, 1536);
        }
        noc_async_read_barrier();
        cb_push_back(15, 8);
    }
}

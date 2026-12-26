// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Slab routing scores, reader: per row tile the top-k logits tile; once, the column of ones over the first top_k rows
// whose matmul sums a row's top_k columns.
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"
void kernel_main() {
    const uint32_t values_addr = get_arg_val<uint32_t>(0), first = get_arg_val<uint32_t>(1),
                   count = get_arg_val<uint32_t>(2);
    constexpr uint32_t top_k = get_named_compile_time_arg_val("top_k"), cb_values = 0, cb_ones = 1;
    static_assert(top_k <= 16, "the ones lie in face 0");
    constexpr auto values_args = TensorAccessorArgs<0>();
    const auto values = TensorAccessor(values_args, values_addr);
    cb_reserve_back(cb_ones, 1);
    auto* ones = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_ones));
    for (uint32_t i = 0; i < 1024; ++i) {
        ones[i] = i < top_k * 16 && (i & 15) == 0 ? 0x3F80 : 0;
    }
    cb_push_back(cb_ones, 1);
    for (uint32_t t = first; t < first + count; ++t) {
        cb_reserve_back(cb_values, 1);
        noc_async_read(values.get_noc_addr(t), get_write_ptr(cb_values), get_tile_size(cb_values));
        noc_async_read_barrier();
        cb_push_back(cb_values, 1);
    }
}

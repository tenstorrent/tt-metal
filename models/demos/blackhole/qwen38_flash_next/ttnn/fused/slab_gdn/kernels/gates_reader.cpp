// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Gates, reader: once, the per-head vectors on every row of a tile; per tile row the projection's b and a tiles.
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"
void kernel_main() {
    const uint32_t projected_addr = get_arg_val<uint32_t>(0), bias_addr = get_arg_val<uint32_t>(1),
                   scale_addr = get_arg_val<uint32_t>(2), first = get_arg_val<uint32_t>(3),
                   end = get_arg_val<uint32_t>(4);
    constexpr uint32_t width = get_named_compile_time_arg_val("width"),
                       a_tile = get_named_compile_time_arg_val("a_tile"),
                       b_tile = get_named_compile_time_arg_val("b_tile");
    static_assert(get_named_compile_time_arg_val("heads") <= 16, "the heads lie in the left faces");
    constexpr auto projected_args = TensorAccessorArgs<0>();
    constexpr auto bias_args = TensorAccessorArgs<projected_args.next_compile_time_args_offset()>();
    constexpr auto scale_args = TensorAccessorArgs<bias_args.next_compile_time_args_offset()>();
    const auto projected = TensorAccessor(projected_args, projected_addr);
    const auto broadcast = [](const auto& vector, uint32_t cb) {
        cb_reserve_back(cb, 1);
        const uint32_t l1 = get_write_ptr(cb);
        noc_async_read(vector.get_noc_addr(0), l1, 4096);
        noc_async_read_barrier();
        invalidate_l1_cache();
        auto* v = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
        for (uint32_t r = 1; r < 32; ++r) {
            const uint32_t row = (r >> 4) * 512 + (r & 15) * 16;
            for (uint32_t c = 0; c < 16; ++c) {
                v[row + c] = v[c];
            }
        }
        cb_push_back(cb, 1);
    };
    broadcast(TensorAccessor(bias_args, bias_addr), 1);
    broadcast(TensorAccessor(scale_args, scale_addr), 2);
    for (uint32_t t = first; t < end; ++t) {
        cb_reserve_back(0, 2);
        const uint32_t l1 = get_write_ptr(0);
        noc_async_read(projected.get_noc_addr(t * width + b_tile), l1, 2048);
        noc_async_read(projected.get_noc_addr(t * width + a_tile), l1 + 2048, 2048);
        noc_async_read_barrier();
        cb_push_back(0, 2);
    }
}

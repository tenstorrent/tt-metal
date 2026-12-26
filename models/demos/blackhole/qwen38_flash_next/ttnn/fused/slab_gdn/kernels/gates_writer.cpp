// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Gates, writer: zeroes the pad rows (row mask 0) of both gates' tiles and writes them.
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"
void kernel_main() {
    const uint32_t mask_addr = get_arg_val<uint32_t>(0), beta_addr = get_arg_val<uint32_t>(1),
                   decay_addr = get_arg_val<uint32_t>(2), first = get_arg_val<uint32_t>(3),
                   end = get_arg_val<uint32_t>(4);
    constexpr auto mask_args = TensorAccessorArgs<0>();
    constexpr auto beta_args = TensorAccessorArgs<mask_args.next_compile_time_args_offset()>();
    constexpr auto decay_args = TensorAccessorArgs<beta_args.next_compile_time_args_offset()>();
    const auto mask = TensorAccessor(mask_args, mask_addr);
    const auto beta = TensorAccessor(beta_args, beta_addr);
    const auto decay = TensorAccessor(decay_args, decay_addr);
    const uint32_t mask_l1 = get_write_ptr(3);
    auto* m = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mask_l1);
    const auto row_of = [](uint32_t r) { return (r >> 4) * 512 + (r & 15) * 16; };
    for (uint32_t t = first; t < end; ++t) {
        noc_async_read(mask.get_noc_addr(t), mask_l1, 4096);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const auto send = [&](const auto& out, uint32_t cb) {
            cb_wait_front(cb, 1);
            auto* v = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb));
            for (uint32_t r = 0; r < 32; ++r) {
                if (m[row_of(r)] == 0) {
                    for (uint32_t c = 0; c < 16; ++c) {
                        v[row_of(r) + c] = 0;
                    }
                }
            }
            noc_async_write(get_read_ptr(cb), out.get_noc_addr(t), 4096);
            noc_async_writes_flushed();
            cb_pop_front(cb, 1);
        };
        send(beta, 16);
        send(decay, 17);
    }
    noc_async_write_barrier();
}

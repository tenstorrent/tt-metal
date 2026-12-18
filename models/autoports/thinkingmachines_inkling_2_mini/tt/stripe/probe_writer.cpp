// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "dm.hpp"
void kernel_main() {
    constexpr auto args = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<args.next_compile_time_args_offset()>();
    const auto states = TensorAccessor(args, get_arg_val<uint32_t>(4));
    const auto params = TensorAccessor(args, get_arg_val<uint32_t>(5));
    const auto dst = TensorAccessor(b, get_arg_val<uint32_t>(6));
    const uint32_t i = get_arg_val<uint32_t>(0);
    const unsigned rows = get_arg_val<uint32_t>(7);
    ink::stripe::writer(
        i % 24,
        get_arg_val<uint32_t>(2),
        get_arg_val<uint32_t>(1),
        get_arg_val<uint32_t>(3),
        {8},
        states,
        params,
        rows);
    DataflowBuffer result(7);
    result.wait_front(3);
    ink::stripe::stamp(12);
    for (unsigned r = 0; r < rows; ++r) {
#ifdef INK_LOCAL_CTRL_PROBE
        noc_async_write(result.get_read_ptr() + r * 384, dst.get_noc_addr(r, i * 192), 192);
        noc_async_write(result.get_read_ptr() + r * 384 + 192, dst.get_noc_addr(rows + r, i * 192), 192);
#else
        noc_async_write(result.get_read_ptr() + r * 192, dst.get_noc_addr(i / 24 * rows + r, i % 24 * 192), 192);
#endif
    }
    noc_async_write_barrier();
    result.pop_front(3);
#ifdef INK_STRIPE_COUNTERS
    ink::stripe::stamp(13);
    constexpr auto c = TensorAccessorArgs<b.next_compile_time_args_offset()>();
    const auto counters = TensorAccessor(c, get_arg_val<uint32_t>(32));
    noc_async_write(DataflowBuffer(39).get_write_ptr(), counters.get_noc_addr(i), 64);
    noc_async_write_barrier();
#endif
}

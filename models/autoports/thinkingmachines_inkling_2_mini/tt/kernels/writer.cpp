// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "stream.hpp"
#ifdef INK_FRONT
#include "front_io.hpp"
#endif

void kernel_main() {
    constexpr auto args = TensorAccessorArgs<0>();
    constexpr auto out_args = TensorAccessorArgs<args.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(args, get_arg_val<uint32_t>(0));
    const auto y = TensorAccessor(out_args, get_arg_val<uint32_t>(1));
    const uint32_t worker = get_arg_val<uint32_t>(2);
#ifdef INK_FRONT
    constexpr auto q_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    const auto q = TensorAccessor(q_args, get_arg_val<uint32_t>(3));
    ink::deliver(x, q, worker, get_arg_val<uint32_t>(4), get_arg_val<uint32_t>(5), get_arg_val<uint32_t>(6));
    if (worker >= 70) {
        return;
    }
#else
    const uint32_t input = (worker < 52) ? 0 : (worker < 61) ? 1 : 2;
    ink::stream<0, 72, 8>(x, input * 72);
#endif
    DataflowBuffer src(16);
    const Noc noc;
    src.wait_front(1);
    noc.async_write(src, y, 4096, {.offset_bytes = 0}, {.page_id = worker});
    noc.async_write_barrier();
    src.pop_front(1);
}

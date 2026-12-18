// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "../kernels/stream.hpp"
#include "writer.hpp"

void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(a, get_arg_val<uint32_t>(0));
    const auto out = TensorAccessor(b, get_arg_val<uint32_t>(1));
    const uint32_t worker = get_arg_val<uint32_t>(2);
    ink::stream<0, 72, 8>(x, 0);
#ifdef INK_MOE_WRITER_ROWS
    ink::moe::writer<true>(worker, get_arg_val<uint32_t>(3), TensorAccessor(a, get_arg_val<uint32_t>(4)));
#else
    ink::moe::writer<true>(worker, get_arg_val<uint32_t>(3));
#endif
    const Noc noc;
    DataflowBuffer result(16);
    result.wait_front(1);
    auto timings = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(DataflowBuffer(42).get_read_ptr());
    timings[768 + 55] = get_timestamp_32b();
    noc.async_write(result, out, 4096, {}, {.page_id = worker});
    noc.async_write(DataflowBuffer(42), out, 4096, {}, {.page_id = 72 + worker});
    noc.async_write_barrier();
    result.pop_front(1);
}

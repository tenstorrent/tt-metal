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
    ink::moe::writer(worker, get_arg_val<uint32_t>(3), my_x[0] - worker % 9, my_y[0] - worker / 9);
    const Noc noc;
    DataflowBuffer result(16);
    result.wait_front(1);
    noc.async_write(result, out, 4096, {}, {.page_id = worker});
    if (worker == 0) {
        noc.async_write(DataflowBuffer(42), out, 4096, {}, {.page_id = 72});
    }
    noc.async_write_barrier();
    result.pop_front(1);
}

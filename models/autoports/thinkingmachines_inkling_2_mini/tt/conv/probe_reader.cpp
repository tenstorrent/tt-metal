// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "../kernels/stream.hpp"
void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    auto src = TensorAccessor(a, get_arg_val<uint32_t>(1));
    DataflowBuffer x(17);
    x.reserve_back(1);
    noc_async_read(src.get_noc_addr(get_arg_val<uint32_t>(0)), x.get_write_ptr(), 4096);
    noc_async_read_barrier();
    x.push_back(1);
}

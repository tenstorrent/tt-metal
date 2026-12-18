// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "consumer.hpp"

void kernel_main() {
    const ink::distributed::Consumer p;
    const auto dst = TensorAccessor(TensorAccessorArgs<0>(), get_arg_val<uint32_t>(7));
    DataflowBuffer out(17);
    auto write = [&](unsigned row) {
        out.wait_front(2);
        const auto tile = (p.base + row) * 70 + p.column;
        for (unsigned col = 0; col < p.valid; ++col) {
            noc_async_write(out.get_read_ptr() + 4096 * col, dst.get_noc_addr(tile + col), 4096);
        }
        noc_async_write_barrier();
        out.pop_front(2);
    };
    ink::distributed::tasks(p, write, [](unsigned) {});
}

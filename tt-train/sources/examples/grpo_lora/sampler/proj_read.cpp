// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const auto input = TensorAccessor(TensorAccessorArgs<0>(), get_arg_val<uint32_t>(0), 2048);
    cb_reserve_back(1, 64 * 17);
    cb_push_back(1, 64 * 17);
    cb_reserve_back(0, 64);
    const auto ptr = get_write_ptr(0);
    for (uint32_t k = 0; k < 64; ++k) {
        noc_async_read(input.get_noc_addr(k), ptr + 2048 * k, 2048);
    }
    noc_async_read_barrier();
    cb_push_back(0, 64);
}

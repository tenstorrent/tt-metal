// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"

inline void collective_residual(uint32_t core) {
    if (core < 84) {
        const InterleavedAddrGen<true> x = {.bank_base_address = get_arg_val<uint32_t>(1), .page_size = 2048};
        cb_reserve_back(35, 1);
        noc_async_read_page(core, x, get_write_ptr(35));
        noc_async_read_barrier();
        cb_push_back(35, 1);
    }
}

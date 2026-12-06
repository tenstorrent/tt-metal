// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Test helper (simulator): fills the first `pages` x `page_bytes` of the user L1 of every core it runs on with the
// bytes of a DRAM tensor (random bf16 / bfp bit patterns, NaN, Inf) through ONE circular buffer, so that a program
// launched afterwards finds the same L1 addresses holding arbitrary stale bytes, as on silicon (the simulator
// zero-fills L1).  Not used by any production path. compile args: [cb, pages, page_bytes, accessor of the DRAM source
// (ROW_MAJOR, one page = page_bytes)]; runtime args: [src_addr]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t pages = get_compile_time_arg_val(1);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(2);
    constexpr auto src_args = TensorAccessorArgs<3>();
    const auto s_src = TensorAccessor(src_args, src_addr, page_bytes);

    cb_reserve_back(cb, pages);
    const uint32_t base = get_write_ptr(cb);
    for (uint32_t p = 0; p < pages; ++p) {
        noc_async_read(s_src.get_noc_addr(p), base + p * page_bytes, page_bytes);
    }
    noc_async_read_barrier();
}

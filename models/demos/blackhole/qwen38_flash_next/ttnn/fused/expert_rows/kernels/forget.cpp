// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// expert_rows.forget: every layer's guess page as expert_rows.first_guess made it (the ids 0, 1, .., then no votes and
// no scale), so that a request does not start from what another one left.  Compile-time args: 0 pages, 1 ids, 2 bytes
// of a page, then TensorAccessorArgs of one.  Runtime args: the pages' addresses.
#include "api/dataflow/dataflow_api.h"
#include "../../kernels/settle.h"

void kernel_main() {
    constexpr uint32_t pages = get_compile_time_arg_val(0), ids = get_compile_time_arg_val(1);
    constexpr uint32_t bytes = get_compile_time_arg_val(2);
    constexpr auto page_args = TensorAccessorArgs<3>();
    const uint32_t from = get_write_ptr(0);
    volatile tt_l1_ptr uint32_t* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(from);
    for (uint32_t w = 0; w < bytes / 4; ++w) {
        words[w] = w < ids ? w : 0;
    }
    settle(from + bytes - 4);
    for (uint32_t p = 0; p < pages; ++p) {
        noc_async_write(from, TensorAccessor(page_args, get_arg_val<uint32_t>(p)).get_noc_addr(0), bytes);
    }
    noc_async_write_barrier();
}

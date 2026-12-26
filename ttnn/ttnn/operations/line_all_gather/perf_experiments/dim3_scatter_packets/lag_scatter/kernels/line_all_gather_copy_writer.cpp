// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// line_all_gather copy writer (BRISC, NoC1): one copy core per link writes the chunks its reader fetched (this chip's
// own shard, the link's banks) into this chip's own output slot, so the port cores only read and send.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "line_all_gather_walk.hpp"

void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t run_pages = get_compile_time_arg_val(2);
    constexpr uint32_t num_banks = get_compile_time_arg_val(3);
    constexpr uint32_t group = get_compile_time_arg_val(4);
    constexpr auto out_args = TensorAccessorArgs<6>();
    constexpr uint32_t chunk_bytes = run_pages * page_bytes;

    size_t a = 0;
    const uint32_t out_addr = get_arg_val<uint32_t>(a++);
    const uint32_t rows = get_arg_val<uint32_t>(a++);
    const uint32_t row_pages = get_arg_val<uint32_t>(a++);
    const uint32_t out_row_stride = get_arg_val<uint32_t>(a++);
    const uint32_t first_bank = get_arg_val<uint32_t>(a++);
    const uint32_t bank_stride = get_arg_val<uint32_t>(a++);
    const uint32_t slot_base = get_arg_val<uint32_t>(a++);  // my shard's place in the output
    uint32_t chunks_left = get_arg_val<uint32_t>(a++);
    const auto out = TensorAccessor(out_args, out_addr, page_bytes);

    MaybeDeviceZoneScope("LAG-COPY");
    uint32_t pending = 0;
    for_each_chunk<num_banks>(
        rows, row_pages, out_row_stride, first_bank, bank_stride, run_pages, 0, [&](const auto& chk, uint32_t) {
            cb_wait_front(cb, run_pages * (pending + 1));
            uint32_t src = get_read_ptr(cb) + pending * chunk_bytes;
            for (uint32_t j = 0; j < chk.runs; ++j) {
                noc_async_write(src, out.get_noc_addr(slot_base + chk.out_rel[j]), chk.n[j] * page_bytes);
                src += chk.n[j] * page_bytes;
            }
            --chunks_left;
            if (++pending == group || chunks_left == 0) {
                noc_async_write_barrier();
                cb_pop_front(cb, run_pages * pending);
                pending = 0;
            }
        });
}

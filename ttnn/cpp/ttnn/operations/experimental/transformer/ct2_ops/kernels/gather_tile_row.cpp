// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Fast 1-core-per-col-tile gather for prompt prefill tail:
// Gathers row `row_idx` from each tile-row b=0..B-1 of [1, 1, B*32, D] TILE BF16 L1
// into rows 0..B-1 (zero-padded to 32) of [1, 1, 32, D] TILE BF16 L1 (~5 us vs ~88 us untilize+slice+tilize!).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t B       = get_compile_time_arg_val(0);
    constexpr uint32_t WT      = get_compile_time_arg_val(1);
    constexpr uint32_t ROW_IDX = get_compile_time_arg_val(2);

    constexpr auto x_args   = TensorAccessorArgs<3>();
    constexpr auto out_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

    const uint32_t x_addr    = get_arg_val<uint32_t>(0);
    const uint32_t out_addr  = get_arg_val<uint32_t>(1);
    const uint32_t start_col = get_arg_val<uint32_t>(2);
    const uint32_t num_cols  = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_buf     = tt::CBIndex::c_0;
    constexpr uint32_t tile_bytes = 2048u;

    const auto x_acc   = TensorAccessor(x_args,   x_addr,   tile_bytes);
    const auto out_acc = TensorAccessor(out_args, out_addr, tile_bytes);

    constexpr uint32_t src_off0 = (ROW_IDX < 16u) ? (ROW_IDX * 32u) : (1024u + (ROW_IDX - 16u) * 32u);
    constexpr uint32_t src_off1 = src_off0 + 512u;

    const uint32_t buf_l1 = get_write_ptr(cb_buf);
    uint32_t* p = reinterpret_cast<uint32_t*>(buf_l1);
    #pragma GCC unroll 8
    for (uint32_t i = 0; i < 512u; ++i) {
        p[i] = 0u;
    }

    for (uint32_t i = 0; i < num_cols; ++i) {
        const uint32_t c = start_col + i;
        for (uint32_t b = 0; b < B; ++b) {
            const uint32_t dst_off0 = (b < 16u) ? (b * 32u) : (1024u + (b - 16u) * 32u);
            const uint32_t dst_off1 = dst_off0 + 512u;
            const uint64_t src_noc = x_acc.get_noc_addr(b * WT + c);
            noc_async_read(src_noc + src_off0, buf_l1 + dst_off0, 32u);
            noc_async_read(src_noc + src_off1, buf_l1 + dst_off1, 32u);
        }
        noc_async_read_barrier();
        noc_async_write_page(c, out_acc, buf_l1);
        if (i + 1u < num_cols) {
            noc_async_writes_flushed();
        }
    }
    noc_async_write_barrier();
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Q writer variants: the Rb x C block (subblock-major in cb_out) to the head-split q pages in chunks of out_rows rows.
// page_mode 1 (placement probe, not the q layout): core k writes pages k * Rb * C + t, consecutive banks.
// flush_mode 0: no per-chunk flush (one barrier at the end), 1: noc_async_writes_flushed per chunk, 2: no writes.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t Rb = get_compile_time_arg_val(1);
    constexpr uint32_t C = get_compile_time_arg_val(2);
    constexpr uint32_t sb_h = get_compile_time_arg_val(3);
    constexpr uint32_t sb_w = get_compile_time_arg_val(4);
    constexpr uint32_t q_tile_bytes = get_compile_time_arg_val(5);
    constexpr uint32_t out_rows = get_compile_time_arg_val(6);
    constexpr uint32_t col_stride = get_compile_time_arg_val(7);
    constexpr uint32_t flush_mode = get_compile_time_arg_val(8);
    constexpr uint32_t page_mode = get_compile_time_arg_val(9);
    constexpr auto q_args = TensorAccessorArgs<10>();
    constexpr uint32_t out_tiles = out_rows * C;
    constexpr uint32_t sb_tiles = sb_h * sb_w;
    constexpr uint32_t in1_num_subblocks = C / sb_w;

    const uint32_t q_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t n0 = get_arg_val<uint32_t>(0);
    const auto q = TensorAccessor(q_args, q_addr, q_tile_bytes);

    for (uint32_t r0 = 0; r0 < Rb; r0 += out_rows) {
        cb_wait_front(cb_out, out_tiles);
        const uint32_t src = get_read_ptr(cb_out);
        for (uint32_t t = 0; t < (flush_mode == 2 ? 0 : out_tiles); ++t) {
            const uint32_t sb = t / sb_tiles;
            const uint32_t in_sb = t % sb_tiles;
            const uint32_t i = r0 + (sb / in1_num_subblocks) * sb_h + in_sb / sb_w;
            const uint32_t n = n0 + ((sb % in1_num_subblocks) * sb_w + in_sb % sb_w) * col_stride;
            const uint32_t page =
                page_mode == 1 ? ((n0 / 16) * 8 + n0 % 16) * Rb * C + r0 * C + t : ((n / 4) * Rb + i) * 4 + n % 4;
            noc_async_write_tile(page, q, src + t * q_tile_bytes);
        }
        if constexpr (flush_mode == 1) {
            noc_async_writes_flushed();
        }
        cb_pop_front(cb_out, out_tiles);
    }
    noc_async_write_barrier();
}

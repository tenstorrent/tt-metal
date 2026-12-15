// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

// Pure-dataflow dual-RISC head concatenation: [B, H, T, hd] -> [1, 1, B*T, H*hd] (BF16 or BFP8_B).
// Each RISC (BRISC=phase 0, NCRISC=phase 1) owns half of this core's bank-aligned output tiles with 0-hop L1 writes!
void kernel_main() {
    const uint32_t in_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t tile_start = get_arg_val<uint32_t>(2);
    const uint32_t tile_count = get_arg_val<uint32_t>(3);
    const uint32_t tile_stride = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_buf_id = get_compile_time_arg_val(0);
    constexpr uint32_t H = get_compile_time_arg_val(1);
    constexpr uint32_t T_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t D_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t TILE_BYTES = get_compile_time_arg_val(4);
    constexpr uint32_t BLK = get_compile_time_arg_val(5);

    constexpr auto in_args = TensorAccessorArgs<6>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();

    const auto sin = TensorAccessor(in_args, in_addr);
    const auto sout = TensorAccessor(out_args, out_addr);
    const Noc noc;
    CircularBuffer cb_buf(cb_buf_id);

    constexpr uint32_t W_tiles = H * D_tiles;
    cb_buf.reserve_back(BLK);
    cb_buf.push_back(BLK);
    cb_buf.wait_front(BLK);

    uint32_t i = 0;
    while (i < tile_count) {
        const uint32_t n = (tile_count - i < BLK) ? (tile_count - i) : BLK;
        uint32_t out_pids[BLK];
        for (uint32_t k = 0; k < n; ++k) {
            const uint32_t out_pid = tile_start + (i + k) * tile_stride;
            out_pids[k] = out_pid;
            const uint32_t row = out_pid / W_tiles;
            const uint32_t col = out_pid % W_tiles;
            const uint32_t b = row / T_tiles;
            const uint32_t tr = row % T_tiles;
            const uint32_t h = col / D_tiles;
            const uint32_t d = col % D_tiles;
            const uint32_t in_pid = ((b * H + h) * T_tiles + tr) * D_tiles + d;
            noc.async_read(sin, cb_buf, TILE_BYTES, {.page_id = in_pid}, {.offset_bytes = k * TILE_BYTES});
        }
        noc.async_read_barrier();
        for (uint32_t k = 0; k < n; ++k) {
            noc.async_write(cb_buf, sout, TILE_BYTES, {.offset_bytes = k * TILE_BYTES}, {.page_id = out_pids[k], .offset_bytes = 0});
        }
        noc.async_writes_flushed();
        i += n;
    }
    noc.async_write_barrier();
    cb_buf.pop_front(BLK);
}

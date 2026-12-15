// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t TILE_BYTES = 2048;
constexpr uint32_t FACE_BYTES = 512;
constexpr uint32_t ROW_HALF_BYTES = 32;

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t len_addr = get_arg_val<uint32_t>(1);
    const uint32_t tile_start = get_arg_val<uint32_t>(2);
    const uint32_t tile_count = get_arg_val<uint32_t>(3);
    const uint32_t tile_stride = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_out_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_scratch_id = get_compile_time_arg_val(1);
    constexpr uint32_t blk = get_compile_time_arg_val(2);
    constexpr uint32_t B = get_compile_time_arg_val(3);
    constexpr uint32_t T_tiles = get_compile_time_arg_val(4);
    constexpr uint32_t C_tiles = get_compile_time_arg_val(5);
    constexpr uint32_t len_offset = get_compile_time_arg_val(6);
    constexpr uint32_t len_total_elems = get_compile_time_arg_val(7);

    constexpr auto out_args = TensorAccessorArgs<8>();
    constexpr auto len_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

    const auto sout = TensorAccessor(out_args, out_addr);
    const auto slen = TensorAccessor(len_args, len_addr);
    const Noc noc;
    CircularBuffer cb_out(cb_out_id);
    CircularBuffer cb_scratch(cb_scratch_id);

    // Scratch layout: [0..2047] = zero tile, [2048..] = lengths int32 array
    for (uint32_t off = 0; off < TILE_BYTES; off += FACE_BYTES) {
        noc.async_read(
            UnicastEndpoint{},
            cb_scratch,
            FACE_BYTES,
            {.noc_x = my_x[noc_index], .noc_y = my_y[noc_index], .addr = MEM_ZEROS_BASE},
            {.offset_bytes = off});
    }
    noc.async_read(slen, cb_scratch, len_total_elems * 4, {.page_id = 0}, {.offset_bytes = TILE_BYTES});
    noc.async_read_barrier();
    invalidate_l1_cache();

    const uint32_t scratch_base = cb_scratch.get_write_ptr();
    volatile tt_l1_ptr int32_t* len_ptr = reinterpret_cast<volatile tt_l1_ptr int32_t*>(scratch_base + TILE_BYTES);
    uint32_t L3[16];
    for (uint32_t b = 0; b < B; ++b) {
        L3[b] = static_cast<uint32_t>(len_ptr[len_offset + b]);
    }

    uint32_t t = 0;
    while (t < tile_count) {
        const uint32_t n = (tile_count - t < blk) ? (tile_count - t) : blk;
        cb_out.wait_front(n);
        const uint32_t out_rd_base = cb_out.get_read_ptr();

        // Patch any partial boundary tiles in-place via local L1 DMA from MEM_ZEROS_BASE
        bool did_patch = false;
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t pid = tile_start + (t + i) * tile_stride;
            const uint32_t row_tile = pid / C_tiles;
            const uint32_t b = row_tile / T_tiles;
            const uint32_t tr = row_tile % T_tiles;
            const uint32_t t0 = tr * 32;
            const uint32_t l3 = L3[b];
            if (t0 < l3 && t0 + 32 > l3) {
                const uint32_t rem = l3 - t0;  // 1..31
                const uint32_t dst_tile = out_rd_base + i * TILE_BYTES;
                if (rem < 16) {
                    const uint32_t zbytes = (16 - rem) * ROW_HALF_BYTES;
                    noc.async_read(
                        UnicastEndpoint{},
                        UnicastEndpoint{},
                        zbytes,
                        {.noc_x = my_x[noc_index], .noc_y = my_y[noc_index], .addr = MEM_ZEROS_BASE},
                        {.noc_x = my_x[noc_index], .noc_y = my_y[noc_index], .addr = dst_tile + rem * ROW_HALF_BYTES});
                    noc.async_read(
                        UnicastEndpoint{},
                        UnicastEndpoint{},
                        zbytes,
                        {.noc_x = my_x[noc_index], .noc_y = my_y[noc_index], .addr = MEM_ZEROS_BASE},
                        {.noc_x = my_x[noc_index], .noc_y = my_y[noc_index], .addr = dst_tile + FACE_BYTES + rem * ROW_HALF_BYTES});
                    noc.async_read(
                        UnicastEndpoint{},
                        UnicastEndpoint{},
                        FACE_BYTES,
                        {.noc_x = my_x[noc_index], .noc_y = my_y[noc_index], .addr = MEM_ZEROS_BASE},
                        {.noc_x = my_x[noc_index], .noc_y = my_y[noc_index], .addr = dst_tile + 2 * FACE_BYTES});
                    noc.async_read(
                        UnicastEndpoint{},
                        UnicastEndpoint{},
                        FACE_BYTES,
                        {.noc_x = my_x[noc_index], .noc_y = my_y[noc_index], .addr = MEM_ZEROS_BASE},
                        {.noc_x = my_x[noc_index], .noc_y = my_y[noc_index], .addr = dst_tile + 3 * FACE_BYTES});
                } else {
                    const uint32_t r2 = rem - 16;
                    const uint32_t zbytes = (16 - r2) * ROW_HALF_BYTES;
                    noc.async_read(
                        UnicastEndpoint{},
                        UnicastEndpoint{},
                        zbytes,
                        {.noc_x = my_x[noc_index], .noc_y = my_y[noc_index], .addr = MEM_ZEROS_BASE},
                        {.noc_x = my_x[noc_index], .noc_y = my_y[noc_index], .addr = dst_tile + 2 * FACE_BYTES + r2 * ROW_HALF_BYTES});
                    noc.async_read(
                        UnicastEndpoint{},
                        UnicastEndpoint{},
                        zbytes,
                        {.noc_x = my_x[noc_index], .noc_y = my_y[noc_index], .addr = MEM_ZEROS_BASE},
                        {.noc_x = my_x[noc_index], .noc_y = my_y[noc_index], .addr = dst_tile + 3 * FACE_BYTES + r2 * ROW_HALF_BYTES});
                }
                did_patch = true;
            }
        }
        if (did_patch) {
            noc.async_read_barrier();
        }

        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t pid = tile_start + (t + i) * tile_stride;
            const uint32_t row_tile = pid / C_tiles;
            const uint32_t b = row_tile / T_tiles;
            const uint32_t tr = row_tile % T_tiles;
            if (tr * 32 >= L3[b]) {
                noc.async_write(
                    cb_scratch,
                    sout,
                    TILE_BYTES,
                    {.offset_bytes = 0},
                    {.page_id = pid, .offset_bytes = 0});
            } else {
                noc.async_write(
                    cb_out,
                    sout,
                    TILE_BYTES,
                    {.offset_bytes = i * TILE_BYTES},
                    {.page_id = pid, .offset_bytes = 0});
            }
        }
        noc.async_writes_flushed();
        cb_out.pop_front(n);
        t += n;
    }
    noc.async_write_barrier();
}

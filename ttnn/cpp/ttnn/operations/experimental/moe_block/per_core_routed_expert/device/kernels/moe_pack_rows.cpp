// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// moe_pack_rows: x [rows, d] bf16 TILE -> the same rows row-major in 2 KB pages, 1024 / d rows per page (tile-row t
// gives pages t * d_tiles ... t * d_tiles + d_tiles - 1; tile-rows from split_units on go to the second output, from
// its page 0). Runs on both data-movement RISCs of every core (`risc`
// 0 / 1): each takes half of its core's tile-rows and half of the CB. Per tile-row: its d_tiles tiles read into L1
// (two buffers), the face rows copied into row-major pages, the pages written out. Pure data movement.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t cb_buf = get_named_compile_time_arg_val("cb_buf");
    constexpr uint32_t DT = get_named_compile_time_arg_val("d_tiles");
    constexpr uint32_t num_units = get_named_compile_time_arg_val("num_units");  // tile-rows
    constexpr uint32_t num_cores = get_named_compile_time_arg_val("num_cores");
    constexpr uint32_t grid_y = get_named_compile_time_arg_val("grid_y");
    constexpr uint32_t risc = get_named_compile_time_arg_val("risc");
    constexpr uint32_t split_units = get_named_compile_time_arg_val("split_units");  // tile-rows of the first output
    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto out_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto rest_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr uint32_t TB = 2048;           // a bf16 tile, and an output page
    constexpr uint32_t IN_BYTES = DT * TB;  // one tile-row
    constexpr uint32_t ROW_WORDS = DT * 16;

    const uint32_t me = get_absolute_logical_x() * grid_y + get_absolute_logical_y();
    constexpr uint32_t BASE = num_units / num_cores, REM = num_units % num_cores;
    const uint32_t core_count = BASE + (me < REM ? 1 : 0);
    const uint32_t core_start = me * BASE + (me < REM ? me : REM);
    const uint32_t first_half = (core_count + 1) / 2;
    const uint32_t count = risc == 0 ? first_half : core_count - first_half;
    const uint32_t start = core_start + (risc == 0 ? 0 : first_half);
    if (count == 0) {
        return;
    }

    const auto x_acc = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0), TB);
    const auto out_acc = TensorAccessor(out_args, get_common_arg_val<uint32_t>(1), TB);
    const auto rest_acc = TensorAccessor(rest_args, get_common_arg_val<uint32_t>(2), TB);
    Noc noc;
    CircularBuffer cb(cb_buf);
    const uint32_t in_l1 = cb.get_write_ptr() + risc * 3 * IN_BYTES;  // two input tile-rows
    const uint32_t rm_l1 = in_l1 + 2 * IN_BYTES;                      // one tile-row of pages

    const auto issue = [&](uint32_t t, uint32_t b) {
        for (uint32_t c = 0; c < DT; ++c) {
            noc.async_read(
                x_acc, CoreLocalMem<uint32_t>(in_l1 + b * IN_BYTES + c * TB), TB, {.page_id = t * DT + c}, {});
        }
    };
    issue(start, 0);
    for (uint32_t k = 0; k < count; ++k) {
        const uint32_t t = start + k, b = k & 1;
        noc.async_read_barrier();
        noc.async_write_barrier();  // the previous tile-row's pages have left rm_l1
        invalidate_l1_cache();      // Blackhole: drop cached lines of the buffer the NoC just filled
        if (k + 1 < count) {
            issue(t + 1, b ^ 1);
        }
        const uint32_t* src = reinterpret_cast<const uint32_t*>(in_l1 + b * IN_BYTES);
        uint32_t* dst = reinterpret_cast<uint32_t*>(rm_l1);
        for (uint32_t r = 0; r < 32; ++r) {
            // row r, columns 16 h ... 16 h + 15 of a tile: face (r / 16) * 2 + h, face row r % 16 (8 words)
            const uint32_t face_row = (r >> 4) * 256 + (r & 15) * 8;
            uint32_t* d = dst + r * ROW_WORDS;
            for (uint32_t c = 0; c < DT; ++c) {
                const uint32_t* s = src + c * 512 + face_row;
#pragma GCC unroll 8
                for (uint32_t w = 0; w < 8; ++w) {
                    d[c * 16 + w] = s[w];
                    d[c * 16 + 8 + w] = s[128 + w];
                }
            }
        }
        asm volatile("fence" ::: "memory");  // the copies reach L1 before the NoC reads them
        if (split_units >= num_units || t < split_units) {
            for (uint32_t p = 0; p < DT; ++p) {
                noc.async_write(CoreLocalMem<uint32_t>(rm_l1 + p * TB), out_acc, TB, {}, {.page_id = t * DT + p});
            }
        } else {
            for (uint32_t p = 0; p < DT; ++p) {
                noc.async_write(
                    CoreLocalMem<uint32_t>(rm_l1 + p * TB), rest_acc, TB, {}, {.page_id = (t - split_units) * DT + p});
            }
        }
    }
    noc.async_write_barrier();
}

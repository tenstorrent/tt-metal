// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer of rope_attention: puts the ones tiles in place, reads this core's rows of the rotary table (on the
// other NoC than the reader's), then writes the output rows.
// Compile-time args: St, Kc, H, rows per read barrier, TensorAccessorArgs(out), (rot)
// Runtime args: out_addr, rot_addr, head, first row, rows

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "api/debug/kernel_profiler.hpp"

#ifdef ZONES
#define ZONE(name) DeviceZoneScopedN(name)
#else
#define ZONE(name)
#endif

void kernel_main() {
    constexpr uint32_t St = get_compile_time_arg_val(0);
    constexpr uint32_t Kc = get_compile_time_arg_val(1);
    constexpr uint32_t H = get_compile_time_arg_val(2);
    constexpr uint32_t batch = get_compile_time_arg_val(3);
    constexpr auto o_args = TensorAccessorArgs<4>();
    constexpr auto r_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    const uint32_t o_addr = get_arg_val<uint32_t>(0);
    const uint32_t r_addr = get_arg_val<uint32_t>(1);
    const uint32_t head = get_arg_val<uint32_t>(2);
    const uint32_t row = get_arg_val<uint32_t>(3);
    const uint32_t rows = get_arg_val<uint32_t>(4);

    Noc noc;
    CircularBuffer cb_v(tt::CBIndex::c_2), cb_own_v(tt::CBIndex::c_7), cb_ones(tt::CBIndex::c_10);
    CircularBuffer cb_r(tt::CBIndex::c_9);
    CircularBuffer cb_o(tt::CBIndex::c_16);
    const uint32_t v_bytes = get_tile_size(tt::CBIndex::c_2);
    const uint32_t o_bytes = get_tile_size(tt::CBIndex::c_16);
    const uint32_t r_bytes = get_tile_size(tt::CBIndex::c_9);
    const auto r = TensorAccessor(r_args, r_addr);
    const auto o = TensorAccessor(o_args, o_addr);

    // Every third tile of the own value chunk is ones (the ring carries them along). A bfp8 tile is 64 exponent bytes,
    // then sign + 7 bit mantissas.
    cb_ones.reserve_back(1);
    const uint32_t base = cb_own_v.get_write_ptr();
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + 2 * v_bytes);
    for (uint32_t w = 0; w < 16 + 256; ++w) {
        p[w] = w < 16 ? 0x7F7F7F7F : 0x40404040;
    }
    for (uint32_t i = 1; i < Kc; ++i) {
        noc_async_write(base + 2 * v_bytes, get_noc_addr(base + (3 * i + 2) * v_bytes), v_bytes);
    }
    noc_async_write_barrier();
    cb_ones.push_back(1);

    for (uint32_t b = 0; b < rows; b += batch) {
        ZONE("TABLE READ");
        const uint32_t n = rows - b < batch ? rows - b : batch;
        cb_r.reserve_back(4 * n);
        for (uint32_t i = 0; i < 4 * n; ++i) {
            noc.async_read(r, cb_r, r_bytes, {.page_id = 4 * (row + b) + i}, {.offset_bytes = i * r_bytes});
        }
        noc.async_read_barrier();
        cb_r.push_back(4 * n);
    }

    const uint32_t first = ((head / H * St + row) * H + head % H) * 2;
    for (uint32_t j = 0; j < rows; ++j) {
        cb_o.wait_front(2);
        for (uint32_t i = 0; i < 2; ++i) {
            noc.async_write(cb_o, o, o_bytes, {.offset_bytes = i * o_bytes}, {.page_id = first + j * 2 * H + i});
        }
        noc.async_writes_flushed();
        cb_o.pop_front(2);
    }
    noc.async_write_barrier();
}

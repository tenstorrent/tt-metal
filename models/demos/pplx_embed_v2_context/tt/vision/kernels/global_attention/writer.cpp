// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer of global_attention: reads each segment's query rows, then the values of its head chunk by chunk (tiles [k][v0 v1 ones]) and
// writes the segment's output rows.
// Compile-time args: St, Kc, H, max rows, TensorAccessorArgs(v), (out), (q)
// Runtime args: v_addr, out_addr, q_addr, first key tile, chain (6, see chain.h), segments, then {head, row, rows} per segment

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "api/debug/kernel_profiler.hpp"
#include "chain.h"

#ifdef ZONES
#define ZONE(name) DeviceZoneScopedN(name)
#else
#define ZONE(name)
#endif

void kernel_main() {
    const uint32_t v_addr = get_arg_val<uint32_t>(0);
    const uint32_t o_addr = get_arg_val<uint32_t>(1);
    const uint32_t q_addr = get_arg_val<uint32_t>(2);
    const uint32_t first_key = get_arg_val<uint32_t>(3);
    const uint32_t segments = get_arg_val<uint32_t>(10);
    constexpr uint32_t St = get_compile_time_arg_val(0);
    constexpr uint32_t Kc = get_compile_time_arg_val(1);
    constexpr uint32_t H = get_compile_time_arg_val(2);
    constexpr auto v_args = TensorAccessorArgs<4>();
    constexpr auto o_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto q_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    constexpr uint32_t Rm = get_compile_time_arg_val(3);

    Noc noc;
    CircularBuffer cb_q(tt::CBIndex::c_0);
    CircularBuffer cb_v(tt::CBIndex::c_2);
    CircularBuffer cb_o(tt::CBIndex::c_16);
    const uint32_t v_bytes = get_tile_size(tt::CBIndex::c_2);
    const uint32_t o_bytes = get_tile_size(tt::CBIndex::c_16);
    const uint32_t q_bytes = get_tile_size(tt::CBIndex::c_0);
    const auto q = TensorAccessor(q_args, q_addr);
    const auto v = TensorAccessor(v_args, v_addr);
    const auto o = TensorAccessor(o_args, o_addr);

    Chain chain(4, 2, 3);
    uint32_t chunk = 0;
    for (uint32_t s = 0; s < segments; ++s) {
        const uint32_t head = get_arg_val<uint32_t>(11 + 3 * s);
        const uint32_t row = get_arg_val<uint32_t>(12 + 3 * s);
        const uint32_t rows = get_arg_val<uint32_t>(13 + 3 * s);
        cb_q.reserve_back(2 * Rm);
        for (uint32_t i = 0; i < 2 * rows; ++i) {
            noc.async_read(q, cb_q, q_bytes, {.page_id = (head * St + row) * 2 + i}, {.offset_bytes = i * q_bytes});
        }
        if (s == 0) {
            // The ones tiles of both chunk slots stay in place: a bfp8 tile is 64 exponent bytes, then sign + 7 bit mantissas.
            const uint32_t base = cb_v.get_write_ptr();
            volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + 2 * v_bytes);
            for (uint32_t w = 0; w < 16 + 256; ++w) {
                p[w] = w < 16 ? 0x7F7F7F7F : 0x40404040;
            }
            for (uint32_t i = 1; i < 2 * Kc; ++i) {
                noc_async_write(base + 2 * v_bytes, get_noc_addr(base + (3 * i + 2) * v_bytes), v_bytes);
            }
            noc_async_write_barrier();
        }
        noc.async_read_barrier();
        cb_q.push_back(2 * Rm);
        for (uint32_t n = 0, c = first_key; n < St; n += Kc, c = c + Kc == St ? 0 : c + Kc) {
            cb_v.reserve_back(3 * Kc);
            ZONE("V READ");
            const uint32_t slot = cb_v.get_write_ptr();
            ++chunk;
            if (chain.from) {
                chain.receive(chunk);
            } else {
                for (uint32_t i = 0; i < Kc; ++i) {
                    const uint32_t page = (head * St + c + i) * 2;
                    noc.async_read(v, cb_v, v_bytes, {.page_id = page}, {.offset_bytes = 3 * i * v_bytes});
                    noc.async_read(v, cb_v, v_bytes, {.page_id = page + 1}, {.offset_bytes = (3 * i + 1) * v_bytes});
                }
                noc.async_read_barrier();
            }
            cb_v.push_back(3 * Kc);
            if (chain.to) {
                chain.forward(chunk, slot, 3 * Kc * v_bytes);
            }
        }
        const uint32_t image = head / H;
        const uint32_t first = ((image * St + row) * H + head % H) * 2;
        for (uint32_t r = 0; r < rows; ++r) {
            cb_o.wait_front(2);
            for (uint32_t i = 0; i < 2; ++i) {
                noc.async_write(
                    cb_o, o, o_bytes, {.offset_bytes = i * o_bytes}, {.page_id = first + r * 2 * H + i});
            }
            noc.async_writes_flushed();
            cb_o.pop_front(2);
        }
    }
    noc.async_write_barrier();
    noc_async_atomic_barrier();
}

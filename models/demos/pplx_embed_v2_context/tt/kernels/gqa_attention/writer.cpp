// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer of gqa_attention: the values of this core's K/V head chunk by chunk (tiles [k][D v, ones]), then the core's
// output rows with the heads concatenated. One core of the head's rectangle reads the values, clears the rows of padded
// keys in v and in ones, and multicasts them.
// Compile-time args: St, Kc, slots, query heads per kv head, kv heads, TensorAccessorArgs(v), (out)
// Runtime args: v_addr, out_addr, kv head, row, rows, sender, Share, valid keys

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "share.h"

// Mantissas of rows [first, 32) of a bfp8 tile (64 exponent bytes, then 4 faces of 16 x 16 sign + 7 bit mantissas).
inline void fill_rows(uint32_t tile, uint32_t first, uint32_t value) {
    for (uint32_t f = 0; f < 4; ++f) {
        const uint32_t top = f < 2 ? 0 : 16;
        const uint32_t r = first > top ? first - top : 0;
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile + 64 + 256 * f);
        for (uint32_t w = 4 * r; w < 64; ++w) {
            p[w] = value;
        }
    }
}

void kernel_main() {
    const uint32_t v_addr = get_arg_val<uint32_t>(0);
    const uint32_t o_addr = get_arg_val<uint32_t>(1);
    const uint32_t head = get_arg_val<uint32_t>(2);
    const uint32_t row = get_arg_val<uint32_t>(3);
    const uint32_t rows = get_arg_val<uint32_t>(4);
    const bool sender = get_arg_val<uint32_t>(5) != 0;
    const uint32_t valid = get_arg_val<uint32_t>(13);
    constexpr uint32_t St = get_compile_time_arg_val(0);
    constexpr uint32_t Kc = get_compile_time_arg_val(1);
    constexpr uint32_t Slots = get_compile_time_arg_val(2);
    constexpr uint32_t G = get_compile_time_arg_val(3);
    constexpr uint32_t Hk = get_compile_time_arg_val(4);
    constexpr uint32_t D = 8;
    constexpr auto v_args = TensorAccessorArgs<5>();
    constexpr auto o_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();

    Noc noc;
    CircularBuffer cb_v(tt::CBIndex::c_2);
    CircularBuffer cb_o(tt::CBIndex::c_16);
    const uint32_t v_bytes = get_tile_size(tt::CBIndex::c_2);
    const uint32_t o_bytes = get_tile_size(tt::CBIndex::c_16);
    const auto v = TensorAccessor(v_args, v_addr);
    const auto o = TensorAccessor(o_args, o_addr);
    const Share share(2, 6);

    if (sender) {  // the ones tiles stay in place in every slot
        const uint32_t base = cb_v.get_write_ptr() + D * v_bytes;
        volatile tt_l1_ptr uint32_t* exponents = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
        for (uint32_t w = 0; w < 16; ++w) {
            exponents[w] = 0x7F7F7F7F;
        }
        fill_rows(base, 0, 0x40404040);
        for (uint32_t i = 1; i < Slots * Kc; ++i) {
            noc_async_read(get_noc_addr(base), base + (D + 1) * i * v_bytes, v_bytes);
        }
        noc_async_read_barrier();
    }
    for (uint32_t c = 0; c < St; c += Kc) {
        cb_v.reserve_back((D + 1) * Kc);
        if (sender) {
            const uint32_t kc = St - c < Kc ? St - c : Kc;
            for (uint32_t i = 0; i < kc; ++i) {
                const uint32_t page = (head * St + c + i) * D;
                for (uint32_t d = 0; d < D; ++d) {
                    noc.async_read(
                        v, cb_v, v_bytes, {.page_id = page + d}, {.offset_bytes = ((D + 1) * i + d) * v_bytes});
                }
            }
            noc.async_read_barrier();
            // only the last tiles have padded keys, and no chunk follows them in their slot
            for (uint32_t i = 0; i < kc; ++i) {
                const uint32_t first = (c + i) * 32;
                if (valid < first + 32) {
                    for (uint32_t d = 0; d <= D; ++d) {
                        fill_rows(
                            cb_v.get_write_ptr() + ((D + 1) * i + d) * v_bytes, valid > first ? valid - first : 0, 0);
                    }
                }
            }
            share.send(cb_v.get_write_ptr(), (D + 1) * Kc * v_bytes);
        } else {
            share.receive();
        }
        cb_v.push_back((D + 1) * Kc);
    }
    const uint32_t image = head / Hk;
    for (uint32_t r = row; r < row + rows; ++r) {
        const uint32_t first = ((image * St + r % St) * Hk * G + (head % Hk) * G + r / St) * D;
        cb_o.wait_front(D);
        for (uint32_t i = 0; i < D; ++i) {
            noc.async_write(cb_o, o, o_bytes, {.offset_bytes = i * o_bytes}, {.page_id = first + i});
        }
        noc.async_writes_flushed();
        cb_o.pop_front(D);
    }
    noc.async_write_barrier();
    noc_async_atomic_barrier();
}

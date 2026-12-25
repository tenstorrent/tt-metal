// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reader of gqa_attention: the query rows of this core and all keys of its K/V head, chunk by chunk. One core of the
// head's rectangle reads the keys and multicasts them. The query heads of a K/V head follow each other, so a core's rows
// are consecutive pages. A key chunk is stored transposed: tile [d][k].
// Compile-time args: St, Kc, max rows, query heads per kv head, TensorAccessorArgs(q), (k)
// Runtime args: q_addr, k_addr, kv head, row, rows, sender, Share

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "share.h"

void kernel_main() {
    const uint32_t q_addr = get_arg_val<uint32_t>(0);
    const uint32_t k_addr = get_arg_val<uint32_t>(1);
    const uint32_t head = get_arg_val<uint32_t>(2);
    const uint32_t row = get_arg_val<uint32_t>(3);
    const uint32_t rows = get_arg_val<uint32_t>(4);
    const bool sender = get_arg_val<uint32_t>(5) != 0;
    constexpr uint32_t St = get_compile_time_arg_val(0);
    constexpr uint32_t Kc = get_compile_time_arg_val(1);
    constexpr uint32_t Rm = get_compile_time_arg_val(2);
    constexpr uint32_t G = get_compile_time_arg_val(3);
    constexpr uint32_t D = 8;
    constexpr auto q_args = TensorAccessorArgs<4>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();

    Noc noc;
    CircularBuffer cb_q(tt::CBIndex::c_0);
    CircularBuffer cb_k(tt::CBIndex::c_1);
    const uint32_t q_bytes = get_tile_size(tt::CBIndex::c_0);
    const uint32_t k_bytes = get_tile_size(tt::CBIndex::c_1);
    const auto q = TensorAccessor(q_args, q_addr);
    const auto k = TensorAccessor(k_args, k_addr);
    const Share share(0, 6);

    cb_q.reserve_back(D * Rm);
    for (uint32_t i = 0; i < D * rows; ++i) {
        noc.async_read(q, cb_q, q_bytes, {.page_id = (head * G * St + row) * D + i}, {.offset_bytes = i * q_bytes});
    }
    for (uint32_t c = 0; c < St; c += Kc) {
        const uint32_t kc = St - c < Kc ? St - c : Kc;
        cb_k.reserve_back(D * Kc);
        if (sender) {
            for (uint32_t i = 0; i < kc; ++i) {
                const uint32_t page = (head * St + c + i) * D;
                for (uint32_t d = 0; d < D; ++d) {
                    noc.async_read(k, cb_k, k_bytes, {.page_id = page + d}, {.offset_bytes = (Kc * d + i) * k_bytes});
                }
            }
        }
        noc.async_read_barrier();
        if (c == 0) {
            cb_q.push_back(D * Rm);
        }
        if (sender) {
            share.send(cb_k.get_write_ptr(), D * Kc * k_bytes);
        } else {
            share.receive();
        }
        cb_k.push_back(D * Kc);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}

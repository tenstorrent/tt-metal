// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// F-QSA (a), NEW file (post_attention_split_reader.cpp stays the default): reader of the K-split post_attention. The
// sparse_sdpa output is [1, 32, S, 288] bf16 ROW_MAJOR (S = lanes * k virtual rows: 256 numerator columns N | 32
// denominator columns D, all equal). Core c handles T = 2 output tiles = head h, tile offset t0 (as
// post_attention_split): its T gate tiles (qg page qg_first + 16 h + 8 + t0 + t), and, for every virtual row v < S, the
// row's T*64 bytes of N (byte offset t0 * 64 of the 576-byte page h * S + v) followed by its 64 bytes of D (byte offset
// 512), gathered into a row-major block of (T + 1) * 32 columns per row, 32 rows per row tile (rows >= S zero: the
// group matrices have zero columns there, and 0 * garbage could be NaN). The block of row tile r is pushed to cb 3 as
// (T + 1) pages (the compute tilizes it). Also reads the constant tiles once: the RT group matrices G_r (cb 4) and the
// dead-row tile (cb 5), from the `consts` tensor ([1, 1, 32 * (RT + 1), 32] bf16 TILE: pages 0..RT - 1 = G, page RT =
// dead). Same single-core dataflow shape as the default (reserve, read, ONE barrier per push, push): no semaphore.
// Compile-time args: TensorAccessorArgs attention, qg, consts, then T. Runtime args: 0 attention, 1 qg, 2 consts
// addresses, 3 S, 4 head, 5 first tile of the qg projection, 6 t0, 7 RT (row tiles of the attention = ceil(S / 32)).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t attention_addr = get_arg_val<uint32_t>(0);
    const uint32_t qg_addr = get_arg_val<uint32_t>(1);
    const uint32_t consts_addr = get_arg_val<uint32_t>(2);
    const uint32_t srows = get_arg_val<uint32_t>(3);
    const uint32_t head = get_arg_val<uint32_t>(4);
    const uint32_t qg_first = get_arg_val<uint32_t>(5);
    const uint32_t t0 = get_arg_val<uint32_t>(6);
    const uint32_t row_tiles = get_arg_val<uint32_t>(7);
    constexpr uint32_t cb_gate = 0, cb_row = 3, cb_g = 4, cb_dead = 5, head_tiles = 8, gate_first_tile = 8,
                       tile_bytes = 2048;
    constexpr uint32_t hd_bytes = 512, d_bytes = 64;
    constexpr auto attention_args = TensorAccessorArgs<0>();
    constexpr auto qg_args = TensorAccessorArgs<attention_args.next_compile_time_args_offset()>();
    constexpr auto consts_args = TensorAccessorArgs<qg_args.next_compile_time_args_offset()>();
    constexpr uint32_t T = get_compile_time_arg_val(consts_args.next_compile_time_args_offset());
    constexpr uint32_t n_bytes = T * 64, row_bytes = (T + 1) * 64;
    const auto attention = TensorAccessor(attention_args, attention_addr);
    const auto qg = TensorAccessor(qg_args, qg_addr);
    const auto consts = TensorAccessor(consts_args, consts_addr);
    const Noc noc;

    CircularBuffer(cb_gate).reserve_back(T);
    CircularBuffer(cb_g).reserve_back(row_tiles);
    CircularBuffer(cb_dead).reserve_back(1);
    for (uint32_t t = 0; t < T; ++t) {
        noc.async_read(
            qg,
            CircularBuffer(cb_gate),
            qg.get_aligned_page_size(),
            {.page_id = qg_first + 2 * head_tiles * head + gate_first_tile + t0 + t},
            {.offset_bytes = t * tile_bytes});
    }
    for (uint32_t r = 0; r < row_tiles; ++r) {
        noc.async_read(
            consts,
            CircularBuffer(cb_g),
            consts.get_aligned_page_size(),
            {.page_id = r},
            {.offset_bytes = r * tile_bytes});
    }
    noc.async_read(consts, CircularBuffer(cb_dead), consts.get_aligned_page_size(), {.page_id = row_tiles}, {});
    noc.async_read_barrier();
    CircularBuffer(cb_gate).push_back(T);
    CircularBuffer(cb_g).push_back(row_tiles);
    CircularBuffer(cb_dead).push_back(1);

    for (uint32_t r = 0; r < row_tiles; ++r) {
        CircularBuffer(cb_row).reserve_back(T + 1);
        const uint32_t block_l1 = CircularBuffer(cb_row).get_write_ptr();
        for (uint32_t i = 0; i < 32; ++i) {
            const uint32_t v = r * 32 + i;
            const uint32_t row_l1 = block_l1 + i * row_bytes;
            if (v < srows) {
                noc.async_read(
                    attention,
                    CoreLocalMem<uint32_t>(row_l1),
                    n_bytes,
                    {.page_id = head * srows + v, .offset_bytes = t0 * 64},
                    {});
                noc.async_read(
                    attention,
                    CoreLocalMem<uint32_t>(row_l1 + n_bytes),
                    d_bytes,
                    {.page_id = head * srows + v, .offset_bytes = hd_bytes},
                    {});
            } else {
                const CoreLocalMem<volatile uint32_t> zero(row_l1);
                for (uint32_t w = 0; w < row_bytes / 4; ++w) {
                    zero[w] = 0;
                }
            }
        }
        noc.async_read_barrier();
        CircularBuffer(cb_row).push_back(T + 1);
    }
}

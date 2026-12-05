// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// PROVENANCE: derived from qsa_q4/kernels/post_attention_reader.cpp (B2-QSA). Change (B2-QSA P2, NEW file; the original
// stays the default): the work is split over 64 / T cores of T tiles instead of 8 cores of 8 tiles. Core c handles
// output tiles c*T .. c*T+T-1 = head head = c*T / 8, tile offset t0 = c*T % 8 of that head: its T gate tiles (qg page
// qg_first + 16*head + 8 + t0 + t) and, for every lane, the T*32 attention columns of the lane's row (T*64 B at byte
// offset t0*64 of the 512 B row page head*rows + lane). Same CB protocol as the original (cb 0 gate and cb 3 row
// scratch: reserve T, one read barrier, push T), only T is a compile-time argument (2, 4 or 8). Compile-time args:
// TensorAccessorArgs attention, qg, then T. Runtime args: 0 attention, 1 qg addresses, 2 rows, 3 head, 4 first tile of
// the qg projection, 5 t0.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t attention_addr = get_arg_val<uint32_t>(0);
    const uint32_t qg_addr = get_arg_val<uint32_t>(1);
    const uint32_t rows = get_arg_val<uint32_t>(2);
    const uint32_t head = get_arg_val<uint32_t>(3);
    const uint32_t qg_first = get_arg_val<uint32_t>(4);
    const uint32_t t0 = get_arg_val<uint32_t>(5);
    constexpr uint32_t cb_gate = 0, cb_row = 3, head_tiles = 8, gate_first_tile = 8, tile_bytes = 2048;
    constexpr auto attention_args = TensorAccessorArgs<0>();
    constexpr auto qg_args = TensorAccessorArgs<attention_args.next_compile_time_args_offset()>();
    constexpr uint32_t T = get_compile_time_arg_val(qg_args.next_compile_time_args_offset());
    constexpr uint32_t row_bytes = T * 64;
    const auto attention = TensorAccessor(attention_args, attention_addr);
    const auto qg = TensorAccessor(qg_args, qg_addr);
    const Noc noc;

    CircularBuffer(cb_gate).reserve_back(T);
    CircularBuffer(cb_row).reserve_back(T);
    const uint32_t row_l1 = CircularBuffer(cb_row).get_write_ptr();
    for (uint32_t t = 0; t < T; ++t) {
        noc.async_read(
            qg,
            CircularBuffer(cb_gate),
            qg.get_aligned_page_size(),
            {.page_id = qg_first + 2 * head_tiles * head + gate_first_tile + t0 + t},
            {.offset_bytes = t * tile_bytes});
    }
    for (uint32_t lane = 0; lane < rows; ++lane) {
        noc.async_read(
            attention,
            CoreLocalMem<uint32_t>(row_l1 + lane * row_bytes),
            row_bytes,
            {.page_id = head * rows + lane, .offset_bytes = t0 * 64},
            {});
    }
    noc.async_read_barrier();
    CircularBuffer(cb_gate).push_back(T);
    CircularBuffer(cb_row).push_back(T);
}

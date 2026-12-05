// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Qwen4 routed-expert gate|up activation feed + act writer (BRISC, NOC1), B2-EXPERTS P2a.
//  1. reads the 32-token activation x (bf16 TILE [32, K], kx tiles) into cb_x,
//  2. reads the ids page ([A, e_0 .. e_{A-1}]) and the score rows of the active experts (bf16 RM [E_local, 32]: the
//     routing weight of every token on that expert, 0 when the token did not pick it), builds for each active expert a
//     bf16 tile whose column 0 holds the 32 scores (the per-row scale of the SwiGLU output) and pushes it to cb_score
//     (up to `score_depth` experts ahead of compute),
//  3. writes every act tile (32 x 32 bf16, expert slot j, intermediate tile column col0 + p) to page j * it + col0 + p
//  of
//     the act tensor (bf16 TILE [max_active * 32, I]).
//
// runtime args: [x_addr, act_addr, ids_addr, scores_addr, col0]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t act_addr = get_arg_val<uint32_t>(1);
    const uint32_t ids_addr = get_arg_val<uint32_t>(2);
    const uint32_t scores_addr = get_arg_val<uint32_t>(3);
    const uint32_t col0 = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_act = get_compile_time_arg_val(1);
    constexpr uint32_t cb_score = get_compile_time_arg_val(2);
    constexpr uint32_t cb_ids = get_compile_time_arg_val(3);
    constexpr uint32_t cb_scr = get_compile_time_arg_val(4);
    constexpr uint32_t kx = get_compile_time_arg_val(5);
    constexpr uint32_t pairs = get_compile_time_arg_val(6);
    constexpr uint32_t it = get_compile_time_arg_val(7);  // intermediate tiles (act tiles per expert slot)
    constexpr uint32_t score_depth = get_compile_time_arg_val(8);
    constexpr uint32_t ids_page_bytes = get_compile_time_arg_val(9);
    constexpr uint32_t score_row_bytes = get_compile_time_arg_val(10);
    constexpr auto x_args = TensorAccessorArgs<11>();
    constexpr auto act_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto ids_args = TensorAccessorArgs<act_args.next_compile_time_args_offset()>();
    constexpr auto scores_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();

    constexpr uint32_t tile_bytes = 32 * 32 * 2;

    const auto s_x = TensorAccessor(x_args, x_addr, tile_bytes);
    const auto s_act = TensorAccessor(act_args, act_addr, tile_bytes);
    const auto s_ids = TensorAccessor(ids_args, ids_addr, ids_page_bytes);
    const auto s_scores = TensorAccessor(scores_args, scores_addr, score_row_bytes);

    cb_reserve_back(cb_ids, 1);
    const uint32_t ids_l1 = get_write_ptr(cb_ids);
    noc_async_read(s_ids.get_noc_addr(0), ids_l1, ids_page_bytes);

    cb_reserve_back(cb_x, kx);
    const uint32_t x_l1 = get_write_ptr(cb_x);
#ifndef COMPUTE_ONLY
    for (uint32_t k = 0; k < kx; ++k) {
        noc_async_read(s_x.get_noc_addr(k), x_l1 + k * tile_bytes, tile_bytes);
    }
#endif
    noc_async_read_barrier();
    cb_push_back(cb_x, kx);

    volatile tt_l1_ptr uint16_t* ids = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ids_l1);
    const uint32_t num_sel = ids[0];

    cb_reserve_back(cb_scr, 1);
    const uint32_t scr = get_write_ptr(cb_scr);
    for (uint32_t j = 0; j < num_sel; ++j) {
        noc_async_read(s_scores.get_noc_addr(ids[1 + j]), scr + j * score_row_bytes, score_row_bytes);
    }
    noc_async_read_barrier();

    auto push_score = [&](uint32_t j) {
        volatile tt_l1_ptr uint16_t* row = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr + j * score_row_bytes);
        cb_reserve_back(cb_score, 1);
        volatile tt_l1_ptr uint16_t* tile = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_score));
        // face layout: rows 0..15 = face 0 (16 x 16), rows 16..31 = face 2 (starts at element 512); column 0 only
        for (uint32_t t = 0; t < 16; ++t) {
            tile[t * 16] = row[t];
            tile[512 + t * 16] = row[16 + t];
        }
        cb_push_back(cb_score, 1);
    };

    for (uint32_t j = 0; j < num_sel && j < score_depth; ++j) {
        push_score(j);
    }
    for (uint32_t j = 0; j < num_sel; ++j) {
        for (uint32_t p = 0; p < pairs; ++p) {
            cb_wait_front(cb_act, 1);
            noc_async_write(get_read_ptr(cb_act), s_act.get_noc_addr(j * it + col0 + p), tile_bytes);
            noc_async_writes_flushed();
            cb_pop_front(cb_act, 1);
        }
        if (j + score_depth < num_sel) {
            push_score(j + score_depth);
        }
    }
    noc_async_write_barrier();
}

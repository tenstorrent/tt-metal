// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Qwen4 routed-expert down projection: act feed + output writer (BRISC, NOC1), B2-EXPERTS P2b.
//  1. per active expert slot j: the 16 act tiles of the expert (page j of the act tensor, `it` tiles back to back,
//  written
//     by the gate|up kernel) into cb_act (double buffered),
//  2. at the end the `cols` accumulated output tiles (bf16 32 x 32) to pages n = col0 .. col0 + cols - 1 of the out
//     tensor (bf16 TILE [32, H]).
//
// runtime args: [act_addr, out_addr, ids_addr, col0]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t act_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t ids_addr = get_arg_val<uint32_t>(2);
    const uint32_t col0 = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_act = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out = get_compile_time_arg_val(1);
    constexpr uint32_t cb_ids = get_compile_time_arg_val(2);
    constexpr uint32_t it = get_compile_time_arg_val(3);
    constexpr uint32_t cols = get_compile_time_arg_val(4);
    constexpr uint32_t ids_page_bytes = get_compile_time_arg_val(5);
    constexpr auto act_args = TensorAccessorArgs<6>();
    constexpr auto out_args = TensorAccessorArgs<act_args.next_compile_time_args_offset()>();
    constexpr auto ids_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

    constexpr uint32_t tile_bytes = 32 * 32 * 2;
    constexpr uint32_t act_page_bytes = it * tile_bytes;
    constexpr uint32_t half_page = act_page_bytes / 2;

    const auto s_act = TensorAccessor(act_args, act_addr, act_page_bytes);
    const auto s_out = TensorAccessor(out_args, out_addr, tile_bytes);
    const auto s_ids = TensorAccessor(ids_args, ids_addr, ids_page_bytes);

    cb_reserve_back(cb_ids, 1);
    const uint32_t ids_l1 = get_write_ptr(cb_ids);
    noc_async_read(s_ids.get_noc_addr(0), ids_l1, ids_page_bytes);
    noc_async_read_barrier();
    const uint32_t num_sel = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ids_l1)[0];

    for (uint32_t j = 0; j < num_sel; ++j) {
        cb_reserve_back(cb_act, it);
        const uint32_t dst = get_write_ptr(cb_act);
        noc_async_read(s_act.get_noc_addr(j), dst, half_page);
        noc_async_read(s_act.get_noc_addr(j, half_page), dst + half_page, half_page);
        noc_async_read_barrier();
        cb_push_back(cb_act, it);
    }

    cb_wait_front(cb_out, cols);
    const uint32_t src = get_read_ptr(cb_out);
    for (uint32_t c = 0; c < cols; ++c) {
        noc_async_write(src + c * tile_bytes, s_out.get_noc_addr(col0 + c), tile_bytes);
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out, cols);
}

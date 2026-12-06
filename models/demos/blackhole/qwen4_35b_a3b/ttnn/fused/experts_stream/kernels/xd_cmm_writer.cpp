// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Qwen4 routed-expert down projection: act feed + output writer for SHORT in0 tiles (BRISC, NOC1), sibling of
// xd_writer.cpp (32-row tiles).
//  1. per active expert slot j: its `it` act tiles (written by xg_cmm_writer.cpp: tile c of slot j = page j * it + c of
//  the act tensor,
//     bf16 ROW_MAJOR [MAX_ACTIVE * it, ROWS * 32], one page = one short tile = ROWS * 64 B) into cb_act (it tiles),
//  2. at the end the `cols` accumulated output tiles (short tiles, ROWS * 64 B: face 0 | face 1 of a [ROWS, 32] tile)
//  to pages col0 .. col0 + cols - 1
//     of the out tensor (bf16 ROW_MAJOR [H / 32, ROWS * 32]).
// A is clamped to XS_MAX_ACTIVE exactly like the reader (E5).
//
// runtime args: [act_addr, out_addr, ids_addr, col0]; defines: ROWS, XS_MAX_ACTIVE

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#ifdef XS_ROUTE_DEV
#include "xs_route.h"
#endif

#ifndef ROWS
#error "ROWS (the in0 tile height) must be defined"
#endif
#ifndef XS_MAX_ACTIVE
#error "XS_MAX_ACTIVE must be defined"
#endif
#ifdef COMPUTE_ONLY
#error "COMPUTE_ONLY is not a pass 2 mode (audit 2 E7): operands would be stale L1"
#endif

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

    constexpr uint32_t tiny_bytes = ROWS * 64;
    static_assert(ROWS == 2 || ROWS == 4 || ROWS == 8, "short in0 height (rows = 1 is refused: 32 B face pieces)");

    const auto s_act = TensorAccessor(act_args, act_addr, tiny_bytes);
    const auto s_out = TensorAccessor(out_args, out_addr, tiny_bytes);

    cb_reserve_back(cb_ids, 1);
    const uint32_t ids_l1 = get_write_ptr(cb_ids);
#ifdef XS_ROUTE_DEV  // K2a R-A1: extra runtime args [drain_x, drain_y, local_lo, scores_addr] after the 4 above
    xs_route::issue<ROWS>(
        ids_l1, get_arg_val<uint32_t>(4), get_arg_val<uint32_t>(5), ids_addr, get_arg_val<uint32_t>(7));
    noc_async_read_barrier();
    xs_route::decode<ROWS, XS_E_LOCAL>(ids_l1, get_arg_val<uint32_t>(6));
#else
    const auto s_ids = TensorAccessor(ids_args, ids_addr, ids_page_bytes);
    noc_async_read(s_ids.get_noc_addr(0), ids_l1, ids_page_bytes);
    noc_async_read_barrier();
#endif
    uint32_t num_sel = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ids_l1)[0];
    if (num_sel > XS_MAX_ACTIVE) {
        num_sel = XS_MAX_ACTIVE;
    }

    for (uint32_t j = 0; j < num_sel; ++j) {
        cb_reserve_back(cb_act, it);
        const uint32_t dst = get_write_ptr(cb_act);
        for (uint32_t c = 0; c < it; ++c) {
            noc_async_read(s_act.get_noc_addr(j * it + c), dst + c * tiny_bytes, tiny_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(cb_act, it);
    }

    cb_wait_front(cb_out, cols);
    const uint32_t src = get_read_ptr(cb_out);
    for (uint32_t c = 0; c < cols; ++c) {
        noc_async_write(src + c * tiny_bytes, s_out.get_noc_addr(col0 + c), tiny_bytes);
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out, cols);
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gdn_rows_solve's edges, one (value head, column block) item.  Seed: the committed state becomes the base, the
// record's coefficients say "the base as it is" for every accept count, and the FIR history goes to the window rows
// that the accept count selects.  Define SOLVE_HISTORY_OUT: the history back from the window's selected rows, nothing
// else. Compile-time args: accessors (accepted, state, base, record, window, history). Runtime args: 0-5 their
// addresses, 6 item, 7 head, 8 block, 9 conv tiles, then their pages.

#include "api/dataflow/dataflow_api.h"
#include "solve.h"
#include "../../kernels/settle.h"

using namespace gdn_solve;

constexpr auto accepted_args = TensorAccessorArgs<0>();
constexpr auto state_args = TensorAccessorArgs<accepted_args.next_compile_time_args_offset()>();
constexpr auto base_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();
constexpr auto record_args = TensorAccessorArgs<base_args.next_compile_time_args_offset()>();
constexpr auto window_args = TensorAccessorArgs<record_args.next_compile_time_args_offset()>();
constexpr auto history_args = TensorAccessorArgs<window_args.next_compile_time_args_offset()>();

void kernel_main() {
    const auto accepted = TensorAccessor(accepted_args, get_arg_val<uint32_t>(0));
    const auto window = TensorAccessor(window_args, get_arg_val<uint32_t>(4));
    const auto history = TensorAccessor(history_args, get_arg_val<uint32_t>(5));
    const uint32_t scratch = get_write_ptr(CB_SCRATCH), rows = scratch + 512;
    noc_async_read(accepted.get_noc_addr(0), scratch, 64);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const float value = *reinterpret_cast<volatile tt_l1_ptr float*>(scratch);
    uint32_t a = value <= 0.0f ? 0u : static_cast<uint32_t>(value);
    if (a >= ROWS) {
        a = ROWS - 1;
    }
    const uint32_t tiles = get_arg_val<uint32_t>(9);
    for (uint32_t t = 0; t < tiles; ++t) {
        const uint32_t page = get_arg_val<uint32_t>(10 + t);
        for (uint32_t f = 0; f < 2; ++f) {
#if defined(SOLVE_HISTORY_OUT)
            noc_async_read(window.get_noc_addr(page, f * FACE16), rows, 256);
            noc_async_read_barrier();
            noc_async_write(rows + (a + 1) * ROW, history.get_noc_addr(page, f * FACE16), HISTORY * ROW);
#else
            noc_async_read(history.get_noc_addr(page, f * FACE16), rows, 256);
            noc_async_read_barrier();
            noc_async_write(rows, window.get_noc_addr(page, f * FACE16 + (a + 1) * ROW), HISTORY * ROW);
#endif
            noc_async_write_barrier();
        }
    }
#if !defined(SOLVE_HISTORY_OUT)
    const auto state = TensorAccessor(state_args, get_arg_val<uint32_t>(1));
    const auto base = TensorAccessor(base_args, get_arg_val<uint32_t>(2));
    const auto record = TensorAccessor(record_args, get_arg_val<uint32_t>(3));
    const uint32_t item = get_arg_val<uint32_t>(6), head = get_arg_val<uint32_t>(7), block = get_arg_val<uint32_t>(8);
    const uint32_t tile = get_write_ptr(CB_STATE);
    for (uint32_t kt = 0; kt < HEAD_TILES; ++kt) {
        const uint32_t page = (head * HEAD_TILES + kt) * HEAD_TILES + block;
        noc_async_read(state.get_noc_addr(page), tile, T32);
        noc_async_read_barrier();
        noc_async_write(tile, base.get_noc_addr(page), T32);
        noc_async_write_barrier();
    }
    volatile tt_l1_ptr uint32_t* coefs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    for (uint32_t w = 0; w < ROWS * COEF_ROW / 4; ++w) {
        coefs[w] = w % (COEF_ROW / 4) == 0 ? 0x3F800000u : 0u;
    }
    settle(scratch + ROWS * COEF_ROW - 4);
    noc_async_write(scratch, record.get_noc_addr(2 * item + 1), ROWS * COEF_ROW);
#endif
    noc_async_full_barrier();
}

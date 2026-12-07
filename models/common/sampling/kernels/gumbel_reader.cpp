// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reader of the full-vocab Gumbel sampler (models/common/sampling/tt_gumbel.py), one noise core:
// 1. this core's PRNG state page (core seed, launch counter) -> cb_seed, for the compute kernel;
// 2. the per-row noise-weight tile (FP32, w[r][c] = weight of row r) -> cb_w, kept for the whole launch;
// 3. this core's logits tiles [t0, t0 + n) of the device's [1, 1, 32, local vocab] logits (tile layout, one page
//    per tile, any tile data format) -> cb_in, one at a time.
// A core without tiles (n == 0) reads nothing: its compute kernel returns at once and its writer reports no
// candidate.
//
// compile-time args: [cb_in, cb_w, cb_seed, tile_bytes, w_tile_bytes, state_page_bytes,
//                     TensorAccessorArgs(logits), TensorAccessorArgs(w), TensorAccessorArgs(state)]
// runtime args: [logits_addr, w_addr, state_addr, slot, t0, n]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t logits_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const uint32_t state_addr = get_arg_val<uint32_t>(2);
    const uint32_t slot = get_arg_val<uint32_t>(3);
    const uint32_t t0 = get_arg_val<uint32_t>(4);
    const uint32_t n = get_arg_val<uint32_t>(5);

    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_seed = get_compile_time_arg_val(2);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(3);
    constexpr uint32_t w_tile_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t state_page_bytes = get_compile_time_arg_val(5);
    constexpr auto logits_args = TensorAccessorArgs<6>();
    constexpr auto w_args = TensorAccessorArgs<logits_args.next_compile_time_args_offset()>();
    constexpr auto state_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();

    if (n == 0) {
        return;
    }
    const auto logits = TensorAccessor(logits_args, logits_addr, tile_bytes);
    const auto w = TensorAccessor(w_args, w_addr, w_tile_bytes);
    const auto state = TensorAccessor(state_args, state_addr, state_page_bytes);

    cb_reserve_back(cb_seed, 1);
    noc_async_read(state.get_noc_addr(slot), get_write_ptr(cb_seed), state_page_bytes);
    cb_reserve_back(cb_w, 1);
    noc_async_read(w.get_noc_addr(0), get_write_ptr(cb_w), w_tile_bytes);
    noc_async_read_barrier();
    cb_push_back(cb_seed, 1);
    cb_push_back(cb_w, 1);

    for (uint32_t i = 0; i < n; ++i) {
        cb_reserve_back(cb_in, 1);
        noc_async_read(logits.get_noc_addr(t0 + i), get_write_ptr(cb_in), tile_bytes);
        noc_async_read_barrier();
        cb_push_back(cb_in, 1);
    }
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reader of the full-vocab Gumbel sampler (models/common/sampling/tt_gumbel.py), one noise core. Noise pass
// (noise = 1):
// 1. this core's PRNG state page (core seed, launch counter) -> cb_seed, for the compute kernel;
// 2. the per-row noise-weight tile (FP32, w[r][c] = weight of row r) -> cb_w, kept for the whole launch;
// 3. the per-row reference tile (FP32, ref[r][c] = maximum logit of row r over the whole vocabulary) -> cb_ref,
//    kept for the whole launch; rows with weight 0 (greedy) get 0 there, see zero_greedy_rows;
// 4. this core's logits tiles [t0, t0 + n) of the device's [1, 1, 32, local vocab] logits (tile layout, one page
//    per tile, any tile data format) -> cb_in, one at a time.
// Maximum pass (noise = 0): step 4 only.
// A core without tiles (n == 0) reads nothing: its compute kernel returns at once and its writer reports no
// candidate.
//
// compile-time args: [cb_in, cb_w, cb_seed, cb_ref, tile_bytes, w_tile_bytes, state_page_bytes, noise,
//                     TensorAccessorArgs(logits), TensorAccessorArgs(w), TensorAccessorArgs(state),
//                     TensorAccessorArgs(ref)]
// runtime args: [logits_addr, w_addr, state_addr, ref_addr, slot, t0, n]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

namespace {
// A greedy row (weight 0) is scored by its raw logits, as on the top-k path: its reference becomes 0. Subtracting
// the maximum would flush a gap below the smallest normal FP32 number (two top logits within 2^-126 of each other,
// both close to 0) to zero and make the lower id win the tie. Both tiles hold one value per row in all 32 columns,
// in tile layout: four 16x16 faces, row-major inside a face, so row r starts at face 2 * (r / 16), line r % 16 and
// continues in the next face. Only the L1 copy changes; ref_tile in DRAM keeps every row's maximum.
inline void zero_greedy_rows(uint32_t w_l1, uint32_t ref_l1) {
    constexpr uint32_t face = 16 * 16;
    const volatile tt_l1_ptr uint32_t* w = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(w_l1);
    volatile tt_l1_ptr uint32_t* ref = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ref_l1);
    for (uint32_t r = 0; r < 32; ++r) {
        const uint32_t start = (r / 16) * 2 * face + (r % 16) * 16;
        if ((w[start] << 1) != 0) {  // weight not +-0.0: a noise row keeps its maximum
            continue;
        }
        for (uint32_t c = 0; c < 16; ++c) {
            ref[start + c] = 0;
            ref[start + face + c] = 0;
        }
    }
}
}  // namespace

void kernel_main() {
    const uint32_t logits_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const uint32_t state_addr = get_arg_val<uint32_t>(2);
    const uint32_t ref_addr = get_arg_val<uint32_t>(3);
    const uint32_t slot = get_arg_val<uint32_t>(4);
    const uint32_t t0 = get_arg_val<uint32_t>(5);
    const uint32_t n = get_arg_val<uint32_t>(6);

    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_seed = get_compile_time_arg_val(2);
    constexpr uint32_t cb_ref = get_compile_time_arg_val(3);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t w_tile_bytes = get_compile_time_arg_val(5);
    constexpr uint32_t state_page_bytes = get_compile_time_arg_val(6);
    constexpr bool noise = get_compile_time_arg_val(7) == 1;
    constexpr auto logits_args = TensorAccessorArgs<8>();
    constexpr auto w_args = TensorAccessorArgs<logits_args.next_compile_time_args_offset()>();
    constexpr auto state_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto ref_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();

    if (n == 0) {
        return;
    }
    const auto logits = TensorAccessor(logits_args, logits_addr, tile_bytes);

    if constexpr (noise) {
        const auto w = TensorAccessor(w_args, w_addr, w_tile_bytes);
        const auto state = TensorAccessor(state_args, state_addr, state_page_bytes);
        const auto ref = TensorAccessor(ref_args, ref_addr, w_tile_bytes);
        cb_reserve_back(cb_seed, 1);
        noc_async_read(state.get_noc_addr(slot), get_write_ptr(cb_seed), state_page_bytes);
        cb_reserve_back(cb_w, 1);
        noc_async_read(w.get_noc_addr(0), get_write_ptr(cb_w), w_tile_bytes);
        cb_reserve_back(cb_ref, 1);
        noc_async_read(ref.get_noc_addr(0), get_write_ptr(cb_ref), w_tile_bytes);
        noc_async_read_barrier();
        zero_greedy_rows(get_write_ptr(cb_w), get_write_ptr(cb_ref));
        cb_push_back(cb_seed, 1);
        cb_push_back(cb_w, 1);
        cb_push_back(cb_ref, 1);
    }

    for (uint32_t i = 0; i < n; ++i) {
        cb_reserve_back(cb_in, 1);
        noc_async_read(logits.get_noc_addr(t0 + i), get_write_ptr(cb_in), tile_bytes);
        noc_async_read_barrier();
        cb_push_back(cb_in, 1);
    }
}

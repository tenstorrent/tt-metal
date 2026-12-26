// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gdn_lanes solve, reader: the item's inputs, and the coefficients that bring its state up to date: the last pass's
// rows 0 .. c - 1 weigh P_(c-1)s in the state after c rows, the old state D_(c-1). Compile-time args: 0 rows, 1 value
// heads, 2-3 first k and v tile of the convolved tensor, 4-6 first z tile, a tile, b tile
//   of the projection, then TensorAccessorArgs convolved, projection, gate constants, norm, state, last k, last delta,
//   last decays, counts.  Runtime args: those nine addresses, 9 head, 10 lane.
#include "solve.h"

template <typename Tensor>
FORCE_INLINE void read_tiles(
    const Tensor& tensor, uint32_t first, uint32_t count, uint32_t cb, uint32_t at, uint32_t bytes) {
    for (uint32_t i = 0; i < count; ++i) {
        noc_async_read(tensor.get_noc_addr(first + i), get_write_ptr(cb) + (at + i) * bytes, bytes);
    }
}

void kernel_main() {
    constexpr uint32_t rows = get_compile_time_arg_val(0), heads = get_compile_time_arg_val(1);
    constexpr uint32_t k_first = get_compile_time_arg_val(2), v_first = get_compile_time_arg_val(3);
    constexpr uint32_t z_first = get_compile_time_arg_val(4), a_tile = get_compile_time_arg_val(5);
    constexpr uint32_t b_tile = get_compile_time_arg_val(6);
    constexpr auto conv_args = TensorAccessorArgs<7>();
    constexpr auto projection_args = TensorAccessorArgs<conv_args.next_compile_time_args_offset()>();
    constexpr auto dtna_args = TensorAccessorArgs<projection_args.next_compile_time_args_offset()>();
    constexpr auto norm_args = TensorAccessorArgs<dtna_args.next_compile_time_args_offset()>();
    constexpr auto state_args = TensorAccessorArgs<norm_args.next_compile_time_args_offset()>();
    constexpr auto kprev_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();
    constexpr auto dprev_args = TensorAccessorArgs<kprev_args.next_compile_time_args_offset()>();
    constexpr auto decays_args = TensorAccessorArgs<dprev_args.next_compile_time_args_offset()>();
    constexpr auto counts_args = TensorAccessorArgs<decays_args.next_compile_time_args_offset()>();
    const auto conv = TensorAccessor(conv_args, get_arg_val<uint32_t>(0));
    const auto projection = TensorAccessor(projection_args, get_arg_val<uint32_t>(1));
    const auto dtna = TensorAccessor(dtna_args, get_arg_val<uint32_t>(2));
    const auto norm = TensorAccessor(norm_args, get_arg_val<uint32_t>(3));
    const auto state = TensorAccessor(state_args, get_arg_val<uint32_t>(4));
    const auto kprev = TensorAccessor(kprev_args, get_arg_val<uint32_t>(5));
    const auto dprev = TensorAccessor(dprev_args, get_arg_val<uint32_t>(6));
    const auto decays = TensorAccessor(decays_args, get_arg_val<uint32_t>(7));
    const auto counts = TensorAccessor(counts_args, get_arg_val<uint32_t>(8));
    const uint32_t head = get_arg_val<uint32_t>(9), lane = get_arg_val<uint32_t>(10);
    const uint32_t item = lane * heads + head, key_head = head / 3, row0 = lane * rows;

    // the gates' inputs first: the writer waits for the gates to build the row coefficients
    cb_reserve_back(CB_AB, 2);
    cb_reserve_back(CB_DTNA, 2);
    read_tiles(projection, a_tile, 1, CB_AB, 0, TILE_BF16);
    read_tiles(projection, b_tile, 1, CB_AB, 1, TILE_BF16);
    read_tiles(dtna, head, 1, CB_DTNA, 0, TILE_FP32);
    read_tiles(dtna, heads + head, 1, CB_DTNA, 1, TILE_FP32);
    cb_reserve_back(CB_QKV, 2 * HT);
    read_tiles(conv, key_head * HT, HT, CB_QKV, 0, TILE_BF16);
    read_tiles(conv, k_first + key_head * HT, HT, CB_QKV, HT, TILE_BF16);
    const uint32_t scratch = get_write_ptr(CB_SCRATCH);
    noc_async_read(counts.get_noc_addr(0), scratch, 128);
    noc_async_read(decays.get_noc_addr(item), scratch + 128, 64);
    cb_reserve_back(CB_WPREV, 1);
    zero_tiles(get_write_ptr(CB_WPREV), TILE_FP32);
    noc_async_read_barrier();
    invalidate_l1_cache();
    cb_push_back(CB_AB, 2);
    cb_push_back(CB_DTNA, 2);
    cb_push_back(CB_QKV, 2 * HT);

    cb_reserve_back(CB_V, HT);
    cb_reserve_back(CB_Z, HT);
    cb_reserve_back(CB_W, HT);
    cb_reserve_back(CB_KPREV, HT);
    cb_reserve_back(CB_DPREV, HT);
    cb_reserve_back(CB_STATE, STATE_TILES);
    read_half_state(state, item, 0, get_write_ptr(CB_STATE));
    read_tiles(kprev, item * HT, HT, CB_KPREV, 0, TILE_BF16);
    read_tiles(dprev, item * HT, HT, CB_DPREV, 0, TILE_FP32);
    read_tiles(conv, v_first + head * HT, HT, CB_V, 0, TILE_BF16);
    read_tiles(projection, z_first + head * HT, HT, CB_Z, 0, TILE_BF16);
    read_tiles(norm, 0, HT, CB_W, 0, TILE_BF16);

    const uint32_t count = reinterpret_cast<const uint32_t*>(scratch)[lane];
    const uint32_t* d = reinterpret_cast<const uint32_t*>(scratch + 128);
    uint32_t weight = ONE;
    volatile tt_l1_ptr uint32_t* diagonal = words(get_write_ptr(CB_WPREV));
    for (uint32_t s = count; s-- > 0;) {
        diagonal[element(row0 + s, row0 + s)] = weight;
        weight = fmul(weight, d[s]);
    }
    cb_reserve_back(CB_SCALAR, 1);
    words(get_write_ptr(CB_SCALAR))[0] = weight;
    words(get_write_ptr(CB_SCALAR))[1] = count;
    noc_async_read_barrier();
    noc_semaphore_wait_min(words(get_semaphore(SEM_STATE)), 1);
    invalidate_l1_cache();
    cb_push_back(CB_SCALAR, 1);
    cb_push_back(CB_WPREV, 1);
    cb_push_back(CB_KPREV, HT);
    cb_push_back(CB_DPREV, HT);
    cb_push_back(CB_STATE, STATE_TILES);
    cb_push_back(CB_V, HT);
    cb_push_back(CB_Z, HT);
    cb_push_back(CB_W, HT);
}

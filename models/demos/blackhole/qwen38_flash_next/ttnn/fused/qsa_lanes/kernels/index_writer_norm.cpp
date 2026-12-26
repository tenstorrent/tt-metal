// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_lanes index program, norm core writer: the normalized query's RoPE tiles to the rope core and tiles 2, 3 into the
// index query; every lane's raw key rows into rows 0 .. rows - 1 of its raw_rows tiles; the pooled keys' RoPE tiles to
// the rope core and their tiles 2, 3 into the lanes' compressed cache rows. Compile-time args: 0 lanes, 1 rows, 2
// blocks per lane region, then TensorAccessorArgs index query, raw rows, cache,
//   positions, active.  Runtime args: 0-4 those addresses, 5 peer x, 6 peer y.
#include "index_lanes.h"
#include "../../qsa_block/kernels/main_tail_started.h"

using namespace index_verify;

namespace {
// The front tiles 0, 1 of `normed_cb` to the peer's in CB (in order) and rot CB (swapped).
FORCE_INLINE void hand_off_rope_tiles(uint32_t normed_cb, uint32_t x, uint32_t y, uint32_t in_cb, uint32_t rot_cb) {
    // the peer's CBs sit at the same L1 addresses (every CB is declared on both cores and these are unused here)
    const uint32_t src = get_read_ptr(normed_cb), rot = get_write_ptr(rot_cb);
    noc_async_write(src, get_noc_addr(x, y, get_write_ptr(in_cb)), rope_tiles * tile_bytes);
    noc_async_write(src + tile_bytes, get_noc_addr(x, y, rot), tile_bytes);
    noc_async_write(src, get_noc_addr(x, y, rot + tile_bytes), tile_bytes);
}
}  // namespace

void kernel_main() {
    constexpr uint32_t lanes = get_compile_time_arg_val(0), rows = get_compile_time_arg_val(1);
    constexpr uint32_t lane_blocks = get_compile_time_arg_val(2);
    constexpr auto out_args = TensorAccessorArgs<3>();
    constexpr auto raw_rows_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto cache_args = TensorAccessorArgs<raw_rows_args.next_compile_time_args_offset()>();
    constexpr auto positions_args = TensorAccessorArgs<cache_args.next_compile_time_args_offset()>();
    constexpr auto active_args = TensorAccessorArgs<positions_args.next_compile_time_args_offset()>();
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(0));
    const auto raw_rows = TensorAccessor(raw_rows_args, get_arg_val<uint32_t>(1));
    const auto cache = TensorAccessor(cache_args, get_arg_val<uint32_t>(2));
    const auto positions = TensorAccessor(positions_args, get_arg_val<uint32_t>(3));
    const auto active = TensorAccessor(active_args, get_arg_val<uint32_t>(4));
    const uint32_t x = get_arg_val<uint32_t>(5), y = get_arg_val<uint32_t>(6);
    volatile tt_l1_ptr uint32_t* rope_ready =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(ready_semaphore_id));

    started_wait(1);  // the rope core runs this program
    cb_wait_front(cb_nq, head_tiles);
    hand_off_rope_tiles(cb_nq, x, y, cb_in_q, cb_rot_q);
    for (uint32_t c = rope_tiles; c < head_tiles; ++c) {
        noc_async_write(get_read_ptr(cb_nq) + c * tile_bytes, out.get_noc_addr(c), tile_bytes);
    }
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(query_semaphore_id)), 1);
    cb_pop_front(cb_nq, head_tiles);

    cb_wait_front(cb_rawout, head_tiles);
    const uint32_t raw = get_read_ptr(cb_rawout);
    for (uint32_t u = 0; u < lanes; ++u) {
        for (uint32_t j = 0; j < rows; ++j) {
            for (uint32_t c = 0; c < head_tiles; ++c) {
                for (uint32_t half = 0; half < 2; ++half) {
                    noc_async_write(
                        raw + c * tile_bytes + chunk_offset(u * rows + j, half),
                        raw_rows.get_noc_addr(u * head_tiles + c, chunk_offset(j, half)),
                        half_row_bytes);
                }
            }
        }
    }

    cb_wait_front(cb_nk, head_tiles);
    noc_semaphore_wait_min(rope_ready, 1);
    hand_off_rope_tiles(cb_nk, x, y, cb_in_k, cb_rot_k);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(key_semaphore_id)), 1);
    cb_pop_front(cb_rawout, head_tiles);
    // the reader's copy of the scalars may still be in use: this RISC reads its own past the staging tiles
    const uint32_t at = (get_write_ptr(cb_stage) + 63) & ~uint32_t{63};
    noc_async_read(positions.get_noc_addr(0), at, 128);
    noc_async_read(active.get_noc_addr(0), at + 128, 128);
    noc_async_read_barrier();
    invalidate_l1_cache();
    index_lanes::write_blocks(
        cache,
        reinterpret_cast<const uint32_t*>(at),
        lanes,
        rows,
        lane_blocks,
        get_read_ptr(cb_nk) + rope_tiles * tile_bytes,
        head_tiles - rope_tiles,
        rope_tiles);
    noc_async_write_barrier();
    cb_pop_front(cb_nk, head_tiles);
    noc_async_atomic_barrier();
}

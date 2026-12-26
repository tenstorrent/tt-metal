// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_lanes index program, rope core writer: the rotated query tiles 0, 1 into the index query; the rotated pooled
// keys' rows into the lanes' compressed cache rows, columns 0..63. Compile-time args: 0 lanes, 1 rows, 2 blocks per
// lane region, then TensorAccessorArgs index query, cache, positions,
//   active.  Runtime args: 0-3 those addresses.
#include "index_lanes.h"

using namespace index_verify;

void kernel_main() {
    constexpr uint32_t lanes = get_compile_time_arg_val(0), rows = get_compile_time_arg_val(1);
    constexpr uint32_t lane_blocks = get_compile_time_arg_val(2);
    constexpr auto out_args = TensorAccessorArgs<3>();
    constexpr auto cache_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto positions_args = TensorAccessorArgs<cache_args.next_compile_time_args_offset()>();
    constexpr auto active_args = TensorAccessorArgs<positions_args.next_compile_time_args_offset()>();
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(0));
    const auto cache = TensorAccessor(cache_args, get_arg_val<uint32_t>(1));
    const auto positions = TensorAccessor(positions_args, get_arg_val<uint32_t>(2));
    const auto active = TensorAccessor(active_args, get_arg_val<uint32_t>(3));
    const uint32_t* scalars = index_lanes::read_scalars(positions, active);

    cb_wait_front(cb_out_q, rope_tiles);
    for (uint32_t t = 0; t < rope_tiles; ++t) {
        noc_async_write(get_read_ptr(cb_out_q) + t * tile_bytes, out.get_noc_addr(t), tile_bytes);
    }
    cb_wait_front(cb_out_k, rope_tiles);
    index_lanes::write_blocks(cache, scalars, lanes, rows, lane_blocks, get_read_ptr(cb_out_k), rope_tiles, 0);
    noc_async_write_barrier();
    cb_pop_front(cb_out_q, rope_tiles);
    cb_pop_front(cb_out_k, rope_tiles);
}

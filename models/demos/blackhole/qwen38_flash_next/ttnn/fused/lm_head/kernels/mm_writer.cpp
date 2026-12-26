// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Worker BRISC of the fused LM head: wait for the exchange core's `row` flag, expand the gathered packed row (64 B per
// tile in `stage`) into row 0 of the k_tiles in0 tiles, kb tiles per push, then write each group's output tiles
// straight into the logits (this core's groups are contiguous vocabulary tiles from `first tile`; rows 1-31 zero: row 0
// copied into zeroed staging tiles, as the chain's output of a zero-padded row). Compile-time args: 0 in0 cb, 1 out cb,
// 2 k_tiles, 3 kb, 4 row sem id, 5 nc, 6 stamp cb, 7 stamps on, 8 staging cb,
//   9.. accessor args (out, stamps).
// Runtime args: 0 stage addr, 1 out addr, 2 groups, 3 stamps addr, 4 stamp row, 5 first tile.

#include "../../halfprog/kernels/halfprog.h"

using namespace halfprog;

constexpr uint32_t c_in0 = get_compile_time_arg_val(0);
constexpr uint32_t c_out = get_compile_time_arg_val(1);
constexpr uint32_t k_tiles = get_compile_time_arg_val(2);
constexpr uint32_t kb = get_compile_time_arg_val(3);
constexpr uint32_t row_sem = get_compile_time_arg_val(4);
constexpr uint32_t nc = get_compile_time_arg_val(5);
constexpr uint32_t stamp_cb = get_compile_time_arg_val(6);
constexpr uint32_t stamps_on = get_compile_time_arg_val(7);
constexpr uint32_t staging_cb = get_compile_time_arg_val(8);
constexpr auto out_args = TensorAccessorArgs<9>();
constexpr auto stamp_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
constexpr uint32_t tile_bytes = 2048;
constexpr uint32_t packed_tile_bytes = 64;

void kernel_main() {
    Stamps stamps;
    stamps.mark();
    const uint32_t stage = get_arg_val<uint32_t>(0);
    const uint32_t groups = get_arg_val<uint32_t>(2);
    const uint32_t staging = get_write_ptr(staging_cb);
    zero_l1(staging, nc * tile_bytes);
    Flag(row_sem).wait(1);
    stamps.mark();
    if (groups != 0) {
        for (uint32_t k = 0; k < k_tiles; k += kb) {
            cb_reserve_back(c_in0, kb);
            expand_row0(stage + k * packed_tile_bytes, kb, get_write_ptr(c_in0));
            cb_push_back(c_in0, kb);
        }
    }
    stamps.mark();
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(1));
    const uint32_t first = get_arg_val<uint32_t>(5);
    for (uint32_t g = 0; g < groups; ++g) {
        cb_wait_front(c_out, nc);
        const uint32_t rd = get_read_ptr(c_out);
        for (uint32_t j = 0; j < nc; ++j) {
            row0_into(rd + j * tile_bytes, staging + j * tile_bytes);
        }
        noc_async_write_barrier();
        for (uint32_t j = 0; j < nc; ++j) {
            noc_async_write(staging + j * tile_bytes, out.get_noc_addr(first + g * nc + j), tile_bytes);
        }
        noc_async_write_barrier();
        cb_pop_front(c_out, nc);
    }
    stamps.mark();
    if constexpr (stamps_on) {
        const auto rows = TensorAccessor(stamp_args, get_arg_val<uint32_t>(3));
        stamps.flush(get_write_ptr(stamp_cb), rows.get_noc_addr(get_arg_val<uint32_t>(4)));
    }
}

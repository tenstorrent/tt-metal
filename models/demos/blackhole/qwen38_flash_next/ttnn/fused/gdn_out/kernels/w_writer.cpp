// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Worker BRISC of gdn_out: wait for `row`, expand the packed gated row in `stage` into row 0 of the k_tiles in0 tiles
// (kb per push), then write row 0 of each of this core's output tiles (64 B) into the RS core's outbox at 64 x its
// global tile index, and post `outbox` once per tile.
// Compile-time args: 0 in0 cb, 1 out cb, 2 k_tiles, 3 kb, 4 row sem id, 5 chunks, 6 nc, 7 outbox sem id, 8 stamp cb,
//   9 stamps on, 10.. accessor args (stamps).
// Runtime args: 0 stage addr, 1 first output tile, 2 outbox addr, 3-4 RS core NoC (x, y), 5 stamps addr, 6 stamp row.

#include "../../halfprog/kernels/halfprog.h"

using namespace halfprog;

constexpr uint32_t c_in0 = get_compile_time_arg_val(0);
constexpr uint32_t c_out = get_compile_time_arg_val(1);
constexpr uint32_t k_tiles = get_compile_time_arg_val(2);
constexpr uint32_t kb = get_compile_time_arg_val(3);
constexpr uint32_t row_sem = get_compile_time_arg_val(4);
constexpr uint32_t chunks = get_compile_time_arg_val(5);
constexpr uint32_t nc = get_compile_time_arg_val(6);
constexpr uint32_t outbox_sem = get_compile_time_arg_val(7);
constexpr uint32_t stamp_cb = get_compile_time_arg_val(8);
constexpr uint32_t stamps_on = get_compile_time_arg_val(9);
constexpr auto stamp_args = TensorAccessorArgs<10>();
constexpr uint32_t tile_bytes = 2048;

void kernel_main() {
    Stamps stamps;
    stamps.mark();
    const uint32_t stage = get_arg_val<uint32_t>(0);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t outbox = get_arg_val<uint32_t>(2);
    const uint32_t rs_x = get_arg_val<uint32_t>(3), rs_y = get_arg_val<uint32_t>(4);
    Flag(row_sem).wait(1);
    stamps.mark();
    for (uint32_t k = 0; k < k_tiles; k += kb) {
        cb_reserve_back(c_in0, kb);
        expand_row0(stage + k * 64, kb, get_write_ptr(c_in0));
        cb_push_back(c_in0, kb);
    }
    stamps.mark();
    for (uint32_t c = 0; c < chunks; ++c) {
        cb_wait_front(c_out, nc);
        const uint32_t rd = get_read_ptr(c_out);
        for (uint32_t j = 0; j < nc; ++j) {
            const uint32_t dst = outbox + (first + c * nc + j) * 64;
            noc_async_write(rd + j * tile_bytes, get_noc_addr(rs_x, rs_y, dst), 32);
            noc_async_write(rd + j * tile_bytes + 512, get_noc_addr(rs_x, rs_y, dst + 32), 32);
        }
        noc_async_write_barrier();
        Flag(outbox_sem).post(rs_x, rs_y, nc);
        cb_pop_front(c_out, nc);
    }
    noc_async_atomic_barrier();
    stamps.mark();
    stamps.merge(get_write_ptr(stamp_cb) + 64, 3);  // the reader's: start, first weight push, last weight push
    if constexpr (stamps_on) {
        const auto rows = TensorAccessor(stamp_args, get_arg_val<uint32_t>(5));
        stamps.flush(get_write_ptr(stamp_cb), rows.get_noc_addr(get_arg_val<uint32_t>(6)));
    }
}

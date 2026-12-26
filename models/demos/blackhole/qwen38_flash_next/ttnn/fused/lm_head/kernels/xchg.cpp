// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The exchange core of the fused LM head (protocol: halfprog.h): one round all-gathers row 0 of each device's 640-wide
// hidden slice (1280 B packed) over the TP group, then the gathered row is multicast to `stage` on every core and `row`
// is set.  NCRISC reads the local row (64 B aligned pieces, so the input may be in DRAM) and sends backward; BRISC
// sends forward, waits for the peers and for every core's `ready`, and multicasts. Compile-time args: 0 devices, 1
// topology, 2 tiles per device, 3 chunk bytes, 4 packed sem id, 5 ready sem id,
//   6 row sem id, 7 ready count, 8 stamp cb, 9 x scratch cb, 10 stamps on, 11.. accessor args (x, stamps).
// Runtime args: 0 rank, 1-3 the round (land, slot bytes, counter), 4 x addr, 5 stage addr, 6-10 the grid rectangle,
//   11 stamps addr, 12 stamp row, 13.. the route block (halfprog Sender) and the fabric connection.

#include "../../halfprog/kernels/halfprog.h"

using namespace halfprog;

constexpr uint32_t devices = get_compile_time_arg_val(0);
constexpr uint32_t topology = get_compile_time_arg_val(1);
constexpr uint32_t tiles = get_compile_time_arg_val(2);
constexpr uint32_t chunk_bytes = get_compile_time_arg_val(3);
constexpr uint32_t packed_sem = get_compile_time_arg_val(4);
constexpr uint32_t ready_sem = get_compile_time_arg_val(5);
constexpr uint32_t row_sem = get_compile_time_arg_val(6);
constexpr uint32_t ready_count = get_compile_time_arg_val(7);
constexpr uint32_t stamp_cb = get_compile_time_arg_val(8);
constexpr uint32_t x_scratch_cb = get_compile_time_arg_val(9);
constexpr uint32_t stamps_on = get_compile_time_arg_val(10);
constexpr auto x_args = TensorAccessorArgs<11>();
constexpr auto stamp_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

void kernel_main() {
    Stamps stamps;
    stamps.mark();
    const uint32_t rank = get_arg_val<uint32_t>(0);
    Round round;
    round.begin(get_arg_val<uint32_t>(1), get_arg_val<uint32_t>(2), get_arg_val<uint32_t>(3));
    const uint32_t mine = round.slot() + rank * chunk_bytes;
    constexpr uint32_t route_arg = 13;
    size_t connection_arg = route_arg + 2 + 2 * get_arg_val<uint32_t>(route_arg + 1);
    Sender<devices, topology> tx;
    tx.range = 0;
#if defined(COMPILE_FOR_BRISC)
    tx.open(rank, route_arg, connection_arg);
    Flag(packed_sem).wait(1);
    stamps.mark();
    tx.gather(mine, chunk_bytes, mine, round.counter);
    round.wait(devices - 1);
    stamps.mark();
    Ready::wait_all(ready_sem, ready_count);
    const Rect grid = rect_arg(6);
    cast_bytes(grid, round.slot(), get_arg_val<uint32_t>(5), devices * chunk_bytes);
    Flag(row_sem).cast(grid, 1);
    noc_async_write_barrier();
    stamps.mark();
    if constexpr (stamps_on) {
        const auto rows = TensorAccessor(stamp_args, get_arg_val<uint32_t>(11));
        stamps.flush(get_write_ptr(stamp_cb), rows.get_noc_addr(get_arg_val<uint32_t>(12)));
    }
#else
    // the local row first: the connection's open handshake is not on the path to `packed`
    read_row0(TensorAccessor(x_args, get_arg_val<uint32_t>(4)), tiles, get_write_ptr(x_scratch_cb), mine);
    Flag(packed_sem).post(my_x[0], my_y[0]);
    tx.open(rank, route_arg, connection_arg);
    tx.gather(mine, chunk_bytes, mine, round.counter);
#endif
    tx.close();
    noc_async_full_barrier();
    round.end();
}

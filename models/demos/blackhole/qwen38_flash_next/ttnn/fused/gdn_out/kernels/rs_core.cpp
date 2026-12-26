// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The reduce-scatter core of gdn_out (protocol: halfprog.h).  1. NCRISC reads row 0 of the gated input (k_tiles BF16
// tiles, packed 64 B per tile); BRISC multicasts it to `stage` on every core and sets `row` (after every core's
// `ready`).  2. The workers write row 0 of each output tile they own into this core's outbox (64 B at 64 x tile; the
// tiles of rank p are p's chunk) and post `outbox`.  3. Each RISC sends the chunks of the peers in its direction
// (one fabric unicast per peer, Sender::send, into the peer's round slot at this rank's chunk); BRISC copies its own
// chunk into its slot, waits for the devices - 1 peer chunks, expands the four chunks into the sum CB (chunk r = tiles
// r x out_tiles
// ..), the TRISC sums them in rank order (rs_sum.cpp), and BRISC writes the summed tiles with rows 1-31 zero.
// Compile-time args: 0 devices, 1 topology, 2 k_tiles, 3 out_tiles (per rank), 4 total output tiles (all ranks),
//   5 ready sem id, 6 row sem id, 7 packed sem id, 8 outbox sem id, 9 ready count, 10 scratch cb (k_tiles x 576 B),
//   11 gated row cb (k_tiles x 64 B), 12 sum cb, 13 result cb, 14 staging cb (4 tiles), 15 stamp cb, 16 stamps on,
//   17 zero cb (one tile for rs_sum), 18.. accessor args (gated, out, stamps).
// Runtime args: 0 rank, 1-3 the round, 4 gated addr, 5 stage addr, 6-10 grid rectangle, 11 outbox addr, 12 out addr,
//   13 stamps addr, 14 stamp row, 15.. the route block (halfprog Sender) and the fabric connection.
// Named compile-time args gated_semaphore / gated_count (inside the fused GDN half; 0xFF: none): NCRISC waits for
// gated_count posts (the units' gated tiles written) before it reads the gated row; ready_semaphore / ready_x /
// ready_y: NCRISC adds 1 there at start (the half program's multicast handshake). gated_box (0: none): the L1 address
// on this core where the units wrote the packed gated row themselves (64 B per tile); NCRISC then skips the gated read
// and BRISC casts from there. Named compile-time args sum_cores (0: this core expands, sums and writes) /
// sum_go_semaphore / sum_x0..sum_y3 (inside the fused GDN half): once the round has landed, BRISC writes the round
// slot's address into each sum core's go semaphore and stops; the sum cores read the four chunks' pieces of their
// tiles, sum and write `out` (gdn_core's rs_sum_dm.cpp + rs_sum4_compute.cpp).

#include "../../halfprog/kernels/halfprog.h"

using namespace halfprog;

constexpr uint32_t devices = get_compile_time_arg_val(0);
constexpr uint32_t topology = get_compile_time_arg_val(1);
constexpr uint32_t k_tiles = get_compile_time_arg_val(2);
constexpr uint32_t out_tiles = get_compile_time_arg_val(3);
constexpr uint32_t total_tiles = get_compile_time_arg_val(4);
constexpr uint32_t ready_sem = get_compile_time_arg_val(5);
constexpr uint32_t row_sem = get_compile_time_arg_val(6);
constexpr uint32_t packed_sem = get_compile_time_arg_val(7);
constexpr uint32_t outbox_sem = get_compile_time_arg_val(8);
constexpr uint32_t ready_count = get_compile_time_arg_val(9);
constexpr uint32_t scratch_cb = get_compile_time_arg_val(10);
constexpr uint32_t gated_row_cb = get_compile_time_arg_val(11);
constexpr uint32_t sum_cb = get_compile_time_arg_val(12);
constexpr uint32_t result_cb = get_compile_time_arg_val(13);
constexpr uint32_t staging_cb = get_compile_time_arg_val(14);
constexpr uint32_t stamp_cb = get_compile_time_arg_val(15);
constexpr uint32_t stamps_on = get_compile_time_arg_val(16);
constexpr uint32_t zero_cb = get_compile_time_arg_val(17);
constexpr auto gated_args = TensorAccessorArgs<18>();
constexpr auto out_args = TensorAccessorArgs<gated_args.next_compile_time_args_offset()>();
constexpr auto stamp_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
constexpr uint32_t chunk_bytes = out_tiles * 64;
constexpr uint32_t tile_bytes = 2048;
constexpr uint32_t staging_tiles = 4;
static_assert(total_tiles == devices * out_tiles, "one chunk of out_tiles per rank");

void kernel_main() {
    Stamps stamps;
    stamps.mark();
    const uint32_t rank = get_arg_val<uint32_t>(0);
    Round round;
    round.begin(get_arg_val<uint32_t>(1), get_arg_val<uint32_t>(2), get_arg_val<uint32_t>(3));
    const uint32_t outbox = get_arg_val<uint32_t>(11);
    constexpr uint32_t gated_box = get_named_compile_time_arg_val("gated_box");
    [[maybe_unused]] const uint32_t gated_row = gated_box != 0 ? gated_box : get_write_ptr(gated_row_cb);
    constexpr uint32_t route_arg = 15;
    size_t connection_arg = route_arg + 2 + 2 * get_arg_val<uint32_t>(route_arg + 1);
    Sender<devices, topology> tx;
    tx.open(rank, route_arg, connection_arg);
#if defined(COMPILE_FOR_BRISC)
    cb_reserve_back(zero_cb, 1);
    zero_l1(get_write_ptr(zero_cb), tile_bytes);
    cb_push_back(zero_cb, 1);
    const uint32_t staging = get_write_ptr(staging_cb);
    zero_l1(staging, staging_tiles * tile_bytes);  // at start: off the tail's critical path
    Flag(packed_sem).wait(1);
    Ready::wait_all(ready_sem, ready_count);
    const Rect grid = rect_arg(6);
    cast_bytes(grid, gated_row, get_arg_val<uint32_t>(5), k_tiles * 64);
    Flag(row_sem).cast(grid, 1);
    stamps.mark();
    Flag(outbox_sem).wait(total_tiles);
    stamps.mark();
    for (uint32_t i = 0; i < tx.range; ++i) {
        const uint32_t peer = tx.peer_ranks[i];
        tx.send(i, outbox + peer * chunk_bytes, chunk_bytes, round.slot() + rank * chunk_bytes, round.counter);
    }
    noc_async_write(
        outbox + rank * chunk_bytes, get_noc_addr(my_x[0], my_y[0], round.slot() + rank * chunk_bytes), chunk_bytes);
    noc_async_write_barrier();
    round.wait(devices - 1);
    stamps.mark();
    constexpr uint32_t sum_cores = get_named_compile_time_arg_val("sum_cores");
    if constexpr (sum_cores > 0) {
        constexpr uint32_t go = get_named_compile_time_arg_val("sum_go_semaphore");
        constexpr uint32_t sx[4] = {
            get_named_compile_time_arg_val("sum_x0"),
            get_named_compile_time_arg_val("sum_x1"),
            get_named_compile_time_arg_val("sum_x2"),
            get_named_compile_time_arg_val("sum_x3")};
        constexpr uint32_t sy[4] = {
            get_named_compile_time_arg_val("sum_y0"),
            get_named_compile_time_arg_val("sum_y1"),
            get_named_compile_time_arg_val("sum_y2"),
            get_named_compile_time_arg_val("sum_y3")};
        for (uint32_t i = 0; i < sum_cores; ++i) {
            noc_inline_dw_write(get_noc_addr(sx[i], sy[i], get_semaphore(go)), round.slot());
        }
        noc_async_write_barrier();
        stamps.mark();
    } else {
        cb_reserve_back(sum_cb, total_tiles);
        expand_row0(round.slot(), total_tiles, get_write_ptr(sum_cb));
        cb_push_back(sum_cb, total_tiles);
        stamps.mark();
        const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(12));
        for (uint32_t t = 0; t < out_tiles; t += staging_tiles) {
            const uint32_t n = out_tiles - t < staging_tiles ? out_tiles - t : staging_tiles;
            cb_wait_front(result_cb, n);
            if (t == 0) {
                stamps.mark();
            }
            const uint32_t rd = get_read_ptr(result_cb);
            for (uint32_t j = 0; j < n; ++j) {
                row0_into(rd + j * tile_bytes, staging + j * tile_bytes);
            }
            noc_async_write_barrier();
            for (uint32_t j = 0; j < n; ++j) {
                noc_async_write(staging + j * tile_bytes, out.get_noc_addr(t + j), tile_bytes);
            }
            noc_async_write_barrier();
            cb_pop_front(result_cb, n);
        }
    }
    stamps.mark();
    if constexpr (stamps_on) {
        const auto rows = TensorAccessor(stamp_args, get_arg_val<uint32_t>(13));
        stamps.flush(get_write_ptr(stamp_cb), rows.get_noc_addr(get_arg_val<uint32_t>(14)));
    }
#else
    constexpr uint32_t ready_post_semaphore = get_named_compile_time_arg_val("ready_semaphore");
    if constexpr (ready_post_semaphore != 0xFF) {
        Ready::arrive(
            ready_post_semaphore, get_named_compile_time_arg_val("ready_x"), get_named_compile_time_arg_val("ready_y"));
    }
    constexpr uint32_t gated_semaphore = get_named_compile_time_arg_val("gated_semaphore");
    if constexpr (gated_semaphore != 0xFF) {
        Flag(gated_semaphore).wait(get_named_compile_time_arg_val("gated_count"));
    }
    if constexpr (gated_box == 0) {
        read_row0(TensorAccessor(gated_args, get_arg_val<uint32_t>(4)), k_tiles, get_write_ptr(scratch_cb), gated_row);
    }
    Flag(packed_sem).post(my_x[0], my_y[0]);
    Flag(outbox_sem).wait(total_tiles);
    for (uint32_t i = 0; i < tx.range; ++i) {
        const uint32_t peer = tx.peer_ranks[i];
        tx.send(i, outbox + peer * chunk_bytes, chunk_bytes, round.slot() + rank * chunk_bytes, round.counter);
    }
#endif
    tx.close();
    noc_async_full_barrier();
    round.end();
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The exchange core of gdn_in (protocol: halfprog.h): one round all-gathers row 0 of each device's 640-wide slice
// (1280 B packed) over the TP group, then the gathered row is multicast to `stage` on every core and `row` is set.
// NCRISC reads the local row (64 B aligned pieces, so the input may be in DRAM) and sends backward; BRISC sends
// forward, waits for the peers and for every core's `ready`, and multicasts.  do_xchg 0 skips the fabric.
// Compile-time args: 0 devices, 1 topology, 2 tiles per device, 3 chunk bytes, 4 do_xchg, 5 packed sem id, 6 ready
//   sem id, 7 row sem id, 8 ready count, 9 stamp cb, 10 x scratch cb, 11 stamps on, 12.. accessor args (x, stamps).
// Runtime args: 0 rank, 1-3 the round (land, slot bytes, counter), 4 x addr, 5 stage addr, 6-10 the grid rectangle,
//   11 stamps addr, 12 stamp row, 13.. the route block (halfprog Sender) and the fabric connection.
// Named compile-time args (inside the fused GDN half; 0xFF: none): proj_semaphore / proj_count: after the multicast,
// BRISC waits for proj_count posts (the projection workers' tiles written), then sets proj_ready_semaphore on every
// core (the units start).
// Defines GDN_IN_ROWS / GDN_IN_PACKETS (default 1 / 1; the verify rows form, standalone only): rows 0..GDN_IN_ROWS-1 of
// each tile travel, packed tile-major (halfprog read_rows; chunk bytes = rows x 64 B x tiles), each chunk sent as
// GDN_IN_PACKETS equal packets per direction.
// Named gr_on 1 (the GR head in front, ttnn/fused/gr_head; 0 off): before its own round the core runs the GR read's
// exchanges in a monotonic order on the staged counter gr_staged_sem (posts: 4 leads (u row + stats), 12 down workers
// (partials), 4 leads (low-rank + normalized rows), 20 gate workers (block row pieces)) and casts to the GR region of
// every core, raising the grid-wide gr_flag_sem to 1 (u row), 2 (gathered slots), 3 (low-rank + normalized rows):
//   BRISC: the u row cast; the GR round (gr_head/kernels/gr_round.h) forward + wait; the gathered cast; the
//     low-rank/normalized cast;
//   NCRISC: the GR slot from the staging into the GR round, `packed` (1), the GR round backward; then the block row
//     pieces from the staging as this device's R3 chunk (in place of reading x), `packed` (2).
// Runtime args with gr_on: 13-15 the GR round (land, slot bytes, counter), 16 the staging (exchange core), 17 the GR
// cast region; the route block follows at 18.  Named: gr_slot_bytes, gr_packets, gr_u_bytes, gr_ln_bytes,
// gr_cast_gathered, gr_cast_ln, gr_stg_u, gr_stg_ln, gr_stg_block.

#include "../../halfprog/kernels/halfprog.h"
#include "../../gr_head/kernels/gr_round.h"

using namespace halfprog;

constexpr uint32_t devices = get_compile_time_arg_val(0);
constexpr uint32_t topology = get_compile_time_arg_val(1);
constexpr uint32_t tiles = get_compile_time_arg_val(2);
constexpr uint32_t chunk_bytes = get_compile_time_arg_val(3);
constexpr uint32_t do_xchg = get_compile_time_arg_val(4);
constexpr uint32_t packed_sem = get_compile_time_arg_val(5);
constexpr uint32_t ready_sem = get_compile_time_arg_val(6);
constexpr uint32_t row_sem = get_compile_time_arg_val(7);
constexpr uint32_t ready_count = get_compile_time_arg_val(8);
constexpr uint32_t stamp_cb = get_compile_time_arg_val(9);
constexpr uint32_t x_scratch_cb = get_compile_time_arg_val(10);
constexpr uint32_t stamps_on = get_compile_time_arg_val(11);
constexpr auto x_args = TensorAccessorArgs<12>();
constexpr auto stamp_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

constexpr uint32_t gr_on = get_named_compile_time_arg_val("gr_on");
constexpr uint32_t gr_staged_sem = get_named_compile_time_arg_val("gr_staged_sem");
constexpr uint32_t gr_flag_sem = get_named_compile_time_arg_val("gr_flag_sem");
constexpr uint32_t gr_slot_bytes = get_named_compile_time_arg_val("gr_slot_bytes");
constexpr uint32_t gr_packets = get_named_compile_time_arg_val("gr_packets");
constexpr uint32_t gr_leads = 4, gr_down = 12, gr_gates = 20;

#ifndef GDN_IN_ROWS
#define GDN_IN_ROWS 1
#endif
#ifndef GDN_IN_PACKETS
#define GDN_IN_PACKETS 1
#endif
constexpr uint32_t x_rows = GDN_IN_ROWS;
constexpr uint32_t packets = GDN_IN_PACKETS;
constexpr uint32_t piece_bytes = chunk_bytes / packets;
static_assert(x_rows >= 1 && x_rows <= 16 && (x_rows == 1 || !gr_on), "1..16 rows; the GR head runs one row");
static_assert(chunk_bytes == x_rows * 64 * tiles && piece_bytes * packets == chunk_bytes && piece_bytes % 16 == 0);

template <typename SenderT>
FORCE_INLINE void gather_chunk(SenderT& tx, uint32_t mine, uint32_t counter) {
    for (uint32_t p = 0; p < packets; ++p) {
        tx.gather(mine + p * piece_bytes, piece_bytes, mine + p * piece_bytes, counter);
    }
}

void kernel_main() {
    Stamps stamps;
    stamps.mark();
    const uint32_t rank = get_arg_val<uint32_t>(0);
    Round round;
    round.begin(get_arg_val<uint32_t>(1), get_arg_val<uint32_t>(2), get_arg_val<uint32_t>(3));
    const uint32_t mine = round.slot() + rank * chunk_bytes;
    Round gr_round;
    if constexpr (gr_on) {
        gr_round.begin(get_arg_val<uint32_t>(13), get_arg_val<uint32_t>(14), get_arg_val<uint32_t>(15));
    }
    const uint32_t gr_staging = gr_on ? get_arg_val<uint32_t>(16) : 0;
    const uint32_t gr_cast = gr_on ? get_arg_val<uint32_t>(17) : 0;
    constexpr uint32_t route_arg = gr_on ? 18 : 13;
    size_t connection_arg = route_arg + 2 + 2 * get_arg_val<uint32_t>(route_arg + 1);
    Sender<devices, topology> tx;
    tx.range = 0;
#if defined(COMPILE_FOR_BRISC)
    if constexpr (do_xchg) {
        tx.open(rank, route_arg, connection_arg);
    }
    if constexpr (gr_on) {
        const Rect grid = rect_arg(6);
        const Flag staged(gr_staged_sem);
        const Flag gr_flag(gr_flag_sem);
        Ready::wait_all(ready_sem, ready_count);
        staged.wait(gr_leads);
        cast_bytes(
            grid,
            gr_staging + get_named_compile_time_arg_val("gr_stg_u"),
            gr_cast,
            get_named_compile_time_arg_val("gr_u_bytes"));
        gr_flag.cast(grid, 1);
        Flag(packed_sem).wait(1);
        gr_head::round_send(tx, gr_round, rank, gr_slot_bytes, gr_packets);
        gr_round.wait((devices - 1) * gr_packets);
        cast_bytes(
            grid,
            gr_round.slot(),
            gr_cast + get_named_compile_time_arg_val("gr_cast_gathered"),
            devices * gr_slot_bytes);
        gr_flag.cast(grid, 2);
        staged.wait(gr_leads + gr_down + gr_leads);
        cast_bytes(
            grid,
            gr_staging + get_named_compile_time_arg_val("gr_stg_ln"),
            gr_cast + get_named_compile_time_arg_val("gr_cast_ln"),
            get_named_compile_time_arg_val("gr_ln_bytes"));
        gr_flag.cast(grid, 3);
        noc_async_write_barrier();
        stamps.mark();
    }
    Flag(packed_sem).wait(gr_on ? 2 : 1);
    stamps.mark();
    gather_chunk(tx, mine, round.counter);
    if constexpr (do_xchg) {
        round.wait((devices - 1) * packets);
    }
    stamps.mark();
    if constexpr (!gr_on) {  // with the GR phase every core was waited for above
        Ready::wait_all(ready_sem, ready_count);
    }
    stamps.mark();
    const Rect grid = rect_arg(6);
    cast_bytes(grid, round.slot(), get_arg_val<uint32_t>(5), devices * chunk_bytes);
    Flag(row_sem).cast(grid, 1);
    noc_async_write_barrier();
    stamps.mark();
    constexpr uint32_t proj_semaphore = get_named_compile_time_arg_val("proj_semaphore");
    if constexpr (proj_semaphore != 0xFF) {
        Flag(proj_semaphore).wait(get_named_compile_time_arg_val("proj_count"));
        Flag(get_named_compile_time_arg_val("proj_ready_semaphore")).cast(grid, 1);
        noc_async_write_barrier();
        stamps.mark();
    }
    if constexpr (stamps_on) {
        const auto rows = TensorAccessor(stamp_args, get_arg_val<uint32_t>(11));
        stamps.flush(get_write_ptr(stamp_cb), rows.get_noc_addr(get_arg_val<uint32_t>(12)));
    }
#else
    if constexpr (gr_on) {
        gr_head::round_local(gr_round, rank, gr_slot_bytes, gr_staging, gr_staged_sem, gr_leads + gr_down, packed_sem);
        if constexpr (do_xchg) {
            tx.open(rank, route_arg, connection_arg);
        }
        gr_head::round_send(tx, gr_round, rank, gr_slot_bytes, gr_packets);
        // the block row: the gate workers' pieces (64 B per tile) in the staging, as this device's chunk
        Flag(gr_staged_sem).wait(gr_leads + gr_down + gr_leads + gr_gates);
        noc_async_write(
            gr_staging + get_named_compile_time_arg_val("gr_stg_block"),
            get_noc_addr(my_x[0], my_y[0], mine),
            chunk_bytes);
        noc_async_write_barrier();
        Flag(packed_sem).post(my_x[0], my_y[0]);
    } else {
        // the local row first: the connection's open handshake is not on the path to `packed`
        if constexpr (x_rows == 1) {
            read_row0(TensorAccessor(x_args, get_arg_val<uint32_t>(4)), tiles, get_write_ptr(x_scratch_cb), mine);
        } else {
            read_rows(
                TensorAccessor(x_args, get_arg_val<uint32_t>(4)), tiles, x_rows, get_write_ptr(x_scratch_cb), mine);
        }
        Flag(packed_sem).post(my_x[0], my_y[0]);
        if constexpr (do_xchg) {
            tx.open(rank, route_arg, connection_arg);
        }
    }
    gather_chunk(tx, mine, round.counter);
#endif
    if constexpr (do_xchg) {
        tx.close();
    }
    noc_async_full_barrier();
    round.end();
    if constexpr (gr_on) {
        gr_round.end();
    }
}

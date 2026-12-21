// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — matmul core writer (BRISC, NoC1).
//
// 1. A feed (once): this core's rh rows of A over the full K land in cb_a_resident round by round; the cores of the
//    grid row take turns as the round's sender (rotating Mcast channel "a"): DRAM read + multicast along the row.
// 2. Per col-pair item, in order:
//    - arrival of the NEXT item (relay / own block): wait until the group's arrival counter covers it, then push the
//      landed slot of cb_arrival to compute. The fabric increments only the group leader's counter (the last row of
//      the link's rows in this grid column), on the group's last packet; the other rows poll the leader's counter.
//    - output of THIS item: steps 0 .. G-2 push the bf16 tiles into the port core of the item's direction and link:
//      the item belongs to the port's group n = i / 2, which sits in slot n % port_depth of the port's
//      cb_port_items (address published by the port in its `base` semaphore). Before reusing a slot, wait until the
//      port's `sent` count covers the group that last used it (slot credit, read remotely only while the cached copy
//      is short); write, write barrier (the item has landed), then increment the port's column counter. The staging
//      slot is free once the write is acknowledged: no round trip through the port. Step G-1 (own block) writes the
//      tiles to the output tensor.
// 3. Leader: once every row of its group has passed its last arrival, re-arm the arrival counters for the next call.
//
// Balanced split (perf_experiments/balance_split): the column runs a list of work units (runtime args;
// balance_schedule in the program descriptor). A whole col-pair is handled as above. A K-piece of a leftover col-pair:
//    - UNIT_CHAIN_IN: its input is the previous piece core's fp32 partial, which that core's writer NoC-writes into
//      this core's cb_chain_in and signals with SEM_CHAIN; push it to compute (prepared ahead, like an arrival). The
//      chain is staggered (each piece core one item later than the previous), so the partial is ready an item early,
//      and the earlier piece core's items all precede this core's waiting item in every port's order: waiting here
//      never blocks a port on which the partial depends.
//    - UNIT_CHAIN_OUT: send the fp32 partial compute packed into cb_chain_out to the next piece core (same grid row).
//      A piece is short and has no arrival, so the unit after it is prepared together with it.
//    - UNIT_FINAL: the col-pair's last piece, where the whole item used to run: its arrival and output are the item's.
//
// Seed tiles (Perf 2, dest_seed): compute adds every arrival into DEST as a matmul term against a bf8b identity tile
// (cb_ident), filled here at the first arrival push (after item 0's hand-off: off the start-up path, and the first
// arrival term comes at the end of a core's 3rd or 4th unit). At LoFi compute adds arrivals with ELWADD against a
// zero tile instead (cb_zero, then filled here too). Before Perf 2 the final-piece columns filled cb_zero before the
// A feed (512 L1 stores, ~1.4 us in front of the A round-0 sends of every row).
//
// A feed in chunks (perf_experiments/startup_feed): the A rounds travel in chunks of kc K-tiles (both of this core's
// rows), stored chunk-major in cb_a_resident ([chunk][row][k in chunk], chunk = round * nsub + j), so every chunk is
// one contiguous multicast. The round's sender tags each chunk's DRAM reads with its own transaction id (`ahead` in
// flight), waits for chunk j alone, pushes and multicasts it while the next chunks are still being read; receivers
// push each chunk as it lands, and compute's first item waits per chunk, so the first matmul starts after one chunk,
// not one round. Look-ahead: the core that sends round b+1 issues that round's first chunks before it receives chunk
// la_j of round b, instead of after the whole of round b (cb_a_resident is written once per call: always free).
// Reads: within a chunk row, pages NUM_DRAM_BANKS apart are consecutive pages of one DRAM bank (the interleaved
// TensorAccessor's contiguity rule), so a chunk row looks up each bank's address once and steps it (same k-major
// issue order as one TensorAccessor lookup per page, fewer BRISC cycles between this core's chunk acknowledgements).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/tensor/noc_traits.h"
#include "hostdevcommon/common_values.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"

// Stage zones: compiled in only for a per-stage breakdown (host define MRS_STAGE_ZONES, env TT_MRS_STAGE_ZONES=1).
// Always on, the per-round zones overflow the device profiler's buffer under eval/ccl_perf.py's 600-call protocol.
#ifndef MaybeDeviceZoneScope
#if defined(MRS_STAGE_ZONES)
#include <api/debug/kernel_profiler.hpp>
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#else
#define MaybeDeviceZoneScope(name)
#endif
#endif

using namespace dataflow_kernel_lib;

void kernel_main() {
    constexpr uint32_t cb_a_resident = get_compile_time_arg_val(0);
    constexpr uint32_t cb_arrival = get_compile_time_arg_val(1);
    constexpr uint32_t cb_partial_out = get_compile_time_arg_val(2);
    constexpr uint32_t kb = get_compile_time_arg_val(3);
    constexpr uint32_t num_kb = get_compile_time_arg_val(4);
    constexpr uint32_t Kt = get_compile_time_arg_val(5);
    constexpr uint32_t rh = get_compile_time_arg_val(6);
    constexpr uint32_t cw = get_compile_time_arg_val(7);
    constexpr uint32_t C = get_compile_time_arg_val(8);
    constexpr uint32_t Q = get_compile_time_arg_val(9);
    constexpr uint32_t n_items_total = get_compile_time_arg_val(10);
    constexpr uint32_t G = get_compile_time_arg_val(11);
    constexpr uint32_t Bw = get_compile_time_arg_val(12);
    constexpr uint32_t half_w = get_compile_time_arg_val(13);
    constexpr uint32_t a_tile_bytes = get_compile_time_arg_val(14);
    constexpr uint32_t out_tile_bytes = get_compile_time_arg_val(15);
    constexpr uint32_t sem_chain = get_compile_time_arg_val(16);  // a piece core's fp32 partial landed in cb_chain_in
    constexpr uint32_t sem_group_done = get_compile_time_arg_val(17);
    constexpr uint32_t sem_poll = get_compile_time_arg_val(18);
    constexpr uint32_t sem_port_col0 = get_compile_time_arg_val(19);
    constexpr uint32_t kc = get_compile_time_arg_val(20);     // K tiles per A chunk (divides kb)
    constexpr uint32_t ahead = get_compile_time_arg_val(21);  // chunks in flight on the sender (trids 1..ahead)
    constexpr uint32_t la_j = get_compile_time_arg_val(22);   // look-ahead before receiving chunk la_j of a round
    constexpr uint32_t cb_chain_in = get_compile_time_arg_val(23);
    constexpr uint32_t cb_chain_out = get_compile_time_arg_val(24);
    constexpr uint32_t cb_zero = get_compile_time_arg_val(25);
    constexpr uint32_t f32_tile_bytes = get_compile_time_arg_val(26);
    constexpr uint32_t cb_ident = get_compile_time_arg_val(27);
    constexpr auto a_args = TensorAccessorArgs<28>();
    constexpr auto out_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto mc = McastArgs<
        get_named_compile_time_arg_val("a_ct_offset"),
        get_named_compile_time_arg_val("a_rt_offset")>();
    constexpr uint32_t item_tiles = rh * cw;
    constexpr uint32_t a_round_tiles = rh * kb;
    constexpr uint32_t nsub = kb / kc;
    constexpr uint32_t a_chunk_tiles = rh * kc;
    constexpr uint32_t a_chunk_bytes = a_chunk_tiles * a_tile_bytes;
    static_assert(kb % kc == 0, "kc must divide kb");
    static_assert(ahead >= 1 && ahead <= NOC_MAX_TRANSACTION_ID, "ahead must fit the NoC transaction ids");
    static_assert(a_chunk_tiles <= NOC_MAX_TRANSACTION_ID_COUNT, "a chunk exceeds the per-id pending-read counter");
    constexpr uint32_t a_round_bytes = a_round_tiles * a_tile_bytes;
    constexpr uint32_t n_first = ahead < nsub ? ahead : nsub;  // chunks a sender issues before its first wait
    constexpr uint32_t n_res = kc < NUM_DRAM_BANKS ? kc : NUM_DRAM_BANKS;  // bank residues within a chunk row

    size_t ai = 0;
    const uint32_t a_addr = get_arg_val<uint32_t>(ai++);
    const uint32_t out_addr = get_arg_val<uint32_t>(ai++);
    const uint32_t g = get_arg_val<uint32_t>(ai++);        // grid column
    const uint32_t r = get_arg_val<uint32_t>(ai++);        // grid row (output rows r*rh ..)
    const uint32_t port_x[2] = {get_arg_val<uint32_t>(ai), get_arg_val<uint32_t>(ai + 2)};  // [East, West] of my link
    const uint32_t port_y[2] = {get_arg_val<uint32_t>(ai + 1), get_arg_val<uint32_t>(ai + 3)};
    ai += 4;
    const uint32_t leader_x = get_arg_val<uint32_t>(ai++);
    const uint32_t leader_y = get_arg_val<uint32_t>(ai++);
    const uint32_t is_leader = get_arg_val<uint32_t>(ai++);
    const uint32_t group_others = get_arg_val<uint32_t>(ai++);  // rows of my group besides the leader
    const uint32_t arrival_sem[2] = {get_arg_val<uint32_t>(ai), get_arg_val<uint32_t>(ai + 1)};  // global, [E, W]
    ai += 2;
    const uint32_t chain_x = get_arg_val<uint32_t>(ai++);  // next piece core (same grid row) of my piece, if any
    const uint32_t chain_y = get_arg_val<uint32_t>(ai++);
    const uint32_t n_units = get_arg_val<uint32_t>(ai++);
    const uint32_t unit_arg0 = ai;
    constexpr uint32_t UNIT_CHAIN_IN = 1u << 24;
    constexpr uint32_t UNIT_CHAIN_OUT = 1u << 25;
    constexpr uint32_t UNIT_FINAL = 1u << 26;
    constexpr uint32_t chain_bytes = item_tiles * f32_tile_bytes;
    auto unit_at = [&](uint32_t u) { return get_arg_val<uint32_t>(unit_arg0 + u); };
    auto is_whole = [](uint32_t unit) { return ((unit >> 16) & 0xFF) == 0xFF; };
    // The seed tiles of compute's arrival term (see the head), filled once at the first arrival push.
    static_assert(a_tile_bytes == 64 + 1024, "the identity tile is built in bfp8_b (A's format: in0 -> srcB)");
    bool seeds_ready = false;
    auto fill_seed_tiles = [&]() {
        // bfp8_b tile: 64 shared exponents (one per 16-datum face row, faces 0..3), then 4 faces x 16 rows x 16
        // sign-magnitude bytes with the hidden bit explicit (1.0 = 0x40 at exponent 127). Faces 0 and 3 hold the
        // diagonal; faces 1 and 2 are zero.
        cb_reserve_back(cb_ident, 1);
        volatile tt_l1_ptr uint32_t* w32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ident));
        for (uint32_t k = 0; k < a_tile_bytes / 4; ++k) {
            w32[k] = 0;
        }
        volatile tt_l1_ptr uint8_t* b8 = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(get_write_ptr(cb_ident));
        for (uint32_t f = 0; f < 4; f += 3) {  // faces 0 and 3
            for (uint32_t row = 0; row < 16; ++row) {
                b8[f * 16 + row] = 127;                    // exponent of the row
                b8[64 + f * 256 + row * 16 + row] = 0x40;  // 1.0 on the diagonal
            }
        }
        cb_push_back(cb_ident, 1);
#ifdef MRS_LOFI
        cb_reserve_back(cb_zero, 1);  // the zero tile of compute's LoFi ELWADD (DEST += arrival + 0)
        volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_zero));
        for (uint32_t k = 0; k < out_tile_bytes / 4; ++k) {
            z[k] = 0;
        }
        cb_push_back(cb_zero, 1);
#endif
        seeds_ready = true;
    };

    const auto a = TensorAccessor(a_args, a_addr, a_tile_bytes);
    const auto out = TensorAccessor(out_args, out_addr, out_tile_bytes);
    Noc noc;

    // ---- 1. A feed: rounds of rh x kb tiles into the resident buffer, chunk by chunk ([chunk][row][k]) ----
    {
        MaybeDeviceZoneScope("a_feed");
        auto sender = mc.sender(noc);
        auto receiver = mc.receiver(noc);
        // Issue chunk j of round b (K b*kb + j*kc .., both rows) into the round's region at wp, tagged by its id.
        auto issue_chunk = [&](uint32_t wp, uint32_t b, uint32_t j) {
            set_read_trid(noc, (j % ahead) + 1);
#ifndef MRS_ABL_AREAD
            uint32_t dst = wp + j * a_chunk_bytes;
            for (uint32_t rr = 0; rr < rh; ++rr) {
                const uint32_t row = (r * rh + rr) * Kt + b * kb + j * kc;
                uint64_t src[n_res];
                for (uint32_t m = 0; m < n_res; ++m) {
                    src[m] = a.get_noc_addr(row + m);
                }
                for (uint32_t kk = 0; kk < kc; ++kk) {
                    const uint32_t m = kk % NUM_DRAM_BANKS;
                    noc_async_read<NOC_MAX_BURST_SIZE>(src[m], dst, a_tile_bytes);
                    src[m] += a_tile_bytes;  // page + NUM_DRAM_BANKS: the next page of the same bank
                    dst += a_tile_bytes;
                }
            }
#endif
        };
        uint32_t pre = 0;  // chunks of my next sending round already issued (look-ahead)
        for (uint32_t b = 0; b < num_kb; ++b) {
            cb_reserve_back(cb_a_resident, a_round_tiles);
            const uint32_t wp = get_write_ptr(cb_a_resident);
            if (mc.should_send(b)) {
                for (uint32_t j = pre; j < n_first; ++j) {
                    issue_chunk(wp, b, j);
                }
                pre = 0;
                for (uint32_t j = 0; j < nsub; ++j) {
                    async_read_barrier_with_trid(noc, (j % ahead) + 1);
                    cb_push_back(cb_a_resident, a_chunk_tiles);
#ifndef MRS_ABL_AMCAST
                    sender.send(wp + j * a_chunk_bytes, wp + j * a_chunk_bytes, a_chunk_bytes);
#endif
                    if (j + ahead < nsub) {
                        issue_chunk(wp, b, j + ahead);  // reuses the id just retired
                    }
                }
            } else {
                const bool la_mine = b + 1 < num_kb && mc.should_send(b + 1);
                for (uint32_t j = 0; j < nsub; ++j) {
                    if (la_mine && j == la_j) {
                        for (uint32_t jj = 0; jj < n_first; ++jj) {
                            issue_chunk(wp + a_round_bytes, b + 1, jj);  // round b+1's region: written once, free
                        }
                        pre = n_first;
                    }
#ifndef MRS_ABL_AMCAST
                    receiver.receive(b);
#endif
                    cb_push_back(cb_a_resident, a_chunk_tiles);
                }
            }
        }
        set_read_trid(noc, 0);  // restore untagged reads (the arrival polls below use plain reads)
    }

    // ---- 2. items ----
    volatile tt_l1_ptr uint32_t* poll = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_poll));
    uint32_t arrived[2] = {0, 0};  // arrivals consumed so far per direction
    uint32_t sent_seen[2] = {0, 0};  // the ports' `sent` counts as last read, [E, W]
    uint32_t port_base[2] = {0, 0};  // the ports' slot addresses (0: not read yet), [E, W]
    constexpr uint32_t port_depth = MRS_PORT_DEPTH;
    constexpr uint32_t item_bytes = item_tiles * out_tile_bytes;
    constexpr uint32_t group_bytes = MRS_R_L * item_bytes;
    const uint32_t my_rr = r % MRS_R_L;  // my place in a group (my row within my link's rows)

    // poll a 32-bit word on another core until pred(value) holds; returns the value
    auto read_remote_until = [&](uint64_t src, auto pred) {
        uint32_t v;
        do {
            noc_async_read(src, reinterpret_cast<uint32_t>(poll), 4);
            noc_async_read_barrier();
            invalidate_l1_cache();
            v = *poll;
        } while (!pred(v));
        return v;
    };

    auto push_arrival = [&](uint32_t i) {
        if (i < Q) {
            return;  // step 0 starts a chain: nothing arrives
        }
        if (!seeds_ready) {
            fill_seed_tiles();
        }
        const uint32_t d = (i % Q) & 1;
        const uint32_t need = ++arrived[d];
#ifndef MRS_ABL_XCHG
        {
            MaybeDeviceZoneScope("arrival_poll");
            if (is_leader) {
                noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrival_sem[d]), need);
            } else {
                const uint64_t leader_sem = get_noc_addr(leader_x, leader_y, arrival_sem[d]);
                while (true) {
                    noc_async_read(leader_sem, reinterpret_cast<uint32_t>(poll), 4);
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                    if (*poll >= need) {
                        break;
                    }
                }
            }
        }
#endif
        cb_reserve_back(cb_arrival, item_tiles);  // the slot already holds the landed tiles (fabric wrote it)
        cb_push_back(cb_arrival, item_tiles);
    };

    volatile tt_l1_ptr uint32_t* chain_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_chain));
    auto prepare = [&](uint32_t unit) {  // a unit's inputs: its arrival (whole items, final piece), its chain partial
        if (is_whole(unit) || (unit & UNIT_FINAL)) {
            push_arrival(unit & 0xFFFF);
        }
        if (unit & UNIT_CHAIN_IN) {
#ifndef MRS_ABL_XCHG
            MaybeDeviceZoneScope("chain_poll");
            noc_semaphore_wait_min(chain_sem, 1);  // one chain partial per core per call (program semaphore)
#endif
            cb_reserve_back(cb_chain_in, item_tiles);  // the slot already holds the partial (written remotely)
            cb_push_back(cb_chain_in, item_tiles);
        }
    };
    // Inputs run ahead of outputs: before handling unit u's output, the next unit's inputs are pushed; when that next
    // unit is a piece (short, no arrival), the unit after it is prepared too, so compute never waits behind an output.
    uint32_t prepared = 0;
    auto prepare_upto = [&](uint32_t n) {
        while (prepared < n && prepared < n_units) {
            prepare(unit_at(prepared++));
        }
    };
    for (uint32_t u = 0; u < n_units; ++u) {
        const uint32_t unit = unit_at(u);
        const bool next_is_piece = u + 1 < n_units && (unit_at(u + 1) & UNIT_CHAIN_OUT);
        prepare_upto(u + 2 + (next_is_piece ? 1 : 0));
        if (unit & UNIT_CHAIN_OUT) {
            MaybeDeviceZoneScope("chain_send");
            cb_wait_front(cb_chain_out, item_tiles);
#ifndef MRS_ABL_XCHG
            // every matmul core has the same CB layout: my cb_chain_in base is the next piece core's too
            noc_async_write(get_read_ptr(cb_chain_out), get_noc_addr(chain_x, chain_y, get_write_ptr(cb_chain_in)), chain_bytes);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(chain_x, chain_y, get_semaphore(sem_chain)), 1);
#endif
            cb_pop_front(cb_chain_out, item_tiles);
            continue;
        }
        const uint32_t i = unit & 0xFFFF;
        const uint32_t t = i / Q;
        const uint32_t q = i - t * Q;
        const uint32_t d = q & 1;
        const uint32_t c = q >> 1;
        cb_wait_front(cb_partial_out, item_tiles);
        if (t + 1 < G) {
            MaybeDeviceZoneScope("handoff");
#ifndef MRS_ABL_XCHG
            const uint32_t n = i >> 1;  // the port of direction d (= i % 2, Q even) sends i = d, d + 2, ...
            if (port_base[d] == 0) {    // published by the port at its start; 0 until then (reset at launch)
                port_base[d] = read_remote_until(
                    get_noc_addr(port_x[d], port_y[d], get_semaphore(MRS_SEM_PORT_BASE)), [](uint32_t v) { return v != 0; });
            }
            if (n >= port_depth && sent_seen[d] < n + 1 - port_depth) {  // slot credit: group n - depth has left
                const uint32_t need = n + 1 - port_depth;
                sent_seen[d] = read_remote_until(
                    get_noc_addr(port_x[d], port_y[d], get_semaphore(MRS_SEM_PORT_SENT)),
                    [need](uint32_t v) { return v >= need; });
            }
            const uint32_t dst = port_base[d] + (n % port_depth) * group_bytes + my_rr * item_bytes;
            noc_async_write(get_read_ptr(cb_partial_out), get_noc_addr(port_x[d], port_y[d], dst), item_bytes);
            noc_async_write_barrier();  // landed before the port may count it
            noc_semaphore_inc(get_noc_addr(port_x[d], port_y[d], get_semaphore(sem_port_col0 + g)), 1);
#endif
        } else {
            MaybeDeviceZoneScope("out_write");
            const uint32_t rp = get_read_ptr(cb_partial_out);
            const uint32_t col0 = d * half_w + c * cw;
#ifndef MRS_ABL_OUT
            for (uint32_t rr = 0; rr < rh; ++rr) {
                for (uint32_t cc = 0; cc < cw; ++cc) {
                    const uint32_t page = (r * rh + rr) * Bw + col0 + cc;
                    noc_async_write(rp + (rr * cw + cc) * out_tile_bytes, out.get_noc_addr(page), out_tile_bytes);
                }
            }
#endif
            noc_async_writes_flushed();
        }
        cb_pop_front(cb_partial_out, item_tiles);
    }
    noc_async_write_barrier();

    // ---- 3. re-arm the group's arrival counters (the leader's are the only ones the fabric increments) ----
    if (is_leader) {
        noc_semaphore_wait_min(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_group_done)), group_others);
        for (uint32_t d = 0; d < 2; ++d) {
#ifdef MRS_ABL_XCHG
            break;  // ablation: nothing incremented the counters
#endif
            if (arrived[d] > 0) {
                noc_semaphore_inc(get_noc_addr(arrival_sem[d]), 0u - arrived[d]);
            }
        }
    } else {
        noc_semaphore_inc(get_noc_addr(leader_x, leader_y, get_semaphore(sem_group_done)), 1);
    }
    noc_async_atomic_barrier();
}

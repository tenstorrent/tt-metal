// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — matmul core writer (BRISC, NoC1).
//
// 1. A feed (once): this core's rh rows of A over the full K land in cb_a_resident chunk by chunk (kc K tiles,
//    layout [chunk][row][k in chunk]), so compute starts on the first chunk instead of a whole K-round. The cores of
//    the grid row take turns as the sender of a K-round (rotating Mcast channel "a"): DRAM read + multicast along
//    the row, chunk by chunk. A DRAM read is one NoC request per tile (~45 cycles of issue each), so the issue, not
//    DRAM, sets a sender's rate: each chunk's reads go under the chunk's own transaction id and are waited alone
//    (noc_async_read_barrier_with_trid), and a_lead chunks are kept issued ahead across rounds: once this core is
//    done with chunk j (multicast it, or received it), the sender of chunk j + a_lead issues it, so the next round's
//    sender prefetches during the round in flight. Measured (perf round 1, glm53_o_proj): first matmul 10.2 -> 6.5 us
//    (median core); whole op -3.5 us on the fastest chip.
// 2. Per col-pair item, in order:
//    - arrival of the NEXT item (relay / own block): wait until the group's arrival counter covers it, then push the
//      landed slot of cb_arrival to compute. The fabric increments only the group leader's counter (the last row of
//      the link's rows in this grid column), on the group's last packet; the other rows poll the leader's counter.
//    - output of THIS item: steps 0 .. G-2 hand the bf16 tiles to the port core of the item's direction and link
//      (increment its column counter; the port reads them from cb_partial_out and increments `consumed`); step G-1
//      (own block) writes them to the output tensor.
// 3. Leader: once every row of its group has passed its last arrival, re-arm the arrival counters for the next call.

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

#ifdef MRS_ABL_FABRIC
constexpr bool MRS_ABLATE_FABRIC = true;  // ablation: no exchange, nothing to re-arm
#else
constexpr bool MRS_ABLATE_FABRIC = false;
#endif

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
    constexpr uint32_t sem_consumed = get_compile_time_arg_val(16);
    constexpr uint32_t sem_group_done = get_compile_time_arg_val(17);
    constexpr uint32_t sem_poll = get_compile_time_arg_val(18);
    constexpr uint32_t sem_port_col0 = get_compile_time_arg_val(19);
    constexpr uint32_t kc = get_compile_time_arg_val(20);      // K tiles per A chunk (divides kb)
    constexpr uint32_t a_lead = get_compile_time_arg_val(21);  // chunks a sender's DRAM reads run ahead
    constexpr uint32_t w_rot = get_compile_time_arg_val(22);   // West col-pair rotation (reader.cpp, host west_rotation)
    constexpr auto a_args = TensorAccessorArgs<23>();
    constexpr auto out_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto mc = McastArgs<
        get_named_compile_time_arg_val("a_ct_offset"),
        get_named_compile_time_arg_val("a_rt_offset")>();
    constexpr uint32_t item_tiles = rh * cw;
    static_assert(kb % kc == 0 && Kt % kc == 0, "A chunks must tile the K-round");
    constexpr uint32_t a_chunk_tiles = rh * kc;
    constexpr uint32_t a_chunk_bytes = a_chunk_tiles * a_tile_bytes;
    constexpr uint32_t n_a_chunks = Kt / kc;
    constexpr uint32_t chunks_per_round = kb / kc;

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

    const auto a = TensorAccessor(a_args, a_addr, a_tile_bytes);
    const auto out = TensorAccessor(out_args, out_addr, out_tile_bytes);
    Noc noc;

    // ---- 1. A feed: chunks of rh x kc tiles into the resident buffer ([chunk][row][k]) ----
    {
        MaybeDeviceZoneScope("a_feed");
        auto sender = mc.sender(noc);
        auto receiver = mc.receiver(noc);
        cb_reserve_back(cb_a_resident, n_a_chunks * a_chunk_tiles);  // resident for the call: the whole buffer
        const uint32_t a_base = get_write_ptr(cb_a_resident);
        auto trid = [](uint32_t j) { return 1 + j % 15; };  // a reused id only widens a barrier (still correct)
        uint32_t next_issue = 0;                            // chunks below it were issued (or another core sends them)
        auto issue_upto = [&](uint32_t last) {
            for (; next_issue <= last && next_issue < n_a_chunks; ++next_issue) {
                const uint32_t j = next_issue;
                if (!mc.should_send(j / chunks_per_round)) {
                    continue;
                }
                MaybeDeviceZoneScope("a_issue");
#ifndef MRS_ABL_ADRAM
                set_read_trid(noc, trid(j));
                for (uint32_t rr = 0; rr < rh; ++rr) {
                    const uint32_t row = (r * rh + rr) * Kt + j * kc;
                    const uint32_t dst = a_base + (j * a_chunk_tiles + rr * kc) * a_tile_bytes;
                    for (uint32_t kk = 0; kk < kc; ++kk) {
                        noc_async_read(a.get_noc_addr(row + kk), dst + kk * a_tile_bytes, a_tile_bytes);
                    }
                }
#endif
            }
        };
        issue_upto(a_lead - 1);
        for (uint32_t j = 0; j < n_a_chunks; ++j) {
            const uint32_t m = j / chunks_per_round;  // the K-round: its sender sends all of its chunks
            const uint32_t wp = a_base + j * a_chunk_bytes;
            if (mc.should_send(m)) {
                {
                    MaybeDeviceZoneScope("a_dram");
#ifndef MRS_ABL_ADRAM
                    async_read_barrier_with_trid(noc, trid(j));
#endif
                }
                MaybeDeviceZoneScope("a_mcast");
#ifdef MRS_ABL_AMC
                sender.send(wp, wp, a_tile_bytes);  // ablation: keep the handshake, move one tile
#else
                sender.send(wp, wp, a_chunk_bytes);
#endif
            } else {
                MaybeDeviceZoneScope("a_recv");
                receiver.receive(m);
            }
            issue_upto(j + a_lead);  // after the multicast: the chunk in flight leaves first
            cb_push_back(cb_a_resident, a_chunk_tiles);
        }
        set_read_trid(noc, 0);  // the read command buffer's id outlives this phase: back to the default
    }

    // ---- 2. items ----
    volatile tt_l1_ptr uint32_t* consumed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_consumed));
    volatile tt_l1_ptr uint32_t* poll = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_poll));
    uint32_t arrived[2] = {0, 0};  // arrivals consumed so far per direction
    uint32_t n_relay = 0;

    auto push_arrival = [&](uint32_t i) {
        if (i < Q) {
            return;  // step 0 starts a chain: nothing arrives
        }
        const uint32_t d = (i % Q) & 1;
        const uint32_t need = ++arrived[d];
        {
            MaybeDeviceZoneScope("arrival_poll");
#ifndef MRS_ABL_FABRIC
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
#endif
        }
        cb_reserve_back(cb_arrival, item_tiles);  // the slot already holds the landed tiles (fabric wrote it)
        cb_push_back(cb_arrival, item_tiles);
    };

    if (g < n_items_total) {
        push_arrival(g);
    }
    for (uint32_t i = g; i < n_items_total; i += C) {
        if (i + C < n_items_total) {
            push_arrival(i + C);
        }
        const uint32_t t = i / Q;
        const uint32_t q = i - t * Q;
        const uint32_t d = q & 1;
        const uint32_t c = q >> 1;
        {
            MaybeDeviceZoneScope("partial_wait");
            cb_wait_front(cb_partial_out, item_tiles);
        }
        if (t + 1 < G) {
            MaybeDeviceZoneScope("handoff");
            // tiles ready in my staging slot: tell the port of this direction (my link) which column is ready
            noc_semaphore_inc(get_noc_addr(port_x[d], port_y[d], get_semaphore(sem_port_col0 + g)), 1);
            ++n_relay;
            noc_semaphore_wait_min(consumed, n_relay);  // the port has read the slot
        } else {
            MaybeDeviceZoneScope("out_write");
#ifndef MRS_ABL_OUT
            const uint32_t rp = get_read_ptr(cb_partial_out);
            const uint32_t col0 = d * half_w + (d == 0 ? c : (c + w_rot) % (half_w / cw)) * cw;
            for (uint32_t rr = 0; rr < rh; ++rr) {
                for (uint32_t cc = 0; cc < cw; ++cc) {
                    const uint32_t page = (r * rh + rr) * Bw + col0 + cc;
                    noc_async_write(rp + (rr * cw + cc) * out_tile_bytes, out.get_noc_addr(page), out_tile_bytes);
                }
            }
            noc_async_writes_flushed();
#endif
        }
        cb_pop_front(cb_partial_out, item_tiles);
    }
    noc_async_write_barrier();

    // ---- 3. re-arm the group's arrival counters (the leader's are the only ones the fabric increments) ----
    MaybeDeviceZoneScope("rearm");
    if (is_leader) {
        noc_semaphore_wait_min(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_group_done)), group_others);
        for (uint32_t d = 0; d < 2; ++d) {
            if (arrived[d] > 0 && !MRS_ABLATE_FABRIC) {
                noc_semaphore_inc(get_noc_addr(arrival_sem[d]), 0u - arrived[d]);
            }
        }
    } else {
        noc_semaphore_inc(get_noc_addr(leader_x, leader_y, get_semaphore(sem_group_done)), 1);
    }
    noc_async_atomic_barrier();
}

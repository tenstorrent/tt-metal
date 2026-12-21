// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — NCRISC (NoC0). Two roles, chosen by define:
//
// MRS_MATMUL (matmul core of half h, grid row i): the activation feed. For every step t (transport order) the core
//   needs A tile row rows[t] (the block that step works on), streamed in K-blocks of kb tiles into cb_act. The grid
//   row's cores take turns (kernel_lib mcast, rotating senders): round r = t * nkb + j is sent by the core whose
//   group index is r mod group: it reads its K-block from DRAM into its own cb_act slot and multicasts it to the
//   same slot of every other core of the row. Every core reserves the slot before acking, so the slots line up.
//   A sender starts the DRAM reads of its round `ahead` rounds early (cb_act holds ahead + 1 K-blocks), so a round
//   costs its multicast, not read latency + multicast.
//
// MRS_PORT (port core of direction d, link l): the receive side of the transport. The upstream chip's port (d, l)
//   lands step t's piece of each of my cores straight into that core's cb_arrival slot t, with a fused increment of
//   my arrival counter (a global semaphore) on every inc_every-th packet of a step and on its last. Per landed
//   piece I bump the destination core's arrival semaphore (program-local), so it may push the slot to compute.
//   Packets of one stream land in order and are cut on the host (a packet may span several cores' pieces), so the
//   host gives, per core, how many of the step's increments cover its last tile: core j of step t has landed once
//   the counter reaches t * incs_per_step + need_j. At the end the counter is re-armed (decremented by what arrived).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "mrs_zones.hpp"

#ifdef MRS_MATMUL
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"

using namespace dataflow_kernel_lib;

void kernel_main() {
    constexpr uint32_t cb_act = get_compile_time_arg_val(0);
    constexpr uint32_t kb = get_compile_time_arg_val(1);     // A K-block (tiles) = compute K-block
    constexpr uint32_t nkb = get_compile_time_arg_val(2);    // K-blocks per step
    constexpr uint32_t Kt = get_compile_time_arg_val(3);     // A row length in tiles
    constexpr uint32_t steps = get_compile_time_arg_val(4);  // G
    constexpr uint32_t a_page = get_compile_time_arg_val(5);
    constexpr uint32_t ahead = get_compile_time_arg_val(6);  // rounds a sender reads ahead (cb_act holds ahead + 1)
    constexpr auto a_args = TensorAccessorArgs<7>();
    constexpr auto mc = McastArgs<
        get_named_compile_time_arg_val("a_ct_offset"),
        get_named_compile_time_arg_val("a_rt_offset")>();
    constexpr uint32_t block_bytes = kb * a_page;
    constexpr uint32_t rounds = steps * nkb;

    const uint32_t a_addr = get_arg_val<uint32_t>(0);  // rows[t] follow at 1 .. steps
    const auto act = TensorAccessor(a_args, a_addr, a_page);

    Noc noc;
    CircularBuffer act_buf(cb_act);
    auto sender = mc.sender(noc);
    auto receiver = mc.receiver(noc);
    const uint32_t fifo_limit = get_local_cb_interface(cb_act).fifo_limit;
    const uint32_t fifo_size = get_local_cb_interface(cb_act).fifo_size;

    // Issue the DRAM reads of one of my rounds into its slot `delta` rounds past the write pointer (no barrier).
    auto read_round = [&](uint32_t round, uint32_t delta) {
        uint32_t dst = act_buf.get_write_ptr() + delta * block_bytes;
        if (dst >= fifo_limit) {
            dst -= fifo_size;
        }
        const uint32_t page0 = get_arg_val<uint32_t>(1 + round / nkb) * Kt + (round % nkb) * kb;
        for (uint32_t q = 0; q < kb; ++q) {
            noc_async_read(act.get_noc_addr(page0 + q), dst + q * a_page, a_page);
        }
    };

    MaybeDeviceZoneScope("mrs_feed_a");
    uint32_t considered = 0;  // rounds below this were checked for a read-ahead
    for (uint32_t round = 0; round < rounds; ++round) {
        // My rounds up to `ahead` ahead start reading now, so their DRAM latency hides behind the rounds before them.
        // Never block here: a core that waited for its own compute before acking this round would hold up the row.
        const uint32_t horizon = round + ahead < rounds ? round + ahead : rounds - 1;
        while (considered <= horizon) {
            if (mc.should_send(considered)) {
                if (considered > round && !cb_pages_reservable_at_back(cb_act, (considered - round + 1) * kb)) {
                    break;  // its slot is not free yet: try again next round (or read it at its own turn)
                }
                act_buf.reserve_back((considered - round + 1) * kb);
                read_round(considered, considered - round);
            }
            ++considered;
        }
        act_buf.reserve_back(kb);
        const uint32_t dst = act_buf.get_write_ptr();
        if (mc.should_send(round)) {
            noc_async_read_barrier();
            sender.send(dst, dst, block_bytes);
        } else {
            receiver.receive(round);
        }
        act_buf.push_back(kb);
    }
}
#endif

#ifdef MRS_PORT
void kernel_main() {
    constexpr uint32_t steps = get_compile_time_arg_val(0);
    constexpr uint32_t sem_arrival_id = get_compile_time_arg_val(1);  // the matmul cores' arrival semaphore

    size_t a = 0;
    const uint32_t arrive_addr = get_arg_val<uint32_t>(a++);    // global semaphore: incremented by the upstream port
    const uint32_t n = get_arg_val<uint32_t>(a++);              // my cores; (x, y, need) triples follow
    const uint32_t incs_per_step = get_arg_val<uint32_t>(a++);  // increments the upstream port sends per step
    const uint32_t xy_idx = a;
    volatile tt_l1_ptr uint32_t* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrive_addr);
    const uint32_t notify_addr = get_semaphore(sem_arrival_id);

    MaybeDeviceZoneScope("mrs_port_notify");
    for (uint32_t t = 0; t + 1 < steps; ++t) {  // arrivals for steps 1 .. steps-1
        uint32_t seen = 0;
        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t need = t * incs_per_step + get_arg_val<uint32_t>(xy_idx + 3 * j + 2);
            if (need > seen) {
                noc_semaphore_wait_min(arrived, need);
                seen = need;
            }
            const uint32_t x = get_arg_val<uint32_t>(xy_idx + 3 * j);
            const uint32_t y = get_arg_val<uint32_t>(xy_idx + 3 * j + 1);
            noc_semaphore_inc(get_noc_addr(x, y, notify_addr), 1);
        }
    }
    // Re-arm: everything the upstream sends this call has arrived; leave the counter at 0 for the next call.
    const uint32_t total = (steps - 1) * incs_per_step;
    noc_semaphore_wait_min(arrived, total);
    noc_semaphore_inc(get_noc_addr(arrive_addr), 0u - total);
    noc_async_atomic_barrier();
}
#endif

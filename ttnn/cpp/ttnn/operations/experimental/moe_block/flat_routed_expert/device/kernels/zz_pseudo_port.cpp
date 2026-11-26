// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// MEASUREMENT ONLY (host FLAT_PSEUDO_PORTS=P): a pseudo combine port. The flat expert's y writers hand every token row
// to one of P port cores (row % P) through the combine's L1 hand-off (y_row_major.hpp combine_handoff): the port grants
// injection-ring slots to every writer, counts the rows each writer landed, and takes row n once every writer has
// landed its columns of it. Taking a row "sends" it: one NoC write of the slot (row + trailer) into this core's own L1
// (the hop to the link's Ethernet core in the real combine; no fabric here), then the slot is granted again.
//
// Start: the port zeroes its landed counters (port 0 also the collector's counts), then waits for the gate: every
// writer zeroes its grant words and adds 1 to semaphore 0 on port 0; port 0 then releases the others (semaphore 1 to
// 1). End: port 0 sees every writer report every local expert (combine_done.hpp, its counts) and sets the others'
// semaphore 1 to 2; a port ends once every row its writers landed is sent.
//
// Runtime args: 0 ring, 1 landed counters, 2 collector counts (port 0), 3 send scratch (L1 addresses), 4 port index,
// 5 ports, 6 writers, 7 slots, 8 slot stride, 9 bytes a slot sends, 10 the writers' words address, 11 local experts,
// 12 grant batch, 13.. ports' noc xy (x | y << 16), then the writers' noc xy
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/waypoint.h"
#include "api/debug/dprint.h"

void kernel_main() {
    const uint32_t ring = get_arg_val<uint32_t>(0);
    const uint32_t landed_addr = get_arg_val<uint32_t>(1);
    const uint32_t counts_addr = get_arg_val<uint32_t>(2);
    const uint32_t scratch = get_arg_val<uint32_t>(3);
    const uint32_t port = get_arg_val<uint32_t>(4);
    const uint32_t ports = get_arg_val<uint32_t>(5);
    const uint32_t writers = get_arg_val<uint32_t>(6);
    const uint32_t slots = get_arg_val<uint32_t>(7);
    const uint32_t stride = get_arg_val<uint32_t>(8);
    const uint32_t send_bytes = get_arg_val<uint32_t>(9);
    const uint32_t words = get_arg_val<uint32_t>(10);
    const uint32_t experts = get_arg_val<uint32_t>(11);
    const uint32_t batch_arg = get_arg_val<uint32_t>(12);
    const bool pull = (batch_arg >> 31) != 0;  // (pull grants: the writers read the count published after landed)
    const uint32_t batch = batch_arg & 0x7FFFFFFF;
    constexpr uint32_t kPortXy = 13;
    const uint32_t writer_xy = kPortXy + ports;
    auto xy_addr = [](uint32_t xy, uint32_t addr) { return get_noc_addr(xy & 0xFFFF, xy >> 16, addr); };

    DPRINT(
        "P{} ring {} landed {} counts {} words {} W {} E {}\n",
        port,
        ring,
        landed_addr,
        counts_addr,
        words,
        writers,
        experts);
    volatile tt_l1_ptr uint32_t* landed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(landed_addr);
    volatile tt_l1_ptr uint32_t* counts = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(counts_addr);
    for (uint32_t w = 0; w < writers; ++w) {
        landed[w] = 0;
    }
    if (port == 0) {
        for (uint32_t e = 0; e < experts; ++e) {
            counts[e] = 0;
        }
    }
    volatile tt_l1_ptr uint32_t* gate = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* release = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    const uint32_t rel_addr = get_semaphore(1);
    WAYPOINT("PGAT");
    if (port == 0) {
        while (*gate < writers) {
            invalidate_l1_cache();
        }
        for (uint32_t q = 1; q < ports; ++q) {
            noc_semaphore_inc(xy_addr(get_arg_val<uint32_t>(kPortXy + q), rel_addr), 1);
        }
        noc_async_atomic_barrier();
    } else {
        while (*release < 1) {
            invalidate_l1_cache();
        }
    }
    auto grant = [&](uint32_t n) {
        for (uint32_t w = 0; w < writers; ++w) {
            noc_semaphore_inc(xy_addr(get_arg_val<uint32_t>(writer_xy + w), words + 4 * port), n);
        }
    };
    volatile tt_l1_ptr uint32_t* published = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(landed_addr + 128);
    *published = slots;  // (before the first grants: a writer reads it only after using those)
    WAYPOINT("PGRA");
    DPRINT("P{} gate passed\n", port);
    grant(slots);
    WAYPOINT("PRUN");

    const uint64_t sink = get_noc_addr(scratch);
    uint32_t taken = 0, pending = 0, settle = 0, spins = 0;
    bool done = false;
    while (true) {
        invalidate_l1_cache();
        uint32_t m = 0xFFFFFFFF;
        for (uint32_t w = 0; w < writers; ++w) {
            const uint32_t v = landed[w];
            m = v < m ? v : m;
        }
        if (++spins % 2000000 == 0) {
            DPRINT(
                "P{} taken {} m {} l0 {} l31 {} c0 {} pub {} at {}\n",
                port,
                taken,
                m,
                landed[0],
                landed[writers - 1],
                counts[0],
                *published,
                (uint32_t)published);
        }
        while (taken < m) {
            if (send_bytes != 0) {
                noc_async_write(ring + (taken % slots) * stride, sink, send_bytes);
            }
            ++taken;
            ++pending;
        }
        if (pending >= batch || (pending != 0 && taken == m)) {
            noc_async_write_barrier();  // (the slots' bytes have left before they are granted again)
            if (pull) {
                *published = slots + taken;
            } else {
                grant(pending);
            }
            pending = 0;
        }
        if (!done) {
            if (port == 0) {
                bool all = true;
                for (uint32_t e = 0; e < experts && all; ++e) {
                    all = counts[e] >= writers;
                }
                if (all) {
                    DPRINT("P0 done, taken {}\n", taken);
                    done = true;
                    for (uint32_t q = 1; q < ports; ++q) {
                        noc_semaphore_inc(xy_addr(get_arg_val<uint32_t>(kPortXy + q), rel_addr), 1);
                    }
                }
            } else {
                done = *release >= 2;
            }
        } else if (taken == m && pending == 0) {
            WAYPOINT("PEND");
            // (a landed count still in flight when the reports arrived: ~2 us more looks before ending)
            if (settle == 0) {
                settle = get_timestamp_32b() | 1;
            } else if (get_timestamp_32b() - settle > 2700) {
                break;
            }
        } else {
            settle = 0;
        }
    }
    DPRINT("P{} exit, taken {}\n", port, taken);
    noc_async_full_barrier();
}

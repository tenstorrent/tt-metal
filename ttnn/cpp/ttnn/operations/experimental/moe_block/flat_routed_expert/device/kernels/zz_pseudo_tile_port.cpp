// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// MEASUREMENT ONLY (host FLAT_PSEUDO_PORTS=P with FLAT_PSEUDO_TILES=1): a pseudo combine port taking whole row tiles.
// The down cores' BRISC writers (down_core_writer.cpp, zz::pseudo_tiles) write their bfp8 tiles of row tile r into a
// row-tile slot of port r % P (each writer its columns' tiles at its column offset: the slot is the row tile's tiles in
// column order). The port grants slots to every writer (cumulative, into their words), takes row tile n once every
// writer's landed counter covers it, spends `work` cycles on it (the untilize and the rows' send it would do; 0: none)
// and grants the slot again.
//
// Start: landed zeroed, then the gate (every writer adds 1 to semaphore 0 on port 0 after zeroing its grant words;
// port 0 releases the others: semaphore 1 to 1). End: every writer adds 1 to port 0's semaphore 2 after its last
// landed count; port 0 then sets the others' semaphore 1 to 2; a port ends once it has taken every landed row tile.
//
// Runtime args: 0 landed counters (L1), 1 port index, 2 ports, 3 writers, 4 slots, 5 the writers' words address, 6 work
// cycles a row tile, 7.. ports' noc xy (x | y << 16), then the writers' noc xy, then: the ring (L1), the slot stride,
// rows forwarded a row tile, row bytes, the forward scratch (L1, alike on every port). Forwarding (timing only): after
// a row tile's work, its rows that other ports send - (P - 1) / P of them, the real combine's rows of a row tile being
// spread over every port - go one NoC write each into the next ports' scratch, round robin, before the slot is granted.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t landed_addr = get_arg_val<uint32_t>(0);
    const uint32_t port = get_arg_val<uint32_t>(1);
    const uint32_t ports = get_arg_val<uint32_t>(2);
    const uint32_t writers = get_arg_val<uint32_t>(3);
    const uint32_t slots = get_arg_val<uint32_t>(4);
    const uint32_t words = get_arg_val<uint32_t>(5);
    const uint32_t work = get_arg_val<uint32_t>(6);
    constexpr uint32_t kPortXy = 7;
    const uint32_t writer_xy = kPortXy + ports;
    const uint32_t tail = writer_xy + writers;
    const uint32_t ring = get_arg_val<uint32_t>(tail), stride = get_arg_val<uint32_t>(tail + 1);
    const uint32_t fwd_rows = get_arg_val<uint32_t>(tail + 2), row_bytes = get_arg_val<uint32_t>(tail + 3);
    const uint32_t fwd_scratch = get_arg_val<uint32_t>(tail + 4);
    auto xy_addr = [](uint32_t xy, uint32_t addr) { return get_noc_addr(xy & 0xFFFF, xy >> 16, addr); };

    volatile tt_l1_ptr uint32_t* landed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(landed_addr);
    for (uint32_t w = 0; w < writers; ++w) {
        landed[w] = 0;
    }
    volatile tt_l1_ptr uint32_t* gate = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* release = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    volatile tt_l1_ptr uint32_t* writers_done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    const uint32_t rel_addr = get_semaphore(1);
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
    grant(slots);

    uint32_t taken = 0, settle = 0;
    bool done = false;
    while (true) {
        invalidate_l1_cache();
        uint32_t m = 0xFFFFFFFF;
        for (uint32_t w = 0; w < writers; ++w) {
            const uint32_t v = landed[w];
            m = v < m ? v : m;
        }
        if (taken < m) {
            if (work != 0) {  // (the row tile's untilize and send, as cycles)
                const uint32_t t0 = get_timestamp_32b();
                while (get_timestamp_32b() - t0 < work) {
                }
            }
            for (uint32_t r = 0; r < fwd_rows; ++r) {
                const uint32_t q = (port + 1 + r % (ports - 1)) % ports;
                noc_async_write(
                    ring + (taken % slots) * stride + (r % 16) * row_bytes,
                    xy_addr(get_arg_val<uint32_t>(kPortXy + q), fwd_scratch),
                    row_bytes);
            }
            if (fwd_rows != 0) {
                noc_async_write_barrier();
            }
            ++taken;
            grant(1);
            settle = 0;
            continue;
        }
        if (!done) {
            if (port == 0) {
                if (*writers_done >= writers) {
                    done = true;
                    for (uint32_t q = 1; q < ports; ++q) {
                        noc_semaphore_inc(xy_addr(get_arg_val<uint32_t>(kPortXy + q), rel_addr), 1);
                    }
                }
            } else {
                done = *release >= 2;
            }
        } else if (settle == 0) {
            settle = get_timestamp_32b() | 1;
        } else if (get_timestamp_32b() - settle > 2700) {
            break;
        }
    }
    noc_async_full_barrier();
}

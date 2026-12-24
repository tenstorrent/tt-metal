// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// CANDIDATE in-group a all-gather (BRISC / NoC1): ONE parallel phase per chunk instead of S rotating rounds.
//
//   per chunk n (all S members concurrently):
//     1. cb_a_gathered.reserve_back(S*T)          -> my slot n%2 is free (compute released chunk n-2)
//     2. "free" credit: +1 on sem_free of every member (multicast atomic inc to the group rectangle,
//        which excludes the source, + one NoC atomic inc to myself)
//     3. wait sem_free >= S*(n+1)                 -> every member's slot n%2 is free
//     4. write my slice to offset s*slice of every member's slot (one loopback multicast, or S unicasts)
//     5. write barrier (payload landed), then "data" credit: +1 on sem_data of every member (same pattern)
//     6. wait sem_data >= S*(n+1)                 -> all S slices landed in my slot; push_back
//   Counters are monotonic (never reset), so no race between chunks; the 2-slot ring is guarded by step 3.
//
// Raw NoC, bypassing ttnn.Mcast (kernel_lib/mcast): a Mcast channel carries one sender at a time — a rotating
// channel serializes its senders with a per-round handshake (that serialization is exactly the cost removed
// here); an all-to-all with S concurrent senders sharing one counter and one consumer-free barrier is not
// expressible by the helper.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t S = get_named_compile_time_arg_val("group_size");
constexpr uint32_t A_LOCAL_TILES = get_named_compile_time_arg_val("slice_tiles");
constexpr uint32_t N_CHUNKS = get_named_compile_time_arg_val("n_chunks");
// mode 0 par_ucast: unicast writes + unicast incs; 1 par_mcast: loopback mcast + mcast atomic inc;
//      2 par_mcast_ui: loopback mcast data + unicast incs; 3 seq_token: one sender at a time (member s sends once
//      the data counter shows members 0..s-1 landed), mcast data + mcast inc, no per-round ack handshake.
constexpr uint32_t MODE = get_named_compile_time_arg_val("mode");
//      4 par_ucast_2noc: mode 0 but each unicast (data + inc) goes on the NoC whose route to that member does
//      not wrap around the torus (NoC0 east/south, NoC1 west/north); needs DM_DYNAMIC_NOC on the node.
constexpr bool MCAST_DATA = MODE == 1 || MODE == 2 || MODE == 3;
constexpr bool TWO_NOC = MODE == 4;
constexpr bool MCAST_INC = MODE == 1 || MODE == 3;
constexpr uint32_t cb_a_local_id = get_named_compile_time_arg_val("cb_a_local");
constexpr uint32_t cb_a_gathered_id = get_named_compile_time_arg_val("cb_a_gathered");
constexpr uint32_t sem_free_id = get_named_compile_time_arg_val("sem_free");
constexpr uint32_t sem_data_id = get_named_compile_time_arg_val("sem_data");

FORCE_INLINE uint8_t noc_for(uint32_t r) {
    if constexpr (!TWO_NOC) {
        return noc_index;
    } else {
        const uint32_t dx = get_arg_val<uint32_t>(6 + 2 * r), dy = get_arg_val<uint32_t>(7 + 2 * r);
        const uint32_t mx = my_x[noc_index], my = my_y[noc_index];
        return (dx > mx || (dx == mx && dy > my)) ? 0 : 1;
    }
}

// runtime args: [g, s, mx_start, my_start, mx_end, my_end (NoC-ordered virtual rect), x0, y0, ..., x7, y7]
FORCE_INLINE void signal_all(uint32_t sem_l1, uint32_t sx, uint32_t sy, uint32_t ex, uint32_t ey, uint32_t s) {
    if constexpr (MCAST_INC) {
        noc_semaphore_inc_multicast(get_noc_multicast_addr(sx, sy, ex, ey, sem_l1), 1, S - 1);
    } else {
        for (uint32_t r = 0; r < S; ++r) {
            if (r != s) {
                const uint8_t nc = noc_for(r);
                noc_semaphore_inc(
                    get_noc_addr(get_arg_val<uint32_t>(6 + 2 * r), get_arg_val<uint32_t>(7 + 2 * r), sem_l1, nc),
                    1,
                    nc);
            }
        }
    }
    noc_semaphore_inc(get_noc_addr(my_x[noc_index], my_y[noc_index], sem_l1), 1);
}

void kernel_main() {
    const uint32_t s = get_arg_val<uint32_t>(1);
    const uint32_t sx = get_arg_val<uint32_t>(2);
    const uint32_t sy = get_arg_val<uint32_t>(3);
    const uint32_t ex = get_arg_val<uint32_t>(4);
    const uint32_t ey = get_arg_val<uint32_t>(5);
    const uint32_t sem_free = get_semaphore(sem_free_id);
    const uint32_t sem_data = get_semaphore(sem_data_id);
    volatile tt_l1_ptr uint32_t* free_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_free);
    volatile tt_l1_ptr uint32_t* data_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_data);

    CircularBuffer cb_a_local(cb_a_local_id);
    CircularBuffer cb_a_gathered(cb_a_gathered_id);
    const uint32_t a_slice_bytes = A_LOCAL_TILES * get_tile_size(cb_a_local_id);

    for (uint32_t n = 0; n < N_CHUNKS; ++n) {
        cb_a_gathered.reserve_back(S * A_LOCAL_TILES);
        signal_all(sem_free, sx, sy, ex, ey, s);
        const uint32_t dst = cb_a_gathered.get_write_ptr() + s * a_slice_bytes;
        cb_a_local.wait_front(A_LOCAL_TILES);
        const uint32_t src = cb_a_local.get_read_ptr();
        noc_semaphore_wait_min(free_ptr, S * (n + 1));
        if constexpr (MODE == 3) {
            noc_semaphore_wait_min(data_ptr, S * n + s);  // token: members 0..s-1 of this chunk have landed
        }
        if constexpr (MCAST_DATA) {
            noc_async_write_multicast_loopback_src(src, get_noc_multicast_addr(sx, sy, ex, ey, dst), a_slice_bytes, S);
        } else {
            for (uint32_t i = 0; i < S; ++i) {
                const uint32_t r = (s + i) % S;  // stagger destinations across members
                const uint8_t nc = noc_for(r);
                noc_async_write(
                    src,
                    get_noc_addr(get_arg_val<uint32_t>(6 + 2 * r), get_arg_val<uint32_t>(7 + 2 * r), dst, nc),
                    a_slice_bytes,
                    nc);
            }
        }
        noc_async_write_barrier();
        if constexpr (TWO_NOC) {
            noc_async_write_barrier(0);
        }
        cb_a_local.pop_front(A_LOCAL_TILES);
        signal_all(sem_data, sx, sy, ex, ey, s);
        noc_semaphore_wait_min(data_ptr, S * (n + 1));
        cb_a_gathered.push_back(S * A_LOCAL_TILES);
    }
    noc_async_atomic_barrier();
    if constexpr (TWO_NOC) {
        noc_async_atomic_barrier(0);
    }
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// K-M row-group weight multicast (define RG_BLOCKS = 4: 32 live rows = 4 row blocks of 8, one compute core per block).
// ONE reader core of a group (the sender) streams its bank's weight chunks from DRAM exactly as the K2a reader does;
// the other RG_BLOCKS - 1 cores of the group (receivers, a contiguous row segment of the grid) never read DRAM: the
// sender multicasts every finished chunk into the SAME CB slot address of the receivers. The DRAM traffic is therefore
// the K2a rows-8 traffic and every core runs the unchanged NBLK = 1 compute kernel (8 rows) on its own block.
//
// Credit / valid protocol (counting, monotonic: no semaphore is ever reset, so there is no reset race):
//   receiver, per chunk q:  cb_reserve_back(cb_w, kt)  ->  noc_semaphore_inc(sender.ready, 1)   (slot q % N is free)
//                           wait valid >= q + 1  ->  cb_push_back(cb_w, kt)
//   sender,   per chunk q:  chunk is in its L1 slot  ->  wait ready >= n_recv * (q + 1)  ->  linked mcast of the chunk
//   to
//                           the receivers' same address  ->  mcast of the 4 B word (q + 1) to their valid semaphore
//                           (written last, same source and VC: it cannot overtake the linked data)  ->  flush  -> push.
// A receiver pushes chunk q only after the valid word q + 1 landed; the sender mcasts chunk q only after every receiver
// reserved slot q % N: slot reuse needs the receiver's compute to have popped it (cb_reserve_back), so a chunk can
// never overwrite a slot still being read. The receivers' CB write pointer walks the ring in the same order as the
// sender's l1_write, so the slot address is the same on every core (identical CB descriptor over the whole core range).
//
// runtime args appended after the reader's own (index base `a`): [role (0 sender, 1 receiver), n_recv, rect x_lo, y_lo,
// x_hi, y_hi (NoC0 order, receivers only), sender noc x, sender noc y]; semaphores: id kSemReady (credits, on the
// sender), id kSemValid (valid word, on the receivers).

#pragma once

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

namespace rg_mc {

constexpr uint32_t kSemReady = 0;
constexpr uint32_t kSemValid = 1;

struct Group {
    bool sender;
    uint32_t n_recv;
    uint64_t rect;  // multicast destination base (rectangle, address 0): add the L1 offset with `at`
    uint32_t sx, sy;
    volatile tt_l1_ptr uint32_t* ready;
    volatile tt_l1_ptr uint32_t* valid;
    uint32_t q;  // chunks sent / received so far
};

inline Group make(uint32_t a) {
    Group g;
    g.sender = get_arg_val<uint32_t>(a) == 0;
    g.n_recv = get_arg_val<uint32_t>(a + 1);
    g.rect = 0;
    g.sx = get_arg_val<uint32_t>(a + 6);
    g.sy = get_arg_val<uint32_t>(a + 7);
    g.ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(kSemReady));
    g.valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(kSemValid));
    g.q = 0;
    return g;
}

// receivers' rectangle + an L1 address (the NoC0 reader: start = low corner, end = high corner)
inline uint64_t rect_addr(uint32_t a, uint32_t l1) {
    return get_noc_multicast_addr(
        get_arg_val<uint32_t>(a + 2),
        get_arg_val<uint32_t>(a + 3),
        get_arg_val<uint32_t>(a + 4),
        get_arg_val<uint32_t>(a + 5),
        l1);
}

// sender: chunk of `bytes` at L1 address `l1` is complete in this core's slot; deliver it
inline void send(Group& g, uint32_t a, uint32_t l1, uint32_t bytes) {
    noc_semaphore_wait_min(g.ready, g.n_recv * (g.q + 1));
    noc_async_write_multicast(l1, rect_addr(a, l1), bytes, g.n_recv, /*linked=*/true);
    g.q += 1;
    // the 4 B word is the monotonic chunk counter: staged in the sender's own valid cell (never read by the sender)
    *g.valid = g.q;
    noc_semaphore_set_multicast(
        reinterpret_cast<uint32_t>(g.valid),
        rect_addr(a, reinterpret_cast<uint32_t>(g.valid)),
        g.n_recv,
        /*linked=*/false);
    noc_async_writes_flushed();  // the slot may be overwritten by the next DRAM read once the data left L1
}

// receiver: slot q is free (cb_reserve_back done by the caller): grant the credit, then wait for the chunk
inline void grant(Group& g) { noc_semaphore_inc(get_noc_addr(g.sx, g.sy, reinterpret_cast<uint32_t>(g.ready)), 1); }
inline void wait_chunk(Group& g) {
    g.q += 1;
    noc_semaphore_wait_min(g.valid, g.q);
}

}  // namespace rg_mc

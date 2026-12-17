// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// K-M row-group weight multicast (define RG_BLOCKS = 4: 32 live rows = 4 row blocks of 8, one compute core per block).
// ONE reader core of a group (the sender) streams its bank's weight chunks from DRAM exactly as the K2a reader does;
// the other RG_BLOCKS - 1 cores of the group (receivers, a contiguous row segment of the grid) never read DRAM: the
// sender multicasts every finished chunk into the SAME CB slot address of the receivers. The DRAM traffic is therefore
// the K2a rows-8 traffic and every core runs the unchanged NBLK = 1 compute kernel (8 rows) on its own block.
//
// Credit / valid protocol (counting, monotonic: no semaphore is ever reset, so there is no reset race).  The credit
// window is W = ring - 1 chunks (ring = depth of the weight CB in chunks: xg 3 -> W 2, xd 4 -> W 3): the receiver
// grants AHEAD, it does not serialise reserve -> grant -> wait valid per chunk (audit D-790 finding 1: that costs one
// credit + data round trip per chunk).
//   receiver, iteration q:  cb_reserve_back(cb_w, kt * min(W, total - q))   (slots q .. q + W - 1 are free: at most
//   chunk q - 1 is still
//                           held by compute)  ->  grant every chunk up to q + W - 1 not yet granted
//                           (noc_semaphore_inc(sender.ready[me]))
//                           ->  wait valid >= q + 1  ->  cb_push_back(cb_w, kt)
//   sender,   per chunk q:  chunk is in its L1 slot  ->  wait ready[i] >= q + 1 for EVERY receiver i  ->  linked mcast
//   of the chunk to the
//                           receivers' same address  ->  mcast of the 4 B word (q + 1) to their valid semaphore
//                           (written last, same source and VC: it cannot overtake the linked data)  ->
//                           noc_async_writes_flushed (the data left L1: the slot may be overwritten by the next DRAM
//                           read; NOT an ack)  -> push.  The reader ends with a write barrier.
// The credit counters are one per receiver (NOT one shared sum): with a look-ahead window a fast receiver can hold
// credits for chunks q + 1, q + 2 while a slow one has not freed slot q, so `sum >= n_recv * (q + 1)` would release
// chunk q too early. A receiver pushes chunk q only after the valid word q + 1 landed; the sender mcasts chunk q only
// after every receiver reserved slot q % ring (granted at iteration <= q - W + 1, after cb_reserve_back saw it free),
// so a chunk can never overwrite a slot still being read.  The receivers' CB write pointer walks the ring in the same
// order as the sender's l1_write, so the slot address is the same on every core (identical CB descriptor over the whole
// core range).
//
// runtime args appended after the reader's own (index base `a`): [role (0 sender, k = receiver k, 1-based), n_recv,
// rect x_lo, y_lo, x_hi, y_hi (NoC0 order, receivers only), sender noc x, sender noc y]; semaphores: ids kSemReady + i
// (credits of receiver i, on the sender), id kSemValid (valid word, on the receivers).

#pragma once

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

namespace rg_mc {

constexpr uint32_t kSemReady =
    0;  // ids 0 .. n_recv - 1: credit counter of receiver i (on the sender): ONE PER RECEIVER, see the header
constexpr uint32_t kSemValid = 3;  // id n_recv (= RG_BLOCKS - 1 = 3)
constexpr uint32_t kMaxRecv = 3;

struct Group {
    bool sender;
    uint32_t n_recv;
    uint64_t rect;  // multicast destination base (rectangle, address 0): add the L1 offset with `at`
    uint32_t sx, sy;
    uint32_t idx;                        // receiver index 0 .. n_recv - 1 (role - 1)
    volatile tt_l1_ptr uint32_t* ready;  // sender: ready[i] = credits of receiver i; receiver: its own cell on the
                                         // sender (address of ready[idx], same on all cores)
    volatile tt_l1_ptr uint32_t* valid;
    uint32_t q;        // chunks sent so far (sender)
    uint32_t granted;  // credits granted so far (receiver)
};

inline Group make(uint32_t a) {
    Group g;
    const uint32_t role = get_arg_val<uint32_t>(a);  // 0 sender, k = receiver k (1-based)
    g.sender = role == 0;
    g.idx = role == 0 ? 0 : role - 1;
    g.n_recv = get_arg_val<uint32_t>(a + 1);
    g.rect = 0;
    g.sx = get_arg_val<uint32_t>(a + 6);
    g.sy = get_arg_val<uint32_t>(a + 7);
    g.ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(kSemReady + g.idx));
    g.valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(kSemValid));
    g.q = 0;
    g.granted = 0;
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
    for (uint32_t i = 0; i < g.n_recv; ++i) {  // EVERY receiver granted chunk q (a sum would let a fast receiver's
                                               // look-ahead credits stand in for a slow one's)
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(kSemReady + i)), g.q + 1);
    }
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

// receiver: all `total` chunks of this program; kRing = chunks the CB holds (credit window kRing - 1)
template <uint32_t kRing>
inline void receive(Group& g, uint32_t cb_w, uint32_t kt, uint32_t total) {
    constexpr uint32_t W = kRing - 1;
    static_assert(W >= 1, "ring of at least 2 chunks");
    for (uint32_t q = 0; q < total; ++q) {
        const uint32_t ahead = total - q < W ? total - q : W;
        cb_reserve_back(cb_w, kt * ahead);
        while (g.granted < q + ahead) {
            noc_semaphore_inc(get_noc_addr(g.sx, g.sy, reinterpret_cast<uint32_t>(g.ready)), 1);
            g.granted += 1;
        }
        noc_semaphore_wait_min(g.valid, q + 1);
        cb_push_back(cb_w, kt);
    }
    noc_async_atomic_barrier();
}

}  // namespace rg_mc

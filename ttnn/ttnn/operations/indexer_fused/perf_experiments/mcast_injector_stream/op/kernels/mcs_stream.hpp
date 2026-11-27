// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Split, credit-ahead multicast stream (raw NoC; bypasses the Mcast helper's SenderPipe / ReceiverPipe).
//
// Why not the helper: its handshake acks a round only inside receive(round), and its Flag signal must be cleared
// before the next round lands, so a receiver can never grant a credit for round g + 1 while it waits for round g: the
// sender idles for one ack round trip per round. Here the data-ready word carries the round number (written linked
// behind the payload, so it is monotone per receiver) and the sender waits on credit counters, so a receiver acks up
// to `lookahead` rounds ahead (as soon as the landing slot is free). Round g's acks go to counter g % ring
// (ring = lookahead + 1): a receiver acks g + ring only after it received g + 1, so each counter holds exactly one
// round's acks when the sender waits on it.
//
// The injector core is split: the reader RISC fills a staging CB from DRAM (one round in flight behind the one it
// waits for, a transaction id per slot) and the sender RISC only waits credits and multicasts, so the DRAM read no
// longer serializes with the multicast.
#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace mcs {

struct RecvClass {
    uint32_t cb;
    uint32_t blk;  // pages per round
    uint32_t count;
    bool use_cb;  // false: no consumer on this core (the payload lands, nothing is reserved or pushed)
    uint32_t acked = 0;
    uint32_t pushed = 0;
};

template <uint32_t NC>
struct Receiver {
    RecvClass cls[NC];
    uint32_t sender_x, sender_y, credit_sem0, ring, lookahead;
    volatile tt_l1_ptr uint32_t* data;
    uint32_t total = 0;
    uint32_t acked_g = 0;

    FORCE_INLINE void init() {
        for (uint32_t k = 0; k < NC; ++k) {
            total += cls[k].count;
        }
    }

    FORCE_INLINE RecvClass& of(uint32_t g) {
        uint32_t k = 0;
        uint32_t end = cls[0].count;
        while (k + 1 < NC && g >= end) {
            ++k;
            end += cls[k].count;
        }
        return cls[k];
    }

    FORCE_INLINE bool ack_one(bool blocking) {
        RecvClass& c = of(acked_g);
        if (c.use_cb) {
            const uint32_t pages = (c.acked - c.pushed + 1) * c.blk;
            if (blocking) {
                cb_reserve_back(c.cb, pages);
            } else if (!cb_pages_reservable_at_back(c.cb, pages)) {
                return false;
            }
        }
        noc_semaphore_inc(get_noc_addr(sender_x, sender_y, get_semaphore(credit_sem0 + acked_g % ring)), 1);
        ++c.acked;
        ++acked_g;
        return true;
    }

    FORCE_INLINE void try_ack(uint32_t limit) {
        limit = limit < total ? limit : total;
        while (acked_g < limit && ack_one(false)) {
        }
    }

    // Round g: acked (blocking on its landing slot), then its data awaited while later rounds are acked, then pushed.
    FORCE_INLINE void receive(uint32_t g) {
        while (acked_g <= g) {
            ack_one(true);
        }
        while (true) {
            invalidate_l1_cache();
            if (*data >= g + 1) {
                break;
            }
            try_ack(g + 1 + lookahead);
        }
        RecvClass& c = of(g);
        if (c.use_cb) {
            cb_push_back(c.cb, c.blk);
        }
        ++c.pushed;
    }

    FORCE_INLINE void finish() { noc_async_atomic_barrier(); }
};

struct SendClass {
    uint32_t count;
    uint32_t slot_bytes;
    uint32_t land_base;
    uint32_t recv_depth;
    uint32_t stage_cb;
    uint32_t stage_pages;
};

// The sender RISC: every class's rounds in order, each from the reader's staging CB to its landing slot.
template <uint32_t NC>
FORCE_INLINE void send_all(
    const SendClass (&cls)[NC],
    uint32_t sx,
    uint32_t sy,
    uint32_t ex,
    uint32_t ey,
    uint32_t num_dests,
    uint32_t credit_sem0,
    uint32_t ring,
    uint32_t data_sem,
    uint32_t sig_base) {
    const uint64_t mc_data = get_noc_multicast_addr(sx, sy, ex, ey, get_semaphore(data_sem));
    uint32_t g = 0;
    for (uint32_t k = 0; k < NC; ++k) {
        const SendClass& s = cls[k];
        for (uint32_t c = 0; c < s.count; ++c, ++g) {
            cb_wait_front(s.stage_cb, s.stage_pages);
            noc_semaphore_wait_min(
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(credit_sem0 + g % ring)),
                num_dests * (g / ring + 1));
            const uint32_t dst = s.land_base + (c % s.recv_depth) * s.slot_bytes;
            noc_async_write_multicast(
                get_read_ptr(s.stage_cb), get_noc_multicast_addr(sx, sy, ex, ey, dst), s.slot_bytes, num_dests, true);
            const uint32_t sig = sig_base + g * 16;
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sig)[0] = g + 1;
            noc_async_write_multicast(sig, mc_data, 4, num_dests, false);
            noc_async_writes_flushed();
            cb_pop_front(s.stage_cb, s.stage_pages);
        }
    }
    noc_async_write_barrier();
}

// The reader RISC: one class's rounds into its staging CB (`depth` slots, >= 2 unless count == 1), the next round's
// reads issued before the current one's barrier. read(c, dst) issues class round c's reads (no barrier).
template <typename Read>
FORCE_INLINE void read_class(
    uint32_t count, uint32_t cb, uint32_t pages, uint32_t slot_bytes, uint32_t depth, Read read) {
    cb_reserve_back(cb, pages);
    const uint32_t base = get_write_ptr(cb);
    for (uint32_t c = 0; c <= count; ++c) {
        if (c < count) {
            cb_reserve_back(cb, (c > 0 ? 2 : 1) * pages);
            noc_async_read_set_trid(1 + c % depth);
            read(c, base + (c % depth) * slot_bytes);
        }
        if (c > 0) {
            noc_async_read_barrier_with_trid(1 + (c - 1) % depth);
            cb_push_back(cb, pages);
        }
    }
    noc_async_read_set_trid(0);
}

}  // namespace mcs

// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Raw multicast stream (bypasses the Mcast helper's SenderPipe / ReceiverPipe): the helper's per-round handshake
// acks a round only when the receiver reaches receive(round), and its Flag signal must be cleared before the next
// round, so a receiver cannot grant a credit ahead of the data it is waiting for. Here the data-ready word carries the
// round number (linked behind the payload, so it is monotone per receiver) and the sender waits a credit counter, so
// a receiver may ack up to `lookahead` rounds ahead of the one it waits for. Round g's acks go to credit counter
// g % ring (ring = lookahead + 1): a receiver acks round g + ring only after it received g + 1, so each counter
// counts exactly one round's acks when the sender waits on it. Resident (every round has its own landing slot): one
// counter, the sender waits for all acks once before round 0.
#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace mcs {

struct RecvClass {
    uint32_t cb;
    uint32_t blk;  // pages per round
    uint32_t count;
    uint32_t acked = 0;
    uint32_t pushed = 0;
};

// Receiver side of one channel: rounds [0, c0.count) land in class 0, then class 1.
template <uint32_t NC>
struct Receiver {
    RecvClass cls[NC];
    uint32_t sender_x, sender_y, credit_sem0, ring;
    volatile tt_l1_ptr uint32_t* data;
    uint32_t total;
    uint32_t lookahead;
    bool handshake;
    uint32_t acked_g = 0;

    FORCE_INLINE RecvClass& of(uint32_t g) {
        if constexpr (NC == 1) {
            return cls[0];
        } else {
            return g < cls[0].count ? cls[0] : cls[1];
        }
    }

    // Ack the next round if its slot is free (blocking: wait for it).
    FORCE_INLINE bool ack_one(bool blocking) {
        RecvClass& c = of(acked_g);
        const uint32_t pages = (c.acked - c.pushed + 1) * c.blk;
        if (blocking) {
            cb_reserve_back(c.cb, pages);
        } else if (!cb_pages_reservable_at_back(c.cb, pages)) {
            return false;
        }
        if (handshake) {
            noc_semaphore_inc(get_noc_addr(sender_x, sender_y, get_semaphore(credit_sem0 + acked_g % ring)), 1);
        }
        ++c.acked;
        ++acked_g;
        return true;
    }

    FORCE_INLINE void try_ack(uint32_t limit) {
        limit = limit < total ? limit : total;
        while (acked_g < limit && ack_one(false)) {
        }
    }

    // Round g: make sure it is acked, wait for its data while acking ahead, push it.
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
        cb_push_back(c.cb, c.blk);
        ++c.pushed;
    }

    FORCE_INLINE void finish() {
        if (handshake) {
            noc_async_atomic_barrier();
        }
    }
};

template <typename Acc>
struct SendClass {
    const Acc& acc;
    uint32_t count, rows, cols, row_stride, tile_bytes;
    uint32_t land_base, recv_depth;
    uint32_t stage_base, stage_depth, prefetch, trid0;
    uint8_t read_noc;
    uint32_t stage_cb;
    uint32_t issued = 0;

    FORCE_INLINE uint32_t slot_bytes() const { return rows * cols * tile_bytes; }

    template <bool TRID>
    FORCE_INLINE void issue() {
        const uint32_t c = issued;
        const uint32_t dst = stage_base + (c % stage_depth) * slot_bytes();
        if constexpr (TRID) {
            noc_async_read_set_trid(trid0 + c % stage_depth, read_noc);
        }
        for (uint32_t i = 0; i < rows; ++i) {
            for (uint32_t kk = 0; kk < cols; ++kk) {
                noc_async_read_tile(
                    i * row_stride + c * cols + kk, acc, dst + (i * cols + kk) * tile_bytes, 0, read_noc);
            }
        }
        ++issued;
    }

    template <bool TRID, bool NOREAD>
    FORCE_INLINE void prefetch_all() {
        if constexpr (NOREAD) {
            return;
        }
        const uint32_t n = prefetch < count ? prefetch : count;
        while (issued < n) {
            issue<TRID>();
        }
    }

    // Send class round c as channel round g.
    // SPLIT: a reader kernel on the other RISC fills the staging CB (stage_base = its base, one round per push).
    template <bool TRID, bool HS, bool RESIDENT, bool NOREAD, bool SPLIT = false>
    FORCE_INLINE void send(
        uint32_t c,
        uint32_t g,
        uint64_t mc_base,
        uint32_t num_dests,
        uint32_t credit_sem0,
        uint32_t ring,
        uint32_t total,
        uint32_t sig_base,
        uint64_t mc_data) {
        if constexpr (SPLIT) {
            cb_wait_front(stage_cb, rows * cols);
        } else if constexpr (!NOREAD) {
            while (issued <= c) {
                issue<TRID>();
            }
            if constexpr (TRID) {
                noc_async_read_barrier_with_trid(trid0 + c % stage_depth, read_noc);
            } else {
                noc_async_read_barrier(read_noc);
            }
        }
        if constexpr (HS) {
            if constexpr (RESIDENT) {
                if (g == 0) {
                    noc_semaphore_wait_min(
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(credit_sem0)), num_dests * total);
                }
            } else {
                noc_semaphore_wait_min(
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(credit_sem0 + g % ring)),
                    num_dests * (g / ring + 1));
            }
        }
        const uint32_t src = stage_base + (c % stage_depth) * slot_bytes();
        const uint32_t dst = land_base + (c % recv_depth) * slot_bytes();
        noc_async_write_multicast(src, mc_base | dst, slot_bytes(), num_dests, true);
        const uint32_t sig = sig_base + g * 16;
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sig)[0] = g + 1;
        noc_async_write_multicast(sig, mc_data, 4, num_dests, false);
        if constexpr (SPLIT) {
            noc_async_writes_flushed();
            cb_pop_front(stage_cb, rows * cols);
        } else if (!NOREAD && issued < count && issued < c + 1 + stage_depth) {
            // the slot just sent is the next one to refill: its source must be read out first
            noc_async_writes_flushed();
            while (issued < count && issued < c + 1 + stage_depth) {
                issue<TRID>();
            }
        }
    }
};

}  // namespace mcs

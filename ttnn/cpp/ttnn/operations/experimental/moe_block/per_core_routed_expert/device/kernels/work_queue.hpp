// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The routed rows' work queue: units of at most unit_tiles row tiles, dealt largest first by one dealer core that
// computes none. A request is a 16-byte record [seq, NoC x | y << 16] in the core's slot on the dealer; the reply is
// [seq, unit index] in the core's box. Plain NoC writes only: on Blackhole a NoC fetch-and-add's returned value was
// sometimes never written to L1, which hung the reader.
// With batches (experts grouped, e.g. by head), the units are dealt batch by batch (largest first within a batch), and
// the writers count each finished unit on the dealer (one word per batch), so the dealer knows when a batch's rows
// are all written.

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace work_queue {

// The units in queue order. at() walks forward only (each core's taken indices increase).
// batch: per expert its batch (nullptr: one batch).
// EVEN: an expert's t row tiles are cut into the same ceil(t / unit_tiles) units, but of near-equal size (t / n or
// t / n + 1) instead of full units and one remainder, so no small unit (whose weight reads cost as much as a full
// one's) is left for the end; dealt largest first as well.
template <uint32_t unit_tiles, bool EVEN = false>
class Units {
public:
    Units(const uint32_t* tiles, uint32_t count, const uint32_t* batch = nullptr, uint32_t batches = 1) :
        tiles_(tiles), count_(count), batch_(batch), batches_(batch == nullptr ? 1 : batches) {}

    // Unit idx (>= every earlier idx): local expert e, its first row tile off, mt row tiles. False past the last unit.
    bool at(uint32_t idx, uint32_t& e, uint32_t& off, uint32_t& mt) {
        bool ok = true;
        for (; ok && pos_ <= idx; ++pos_) {
            ok = next(e, off, mt);
        }
        return ok;
    }

private:
    bool in_batch(uint32_t e) const { return batch_ == nullptr || batch_[e] == b_; }

    bool next(uint32_t& e_out, uint32_t& off, uint32_t& mt) {
        while (b_ < batches_) {
            while (size_ > 0) {
                while (e_ < count_) {
                    const uint32_t t = in_batch(e_) ? tiles_[e_] : 0;
                    if constexpr (EVEN) {
                        if (t > 0) {
                            const uint32_t n = (t + unit_tiles - 1) / unit_tiles, q = t / n, r = t % n;
                            if (size_ == q + 1 && k_ < r) {
                                e_out = e_;
                                off = k_ * (q + 1);
                                mt = q + 1;
                                ++k_;
                                return true;
                            }
                            if (size_ == q && k_ < n - r) {
                                e_out = e_;
                                off = r * (q + 1) + k_ * q;
                                mt = q;
                                ++k_;
                                return true;
                            }
                        }
                    } else if (size_ == unit_tiles) {
                        if (k_ < t / unit_tiles) {
                            e_out = e_;
                            off = k_ * unit_tiles;
                            mt = unit_tiles;
                            ++k_;
                            return true;
                        }
                    } else if (k_ == 0 && t % unit_tiles == size_) {
                        e_out = e_;
                        off = t - size_;
                        mt = size_;
                        k_ = 1;
                        return true;
                    }
                    ++e_;
                    k_ = 0;
                }
                --size_;
                e_ = 0;
                k_ = 0;
            }
            ++b_;
            size_ = unit_tiles;
        }
        return false;
    }

    const uint32_t* tiles_;
    uint32_t count_;
    const uint32_t* batch_;
    uint32_t batches_;
    uint32_t pos_ = 0;            // units walked
    uint32_t b_ = 0;              // the walk: batch, unit size, expert, unit of that expert
    uint32_t size_ = unit_tiles;
    uint32_t e_ = 0;
    uint32_t k_ = 0;
};

// The number of units (the dealer's), of batch b only when batch is given.
template <uint32_t unit_tiles>
uint32_t count_units(const uint32_t* tiles, uint32_t count, const uint32_t* batch = nullptr, uint32_t b = 0) {
    uint32_t n = 0;
    for (uint32_t e = 0; e < count; ++e) {
        if (batch == nullptr || batch[e] == b) {
            n += tiles[e] / unit_tiles + (tiles[e] % unit_tiles != 0 ? 1 : 0);
        }
    }
    return n;
}

constexpr uint32_t kRecordBytes = 16;
// Polls of the box before a request is sent again: the dealer clears its request slots at its start, which may wipe a
// request that arrived earlier; a request sent again carries the same seq (the dealer serves each seq once).
constexpr uint32_t kResendPolls = 1u << 12;

// The dealer's L1 region (cb_queue): num_cores request records, num_cores reply records, then one record per batch
// whose first word counts the batch's finished units (incremented by the writers).
FORCE_INLINE uint32_t done_offset(uint32_t num_cores) { return 2 * num_cores * kRecordBytes; }

// A core's side. box_l1: 2 records of this core's L1 at the same address on every core: the dealer's reply, then this
// core's request (the source of its writes). requests: the dealer's request slots (NoC address); slot: this core's.
class Client {
public:
    Client(uint64_t requests, uint32_t slot, uint32_t box_l1) :
        dest_(requests + slot * kRecordBytes), box_l1_(box_l1) {
        reply()[0] = 0;  // seq 0: no reply yet (this program's first request is seq 1)
        asm volatile("fence" ::: "memory");
    }

    // The next unit's index (past the last unit: the end).
    uint32_t take() { return take_reply()[1]; }

    // The next reply record (valid until the next take).
    volatile tt_l1_ptr uint32_t* take_reply() {
        noc_async_writes_flushed();  // the request record is not read by a write in flight when changed
        ++seq_;
        volatile tt_l1_ptr uint32_t* req = request();
        req[0] = seq_;
        req[1] = static_cast<uint32_t>(my_x[noc_index]) | (static_cast<uint32_t>(my_y[noc_index]) << 16);
        asm volatile("fence" ::: "memory");
        send();
        uint32_t polls = 0;
        while (true) {
            invalidate_l1_cache();
            if (reply()[0] == seq_) {
                return reply();
            }
            if (++polls == kResendPolls) {
                polls = 0;
                send();
            }
        }
    }

    // Before the kernel ends: the requests have landed (none reaches the dealer's L1 after this program).
    void finish() { noc_async_write_barrier(); }

private:
    void send() { noc_async_write(box_l1_ + kRecordBytes, dest_, kRecordBytes); }
    volatile tt_l1_ptr uint32_t* reply() const { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box_l1_); }
    volatile tt_l1_ptr uint32_t* request() const {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box_l1_ + kRecordBytes);
    }

    uint64_t dest_;
    uint32_t box_l1_;
    uint32_t seq_ = 0;
};

// The dealer's slots and batch counters, cleared first thing in the kernel.
FORCE_INLINE void clear_slots(uint32_t slots_l1, uint32_t num_cores, uint32_t batches = 0) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slots_l1);
    for (uint32_t i = 0; i < (2 * num_cores + batches) * (kRecordBytes / 4); ++i) {
        p[i] = 0;
    }
    asm volatile("fence" ::: "memory");
}

// The dealer: hands out units 0 ... num_units - 1 in request order, then the end (num_units) once to each of the
// other cores (slots 1 ... num_cores - 1; the dealer is slot 0), and returns when all have had it.
FORCE_INLINE void deal(uint32_t slots_l1, uint32_t num_cores, uint32_t box_l1, uint32_t num_units) {
    const uint32_t replies_l1 = slots_l1 + num_cores * kRecordBytes;
    uint32_t next = 0;
    uint32_t ended = 0;
    while (ended + 1 < num_cores) {
        for (uint32_t w = 1; w < num_cores; ++w) {
            volatile tt_l1_ptr uint32_t* req =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slots_l1 + w * kRecordBytes);
            volatile tt_l1_ptr uint32_t* rep =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(replies_l1 + w * kRecordBytes);
            invalidate_l1_cache();
            const uint32_t seq = req[0];
            if (seq != rep[0] + 1) {  // nothing new (a request sent again, or none)
                continue;
            }
            const uint32_t xy = req[1];
            const uint32_t idx = next < num_units ? next++ : num_units;
            ended += idx == num_units ? 1 : 0;
            rep[0] = seq;
            rep[1] = idx;
            asm volatile("fence" ::: "memory");
            noc_async_write(
                replies_l1 + w * kRecordBytes, get_noc_addr(xy & 0xFFFF, xy >> 16, box_l1), kRecordBytes);
        }
    }
    noc_async_write_barrier();
}

// The dealer, after deal(): waits until batch b's finished-unit count reaches units[b], batch by batch in order, and
// calls on_done(b) as each completes (in order: batch b is reported once it and every earlier batch are done).
template <typename OnDone>
FORCE_INLINE void wait_batches(
    uint32_t slots_l1, uint32_t num_cores, const uint32_t* units, uint32_t batches, OnDone&& on_done) {
    const uint32_t done_l1 = slots_l1 + done_offset(num_cores);
    for (uint32_t b = 0; b < batches; ++b) {
        volatile tt_l1_ptr uint32_t* count =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(done_l1 + b * kRecordBytes);
        do {
            invalidate_l1_cache();
        } while (count[0] < units[b]);
        on_done(b);
    }
}

}  // namespace work_queue

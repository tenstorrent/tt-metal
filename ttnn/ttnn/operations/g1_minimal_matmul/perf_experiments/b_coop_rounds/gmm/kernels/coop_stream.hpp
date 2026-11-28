// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// P2E3 (perf_experiments/b_coop_rounds): COOPERATIVE line rounds for the R1a split-lines B column line.
//
// The line stream (line_stream.hpp) reads each round's whole K-block on ONE injector (rotating, r % SPAN) and spreads
// a turn's reads over the WINDOW rounds before it. Here a round r may instead be split into C_r > 1 SLICES (contiguous
// tile ranges of the K-row-major slot); slice c is read by line core (base_r + c) % SPAN into its own staging and
// multicast into the same slot offset on every line core (base_{r+1} = base_r + C_r, so the duty keeps rotating). The
// concurrency is focused on the SOONEST round. A round with C_r == 1 is the line stream's turn (one injector, its
// reads spread over the WINDOW rounds before it in K-row chunks, STARTUP_SHARE at round 0) -- so a schedule can split
// only the head rounds and keep the window pacing on the body.
//
// HELPER BYPASS (dataflow_kernel_lib McastArgs / SenderPipe / ReceiverPipe, kernel_lib/mcast): the helper's channel
// carries ONE active sender per round (rotating: sender = round % span). A round with C concurrent senders needs a
// receiver to ack every slice sender of the round BEFORE waiting on any slice, and to wait on C independent
// data-ready words. ReceiverPipe::receive(round) couples "ack the round's one sender" with "wait for its data", so
// expressing C slices as C helper rounds serializes the slices (slice c+1's sender is acked only after slice c landed:
// C ack round trips per round), and the decoder does not expose the semaphore ids / sender coordinates to hand-roll
// the ack. Protocol here (raw dataflow API):
//   * ack: one host-initialized semaphore per core (cumulative count). Every line core, once it has reserved round
//     r's slot, atomically increments the ack word of each non-empty slice's sender; a sender waits for
//     SPAN x (its sends so far + 1) acks (monotone, never reset).
//   * data-ready: one L1 word per slice index c (FLAG_STRIDE bytes apart, after the staging; zeroed by the kernel
//     before its first ack, so no remote write can precede the zeroing). The sender of slice c of round r multicasts
//     the payload (linked, loopback) and then the word, holding r + 1 (loopback); receivers wait word[c] >= r + 1.
//   * the sender fences its own loopback with a write barrier (it never waits on its own data otherwise).
//
// Staging (from the staging CB base): [body: BODY_TILES (one K-block when any round has C == 1, else 0)]
// [slices: STG_SLOTS x STG_SLOT_TILES][flags]. Slice turns use slot i % STG_SLOTS (trid 1 + slot), issued whole at the
// first pump point (round start, or right after this core's send) within LEAD rounds of the current round; body turns
// use trid BODY_TRID.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

namespace gm_coop {

constexpr uint32_t FLAG_STRIDE = 16;
constexpr uint32_t BODY_TRID = 3;

// Slice c of a kv-row round split C ways: [lo, hi) tiles. ROW_GRAN: boundaries on K rows (BLOCK_N tiles).
template <bool ROW_GRAN, uint32_t BLOCK_N>
FORCE_INLINE void slice_bounds(uint32_t kv, uint32_t C, uint32_t c, uint32_t& lo, uint32_t& hi) {
    if constexpr (ROW_GRAN) {
        lo = (c * kv / C) * BLOCK_N;
        hi = ((c + 1) * kv / C) * BLOCK_N;
    } else {
        const uint32_t t = kv * BLOCK_N;
        lo = c * t / C;
        hi = (c + 1) * t / C;
    }
}

// This core's turns of one kind (SLICED: rounds with C > 1, else rounds with C == 1), in round order.
template <uint32_t SPAN, uint32_t BLOCK_N, bool ROW_GRAN, bool SLICED>
struct TurnScan {
    uint32_t r = 0, base = 0;
    uint32_t t_round = 0, t_c = 0, t_lo = 0, t_hi = 0;  // the current turn (t_round == total: none)
    template <typename KVFn, typename CoopFn>
    FORCE_INLINE void next(uint32_t total, uint32_t me, KVFn& kv_fn, CoopFn& coop_fn) {
        while (r < total) {
            const uint32_t C = coop_fn(r);
            const uint32_t kv = kv_fn(r);
            const uint32_t c = (me + SPAN - base % SPAN) % SPAN;
            const uint32_t rr = r;
            base += C;
            ++r;
            if ((C > 1) == SLICED && c < C) {
                uint32_t lo, hi;
                slice_bounds<ROW_GRAN, BLOCK_N>(kv, C, c, lo, hi);
                if (hi > lo) {
                    t_round = rr, t_c = c, t_lo = lo, t_hi = hi;
                    return;
                }
            }
        }
        t_round = total;
    }
};

template <
    uint32_t CB,
    uint32_t BLOCK_TILES,
    uint32_t TILE_BYTES,
    uint32_t DEPTH,
    uint32_t SPAN,
    uint32_t BLOCK_N,
    uint32_t K_ROWS,      // nominal K rows of a slot (block_k)
    uint32_t BODY_TILES,  // body staging (0: every round is sliced)
    uint32_t STG_SLOTS,
    uint32_t STG_SLOT_TILES,
    uint32_t LEAD,
    uint32_t WINDOW,
    uint32_t STARTUP_SHARE,
    bool ROW_GRAN,
    typename KVFn,    // uint32_t(uint32_t r): the round's K width (tiles)
    typename CoopFn>  // uint32_t(uint32_t r): the round's cooperators (1..SPAN)
class Stream {
public:
    static_assert(DEPTH >= 1 && SPAN >= 1 && (STG_SLOTS == 1 || STG_SLOTS == 2) && WINDOW >= 1);
    static constexpr uint32_t BLOCK_BYTES = BLOCK_TILES * TILE_BYTES;

    FORCE_INLINE Stream(
        uint32_t total,
        uint32_t me,
        const uint32_t* coords,  // SPAN (x, y) virtual NoC coordinate pairs, line order
        uint32_t rect_x0,
        uint32_t rect_y0,
        uint32_t rect_x1,
        uint32_t rect_y1,
        uint32_t stage_l1,
        uint32_t ack_sem_l1,
        KVFn kv_fn,
        CoopFn coop_fn) :
        ring_base_(total != 0 ? get_write_ptr(CB) : 0),
        body_(stage_l1),
        slices_(stage_l1 + BODY_TILES * TILE_BYTES),
        flags_(stage_l1 + (BODY_TILES + STG_SLOTS * STG_SLOT_TILES) * TILE_BYTES),
        ack_(ack_sem_l1),
        total_(total),
        me_(me),
        coords_(coords),
        kv_(kv_fn),
        coop_(coop_fn) {
        // NoC0 multicast rectangles run start (min) -> end (max); NoC1 the reverse.
        if (noc_index == 0) {
            mx0_ = rect_x0, my0_ = rect_y0, mx1_ = rect_x1, my1_ = rect_y1;
        } else {
            mx0_ = rect_x1, my0_ = rect_y1, mx1_ = rect_x0, my1_ = rect_y0;
        }
        for (uint32_t c = 0; c < SPAN; ++c) {
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flags_ + c * FLAG_STRIDE) = 0;
        }
        sscan_.next(total_, me_, kv_, coop_);
        if constexpr (BODY_TILES != 0) {
            bscan_.next(total_, me_, kv_, coop_);
        }
    }

    FORCE_INLINE uint32_t slot(uint32_t r) const { return ring_base_ + (r % DEPTH) * BLOCK_BYTES; }

    template <typename ReadFn>
    FORCE_INLINE void round(Noc noc, ReadFn& read) {
        const uint32_t r = seq_++;
#ifdef GM_ABLATE_DM
        cb_reserve_back(CB, BLOCK_TILES);
        cb_push_back(CB, BLOCK_TILES);
        return;
#endif
        pump(noc, read, r);
        if constexpr (BODY_TILES != 0) {
            body_issue(noc, read, r);
        }
        cb_reserve_back(CB, BLOCK_TILES);
        const uint32_t C = coop_(r);
        const uint32_t kv = kv_(r);
        {
            MaybeDeviceZoneScope("coop_ack");
            for (uint32_t c = 0; c < C; ++c) {
                uint32_t lo, hi;
                slice_bounds<ROW_GRAN, BLOCK_N>(kv, C, c, lo, hi);
                if (hi > lo) {
                    const uint32_t s = (base_ + c) % SPAN;
                    noc_semaphore_inc(get_noc_addr(coords_[2 * s], coords_[2 * s + 1], ack_), 1);
                }
            }
        }
        if (n_q_ != 0 && q_round_[q_head_] == r) {
            const uint32_t s = q_head_;
            send(noc, r, slices_ + s * STG_SLOT_TILES * TILE_BYTES, 1 + s, q_c_[s], q_lo_[s], q_hi_[s]);
            q_head_ = (q_head_ + 1) % STG_SLOTS;
            --n_q_;
            pump(noc, read, r);
        }
        if constexpr (BODY_TILES != 0) {
            if (bscan_.t_round == r) {
                send(noc, r, body_, BODY_TRID, 0, 0, kv * BLOCK_N);
                bdone_ = 0;
                bscan_.next(total_, me_, kv_, coop_);
            }
        }
        {
            MaybeDeviceZoneScope("coop_wait");
            for (uint32_t c = 0; c < C; ++c) {
                uint32_t lo, hi;
                slice_bounds<ROW_GRAN, BLOCK_N>(kv, C, c, lo, hi);
                if (hi > lo) {
                    noc_semaphore_wait_min(
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flags_ + c * FLAG_STRIDE), r + 1);
                }
            }
        }
        cb_push_back(CB, BLOCK_TILES);
        base_ += C;
    }

    FORCE_INLINE void finish() { noc_async_atomic_barrier(); }

private:
    // Slice turns: issue whole, up to LEAD rounds ahead, while a slice slot is free.
    template <typename ReadFn>
    FORCE_INLINE void pump(Noc noc, ReadFn& read, uint32_t r) {
        while (sscan_.t_round < total_ && sscan_.t_round <= r + LEAD && n_q_ < STG_SLOTS) {
            MaybeDeviceZoneScope("coop_issue");
            const uint32_t s = (q_head_ + n_q_) % STG_SLOTS;
            const uint32_t buf = slices_ + s * STG_SLOT_TILES * TILE_BYTES;
            dataflow_kernel_lib::set_read_trid(noc, 1 + s);
            // read(r, l1, lo, hi): tiles [lo, hi) of round r's slot-shaped K-block into l1 + t * TILE_BYTES
            read(sscan_.t_round, buf - sscan_.t_lo * TILE_BYTES, sscan_.t_lo, sscan_.t_hi);
            dataflow_kernel_lib::set_read_trid(noc, 0);
            q_round_[s] = sscan_.t_round, q_c_[s] = sscan_.t_c, q_lo_[s] = sscan_.t_lo, q_hi_[s] = sscan_.t_hi;
            ++n_q_;
            sscan_.next(total_, me_, kv_, coop_);
        }
    }

    // Body turn (C == 1): this round's share of the pending turn, as the line stream (K-row chunks over WINDOW).
    template <typename ReadFn>
    FORCE_INLINE void body_issue(Noc noc, ReadFn& read, uint32_t r) {
        const uint32_t pending = bscan_.t_round;
        if (pending < total_ && bdone_ < K_ROWS && pending - r <= WINDOW) {
            MaybeDeviceZoneScope("line_issue");
            const uint32_t rounds_left = pending == r ? 1 : pending - r + (r == 0 ? STARTUP_SHARE : 0);
            const uint32_t k_hi = bdone_ + (K_ROWS - bdone_ + rounds_left - 1) / rounds_left;
            const uint32_t kv = kv_(pending);
            const uint32_t lo = (bdone_ < kv ? bdone_ : kv) * BLOCK_N;
            const uint32_t hi = (k_hi < kv ? k_hi : kv) * BLOCK_N;
            if (hi > lo) {
                dataflow_kernel_lib::set_read_trid(noc, BODY_TRID);
                read(pending, body_, lo, hi);
                dataflow_kernel_lib::set_read_trid(noc, 0);
            }
            bdone_ = k_hi;
        }
    }

    FORCE_INLINE void send(Noc noc, uint32_t r, uint32_t buf, uint32_t trid, uint32_t c, uint32_t lo, uint32_t hi) {
        MaybeDeviceZoneScope("coop_send");
        dataflow_kernel_lib::async_read_barrier_with_trid(noc, trid);
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ack_), SPAN * (n_sent_ + 1));
        const uint32_t dst = slot(r) + lo * TILE_BYTES;
        noc_async_write_multicast_loopback_src(
            buf, get_noc_multicast_addr(mx0_, my0_, mx1_, my1_, dst), (hi - lo) * TILE_BYTES, SPAN, true);
        const uint32_t flag = flags_ + c * FLAG_STRIDE;
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flag) = r + 1;
        noc_semaphore_set_multicast_loopback_src(flag, get_noc_multicast_addr(mx0_, my0_, mx1_, my1_, flag), SPAN);
        noc_async_write_barrier();  // own loopback landed; staging + flag source read
        ++n_sent_;
    }

    uint32_t ring_base_;
    uint32_t body_;
    uint32_t slices_;
    uint32_t flags_;
    uint32_t ack_;
    uint32_t total_;
    uint32_t me_;
    const uint32_t* coords_;
    KVFn kv_;
    CoopFn coop_;
    uint32_t mx0_ = 0, my0_ = 0, mx1_ = 0, my1_ = 0;
    uint32_t seq_ = 0;     // rounds walked
    uint32_t base_ = 0;    // rotation base of round seq_
    uint32_t n_sent_ = 0;  // non-empty sends (slices and body turns)
    TurnScan<SPAN, BLOCK_N, ROW_GRAN, true> sscan_;
    TurnScan<SPAN, BLOCK_N, ROW_GRAN, false> bscan_;
    uint32_t bdone_ = 0;  // K rows of the pending body turn issued
    // issued, unsent slice turns (ring over the slice slots)
    uint32_t q_round_[2] = {0, 0}, q_c_[2] = {0, 0}, q_lo_[2] = {0, 0}, q_hi_[2] = {0, 0};
    uint32_t q_head_ = 0, n_q_ = 0;
};

}  // namespace gm_coop

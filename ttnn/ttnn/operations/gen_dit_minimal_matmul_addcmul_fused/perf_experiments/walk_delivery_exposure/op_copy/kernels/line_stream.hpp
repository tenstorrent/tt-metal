// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// Refinement 16: the R1a split line streams (host R1A_SPLIT_LINES). One operand's line channel on ONE data-movement
// RISC -- the A row lines on the writer (BRISC / NoC1), the B column lines on the reader (NCRISC / NoC0) -- so the two
// lines no longer serialize on one RISC (the R1a reader received A(kb) before it could ack B(kb)), with ROTATING
// injectors: round r (the walk's global K-block sequence; every core of a line walks the same nominal sequence, so
// their operand rings are in lockstep and round r lands at the same slot address everywhere) is read from DRAM and
// multicast by the line core whose turn it is (`mc.should_send(r)`, span = the line's length); every other core acks
// its reserved ring slot and waits. Before, ONE fixed core per line issued every tile read of its line (text encoder /
// Qwen3.8 M = 512: 1920 bfp4 tile reads per B line at ~35 RISC cycles each, 50 of a 97 us data-movement-only walk) and
// its whole line waited on that serial chain each K-block.
//
// Staging: an injector reads its turn into its own one-K-block staging buffer (`stage_l1`, a scratch CB this RISC
// alone owns), not into the ring slot, which frees only when compute pops the round DEPTH earlier (a depth-2 ring left
// the read no slack: the issue sat on the critical path every round). At its turn it reserves the round's slot like
// every receiver and multicasts staging -> slot, the payload looping back into its own slot (the sender is in its
// line's rectangle); the send fences its writes, so staging is free on return.
// Issue pacing (WINDOW): a turn's reads go out in K-row chunks spread evenly over the WINDOW rounds before it, one
// chunk at the start of each round, before this RISC waits for that round's slot (compute holds it for most of a round,
// so the chunk hides there); round 0 is issued alone, at round 0. In steady state a line then has about one K-block of
// reads issued per round -- what it consumes -- and the soonest rounds are never queued behind later ones. Measured on
// Qwen3.8 M = 512 (B: 240 bfp4 tile reads per K-block at ~35 RISC cycles each, the whole walk ~87 % of DRAM bandwidth):
// issuing every turn as soon as staging allowed put the whole walk's operand on the wire at once (round 0 landed after
// ~40 us, round 1 after ~29); issuing a whole turn one round ahead delayed that round's ack by the ~6 us issue.
// Chunk reads carry transaction id TRID and are retired by it alone, at the send.
// Injector stagger (Refinement 4, host R1A_LINE_STAGGER): every core of a line walks round r as virtual round r + off,
// `off` the same on the whole line (its index among the parallel lines), so round r's injectors form a diagonal over
// the grid instead of one physical row / column whose DRAM reads and multicasts share the same NoC links. The rotating
// channel only maps a round to its sender (round % span), so a line-wide offset is consistent; off = 0 is the plain
// rotation.
//
// Contract: the operand CB is exactly DEPTH K-blocks of BLOCK_TILES pages and this RISC is its only producer; rounds
// are called in order 0, 1, .. total - 1; `read(r, l1, k_lo, k_hi)` issues K rows [k_lo, k_hi) of round r's K-block
// (K_ROWS nominal rows; the functor skips rows past a ragged K-block's valid width) into the slot-shaped buffer `l1`.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

// walk_delivery_exposure attribution zones (ABLATE_DEFINES=WDE_ZONES): per-round waits, split by cause.
#ifdef WDE_ZONES
#define WDE_Z(n) MaybeDeviceZoneScope(n)
#else
#define WDE_Z(n)
#endif

#ifndef GM_LINE_SERIAL_HEAD
#define GM_LINE_SERIAL_HEAD 0
#endif
#ifndef GM_LINE_DEFER_START
#define GM_LINE_DEFER_START 0
#endif
#ifndef GM_LINE_DEFER_ONLY_NEXT
#define GM_LINE_DEFER_ONLY_NEXT 0
#endif

namespace gm_line {

template <
    uint32_t CB,
    uint32_t BLOCK_TILES,
    uint32_t BLOCK_BYTES,
    uint32_t DEPTH,
    uint32_t SPAN,
    uint32_t TRID,
    uint32_t K_ROWS,
    uint32_t WINDOW,
    uint32_t STARTUP_SHARE = 1>
class Stream {
public:
    static_assert(DEPTH >= 1 && SPAN >= 1 && TRID >= 1 && K_ROWS >= 1 && WINDOW >= 1);

    // `phase`: this core's first turn (< SPAN), or SPAN when it never sends.
    // `off`: the line's virtual round offset (injector stagger), the same on every core of the line.
    FORCE_INLINE Stream(uint32_t total, uint32_t phase, uint32_t stage_l1, uint32_t off = 0) :
        ring_base_(total != 0 ? get_write_ptr(CB) : 0),
        stage_(stage_l1),
        total_(total),
        off_(off),
        pending_(phase < SPAN ? phase : total),
        t0_(get_timestamp_32b()) {}

    FORCE_INLINE uint32_t slot(uint32_t r) const { return ring_base_ + (r % DEPTH) * BLOCK_BYTES; }

    // One round (the next one): send it on this core's turn, else ack the reserved slot and wait for it.
    template <typename Sender, typename Receiver, typename ReadFn>
    FORCE_INLINE void round(Noc noc, Sender& sender, Receiver& receiver, ReadFn& read, uint32_t bytes) {
        const uint32_t r = seq_++;
#ifdef GM_ABLATE_DM
        // Perf tooling (/perf-measure): the line's reads and multicasts are stubbed (reserve / push only).
        cb_reserve_back(CB, BLOCK_TILES);
        cb_push_back(CB, BLOCK_TILES);
#ifdef WDE_SELF_COPY
        {
            // attribution: an L1 -> L1 self copy of half the round's payload through this RISC's NoC (bytes / 2 read +
            // bytes / 2 written in this core's L1): the L1 traffic of a delivery without any multicast or DRAM.
            WDE_Z("l_self");
            const uint64_t dst = get_noc_addr(my_x[noc_index], my_y[noc_index], stage_ + bytes / 2);
            noc_async_write(stage_, dst, bytes / 2);
            noc_async_write_barrier();
        }
#endif
#ifdef WDE_SELF_READ
        {
            // attribution: the same bytes as WDE_SELF_COPY moved by a NoC READ (request + read response into L1).
            WDE_Z("l_selfr");
            const uint64_t src = get_noc_addr(my_x[noc_index], my_y[noc_index], stage_);
            noc_async_read(src, stage_ + bytes / 2, bytes / 2);
            noc_async_read_barrier();
        }
#endif
#ifdef WDE_POLL_ITERS
        {
            // attribution: an L1 semaphore-style spin (volatile L1 loads) of the length a receiver polls per round.
            WDE_Z("l_poll");
            volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage_);
            uint32_t acc = 0;
            for (uint32_t i = 0; i < WDE_POLL_ITERS; ++i) {
                acc += *w;
            }
            asm volatile("" ::"r"(acc));
        }
#endif
        return;
#endif
        // walk_delivery_exposure (GM_LINE_SERIAL_HEAD = H, host R1A_LINE_SERIAL_HEAD): the first H rounds are issued
        // serially -- at call r < H only round r's own injector issues (its whole turn, on the turn), so round r's
        // DRAM read never shares the DRAM with the later turns' reads; the windowed pacing starts at call H (with
        // the STARTUP_SHARE carve-out there). A core makes call r only after it received round r - 1, so in the
        // head round r's read starts when round r - 1 has landed. H = 0 is the plain windowed issue.
        const uint32_t window = r < GM_LINE_SERIAL_HEAD ? 0 : WINDOW;
        // GM_LINE_DEFER_ONLY_NEXT: at round 0 only round 1's injector issues (its whole turn, deferred); the later
        // turns start at round 1 (the windowed pacing), so the DRAM serves round 0, then round 1, then the rest.
        const uint32_t w0 = (GM_LINE_DEFER_ONLY_NEXT != 0 && r == 0) ? 1 : window;
        const bool due = pending_ < total_ && done_ < K_ROWS && pending_ - r <= w0;
        // walk_delivery_exposure (GM_LINE_DEFER_START = D cycles, host R1A_LINE_DEFER_START): at round 0 a core that
        // is NOT round 0's injector holds its startup share of a later turn back until D cycles after its kernel
        // started (it acks round 0 first and issues the share from inside the round-0 wait), so every line's round-0
        // reads reach the DRAM queues ahead of the later turns' reads instead of interleaved with them. 0 = off.
        const bool defer = GM_LINE_DEFER_START != 0 && r == 0 && pending_ != r && due;
        if (due && !defer) {
            share(noc, read, r);
        }
        {
            WDE_Z("l_res");
            cb_reserve_back(CB, BLOCK_TILES);
        }
#if defined(GM_LINE_ACK_DELAY) && defined(COMPILE_FOR_NCRISC)
        // walk_delivery_exposure (GM_LINE_ACK_DELAY = D cycles, the B column line on the reader only): from round
        // GM_LINE_ACK_DELAY_FROM on, a B receiver (and the B injector) waits D cycles after its slot frees before it
        // acks / sends, so the B multicast lands after the A row multicast instead of at the same time.
        if (r >= GM_LINE_ACK_DELAY_FROM) {
            const uint32_t t = get_timestamp_32b();
            while (get_timestamp_32b() - t < GM_LINE_ACK_DELAY) {
            }
        }
#endif
        if (r == pending_) {
#ifdef WDE_ZONES
            {
                WDE_Z("l_rdb");
                dataflow_kernel_lib::async_read_barrier_with_trid(noc, TRID);
            }
            {
                WDE_Z("l_snd");
#if defined(WDE_SMALL_MC) || (defined(WDE_SMALL_MC_A) && defined(COMPILE_FOR_BRISC)) || \
    (defined(WDE_SMALL_MC_B) && defined(COMPILE_FOR_NCRISC))
                sender->send(stage_, slot(r), 64);  // attribution: the payload stubbed, the handshake kept
#else
                sender->send(stage_, slot(r), bytes);
#endif
            }
#else
            {
                MaybeDeviceZoneScope("line_send");
                dataflow_kernel_lib::async_read_barrier_with_trid(noc, TRID);
                sender->send(stage_, slot(r), bytes);
            }
#endif
            cb_push_back(CB, BLOCK_TILES);
            pending_ += SPAN;
            done_ = 0;  // staging is free again
        } else {
#ifdef WDE_ZONES
            WDE_Z("l_rcv");
#else
            MaybeDeviceZoneScope("line_recv");
#endif
#if GM_LINE_DEFER_START
            if (defer) {
                receiver->ack(r + off_);
                bool issued = false;
                while (!receiver->ready(r + off_)) {
                    if (!issued && get_timestamp_32b() - t0_ >= GM_LINE_DEFER_START) {
                        share(noc, read, r);
                        issued = true;
                    }
                }
                receiver->wait(r + off_);
                if (!issued) {
                    share(noc, read, r);
                }
            } else {
                receiver->receive(r + off_);
            }
#else
            receiver->receive(r + off_);
#endif
            cb_push_back(CB, BLOCK_TILES);
        }
    }

private:
    // Call r's share of the pending turn: the rest over the rounds left before it (all of it on the turn). At the
    // first windowed call a later turn takes only the share it would over one more round, so round 0's own read is
    // not queued behind whole later turns (STARTUP_SHARE).
    template <typename ReadFn>
    FORCE_INLINE void share(Noc noc, ReadFn& read, uint32_t r) {
        const uint32_t rounds_left = pending_ == r || (GM_LINE_DEFER_ONLY_NEXT != 0 && r == 0)
                                         ? 1
                                         : pending_ - r + (r == GM_LINE_SERIAL_HEAD ? STARTUP_SHARE : 0);
        issue(noc, read, done_ + (K_ROWS - done_ + rounds_left - 1) / rounds_left);
    }
    template <typename ReadFn>
    FORCE_INLINE void issue(Noc noc, ReadFn& read, uint32_t k_hi) {
        MaybeDeviceZoneScope("line_issue");
        dataflow_kernel_lib::set_read_trid(noc, TRID);
        read(pending_, stage_, done_, k_hi);
        dataflow_kernel_lib::set_read_trid(noc, 0);
        done_ = k_hi;
    }

    uint32_t ring_base_;
    uint32_t stage_;
    uint32_t total_;
    uint32_t off_;
    uint32_t seq_ = 0;   // rounds walked
    uint32_t pending_;   // this core's next turn (>= seq_), or >= total_
    uint32_t done_ = 0;  // K rows of pending_ issued so far
    uint32_t t0_;        // wall clock at construction (GM_LINE_DEFER_START)
};

// walk_delivery_exposure (GM_LINE_POLL_BACKOFF = N cycles, host R1A_LINE_POLL_BACKOFF): a line receiver acks its
// slot, then checks round r's data-ready signal once every N cycles (riscv_wait spins on the wall-clock register, not
// on L1) instead of the pipe's tight L1 load loop. The DM RISCs' L1 polling during the walk (each RISC ~100 us of
// receive wait per core on Qwen wo) contends with the unpacker / packer for L1 and stretches every K-block's compute.
// The protocol is the pipe's own (gm_rx::SplitReceiver: ack = consumer_ready.up of round r's sender, wait = consume
// the flag / counter), only the polling cadence changes. SR: a gm_rx::SplitReceiver.
#ifndef GM_LINE_POLL_BACKOFF
#define GM_LINE_POLL_BACKOFF 0
#endif
template <typename SR>
struct LazyRx {
    SR sr;
    FORCE_INLINE explicit LazyRx(const Noc& noc) : sr(noc) {}
    FORCE_INLINE LazyRx* operator->() { return this; }
    FORCE_INLINE void receive(uint32_t r) {
        sr.ack(r);
        while (!sr.ready(r)) {
            if constexpr (GM_LINE_POLL_BACKOFF != 0) {
                riscv_wait(GM_LINE_POLL_BACKOFF);
            }
        }
        sr.wait(r);
    }
    FORCE_INLINE void ack(uint32_t r) { sr.ack(r); }
    FORCE_INLINE bool ready(uint32_t r) const { return sr.ready(r); }
    FORCE_INLINE void wait(uint32_t r) { sr.wait(r); }
};
struct NoLazyRx {
    FORCE_INLINE explicit NoLazyRx(const Noc&) {}
    FORCE_INLINE NoLazyRx* operator->() { return this; }
    FORCE_INLINE void receive(uint32_t) {}
    FORCE_INLINE void ack(uint32_t) {}
    FORCE_INLINE bool ready(uint32_t) const { return true; }
    FORCE_INLINE void wait(uint32_t) {}
};

// `line.round(...)` when ON (a template, so a regime without the stream never instantiates it on its absent faces).
template <bool ON, typename Line, typename Sender, typename Receiver, typename ReadFn>
FORCE_INLINE void round_if(Line& line, Noc noc, Sender& sender, Receiver& receiver, ReadFn& read, uint32_t bytes) {
    if constexpr (ON) {
        line.round(noc, sender, receiver, read, bytes);
    }
}

// This core's first turn on a rotating channel (SPAN when it never sends); `off`: the line's virtual round offset.
template <uint32_t SPAN, typename Mc>
FORCE_INLINE uint32_t first_turn(const Mc& mc, uint32_t off = 0) {
    for (uint32_t r = 0; r < SPAN; ++r) {
        if (mc.should_send(r + off)) {
            return r;
        }
    }
    return SPAN;
}

}  // namespace gm_line

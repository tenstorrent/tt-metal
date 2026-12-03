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

namespace gm_line {

// Perf 1 (tournament round 1, perf_experiments/residual_whole_block): chunked staging. A turn's K-block is cut into
// CHUNKS contiguous chunks of CU = ceil(UNITS / CHUNKS) units each (a unit is a contiguous run of `ub(r)` bytes of the
// slot: a K row of B, an M row of A), staged through NSLOT = min(SLOTS, CHUNKS) chunk-sized staging slots, and
// multicast chunk by chunk
// -- one full pipe send (handshake + payload + flag) per chunk, so every receiver calls receive() CHUNKS times per
// round. Before the turn only the first NSLOT chunks are read (paced as before); chunk c + NSLOT is read into chunk c's
// staging slot right after chunk c's send fenced (its own trid TRID + slot). Staging shrinks to NSLOT / CHUNKS of a
// K-block; the cost is the in-turn reads of the chunks past the first NSLOT (on the turn's critical path when the
// ring slot frees late). CHUNKS = SLOTS = 1 is the original stream exactly (bytes sent as given, one send).
// The host picks CHUNKS (Blocking.line_chunks, S5): 2 when the halved staging buys residual rows, else 1 (where the
// whole residual already fits, chunking only costs the walk: klein to_out +2.6 %, Qwen w_down +2.4 %, measured).
template <
    uint32_t CB,
    uint32_t BLOCK_TILES,
    uint32_t BLOCK_BYTES,
    uint32_t DEPTH,
    uint32_t SPAN,
    uint32_t TRID,
    uint32_t K_ROWS,
    uint32_t WINDOW,
    uint32_t STARTUP_SHARE = 1,
    uint32_t CHUNKS = 1,
    uint32_t SLOTS = 1>
class Stream {
public:
    static_assert(DEPTH >= 1 && SPAN >= 1 && TRID >= 1 && K_ROWS >= 1 && WINDOW >= 1);
    static_assert(CHUNKS >= 1 && CHUNKS <= K_ROWS && SLOTS >= 1);
    static constexpr uint32_t CU = (K_ROWS + CHUNKS - 1) / CHUNKS;              // units per chunk
    static constexpr uint32_t NCH = (K_ROWS + CU - 1) / CU;                     // chunks actually used
    static constexpr uint32_t NSLOT = SLOTS < NCH ? SLOTS : NCH;                // staging slots
    static constexpr uint32_t PRE = NSLOT * CU < K_ROWS ? NSLOT * CU : K_ROWS;  // units readable before the turn
    static constexpr uint32_t SLOT_BYTES = (BLOCK_BYTES / K_ROWS) * CU;         // one staging slot (nominal unit bytes)
    static_assert(TRID + NSLOT - 1 <= 2, "line trids 1, 2");

    // `phase`: this core's first turn (< SPAN), or SPAN when it never sends.
    // `off`: the line's virtual round offset (injector stagger), the same on every core of the line.
    FORCE_INLINE Stream(uint32_t total, uint32_t phase, uint32_t stage_l1, uint32_t off = 0) :
        ring_base_(total != 0 ? get_write_ptr(CB) : 0),
        stage_(stage_l1),
        total_(total),
        off_(off),
        pending_(phase < SPAN ? phase : total) {}

    FORCE_INLINE uint32_t slot(uint32_t r) const { return ring_base_ + (r % DEPTH) * BLOCK_BYTES; }

    // One round (the next one): send it on this core's turn, else ack the reserved slot and wait for it.
    // `ub(r)`: round r's unit bytes (only read when CHUNKS > 1).
    template <typename Sender, typename Receiver, typename ReadFn, typename UnitBytes>
    FORCE_INLINE void round(Noc noc, Sender& sender, Receiver& receiver, ReadFn& read, uint32_t bytes, UnitBytes ub) {
        const uint32_t r = seq_++;
#ifdef GM_ABLATE_DM
        // Perf tooling (/perf-measure): the line's reads and multicasts are stubbed (reserve / push only).
        cb_reserve_back(CB, BLOCK_TILES);
        cb_push_back(CB, BLOCK_TILES);
        return;
#endif
        if (pending_ < total_ && done_ < PRE && pending_ - r <= WINDOW) {
            // This round's share of the pending turn's pre-turn units: the rest over the rounds left before it (all
            // of it on the turn). At round 0 a later turn takes only the share it would over one more round, so
            // round 0's own read is not queued behind whole later turns (STARTUP_SHARE).
            const uint32_t rounds_left = pending_ == r ? 1 : pending_ - r + (r == 0 ? STARTUP_SHARE : 0);
            issue(noc, read, ub, done_ + (PRE - done_ + rounds_left - 1) / rounds_left);
        }
        cb_reserve_back(CB, BLOCK_TILES);
        if (r == pending_) {
            {
                MaybeDeviceZoneScope("line_send");
                if constexpr (NCH == 1) {
                    dataflow_kernel_lib::async_read_barrier_with_trid(noc, TRID);
                    sender->send(stage_, slot(r), bytes);
                } else {
                    const uint32_t u = ub(r);
                    for (uint32_t c = 0; c < NCH; ++c) {
                        const uint32_t s = c % NSLOT;
                        const uint32_t lo = c * CU;
                        const uint32_t hi = lo + CU < K_ROWS ? lo + CU : K_ROWS;
                        uint32_t cb = bytes > lo * u ? bytes - lo * u : 0;
                        cb = cb < (hi - lo) * u ? cb : (hi - lo) * u;
                        if (cb == 0) {
                            cb = 32;  // a chunk past the round's valid bytes: a token payload (compute ignores it)
                        }
                        dataflow_kernel_lib::async_read_barrier_with_trid(noc, TRID + s);
                        sender->send(stage_ + s * SLOT_BYTES, slot(r) + lo * u, cb);
                        if (c + NSLOT < NCH) {
                            issue_chunk(noc, read, u, c + NSLOT, (c + NSLOT) * CU, (c + NSLOT + 1) * CU);
                        }
                    }
                }
            }
            cb_push_back(CB, BLOCK_TILES);
            pending_ += SPAN;
            done_ = 0;  // staging is free again
        } else {
            MaybeDeviceZoneScope("line_recv");
            for (uint32_t c = 0; c < NCH; ++c) {
                receiver->receive(r + off_);
            }
            cb_push_back(CB, BLOCK_TILES);
        }
    }

private:
    // Units [lo, hi) (within chunk c) of the pending turn into chunk c's staging slot, under its trid.
    template <typename ReadFn>
    FORCE_INLINE void issue_chunk(Noc noc, ReadFn& read, uint32_t u, uint32_t c, uint32_t lo, uint32_t hi) {
        hi = hi < K_ROWS ? hi : K_ROWS;
        if (lo >= hi) {
            return;
        }
        const uint32_t s = c % NSLOT;
        dataflow_kernel_lib::set_read_trid(noc, TRID + s);
        // A slot-shaped virtual base: unit v lands at stage slot s + (v - c * CU) * u.
        read(pending_, stage_ + s * SLOT_BYTES - c * CU * u, lo, hi);
        dataflow_kernel_lib::set_read_trid(noc, 0);
    }

    template <typename ReadFn, typename UnitBytes>
    FORCE_INLINE void issue(Noc noc, ReadFn& read, UnitBytes ub, uint32_t k_hi) {
        MaybeDeviceZoneScope("line_issue");
        if constexpr (NCH == 1) {
            dataflow_kernel_lib::set_read_trid(noc, TRID);
            read(pending_, stage_, done_, k_hi);
            dataflow_kernel_lib::set_read_trid(noc, 0);
        } else {
            const uint32_t u = ub(pending_);
            for (uint32_t c = done_ / CU; c * CU < k_hi; ++c) {
                const uint32_t lo = done_ > c * CU ? done_ : c * CU;
                const uint32_t hi = k_hi < (c + 1) * CU ? k_hi : (c + 1) * CU;
                issue_chunk(noc, read, u, c, lo, hi);
            }
        }
        done_ = k_hi;
    }

    uint32_t ring_base_;
    uint32_t stage_;
    uint32_t total_;
    uint32_t off_;
    uint32_t seq_ = 0;   // rounds walked
    uint32_t pending_;   // this core's next turn (>= seq_), or >= total_
    uint32_t done_ = 0;  // units of pending_ issued so far (before the turn: < PRE)
};

// `line.round(...)` when ON (a template, so a regime without the stream never instantiates it on its absent faces).
struct NoUnitBytes {
    FORCE_INLINE uint32_t operator()(uint32_t) const { return 0; }
};
template <bool ON, typename Line, typename Sender, typename Receiver, typename ReadFn, typename UnitBytes = NoUnitBytes>
FORCE_INLINE void round_if(
    Line& line, Noc noc, Sender& sender, Receiver& receiver, ReadFn& read, uint32_t bytes, UnitBytes ub = {}) {
    if constexpr (ON) {
        line.round(noc, sender, receiver, read, bytes, ub);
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

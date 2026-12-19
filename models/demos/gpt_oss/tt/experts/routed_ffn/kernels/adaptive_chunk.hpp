// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Runtime chunk-size picker, shared by the reader, writer, and compute kernels.
//
// The kernel reads this expert's actual token count device-side and picks
// chunk_M_tiles (hence per_core_M = chunk_M_tiles / GRID_Y and num_chunks)
// FROM THAT COUNT — the adaptive per_core_M work that used to be sized on the
// host from an `expected_tokens` argument now happens at runtime, so no caller
// has to know the token count in advance.
//
// CBs are sized on the host to the MAX chunk, passed in as `max_chunk`
// (= per_core_M_max * kGridY: the factory requests per_core_M 4, widens it to 8
// only where the avoided weight traffic pays for it, and its L1 guard may lower
// it). The picker never returns more than `max_chunk`, so the runtime
// per_core_M always fits the allocated CBs; a smaller pick simply uses fewer of
// the reserved tiles and shrinks every M-dimension loop.
//
// The three kernels MUST derive identical chunk_M_tiles / per_core_M / chunk
// counts from the same count, or the reader/compute/writer disagree on the row
// mapping and FFN output lands on the wrong token rows. This is the single
// source of truth. Pure integer arithmetic (no NoC/CB/reg APIs) so the header
// is valid in BRISC, NCRISC, and TRISC translation units alike.
namespace adaptive_chunk {

// M-row cores; a chunk spans per_core_M * kGridY tile-rows. The program factory defines UNIFIED_RE_GRID_Y when its
// grid (an expert group's) is not 8 rows tall.
#ifndef UNIFIED_RE_GRID_Y
#define UNIFIED_RE_GRID_Y 8
#endif
constexpr uint32_t kGridY = UNIFIED_RE_GRID_Y;

// Row-major x, tilized once per M-row: how many gate/up K-blocks ahead of its matmul an
// owner core tilizes (it tilizes block kb + kXTilizeLookahead before MACing kb). The
// reader and compute must agree on it. 2 measured slower than 1 at ISL 384/512 and no
// better below. Must stay below the owner rotation period minus 2 so a core never
// holds two of its own blocks in its single-slot x staging.
constexpr uint32_t kXTilizeLookahead = 1;

// Owner rotation for row-major x, tilized once per M-row. The weight (in1) sender of
// column gx sits on row gx % kGridY; an owner on that core would run its x multicast
// handshake ahead of the column's gate read every block it owns, stalling the column.
// So each M-row rotates ownership only over its NON-weight-sender columns: block b is
// owned by the (b % period)-th such column. Pure arithmetic, shared by the reader and
// (through host-computed slots) the compute kernel; the host mirrors the rule.
inline bool x_owner_eligible(uint32_t gx, uint32_t gy) { return (gx % kGridY) != gy; }
inline uint32_t x_owner_period(uint32_t grid_x, uint32_t gy) {
    uint32_t n = 0;
    for (uint32_t c = 0; c < grid_x; ++c) {
        n += x_owner_eligible(c, gy) ? 1u : 0u;
    }
    return n;
}
// Column of the owner of gate/up K-block b in M-row gy.
inline uint32_t x_owner_col(uint32_t b, uint32_t grid_x, uint32_t gy, uint32_t period) {
    uint32_t slot = b % period;
    for (uint32_t c = 0; c < grid_x; ++c) {
        if (x_owner_eligible(c, gy)) {
            if (slot == 0) {
                return c;
            }
            --slot;
        }
    }
    return 0;
}

// Chunk layout for `count_tiles` tile-rows, given the CB-sized maximum chunk
// `max_chunk` (= per_core_M_max * kGridY): a run of FULL chunks of max_chunk,
// then ONE tail chunk sized down to the remainder. This minimizes the chunk
// count (each chunk re-reads the full gate/up/down weights, the DRAM bottleneck)
// AND minimizes phantom M-work (the tail covers only the leftover rows), so
// per_core_M adapts to the actual token count per chunk with essentially no
// wasted rows — e.g. with max_chunk 64, 160 tiles -> 64 + 64 + 32
// (per_core_M 8,8,4), 3 chunks, zero phantom.
//
// CRITICAL — per_core_M BOUNDS WORK, IT DOES NOT SIZE CB BLOCKS.
//
// per_core_M is free to differ per expert and per chunk (that is the whole point:
// each expert gets the chunk shape its own token count deserves). It bounds MACs,
// tilize strips, DRAM reads, multicast payloads and emitted output rows.
//
// It must NOT size any circular-buffer block. cb_push_back / cb_pop_front wrap the
// FIFO pointer only when it lands EXACTLY on fifo_limit:
//
//     fifo_wr_ptr += num_words;
//     // this will basically reset fifo_wr_ptr to fifo_addr -- no other wrap is legal
//     ASSERT(fifo_wr_ptr <= fifo_limit);
//     if (fifo_wr_ptr == fifo_limit) { fifo_wr_ptr -= fifo_size; }
//                                              (tt_metal/hw/inc/api/dataflow/dataflow_api.h)
//
// A block size that changes between pushes leaves the pointer at an offset the
// next (larger) block does not divide; that push OVERSHOOTS fifo_limit, the
// equality fails, the wrap is skipped, the ASSERT is a no-op in release, and the
// CB pointer then runs away into neighbouring L1 for the rest of the kernel.
//
// Under the retired one-program-per-expert design this was invisible: every expert
// launched its own program, so the pointers restarted at fifo_addr and only the
// within-expert full-chunks-then-tail order mattered (and that order happens to
// realign). ONE program looping over all local experts carries the pointers over,
// so a per-expert block size corrupts L1 — e.g. on cb_activated (ring = 8 blocks at
// per_core_M=1, one push per chunk) a run of per_core_M=1 experts leaves the
// pointer at 3, and a following per_core_M=2 expert pushes 3 -> 5 -> 7 -> 9, which
// never equals 8.
//
// So the reader/compute kernels reserve/push/wait/pop a CONSTANT compile-time-max
// block on cb_x_rm, cb_in0_x, cb_gate_intermed, cb_activated and cb_mm_partials_*,
// and settle the runtime remainder with O(1) pointer-only bumps. This is the same
// pattern cb_in0_down_full and cb_out already use. The adaptive win is untouched:
// no MAC, tilize, DRAM read or multicast byte is spent on the padded rows.
//
// The tail per_core_M is therefore free to be ANY value in [1, per_core_M_max]:
// it bounds work only, and each CB still moves its whole constant block (the
// runtime remainder arrives as a pointer-only pad). The host asserts every ring
// is a whole number of the granule its kernels push, which is the property the
// FIFO wrap actually depends on.

// Clamp a DEVICE-PROVIDED token-tile count to what this expert can actually
// hold: its region (`m_tiles_full` tile-rows), and — as a backstop — the chunk
// loop the program was built for (`num_chunks_max` chunks of `max_chunk`).
//
// counts[] is produced on device (dispatch) and is never host-validated, so an
// over-capacity entry must not be allowed to drive the chunk loop past
// num_chunks_max: the CBs and the num_chunks compile-time arg are sized to that
// bound. ASSERT is a no-op unless watcher / lightweight kernel
// asserts are enabled, so the bound has to be enforced by arithmetic to hold in
// Release builds — the kernels ASSERT on top of it to still fail loudly in
// debug builds.
//
// Clamping the COUNT (not the chunk index) is what keeps the three kernels in
// lockstep: reader, compute and writer all derive effective_chunks, per_core_M
// and their row-validity guards from this same value, so they agree on the row
// mapping and the excess rows are uniformly dropped rather than emitted at the
// wrong offsets.
inline uint32_t clamp_count_tiles(
    uint32_t count_tiles, uint32_t max_chunk, uint32_t num_chunks_max, uint32_t m_tiles_full) {
    // Two independent caps; the tighter one wins.
    //   * m_tiles_full  - this expert's region is only this many tile-rows, so a
    //     larger count is bogus. Rows past it are dropped downstream anyway (the
    //     reader zero-fills past M_bound, the writer guards row < M_tiles_full), so
    //     without this cap an over-capacity count only bought wasted chunks.
    //   * num_chunks_max * max_chunk - the chunk-loop bound the CBs and the
    //     num_chunks compile-time arg were sized for.
    // m_tiles_full is normally much the tighter of the two: num_chunks_max is
    // ceil(m_tiles_full / min_chunk) with min_chunk <= max_chunk, so the loop cap
    // sits at roughly (max_chunk / min_chunk) * m_tiles_full. Both are kept so
    // neither bound can be violated if that host-side derivation ever changes.
    const uint32_t loop_cap = num_chunks_max * max_chunk;
    const uint32_t cap = (m_tiles_full < loop_cap) ? m_tiles_full : loop_cap;
    return (count_tiles < cap) ? count_tiles : cap;
}

// Active-token band, applied to the RAW token count before it becomes tiles.
//
// A hybrid dispatch runs this op and moe_fused_swiglu over the SAME counts vector and
// splits the experts by load: each op is given the band it is faster on and drops the
// rest. Dropping is spelled as count 0 because that is already the uniform skip every
// kernel agrees on -- effective_chunks becomes 0 and the expert costs no CB traffic, no
// collective and no semaphore. Applied to tokens, not tiles: a tile-granular bound
// cannot separate 300 from 320.
inline uint32_t count_in_band(uint32_t count_value, uint32_t min_tokens, uint32_t max_tokens) {
    return (count_value < min_tokens || count_value > max_tokens) ? 0u : count_value;
}

// Expert groups (EXPERT_GROUPS = NG): the local experts group `group` runs, in run order; returns how many. Every
// RISC of every core computes the same assignment from the device token counts: the experts in decreasing cost (ties:
// lower local id) each go to the group with the least cost so far (the first such group on ties). A round-robin
// split (experts g, g + NG, ...) left one of two groups ~7-15% longer than the other on skewed loads.
// Cost: an expert's tile-rows plus kExpertFixedTiles for its fixed work (one ~45 us expert costs as much as ~16
// tile-rows of 2 x 12x5 groups); an empty expert costs 1.
inline constexpr uint32_t kExpertFixedTiles = 16;
// Row weights (URX_ROW_WEIGHTS, program.py sets it under env URX_ROW_WEIGHTS=1; default off): per-geometry fixed cost
// and per-group-row slowness (x16) for the static assignment. Light-load 2-row groups pay ~3-4 tile-rows of fixed work
// per expert (not 16), and on a 10-row grid the top group rows run slower while every group is busy (NoC/DRAM
// arbitration), so they get proportionally less work. Each expert still runs whole on one group, so the output is
// bit-identical; only the run time changes. Without the define every weight is 16 and the fixed cost 16, which picks
// the same groups as the unweighted least-load rule.
#ifdef URX_ROW_WEIGHTS
#define URX_FIXED_LIGHT 4
#define URX_ROWW_LIGHT 28, 25, 20, 17, 16
#define URX_ROWW_TALL 19, 16
#endif
#ifndef URX_FIXED_LIGHT
#define URX_FIXED_LIGHT 16
#endif
#ifndef URX_ROWW_LIGHT
#define URX_ROWW_LIGHT 16, 16, 16, 16, 16
#endif
#ifndef URX_ROWW_TALL
#define URX_ROWW_TALL 16, 16
#endif
inline constexpr uint32_t kGridRows = 10;  // Blackhole worker rows the factory stacks groups over
inline constexpr uint32_t kGroupRows = (kGridY >= 1 && kGridY <= kGridRows) ? kGridRows / kGridY : 1;
inline constexpr uint32_t kFixedTiles = kGridY == 2 ? URX_FIXED_LIGHT : kExpertFixedTiles;
inline uint32_t group_row_weight(uint32_t g, uint32_t NG) {
    // groups are numbered row-major: g = row * NGX + col, NGX = NG / rows (when it divides)
    const uint32_t rows = (NG % kGroupRows == 0) ? kGroupRows : NG;
    const uint32_t ngx = NG / rows;
    const uint32_t row = g / (ngx ? ngx : 1);
    if (kGridY == 2 && rows == 5) {
        constexpr uint32_t w[5] = {URX_ROWW_LIGHT};
        return w[row < 5 ? row : 4];
    }
    if (rows == 2) {
        constexpr uint32_t w[2] = {URX_ROWW_TALL};
        return w[row < 2 ? row : 1];
    }
    return 16;
}
// Local expert ids are kept as uint8_t (run-order arrays on the RISC stack); the host caps experts_per_chip to match
// (MAX_LOCAL_EXPERTS).
inline constexpr uint32_t kMaxLocalExperts = 256;
template <uint32_t E, uint32_t NG, typename P>
inline uint32_t group_experts(
    P counts, P idx, uint32_t min_tokens, uint32_t max_tokens, uint32_t group, uint8_t (&order)[E]) {
    static_assert(E <= kMaxLocalExperts, "local expert ids must fit uint8_t");
    uint32_t cost[E];
    uint8_t sorted[E];
    for (uint32_t e = 0; e < E; ++e) {
        const uint32_t tiles = (count_in_band(counts[idx[e]], min_tokens, max_tokens) + 31) / 32;
        cost[e] = tiles ? tiles + kFixedTiles : 1u;
        sorted[e] = static_cast<uint8_t>(e);
    }
    // Insertion sort by decreasing cost; stable, so equal costs keep increasing local id.
    for (uint32_t i = 1; i < E; ++i) {
        const uint8_t v = sorted[i];
        uint32_t j = i;
        while (j > 0 && cost[sorted[j - 1]] < cost[v]) {
            sorted[j] = sorted[j - 1];
            --j;
        }
        sorted[j] = v;
    }
    uint32_t load[NG];
    uint32_t wgt[NG];
    for (uint32_t g = 0; g < NG; ++g) {
        load[g] = 0;
        wgt[g] = group_row_weight(g, NG);
    }
    uint32_t n = 0;
    for (uint32_t i = 0; i < E; ++i) {
        // the group that would finish this expert first (weighted finish time; ties: lowest group)
        const uint32_t c = cost[sorted[i]];
        uint32_t g = 0;
        uint32_t best = (load[0] + c) * wgt[0];
        for (uint32_t h = 1; h < NG; ++h) {
            const uint32_t f = (load[h] + c) * wgt[h];
            if (f < best) {
                best = f;
                g = h;
            }
        }
        load[g] += c;
        if (g == group) {
            order[n++] = sorted[i];
        }
    }
    return n;
}

// Number of chunks for `count_tiles`: full chunks of max_chunk + one tail chunk.
inline uint32_t num_chunks(uint32_t count_tiles, uint32_t max_chunk) {
    if (count_tiles < 1) {
        return 0;
    }
    const uint32_t num_full = count_tiles / max_chunk;
    const uint32_t tail = count_tiles - num_full * max_chunk;
    return num_full + ((tail > 0) ? 1u : 0u);
}

// per_core_M for chunk index `c`: per_core_M_max for the full chunks; for the
// tail chunk, exactly the rows/core needed to cover the tail tiles, so no MAC,
// DRAM read or multicast byte is spent on a row the tail does not hold.
inline uint32_t per_core_M_for_chunk(uint32_t c, uint32_t count_tiles, uint32_t max_chunk) {
    const uint32_t per_core_M_max = max_chunk / kGridY;
    const uint32_t num_full = count_tiles / max_chunk;
    if (c < num_full) {
        return per_core_M_max;
    }
    const uint32_t tail = count_tiles - num_full * max_chunk;  // > 0 for the tail chunk
    uint32_t need = (tail + kGridY - 1) / kGridY;              // min rows/core to cover the tail
    if (need < 1) {
        need = 1;
    }
    return (need < per_core_M_max) ? need : per_core_M_max;
}

}  // namespace adaptive_chunk

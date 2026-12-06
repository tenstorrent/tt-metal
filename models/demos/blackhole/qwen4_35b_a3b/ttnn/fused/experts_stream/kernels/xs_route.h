// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Device-side routing decode for the stream path (K2a rung R-A1): the ids page [A, e_0 .. e_{A-1}] and the per-row
// scale rows that the host used to build (``stream_routing``) are decoded from moe_front's idx / scores shards ([rows,
// 8] uint16 / bf16 row-major in the L1 of the drain core) by every reader and writer core itself: no producer program,
// no cross-core sync (program-boundary ordering: moe_front finished before this program starts), the two RISCs of a
// core run the same pure function on the same bytes and so agree on A and the order.
//
// Semantics = ``stream_routing`` exactly (kernels and host are bit-compared by the bench):
//   * pick (t, k) with t < kRows is a LOCAL pick when 0 <= idx - local_lo < kLocal and its bf16 score is non-zero
//     (``S[e, t] != 0`` on the host; -0 and +0 both count as zero, NaN as non-zero),
//   * active = the distinct local experts of the local picks, ascending; none: A = 1, expert 0, all-zero scores,
//   * the score of (slot of e, row t) = the pick's score bits (the top-8 of a row is distinct, so there is no sum).
// A <= kLocal <= XS_MAX_ACTIVE: no clamp is needed.
//
// Scratch (one cb page of kPageBytes, the ids page is what the readers / writers already index):
//   +0    ids page  uint16 [A, e_0 ..]   (kIdsBytes)
//   +256  raw idx   uint16 [kRows, 8]     (read from the drain core)
//   +768  raw score uint16 [kRows, 8]
//   +1280 rank      uint8  [kLocal]     (slot of an active expert)

#pragma once

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

namespace xs_route {

constexpr uint32_t kIdsBytes = 256;
constexpr uint32_t kRawIdx = 256;
constexpr uint32_t kRawScores = 768;
constexpr uint32_t kRank = 1280;
constexpr uint32_t kPageBytes = 1536;
constexpr uint32_t kPicks = 8;  // the router's top-8

// Start the two remote reads of the first kRows rows (16 B each) of the drain core's idx / scores shards. Complete them
// with noc_async_read_barrier() before decode().
template <uint32_t kRows>
inline void issue(uint32_t scratch, uint32_t drain_x, uint32_t drain_y, uint32_t idx_addr, uint32_t scores_addr) {
    constexpr uint32_t bytes = kRows * kPicks * 2;
    noc_async_read(get_noc_addr(drain_x, drain_y, idx_addr), scratch + kRawIdx, bytes);
    noc_async_read(get_noc_addr(drain_x, drain_y, scores_addr), scratch + kRawScores, bytes);
}

// Build the ids page (and rank) from the raw rows. Returns A.
template <uint32_t kRows, uint32_t kLocal>
inline uint32_t decode(uint32_t scratch, uint32_t local_lo) {
    static_assert(kLocal <= 64, "the active set is a 64-bit mask");
    volatile tt_l1_ptr uint16_t* gi = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch + kRawIdx);
    volatile tt_l1_ptr uint16_t* gs = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch + kRawScores);
    volatile tt_l1_ptr uint16_t* ids = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch);
    volatile tt_l1_ptr uint8_t* rank = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(scratch + kRank);
    uint32_t lo = 0, hi = 0;
    for (uint32_t i = 0; i < kRows * kPicks; ++i) {
        const uint32_t l = static_cast<uint32_t>(gi[i]) - local_lo;  // below local_lo: wraps to a huge value
        if (l < kLocal && (gs[i] & 0x7FFF) != 0) {
            if (l < 32) {
                lo |= 1u << l;
            } else {
                hi |= 1u << (l - 32);
            }
        }
    }
    uint32_t a = 0;
    for (uint32_t e = 0; e < kLocal; ++e) {
        if ((e < 32 ? (lo >> e) : (hi >> (e - 32))) & 1) {
            ids[1 + a] = e;
            rank[e] = a;
            ++a;
        }
    }
    if (a == 0) {  // nothing local: one expert (0) with zero scores, as the host
        ids[1] = 0;
        a = 1;
    }
    ids[0] = a;
    return a;
}

// Zero the kRows weights of each of the A scale rows (score_row_bytes apart from `scr`) and drop every local pick's
// score into its (slot, row). Needs the rank table of decode() and the raw rows.
template <uint32_t kRows, uint32_t kLocal>
inline void fill_scores(uint32_t scratch, uint32_t local_lo, uint32_t scr, uint32_t score_row_bytes, uint32_t a) {
    volatile tt_l1_ptr uint16_t* gi = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch + kRawIdx);
    volatile tt_l1_ptr uint16_t* gs = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch + kRawScores);
    volatile tt_l1_ptr uint8_t* rank = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(scratch + kRank);
    for (uint32_t j = 0; j < a; ++j) {
        volatile tt_l1_ptr uint16_t* row = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr + j * score_row_bytes);
        for (uint32_t r = 0; r < kRows; ++r) {
            row[r] = 0;
        }
    }
    for (uint32_t t = 0; t < kRows; ++t) {
        for (uint32_t k = 0; k < kPicks; ++k) {
            const uint32_t l = static_cast<uint32_t>(gi[t * kPicks + k]) - local_lo;
            const uint32_t s = gs[t * kPicks + k];
            if (l < kLocal && (s & 0x7FFF) != 0) {
                reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr + rank[l] * score_row_bytes)[t] = s;
            }
        }
    }
}

}  // namespace xs_route

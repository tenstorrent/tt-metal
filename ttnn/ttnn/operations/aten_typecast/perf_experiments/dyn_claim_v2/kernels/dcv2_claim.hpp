// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// dyn_claim_v2 — the dynamic-block pieces shared by the reader and the writer.
//
// A pool is a range [start, end) of positions in one bank group's page order (the op's PageWalk order: position q of
// group g is page (q / group) * nb + g * group + q % group, nb = group + skip). Contiguous regime: group = nb, one
// group, so position q is page q. A claimed block is a run of pages from one position: Run walks it exactly as the
// op's PageWalk walks a segment, so the reader and the writer visit the identical pages.
//
// Control messages (16 B CB pages):
//   reader -> writer  (cb_ctrl_w), one per dynamic block: {page, run_pos, count}; count == 0 ends the stream.
//   reader -> compute (cb_ctrl_c), one per claimed chunk:  {blocks};              blocks == 0 ends the stream.
// Both streams exist only when the core has a pool (runtime arg); an empty pool is the op's static program.
//
// Self-validating slots. cb_push_back publishes through a stream REGISTER while the message is written to L1 with
// ordinary stores, so a consumer that polls the CB can see the push before the message lands and read the slot's
// previous content: the last launch's message, often a terminator. A writer that read a stale count of 0 exited
// early and left one dynamic block unwritten (about 1 launch in 300-800 at 2 tiles per core; test_dcv2_stress,
// results/stress_stress1.json, stress_stress2.json). So the reader sets every slot's key word to CTRL_INVALID at the
// start of its dynamic phase (same-hart stores land in program order, and the first real message follows by >= one
// claim round trip), writes a message's other words before its key word, and each consumer re-reads the key word
// after a fence until it is not CTRL_INVALID. Key word: count (msg[2]) for the writer, blocks (msg[0]) for compute.

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace dcv2 {

constexpr uint32_t CTRL_PAGE_BYTES = 16;
constexpr uint32_t CTRL_INVALID = 0xFFFFFFFFu;  // never a page / block count

// Blackhole's RISC L1 read cache is invalidated by `fence`; the memory clobber also keeps the compiler from moving
// loads across it (invalidate_l1_cache() is a bare asm("fence") with no clobber).
FORCE_INLINE void l1_fence() { asm volatile("fence" ::: "memory"); }
constexpr uint32_t POOL_WORDS = 6;  // counter_x, counter_y (virtual NoC coords), group, start, end, chunk (pages)

template <uint32_t group, uint32_t skip>
struct Run {
    uint32_t page;
    uint32_t run_pos;
    FORCE_INLINE uint32_t next() {
        const uint32_t p = page;
        ++page;
        if constexpr (skip != 0) {
            if (++run_pos == group) {
                run_pos = 0;
                page += skip;
            }
        }
        return p;
    }
};

// Position q of group g -> its first page and run position.
template <uint32_t group, uint32_t skip>
FORCE_INLINE Run<group, skip> run_at(uint32_t g, uint32_t q) {
    constexpr uint32_t nb = group + skip;
    if constexpr (skip == 0) {
        return Run<group, skip>{g * group + q, 0};  // contiguous: no division
    } else {
        return Run<group, skip>{(q / group) * nb + g * group + q % group, q % group};
    }
}

}  // namespace dcv2

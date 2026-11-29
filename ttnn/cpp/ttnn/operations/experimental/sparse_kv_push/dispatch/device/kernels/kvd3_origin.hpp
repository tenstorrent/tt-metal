// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// sparse_kv_dispatch: the planners' work on the worker cores. Worker core i is producer i of class 0 (freed words
// p_freed, its own class-0 staging after the worker's, kvd3_common.hpp origin_slot_off). Its TRISCs
// route: walker w = 3 i + t (TRISC t) takes units w, w + 3 P, ... (the planner's dealing over 3 P walkers) and writes
// origin entries (a row's port, entry word 0, mask, local row; or a local copy) into rings in L1, one ring a (TRISC,
// DM RISC). BRISC reads the slices' headers, summaries and lines first (and, on core 0, does the chip barrier and the
// slice exchange); then BRISC and NCRISC place their rings' rows in class-0 staging (DRAM reads over the NoC), publish
// them to TX and send done(0), between forwarding (forwarding first). Port q goes to DM RISC or_risc(q, i); copies to
// BRISC. Layout: the origin area at KVD3_ORIGIN_OFF in the plan CB: the params (kOrParamsBytes), then the 6 rings.
#pragma once

#include <cstdint>

#include "kvd3_common.hpp"

namespace kvd3 {

constexpr uint32_t kOrRingN = 256;  // entries a ring (16 B each)
constexpr uint32_t kOrRingHdr = 64;
constexpr uint32_t kOrRingBytes = kOrRingHdr + kOrRingN * 16;
constexpr uint32_t kOrParamsBytes = 256;
constexpr uint32_t kOrRings = 6;  // (TRISC t, DM RISC r) at t * 2 + r
constexpr uint32_t origin_bytes() { return kOrParamsBytes + kOrRings * kOrRingBytes; }
// the DM RISC that places planner pi's rows for port q = d * L + l: (q + pi) % 2, so (with 2 links) each link's rows
// are placed by BRISC on half the cores and by NCRISC on the other half
constexpr uint32_t or_risc(uint32_t q, uint32_t pi) { return (q + pi) % 2; }
// Record / replay (KVD_REPLAY 1 / 2): recorder rr = 2 pi + r (this core's DM RISC r) keeps its rings' entries as
// consumed (16 B each, rows and copies) in rec_cap(2 P) entries from entry kRecEntriesPage + rr rec_cap: the non-REST
// entries up from the start, the REST entries (kOrRest) down from the end, so a replay reads only its part's (REST in
// reverse order: every entry carries its own routing). Their counts in page 0's line 1 + rr (words 0 and 1; word 0 ~0:
// overflowed; word 2: the call's status); the header (core 0): 2 P, links, ports, kRecMagicPT, landing, generation. A
// recording routes every part's rows and sends only its own part's.
constexpr uint32_t kRecMagicPT = 0x4b565032;  // "KVP2" (two streams a recorder)
// a recorder's capacity in entries for `rows` own rows over `recorders`: up to 5 entries a row (4 directions and its
// local copy), x2 for the deal's imbalance, plus the coarsest deal's lumps (3 walkers' 64-row groups); a multiple of 4
// (every stream starts on 64 B). A recorder past it marks overflow and the replays route instead (exact).
constexpr uint32_t rec_cap(uint32_t rows, uint32_t recorders) {
    return (2 * ((5 * rows + recorders - 1) / recorders) + 3 * 5 * 64 + 64 + 3) & ~3u;
}
constexpr uint32_t or_ring_off(uint32_t t, uint32_t r) { return kOrParamsBytes + (t * 2 + r) * kOrRingBytes; }
// ring header words: produced (the TRISC), fin (the TRISC: no more), consumed (the DM RISC, its own 16 B)
constexpr uint32_t kOrProduced = 0, kOrFin = 1, kOrConsumed = 4;
// entry word 0: port q | kOrKindCopy (a local copy, no port) | kOrRest (a REST row: not in the PREFIX part)
constexpr uint32_t kOrKindCopy = 1u << 8, kOrRest = 1u << 12;

// params (words): written by BRISC before it sets kOpReady
enum : uint32_t {
    kOpReady = 0,
    kOpNUnits,
    kOpVFirst,
    kOpNCold,
    kOpColdSplit,
    kOpHotSplit,
    kOpGLo,
    kOpGHot,
    kOpALo,
    kOpUseSum,
    kOpMeO,
    kOpHasSplit,
    kOpSplitBlock,
    kOpPortsPresent,
    kOpLines,            // L1 address of the core's lines (unit jj of the core: + jj * N * 64)
    kOpWm,               // L1 address of the per-word slice masks (jj * kGW + word)
    kOpSlotBase,         // the cache slot's first page (the DM RISCs' row reads)
    kOpAHi,              // the owned words' end (a group's last word)
    kOpJjBase = 20,      // 3: TRISC t's first unit index in the core's lines
    kOpJjCount = 24,     // 3: its unit count
    kOpReplay = 28,      // 1: replaying the record (no routing)
    kOpLinesRank = 29,   // the TRISCs may read unit rank j's lines once this is > j (the BRISC streams them)
    kOpOwnedWords = 32,  // N (<= 32): slice i's owned words
};
static_assert(kOpOwnedWords + 32 <= kOrParamsBytes / 4);

// The dealing: units v (of this part) -> group and row mask
struct Deal {
    uint32_t v_first, n_cold, cold_split, hot_split, g_lo, g_hot;
    uint32_t group(uint32_t v0) const {
        const uint32_t v = v0 + v_first;
        return v < n_cold ? g_lo + v / cold_split : g_hot + (v - n_cold) / hot_split;
    }
    uint32_t rows(uint32_t v0) const {
        const uint32_t v = v0 + v_first;
        const uint32_t s = v < n_cold ? cold_split : hot_split;
        const uint32_t part = v < n_cold ? v % cold_split : (v - n_cold) % hot_split;
        const uint32_t n = 32 / s;
        return s == 1 ? ~0u : ((1u << n) - 1) << (part * n);
    }
};

}  // namespace kvd3

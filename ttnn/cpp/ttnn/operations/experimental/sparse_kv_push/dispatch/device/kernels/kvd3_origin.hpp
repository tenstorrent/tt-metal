// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// sparse_kv_dispatch v3, KVD3=PTRISC=1: the planners' work on the worker cores, no planner cores. Worker core i is
// producer i of class 0 (as PONW: freed words at kPonwFreed, its own class-0 staging after the workers'). Its TRISCs
// route: walker w = 3 i + t (TRISC t) takes units w, w + 3 P, ... (the planner's dealing over 3 P walkers) and writes
// origin entries (a row's port, entry word 0, mask, local row; or a local copy) into rings in L1, one ring a (TRISC,
// DM RISC). BRISC reads the slices' headers, summaries and lines first (and, on core 0, does the chip barrier and the
// slice exchange); then BRISC and NCRISC place their rings' rows in class-0 staging (DRAM reads over the NoC), publish
// them to TX and send done(0), between forwarding (forwarding first). Port q goes to DM RISC q % 2; copies to BRISC.
// Layout: the origin area at KVD3_ORIGIN_OFF in the WTRISC plan CB: the params (kOrParamsBytes), then the 6 rings.
#pragma once

#include <cstdint>

#include "kvd3_common.hpp"

namespace kvd3 {

constexpr uint32_t kOrRingN = 256;  // entries a ring (16 B each)
constexpr uint32_t kOrRingHdr = 64;
constexpr uint32_t kOrRingBytes = kOrRingHdr + kOrRingN * 16;
constexpr uint32_t kOrParamsBytes = 256;
constexpr uint32_t kOrRings = 6;  // (TRISC t, DM RISC r) at t * 2 + r
// First-hop dealing (KVD3=FH=1): a row's entry for port q is placed by the worker core W(d, l, k) of that port (d, l)
// = q (k by row), the core next to TX(d, l): the routing core's DM RISC sends it to that core's inbound ring for this
// source core (16 B NoC writes; an entry stamps word 0 with its sequence number, so the target polls the slot), and
// the target returns credits to the source's word for it. A source ends each target's stream with a FIN entry.
constexpr uint32_t kInN = 32, kInBytes = kInN * 16;
constexpr uint32_t or_in_off(uint32_t s) { return kOrParamsBytes + kOrRings * kOrRingBytes + s * kInBytes; }
constexpr uint32_t or_out_off(uint32_t P, uint32_t d) { return or_in_off(P) + d * kInBytes; }  // mirrors, a target
constexpr uint32_t or_cons_off(uint32_t P) { return or_out_off(P, P); }  // P words: credits from each target
// (KVD_ABL=ODEFER) a RISC's rows for a port with no free slot wait in that port's list: 2 RISCs x 8 ports x kDefN
constexpr uint32_t kDefN = 32;
constexpr uint32_t or_def_off(uint32_t P, uint32_t r, uint32_t q) {
    return or_cons_off(P) + ((P * 4 + 63) & ~63u) + ((r * 8 + q) * kDefN) * 16;
}
constexpr uint32_t origin_bytes(uint32_t P) { return or_def_off(P, 2, 0); }
constexpr uint32_t kOrKindFin = 2u << 8;
// the DM RISC that places planner pi's rows for port q: q % 2 (the link, with 2 links), or with KVD_ABL=OR_MIX
// (q + pi) % 2, so each link's rows are placed by BRISC on half the cores and by NCRISC on the other half
constexpr uint32_t or_risc(uint32_t q, uint32_t pi) {
#if defined(KVD_ABL_W_SPLIT_ROLE)
    (void)q;
    (void)pi;
    return 1 - KVD_ABL_W_SPLIT_ROLE;  // (the RISC that is not the pickup RISC)
#elif defined(KVD_ABL_OR_ONE)
    (void)q;
    (void)pi;
    return 1;  // (every own row on NCRISC)
#elif defined(KVD_ABL_OR_MIX)
    return (q + pi) % 2;
#else
    (void)pi;
    return q % 2;
#endif
}
// Record / replay (KVD_REPLAY 1 / 2, the planners' replay buffer layout of kvd3_planner.cpp): recorder rr = 2 pi + r
// (this core's DM RISC r) has one stream of its rings' entries as consumed (16 B each, rows and copies), capacity
// rec_cap(2 P), from entry kRecEntriesPage + 2 rr rec_cap on; its count in page 0's line 1 + rr; the header (core 0):
// 2 P, lanes, ports, kRecMagicPT, landing, generation.
constexpr uint32_t kRecMagicPT = 0x4b565054;  // "KVPT"
constexpr uint32_t or_ring_off(uint32_t t, uint32_t r) { return kOrParamsBytes + (t * 2 + r) * kOrRingBytes; }
// ring header words: produced (the TRISC), fin (the TRISC: no more), consumed (the DM RISC, its own 16 B)
constexpr uint32_t kOrProduced = 0, kOrFin = 1, kOrConsumed = 4;
// entry word 0: port q | kind << 8 (0: a row for port q; 1: a local copy, no port)
constexpr uint32_t kOrKindCopy = 1u << 8;
// (KVD3=LEAF=1) a first-hop leaf for out direction q / L (entry word 1: its output page): the worker's leaf slots
constexpr uint32_t kOrKindLeaf = 4u << 8;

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
    kOpRepN0 = 18,       // (replay) this core's BRISC stream's entries
    kOpRepN1 = 19,       // (replay) its NCRISC stream's entries
    kOpJjCount = 24,     // 3: its unit count
    kOpReplay = 28,      // 1: replaying the record (no routing)
    kOpOwnedWords = 32,  // N (<= 32): slice i's owned words
};
static_assert(kOpOwnedWords + 32 <= kOrParamsBytes / 4);

// The planner's dealing (kvd3_planner.cpp): units v (of this part) -> group and row mask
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

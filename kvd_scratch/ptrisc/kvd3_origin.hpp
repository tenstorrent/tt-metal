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
constexpr uint32_t origin_bytes() { return kOrParamsBytes + kOrRings * kOrRingBytes; }
constexpr uint32_t or_ring_off(uint32_t t, uint32_t r) { return kOrParamsBytes + (t * 2 + r) * kOrRingBytes; }
// ring header words: produced (the TRISC), fin (the TRISC: no more), consumed (the DM RISC, its own 16 B)
constexpr uint32_t kOrProduced = 0, kOrFin = 1, kOrConsumed = 4;
// entry word 0: port q | kind << 8 (0: a row for port q; 1: a local copy, no port)
constexpr uint32_t kOrKindCopy = 1u << 8;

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

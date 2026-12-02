// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// sparse_sdpa_plan with five workers per core: the two data movement RISCs (workers 0, 1) and the three TRISCs (2-4).
// Every worker is one sender and one owner, NW = 5 * cores. Logical row v has key v / NW and owner r = v % NW: core
// r % cores, worker r / cores (so consecutive rows go to different cores, and their plan slots to different holders).
// The workers do the L1-only passes; the data movement RISCs also do every NoC step:
//   load (DM)   the index-row segments of the core's workers (units u = gw, gw + NW, ...; row u / SPLIT)
//   bin (all)   each pick -> (key << 16 | its word in the worker's rows) in sub-bin [owner core][owner worker][me]
//   send (DM)   one write per owner core: this core's 25 sub-bins for it; barrier (GO 1)
//   own (all)   count the keys of my sub-bins from every core, stage the hottest (count >= MIN_COUNT) until they cover
//               KNEE_PCT of my picks (at most CAP, plan slots c * 128 + w * SPO + i), list them, and turn every entry
//               into its reply: STAGED_BIT | holder << 16 | slot, or 0 (in DRAM)
//   reply (DM)  the core's row-list page to DRAM; each source core's block of replies back to it; barrier (GO 2)
//   apply (all) write each reply into my rows at its pick's position
//   store (DM)  the rows to the plan's index tensor
// Sync inside a core: program semaphores as plain L1 words (local_semaphore); across cores: barriers through core 0.
#pragma once

#include <stdint.h>
#include "ttnn/cpp/ttnn/kernel_lib/local_semaphore.hpp"
#include "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/sparse_sdpa_common.hpp"

namespace sparse_sdpa::plan5 {

constexpr uint32_t ROLE = get_compile_time_arg_val(0);  // 0, 1: data movement RISC (worker 0, 1); 2: compute kernel
constexpr uint32_t G = get_compile_time_arg_val(1);
constexpr uint32_t S = get_compile_time_arg_val(2);
constexpr uint32_t TOPK = get_compile_time_arg_val(3);
constexpr uint32_t SPLIT = get_compile_time_arg_val(4);
constexpr uint32_t MAX_UNITS = get_compile_time_arg_val(5);
constexpr uint32_t KNEE_PCT = get_compile_time_arg_val(6);
constexpr uint32_t CAP = get_compile_time_arg_val(7);
constexpr uint32_t MIN_COUNT = get_compile_time_arg_val(8);
constexpr uint32_t SBW = get_compile_time_arg_val(9);  // sub-bin words: [0] count, entries, an overflow word
constexpr uint32_t NLKEYS = get_compile_time_arg_val(10);
constexpr uint32_t MAXD = get_compile_time_arg_val(11);
constexpr uint32_t OFF_ROWS = get_compile_time_arg_val(12);
constexpr uint32_t OFF_NV = get_compile_time_arg_val(13);
constexpr uint32_t OFF_BINS = get_compile_time_arg_val(14);
constexpr uint32_t OFF_INBOX = get_compile_time_arg_val(15);
constexpr uint32_t OFF_REPLY = get_compile_time_arg_val(16);
constexpr uint32_t OFF_CNT = get_compile_time_arg_val(17);
constexpr uint32_t OFF_DIST = get_compile_time_arg_val(18);
constexpr uint32_t OFF_LIST = get_compile_time_arg_val(19);
constexpr uint32_t OFF_WORK = get_compile_time_arg_val(20);
constexpr uint32_t WORK_BYTES = get_compile_time_arg_val(21);
constexpr bool IDX_IN_DRAM = get_compile_time_arg_val(22) != 0;
constexpr uint32_t SPO = get_compile_time_arg_val(23);
constexpr uint32_t CNT_STRIDE = get_compile_time_arg_val(24);
constexpr uint32_t OFF_MERGED = get_compile_time_arg_val(
    25);  // the core's merged bins, by owner (sent)  // bytes per owner's counts (>= NLKEYS, aligned)

constexpr uint32_t NWK = 5;  // workers per core
// Sampled plan (SAMPLE_STRIDE > 1): the data movement RISCs add every SAMPLE_STRIDE-th pick to its owner's 8-bit
// count in the owner core's L1 by NoC atomics (OFF_CNT, zeroed before GO 1, complete at GO 2) instead of binning and
// exchanging every pick; each core then lists its staged keys in a table (TABLE_WORDS, open addressing), core 0
// multicasts all tables with GO 3 (in the bins..reply regions, unused in this mode), and every worker looks its own
// picks up (apply_lookup) instead of the owners replying per pick. Counts stay below 256: a row has at most one pick
// per token. Measured (LOG "planx"): 56-65 us instead of 120-125 on 120 cores, but sampled counts misrank rows where
// the slots run out (GLM-5.3 L42 512K chips 0/1/30: 0.44 of the picks staged vs 0.57), so the host picks it per call
// (mla.py); with SAMPLE_STRIDE 8 use knee_pct 90, min_count 1.
constexpr uint32_t SAMPLE_STRIDE = get_compile_time_arg_val(26);
constexpr bool ATOMIC_COUNTS = SAMPLE_STRIDE > 1;
constexpr uint32_t GO_OWN = ATOMIC_COUNTS ? 2 : 1;    // GO that starts own()
constexpr uint32_t GO_APPLY = ATOMIC_COUNTS ? 3 : 2;  // GO that starts apply()
constexpr uint32_t TABLE_WORDS = 256;
constexpr uint32_t TABLE_EMPTY = 0xFFFFFFFFu;
constexpr uint32_t OFF_TABLES = OFF_BINS;
static_assert(!ATOMIC_COUNTS || OFF_TABLES + G * TABLE_WORDS * 4 <= OFF_CNT, "the tables fit the bins..reply regions");
constexpr uint32_t NW = G * NWK;
constexpr uint32_t SEG = TOPK / SPLIT;
constexpr uint32_t SEG_BYTES = SEG * 4;
constexpr uint32_t UNITS = S * SPLIT;
constexpr uint32_t ROW_BYTES = TOPK * 4;
constexpr uint32_t BCAP = SBW - 2;
constexpr uint32_t MBW = (1 + NWK * BCAP + 3) / 4 * 4;  // merged bin words: [0] count, the core's entries for an owner
constexpr uint32_t BLOCK_WORDS = NWK * MBW;             // merged bins one core exchanges with another
constexpr uint32_t LEVELS = 16;
constexpr uint32_t SENTINEL = 0xFFFFFFFFu;
namespace kp = sparse_sdpa::kv_plan;
static_assert(G <= kp::PAGES && CAP < 128 && WORK_BYTES >= (2 * 16 + 1) * 4);
static_assert(TOPK % SPLIT == 0 && SEG_BYTES % 64 == 0 && MAX_UNITS * SEG <= 0x10000);

// Semaphores: ARRIVE (core 0: arrivals at the barriers), GO (every core: the phase every worker may start), DONE + w
// (local: worker w finished phase n).
constexpr uint32_t SEM_ARRIVE = 0;
constexpr uint32_t SEM_GO = 1;
constexpr uint32_t SEM_DONE0 = 2;
constexpr uint32_t SEM_SCRATCH = 8;  // local: the scratch CB's L1 address (worker 0 posts it for the TRISCs)
// Phases a worker reports on its DONE semaphore.
constexpr uint32_t PHASE_BIN = 1, PHASE_MERGE = 2, PHASE_WANT = 3, PHASE_OWN = 4, PHASE_APPLY = 5;
constexpr uint32_t POOL = kp::PAGE_WORDS - 1;  // plan slots per core, shared by its owners (each < 0x80)
constexpr uint32_t WANT_WORD = 2 * 16;         // in each worker's work area, after its level counts

template <uint32_t D>
FORCE_INLINE uint32_t div_row(uint32_t v) {
    if constexpr ((D & (D - 1)) == 0) {
        return v / D;
    } else {
        constexpr uint32_t L = 31 - __builtin_clz(D);
        constexpr uint32_t SH = 31 + L;
        constexpr uint64_t M = ((uint64_t{1} << SH) + D - 1) / D;
        static_assert(M < (uint64_t{1} << 32));
        return static_cast<uint32_t>((static_cast<uint64_t>(v) * M) >> SH);
    }
}

struct Layout {
    uint32_t scratch;
    uint32_t core;
    FORCE_INLINE uint32_t* rows(uint32_t w) const {
        return reinterpret_cast<uint32_t*>(scratch + OFF_ROWS + w * MAX_UNITS * SEG_BYTES);
    }
    FORCE_INLINE uint32_t* nv(uint32_t w) const {
        return reinterpret_cast<uint32_t*>(scratch + OFF_NV + w * MAX_UNITS * 4);
    }
    // Sub-bin of (owner core oc, owner worker ow, sender worker sw) in a block region.
    FORCE_INLINE uint32_t* sub(uint32_t off, uint32_t c, uint32_t ow, uint32_t sw) const {
        return reinterpret_cast<uint32_t*>(scratch + off + (((c * NWK + ow) * NWK) + sw) * SBW * 4);
    }
    // Merged bin of owner (core c, worker o) in a merged region (MERGED / INBOX / REPLY: [core][owner worker]).
    FORCE_INLINE uint32_t* mbin(uint32_t off, uint32_t c, uint32_t o) const {
        return reinterpret_cast<uint32_t*>(scratch + off + (c * NWK + o) * MBW * 4);
    }
    FORCE_INLINE uint8_t* cnt(uint32_t w) const {
        return reinterpret_cast<uint8_t*>(scratch + OFF_CNT + w * CNT_STRIDE);
    }
    FORCE_INLINE uint16_t* dist(uint32_t w) const {
        return reinterpret_cast<uint16_t*>(scratch + OFF_DIST + w * MAXD * 2);
    }
    FORCE_INLINE uint32_t* list() const { return reinterpret_cast<uint32_t*>(scratch + OFF_LIST); }
    FORCE_INLINE uint8_t* work(uint32_t w) const {
        return reinterpret_cast<uint8_t*>(scratch + OFF_WORK + w * WORK_BYTES);
    }
};

FORCE_INLINE void done(uint32_t w, uint32_t phase) {
    local_semaphore::post(local_semaphore::addr(SEM_DONE0 + w), phase);
}
FORCE_INLINE void wait_go(uint32_t phase) { local_semaphore::wait_at_least(local_semaphore::addr(SEM_GO), phase); }
FORCE_INLINE void wait_done_all(uint32_t phase) {
    for (uint32_t w = 0; w < NWK; ++w) {
        local_semaphore::wait_at_least(local_semaphore::addr(SEM_DONE0 + w), phase);
    }
}

// Per-owner fill counts of the binning worker, in its local memory (an L1 read-modify-write costs ~20 cycles).
inline uint8_t fill_ldm[(NW + 3) / 4 * 4];

// bin: worker w's picks into its sub-bins (sub-bin of owner ow from sender worker w: (ow * NWK + w) in a block region).
FORCE_INLINE void bin(const Layout& L, uint32_t w) {
    uint8_t* fill = fill_ldm;
    for (uint32_t i = 0; i < (NW + 3) / 4; ++i) {
        reinterpret_cast<uint32_t*>(fill)[i] = 0;
    }
    const uint32_t* rows = L.rows(w);
    const uint32_t* nv = L.nv(w);
    const uint32_t gw = L.core * NWK + w;
    uint32_t nunits = 0;
    for (uint32_t u = gw; u < UNITS && nunits < MAX_UNITS; u += NW) {
        ++nunits;
    }
    uint32_t* bins = reinterpret_cast<uint32_t*>(L.scratch + OFF_BINS) + w * SBW;
    for (uint32_t j = 0; j < nunits; ++j) {
        const uint32_t* p = rows + j * SEG;
        const uint32_t n = nv[j];
        const uint32_t pos0 = w * MAX_UNITS * SEG + j * SEG;  // in the core's rows (the workers' rows are contiguous)
        for (uint32_t k = 0; k < n; ++k) {
            const uint32_t v = p[k];
            const uint32_t key = div_row<NW>(v);
            const uint32_t r = v - key * NW;  // owner core r % G, owner worker r / G: consecutive rows, other cores
            const uint32_t o = div_row<G>(r);
            const uint32_t ow = (r - o * G) * NWK + o;
            const uint32_t c = fill[ow];
            fill[ow] = c + (c <= BCAP ? 1 : 0);
            bins[ow * (NWK * SBW) + 1 + (c < BCAP ? c : BCAP)] = (key << 16) | (pos0 + k);
        }
    }
    for (uint32_t ow = 0; ow < NW; ++ow) {
        const uint32_t c = fill[ow];
        bins[ow * (NWK * SBW)] = c < BCAP ? c : BCAP;
    }
}

// An owner's key counts in local memory when they fit (L1 when the cache has more keys per owner).
constexpr uint32_t LDM_KEYS = 1024;
inline uint8_t cnt_ldm[NLKEYS <= LDM_KEYS ? (CNT_STRIDE < LDM_KEYS ? CNT_STRIDE : LDM_KEYS) : 4];

// own: worker w as owner (core L.core, worker w): count, select, list, replies in place.
FORCE_INLINE void own(const Layout& L, uint32_t w) {
    uint8_t* cnt = (NLKEYS <= LDM_KEYS && !ATOMIC_COUNTS) ? cnt_ldm : L.cnt(w);
    uint16_t* dist = L.dist(w);
    uint32_t* level = reinterpret_cast<uint32_t*>(L.work(w));  // [0, LEVELS): keys, [LEVELS, 2 LEVELS): picks
    for (uint32_t i = 0; i < 2 * LEVELS; ++i) {
        level[i] = 0;
    }
    uint32_t total = 0, nd = 0;
    if constexpr (ATOMIC_COUNTS) {
        uint32_t* words = reinterpret_cast<uint32_t*>(cnt);
        for (uint32_t i = 0; i < CNT_STRIDE / 4; ++i) {
            uint32_t x = words[i];
            if (x == 0) {
                continue;
            }
            uint32_t clamped = 0;
            for (uint32_t b = 0; b < 4; ++b) {
                uint32_t c = (x >> (8 * b)) & 0xffu;
                if (c != 0) {
                    total += c;
                    if (nd < MAXD) {
                        dist[nd++] = 4 * i + b;
                    }
                    c = c < 127 ? c : 127;  // bit 7 marks staged keys below
                }
                clamped |= c << (8 * b);
            }
            words[i] = clamped;
        }
    } else {
        for (uint32_t i = 0; i < CNT_STRIDE / 4; ++i) {
            reinterpret_cast<uint32_t*>(cnt)[i] = 0;
        }
        for (uint32_t c = 0; c < G; ++c) {
            const uint32_t* e = L.mbin(OFF_INBOX, c, w);
            const uint32_t n = e[0];
            total += n;
            for (uint32_t j = 1; j <= n; ++j) {
                const uint32_t k = e[j] >> 16;
                const uint32_t x = cnt[k];
                cnt[k] = x < 127 ? x + 1 : 127;
                if (x == 0 && nd < MAXD) {
                    dist[nd++] = k;
                }
            }
        }
    }
    for (uint32_t i = 0; i < nd; ++i) {
        const uint32_t c = cnt[dist[i]];
        if (c >= MIN_COUNT) {
            const uint32_t lv = c < LEVELS - 1 ? c : LEVELS - 1;
            level[lv]++;
            level[LEVELS + lv] += c;
        }
    }
    // Hottest levels first until KNEE_PCT of my picks are covered, at most `cap` keys.
    const uint32_t target = total * KNEE_PCT / 100;
    uint32_t cut = 0xffffu, partial = 0, taken = 0;
    auto knee = [&](uint32_t cap) {
        uint32_t covered = 0;
        cut = 0xffffu, partial = 0, taken = 0;
        for (uint32_t v = LEVELS - 1; v >= MIN_COUNT && taken < cap; --v) {
            const uint32_t lv = level[v];
            if (lv == 0) {
                continue;
            }
            const uint32_t take = lv < cap - taken ? lv : cap - taken;
            taken += take;
            covered += take == lv ? level[LEVELS + v] : take * (level[LEVELS + v] / lv);
            cut = v, partial = take;
            if (covered >= target) {
                break;
            }
        }
    };
    // The core's POOL slots (one row-list page) go to its owners by need: each posts what its knee wants, then all
    // compute the same water-filled shares (equal shares, leftovers to the ones that want more).
    knee(POOL);
    volatile tt_l1_ptr uint32_t* wants = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(L.work(0)) + WANT_WORD;
    wants[w * (WORK_BYTES / 4)] = taken < CAP ? taken : CAP;
    done(w, PHASE_WANT);
    wait_done_all(PHASE_WANT);
    uint32_t want[NWK], alloc[NWK];
    for (uint32_t o = 0; o < NWK; ++o) {
        want[o] = wants[o * (WORK_BYTES / 4)];
        alloc[o] = 0;
    }
    uint32_t left = POOL;
    for (uint32_t round = 0; round < NWK && left > 0; ++round) {
        uint32_t needy = 0;
        for (uint32_t o = 0; o < NWK; ++o) {
            needy += alloc[o] < want[o] ? 1 : 0;
        }
        if (needy == 0) {
            break;
        }
        const uint32_t share = left / needy > 0 ? left / needy : 1;
        for (uint32_t o = 0; o < NWK && left > 0; ++o) {
            const uint32_t more = want[o] - alloc[o] < share ? want[o] - alloc[o] : share;
            const uint32_t give = more < left ? more : left;
            alloc[o] += give;
            left -= give;
        }
    }
    uint32_t off = 0;
    for (uint32_t o = 0; o < w; ++o) {
        off += alloc[o];
    }
    knee(alloc[w]);
    uint32_t* list = L.list() + off;
    uint32_t nst = 0;
    for (uint32_t i = 0; i < nd && nst < taken; ++i) {
        const uint32_t k = dist[i];
        uint32_t c = cnt[k];
        if (c < MIN_COUNT) {
            continue;
        }
        c = c < LEVELS - 1 ? c : LEVELS - 1;
        bool take = c > cut;
        if (c == cut && partial > 0) {
            take = true;
            --partial;
        }
        if (take) {
            cnt[k] = 0x80u | nst;
            list[nst++] = k * NW + w * G + L.core;
        }
    }
    const uint32_t slot0 = L.core * kp::PAGE_WORDS + off;
    if constexpr (ATOMIC_COUNTS) {
        return;  // the core's table (build_table) replaces the replies
    }
    for (uint32_t c = 0; c < G; ++c) {
        uint32_t* e = L.mbin(OFF_INBOX, c, w);
        const uint32_t n = e[0];
        for (uint32_t j = 1; j <= n; ++j) {
            const uint32_t x = cnt[e[j] >> 16];
            const uint32_t g = slot0 + (x & 0x7fu);
            e[j] = (x & 0x80u) ? kp::staged_index(g) : 0u;
        }
    }
}

// merge: after every worker binned, worker w merges the five workers' sub-bins of owners ow = w, w + NWK, ... into
// the core's one bin per owner, so an owner reads one bin per source core (not one per source worker).
FORCE_INLINE void merge(const Layout& L, uint32_t w) {
    const uint32_t* bins = reinterpret_cast<const uint32_t*>(L.scratch + OFF_BINS);
    uint32_t* merged = reinterpret_cast<uint32_t*>(L.scratch + OFF_MERGED);
    for (uint32_t ow = w; ow < NW; ow += NWK) {
        uint32_t* out = merged + ow * MBW;
        uint32_t n = 0;
        for (uint32_t sw = 0; sw < NWK; ++sw) {
            const uint32_t* sb = bins + (ow * NWK + sw) * SBW;
            const uint32_t c = sb[0];
            for (uint32_t j = 1; j <= c; ++j) {
                out[1 + n++] = sb[j];
            }
        }
        out[0] = n;
    }
}

// Table slot of (owner worker o, key) in a core's table.
FORCE_INLINE uint32_t table_hash(uint32_t tag) { return (tag * 0x9E3779B1u) >> 24; }  // TABLE_WORDS = 256

// The core's staged keys (its row-list page: slot i holds row k * NW + o * G + core) as a table at its own offset:
// entry tag (o << 16 | key) | i << 24.
FORCE_INLINE void build_table(const Layout& L) {
    static_assert(TABLE_WORDS == 256 && 2 * POOL <= TABLE_WORDS + 2 && POOL < 256);
    uint32_t* t = reinterpret_cast<uint32_t*>(L.scratch + OFF_TABLES) + L.core * TABLE_WORDS;
    for (uint32_t i = 0; i < TABLE_WORDS; ++i) {
        t[i] = TABLE_EMPTY;
    }
    const uint32_t* list = L.list();
    for (uint32_t i = 0; i < POOL; ++i) {
        const uint32_t v = list[i];
        if (v == kp::EMPTY) {
            continue;
        }
        const uint32_t key = div_row<NW>(v);
        const uint32_t o = div_row<G>(v - key * NW);  // (v % NW) = o * G + core
        const uint32_t tag = (o << 16) | key;
        uint32_t h = table_hash(tag);
        while (t[h] != TABLE_EMPTY) {
            h = (h + 1) & (TABLE_WORDS - 1);
        }
        t[h] = tag | (i << 24);
    }
}

// Sampled plan: worker w rewrites each of its own picks whose row some core staged (looked up in that core's table).
FORCE_INLINE void apply_lookup(const Layout& L, uint32_t w) {
    const uint32_t* tables = reinterpret_cast<const uint32_t*>(L.scratch + OFF_TABLES);
    uint32_t* rows = L.rows(w);
    const uint32_t* nv = L.nv(w);
    const uint32_t gw = L.core * NWK + w;
    uint32_t nunits = 0;
    for (uint32_t u = gw; u < UNITS && nunits < MAX_UNITS; u += NW) {
        ++nunits;
    }
    // One pick: probe core c's table from slot h (entry e already loaded) and rewrite p[k] on a hit.
    auto resolve = [&](uint32_t* p, uint32_t k, uint32_t c, uint32_t tag, uint32_t h, uint32_t e) {
        const uint32_t* t = tables + c * TABLE_WORDS;
        while (e != TABLE_EMPTY) {
            if ((e & 0xFFFFFFu) == tag) {
                const uint32_t g = c * kp::PAGE_WORDS + (e >> 24);
                p[k] = kp::staged_index(g);
                return;
            }
            h = (h + 1) & (TABLE_WORDS - 1);
            e = t[h];
        }
    };
    constexpr uint32_t B = 4;  // picks whose loads are issued before any is used (L1 latencies overlap)
    for (uint32_t j = 0; j < nunits; ++j) {
        uint32_t* p = rows + j * SEG;
        const uint32_t n = nv[j];
        uint32_t k = 0;
        for (; k + B <= n; k += B) {
            uint32_t v[B], c[B], tag[B], h[B], e[B];
#pragma GCC unroll 4
            for (uint32_t i = 0; i < B; ++i) {
                v[i] = p[k + i];
            }
#pragma GCC unroll 4
            for (uint32_t i = 0; i < B; ++i) {
                const uint32_t key = div_row<NW>(v[i]);
                const uint32_t r = v[i] - key * NW;
                const uint32_t o = div_row<G>(r);
                c[i] = r - o * G;
                tag[i] = (o << 16) | key;
                h[i] = table_hash(tag[i]);
            }
#pragma GCC unroll 4
            for (uint32_t i = 0; i < B; ++i) {
                e[i] = tables[c[i] * TABLE_WORDS + h[i]];
            }
#pragma GCC unroll 4
            for (uint32_t i = 0; i < B; ++i) {
                resolve(p, k + i, c[i], tag[i], h[i], e[i]);
            }
        }
        for (; k < n; ++k) {
            const uint32_t v = p[k];
            const uint32_t key = div_row<NW>(v);
            const uint32_t r = v - key * NW;
            const uint32_t o = div_row<G>(r);
            const uint32_t c = r - o * G;
            const uint32_t tag = (o << 16) | key;
            const uint32_t h = table_hash(tag);
            resolve(p, k, c, tag, h, tables[c * TABLE_WORDS + h]);
        }
    }
}

// apply: the replies of owners ow = w, w + NWK, ... into the core's rows (positions are core-level).
FORCE_INLINE void apply(const Layout& L, uint32_t w) {
    if constexpr (ATOMIC_COUNTS) {
        apply_lookup(L, w);
        return;
    }
    uint32_t* rows = L.rows(0);
    const uint32_t* merged = reinterpret_cast<const uint32_t*>(L.scratch + OFF_MERGED);
    const uint32_t* replies = reinterpret_cast<const uint32_t*>(L.scratch + OFF_REPLY);
    for (uint32_t ow = w; ow < NW; ow += NWK) {
        const uint32_t* mine = merged + ow * MBW;
        const uint32_t* rep = replies + ow * MBW;
        const uint32_t n = mine[0];
        for (uint32_t j = 1; j <= n; ++j) {
            const uint32_t v = rep[j];
            if (v != 0) {
                rows[mine[j] & 0xffffu] = v;
            }
        }
    }
}

}  // namespace sparse_sdpa::plan5

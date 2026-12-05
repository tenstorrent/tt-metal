// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 expert-parallel routed experts (expert_kernel.py): the deal of the (expert, row-tile) work over the cores.
//
// Expert g has t_g = ceil(count_g / 32) row tiles. A core's cost is its row tiles plus wcost per expert piece it runs
// (the expert's weights are read once per piece: the DRAM traffic). The experts are walked in order and dealt
// greedily to cores of budget B: an expert that fits in the current core's remainder goes there whole; one that does
// not is split (the current core filled up) only if at least half the budget is left, else it starts on the next
// core. B is the smallest budget (binary search) for which the deal needs at most ncores cores. Each core thus runs
// whole experts or a few large slices of one, reading each piece's weights once (per mt_max row tiles).
// The reader runs the deal and writes this core's units (expert, first row, row tiles, valid rows) into the plan
// page that the compute and writer kernels read.

#pragma once

#include <cstdint>

#ifndef EX_DUO
#define EX_DUO 0
#endif
// EX_DUO (a39): the deal runs over core pairs (deal cores EX_NCORES / 2); a pair's unit holds up to 2 EX_MTMAX row
// tiles, split between the two cores, which share the unit's weight reads (each reads half a block, sends it to the
// other). Deal row tiles per unit / deal cores:
#if EX_DUO
#define EX_UNIT_TILES (2 * EX_MTMAX)
#define EX_DEAL_CORES (EX_NCORES / 2)
#else
#define EX_UNIT_TILES EX_MTMAX
#define EX_DEAL_CORES EX_NCORES
#endif

namespace experts_plan {

constexpr uint32_t kUnitWords = 4;  // g, first row (in the expert's region), row tiles, valid rows

// Cores the deal with budget B needs; with record, this core's (me) units are written to out (*nunits: their count).
// tiles[g]: row tiles of expert g (local memory).
template <bool record, bool wrap = false>
uint32_t deal(
    const uint16_t* tiles,
    volatile tt_l1_ptr uint32_t* counts,
    uint32_t num_experts,
    uint32_t max_rows,
    uint32_t mt_max,
    uint32_t wcost,
    uint32_t budget,
    uint32_t me,
    volatile tt_l1_ptr uint32_t* out,
    uint32_t* nunits,
    uint32_t* stats = nullptr) {  // !record: [most row tiles on a core, total units] of the deal
    // a70 s24 EX_SLOW_FROM / EX_SLOW_PCT: deal cores from EX_SLOW_FROM on take EX_SLOW_PCT % of the budget (the
    // moe_ring's grid rows next to the fabric run slower); default: every core the full budget
#ifndef EX_SLOW_FROM
#define EX_SLOW_FROM 0xFFFFFFFFu
#define EX_SLOW_PCT 100
#endif
    const auto capof = [&](uint32_t c) -> uint32_t {
        return c >= EX_SLOW_FROM ? budget * EX_SLOW_PCT / 100 : budget;
    };
    uint32_t core = 0, rem = budget, units = 0;
    uint32_t core_tiles = 0, tiles_max = 0, units_all = 0;
    // a piece of k row tiles runs as ceil(k / mt_max) units, each reading the expert's weights once
    // (mt_max == EX_MTMAX: the compile-time value, so the division is by a constant; the deal runs ~12 times)
    const auto cost = [&](uint32_t k) { return k + wcost * ((k + EX_UNIT_TILES - 1) / EX_UNIT_TILES); };
    for (uint32_t g = 0; g < num_experts; ++g) {
        uint32_t t = tiles[g];
        uint32_t off = 0;
        while (t > 0) {
            uint32_t take;
            if (cost(t) <= rem) {
                take = t;
            } else if (rem >= wcost + 1 && 2 * rem >= capof(core)) {
                take = rem - wcost;
                while (take > 1 && cost(take) > rem) {
                    --take;
                }
            } else {
                ++core;
                rem = capof(core);
                core_tiles = 0;
                if (rem < wcost + 1) {
                    return 0xFFFFFFFFu;  // a budget below one piece's cost never fits
                }
#if EX_GALLOP
                if constexpr (!record) {
                    if (core >= EX_DEAL_CORES) {  // a piece needs core index EX_NCORES: does not fit, stop here
                        return EX_DEAL_CORES + 1;
                    }
                }
#endif
                continue;
            }
            if constexpr (record) {
                // wrap (a70 fast plan): a deal past the last core goes round again (core c runs on c mod ncores)
                if ((wrap ? core % EX_DEAL_CORES : core) == me) {
                    uint32_t cnt = counts[g];
                    cnt = cnt < max_rows ? cnt : max_rows;
                    for (uint32_t c = 0; c < take; c += mt_max) {
                        const uint32_t mt = (take - c) < mt_max ? (take - c) : mt_max;
                        const uint32_t row0 = (off + c) * 32;
                        const uint32_t left = cnt - row0;
                        volatile tt_l1_ptr uint32_t* u = out + units * kUnitWords;
                        u[0] = g;
                        u[1] = row0;
                        u[2] = mt;
                        u[3] = left < mt * 32 ? left : mt * 32;
                        ++units;
                    }
                } else if (!wrap && core > me) {
                    *nunits = units;
                    return core;
                }
            }
            if constexpr (!record) {
                core_tiles += take;
                tiles_max = core_tiles > tiles_max ? core_tiles : tiles_max;
                units_all += (take + EX_UNIT_TILES - 1) / EX_UNIT_TILES;
            }
            off += take;
            t -= take;
            rem -= cost(take);
            if (rem <= wcost) {
                ++core;
                rem = capof(core);
                core_tiles = 0;
            }
        }
    }
    if constexpr (record) {
        *nunits = units;
    } else if (stats != nullptr) {
        stats[0] = tiles_max;
        stats[1] = units_all;
    }
    return core + (rem < capof(core) ? 1 : 0);
}

// Smallest budget whose deal fits on ncores cores, then this core's units. Returns the unit count.
FORCE_INLINE uint32_t make_plan(
    volatile tt_l1_ptr uint32_t* counts,
    uint32_t num_experts,
    uint32_t max_rows,
    uint32_t mt_max,
    uint32_t wcost,
    uint32_t ncores,
    uint32_t me,
    volatile tt_l1_ptr uint32_t* out) {
    uint16_t tiles[EX_G];
    uint32_t total = 0, pieces = 0;
    for (uint32_t g = 0; g < num_experts; ++g) {
        uint32_t c = counts[g];
        c = c < max_rows ? c : max_rows;
        tiles[g] = (c + 31) >> 5;
        total += tiles[g];
        pieces += (tiles[g] + mt_max - 1) / mt_max;  // units, at least
    }
    if (total == 0) {
        return 0;
    }
    uint32_t dummy = 0;
    // smallest budget for a weight cost w (binary search); stats: the deal's [max row tiles per core, units]
    const auto search = [&](uint32_t w, uint32_t* stats) {
        uint32_t lo = (total + pieces * w + ncores - 1) / ncores, hi = total + pieces * w + w + 1;
#if EX_GALLOP
        // the answer is usually a few above the lower bound: gallop up from it (lo + 1, 3, 7, ...), then bisect
        for (uint32_t step = 1; lo + step < hi; step = 2 * step + 1) {
            if (deal<false>(tiles, counts, num_experts, max_rows, mt_max, w, lo + step - 1, 0, out, &dummy) <= ncores) {
                hi = lo + step - 1;
                break;
            }
            lo = lo + step;
        }
#endif
        while (lo < hi) {
            const uint32_t mid = (lo + hi) / 2;
            if (deal<false>(tiles, counts, num_experts, max_rows, mt_max, w, mid, 0, out, &dummy) <= ncores) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        // the deal is not strictly monotonic in the budget: never return one that needs more cores than there are
        while (deal<false>(tiles, counts, num_experts, max_rows, mt_max, w, lo, 0, out, &dummy, stats) > ncores) {
            ++lo;
        }
        return lo;
    };
    uint32_t budget = 0;
#if EX_WAUTO
    // EX_WAUTO = k: deal with weight cost 0 (row tiles balanced, more weight reads) or wcost (whole experts, fewer
    // reads), whichever has the lower k * (most row tiles on a core) + (units: weight reads, the DRAM traffic)
    uint32_t s0[2], s1[2];
    const uint32_t b0 = search(0, s0), b1 = search(wcost, s1);
    const bool pick0 = EX_WAUTO * s0[0] + s0[1] <= EX_WAUTO * s1[0] + s1[1];
    budget = pick0 ? b0 : b1;
    wcost = pick0 ? 0 : wcost;
#else
    budget = search(wcost, nullptr);
#endif
    uint32_t units = 0;
    deal<true>(tiles, counts, num_experts, max_rows, mt_max, wcost, budget, me, out, &units);
    return units;
}

// a70 fast plan (the ring's per-hop deals): no budget search, one deal pass at the lower bound plus `slack` row tiles;
// pieces past the last core wrap round (core c runs on c mod ncores). The same units as a searched deal would make
// up to the budget, so the same rows (bit-identical results), a little less balanced.
FORCE_INLINE uint32_t make_plan_fast(
    volatile tt_l1_ptr uint32_t* counts,
    uint32_t num_experts,
    uint32_t max_rows,
    uint32_t mt_max,
    uint32_t wcost,
    uint32_t ncores,
    uint32_t me,
    uint32_t slack,
    volatile tt_l1_ptr uint32_t* out) {
    uint16_t tiles[EX_G];
    uint32_t total = 0, pieces = 0;
    for (uint32_t g = 0; g < num_experts; ++g) {
        uint32_t c = counts[g];
        c = c < max_rows ? c : max_rows;
        tiles[g] = (c + 31) >> 5;
        total += tiles[g];
        pieces += (tiles[g] + mt_max - 1) / mt_max;
    }
    if (total == 0) {
        return 0;
    }
    uint32_t budget = (total + pieces * wcost + ncores - 1) / ncores + slack;
    budget = budget < wcost + 1 ? wcost + 1 : budget;
    uint32_t units = 0;
    deal<true, true>(tiles, counts, num_experts, max_rows, mt_max, wcost, budget, me, out, &units);
    return units;
}

}  // namespace experts_plan

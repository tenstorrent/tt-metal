// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The deal of the routed rows over the cores, run on device from the token counts (every core runs the same deal and
// keeps its own share, so the host never reads the counts).
//
// Expert e has t_e = ceil(rows_e / 32) row tiles. A core's cost is its row tiles plus wcost per expert piece it runs
// (the piece's weights are read once per unit of at most unit_tiles row tiles: the DRAM traffic). The experts are
// walked in order and dealt greedily to cores of budget B: an expert that fits in the current core's remainder goes
// there whole; one that does not is split (the current core filled up) only if at least half the budget is left,
// else it starts on the next core. B is the smallest budget for which the deal needs at most ncores cores. Each core
// thus runs whole experts or a few large slices of one.
//
// Two weight costs are tried: 0 (row tiles balanced, more weight reads) and kWeightCost (whole experts, fewer
// reads); the deal with the lower kBalanceWeight * (most row tiles on a core) + (units: weight passes) is kept.
//
// The deal only needs per-expert row counts, so a caller can run it per call, per shard or per ring hop: whatever
// counts the op is given.

#pragma once

#include <cstdint>

namespace expert_plan {

constexpr uint32_t kUnitWords = 4;     // local expert, first output row, row tiles, valid rows
constexpr uint32_t kWeightCost = 6;    // deal cost of one weight pass, in row tiles
constexpr uint32_t kBalanceWeight = 20;

// Tables in this RISC's L1, written by it (not by the NoC), so plain loads.
struct Experts {
    const uint32_t* rows;   // valid rows of local expert e
    const uint32_t* first;  // its first output row
    const uint32_t* tiles;  // its row tiles
    uint32_t count;
};

// Cores the deal with budget B needs. With record, core me's units go to out (*nunits: their count). Without, stats
// (if given) gets [most row tiles on a core, total units].
template <bool record, uint32_t unit_tiles>
uint32_t deal(
    const Experts& ex,
    uint32_t wcost,
    uint32_t budget,
    uint32_t ncores,
    uint32_t me,
    volatile tt_l1_ptr uint32_t* out,
    uint32_t* nunits,
    uint32_t* stats = nullptr) {
    uint32_t core = 0, rem = budget, units = 0;
    uint32_t core_tiles = 0, tiles_max = 0, units_all = 0;
    const auto cost = [&](uint32_t k) { return k + wcost * ((k + unit_tiles - 1) / unit_tiles); };
    for (uint32_t e = 0; e < ex.count; ++e) {
        uint32_t t = ex.tiles[e];
        uint32_t off = 0;
        while (t > 0) {
            uint32_t take;
            if (cost(t) <= rem) {
                take = t;
            } else if (rem >= wcost + 1 && 2 * rem >= budget) {
                take = rem - wcost;
                while (take > 1 && cost(take) > rem) {
                    --take;
                }
            } else {
                ++core;
                rem = budget;
                core_tiles = 0;
                if (budget < wcost + 1) {
                    return 0xFFFFFFFFu;  // a budget below one piece's cost never fits
                }
                if constexpr (!record) {
                    if (core >= ncores) {
                        return ncores + 1;
                    }
                }
                continue;
            }
            if constexpr (record) {
                if (core == me) {
                    const uint32_t rows = ex.rows[e];
                    for (uint32_t c = 0; c < take; c += unit_tiles) {
                        const uint32_t mt = (take - c) < unit_tiles ? (take - c) : unit_tiles;
                        const uint32_t row0 = (off + c) * 32;
                        const uint32_t left = rows - row0;
                        volatile tt_l1_ptr uint32_t* u = out + units * kUnitWords;
                        u[0] = e;
                        u[1] = ex.first[e] + row0;
                        u[2] = mt;
                        u[3] = left < mt * 32 ? left : mt * 32;
                        ++units;
                    }
                } else if (core > me) {
                    *nunits = units;
                    return core;
                }
            } else {
                core_tiles += take;
                tiles_max = core_tiles > tiles_max ? core_tiles : tiles_max;
                units_all += (take + unit_tiles - 1) / unit_tiles;
            }
            off += take;
            t -= take;
            rem -= cost(take);
            if (rem <= wcost) {
                ++core;
                rem = budget;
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
    return core + (rem < budget ? 1 : 0);
}

// Smallest budget whose deal fits on ncores cores for weight cost w (gallop up from the lower bound, then bisect).
template <uint32_t unit_tiles>
uint32_t smallest_budget(const Experts& ex, uint32_t total, uint32_t w, uint32_t ncores, uint32_t* stats) {
    uint32_t pieces = 0;
    for (uint32_t e = 0; e < ex.count; ++e) {
        pieces += (ex.tiles[e] + unit_tiles - 1) / unit_tiles;
    }
    uint32_t unused = 0;
    const auto fits = [&](uint32_t b, uint32_t* s) {
        return deal<false, unit_tiles>(ex, w, b, ncores, 0, nullptr, &unused, s) <= ncores;
    };
    uint32_t lo = (total + pieces * w + ncores - 1) / ncores, hi = total + pieces * w + w + 1;
    for (uint32_t step = 1; lo + step < hi; step = 2 * step + 1) {
        if (fits(lo + step - 1, nullptr)) {
            hi = lo + step - 1;
            break;
        }
        lo = lo + step;
    }
    while (lo < hi) {
        const uint32_t mid = (lo + hi) / 2;
        if (fits(mid, nullptr)) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    // the deal is not strictly monotonic in the budget: never return one that needs more cores than there are
    while (!fits(lo, stats)) {
        ++lo;
    }
    return lo;
}

// This core's units into out; returns their count.
template <uint32_t unit_tiles>
uint32_t make_plan(const Experts& ex, uint32_t ncores, uint32_t me, volatile tt_l1_ptr uint32_t* out) {
    uint32_t total = 0;
    for (uint32_t e = 0; e < ex.count; ++e) {
        total += ex.tiles[e];
    }
    if (total == 0) {
        return 0;
    }
    uint32_t s0[2], s1[2];
    const uint32_t b0 = smallest_budget<unit_tiles>(ex, total, 0, ncores, s0);
    const uint32_t b1 = smallest_budget<unit_tiles>(ex, total, kWeightCost, ncores, s1);
    const bool pick0 = kBalanceWeight * s0[0] + s0[1] <= kBalanceWeight * s1[0] + s1[1];
    uint32_t units = 0;
    deal<true, unit_tiles>(ex, pick0 ? 0 : kWeightCost, pick0 ? b0 : b1, ncores, me, out, &units);
    return units;
}

}  // namespace expert_plan

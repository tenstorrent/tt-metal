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

namespace experts_plan {

constexpr uint32_t kUnitWords = 4;  // g, first row (in the expert's region), row tiles, valid rows

// Cores the deal with budget B needs; with record, this core's (me) units are written to out (*nunits: their count).
// tiles[g]: row tiles of expert g (local memory).
template <bool record>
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
    uint32_t* nunits) {
    uint32_t core = 0, rem = budget, units = 0;
    // a piece of k row tiles runs as ceil(k / mt_max) units, each reading the expert's weights once
    // (mt_max == EX_MTMAX: the compile-time value, so the division is by a constant; the deal runs ~12 times)
    const auto cost = [&](uint32_t k) { return k + wcost * ((k + EX_MTMAX - 1) / EX_MTMAX); };
    for (uint32_t g = 0; g < num_experts; ++g) {
        uint32_t t = tiles[g];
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
                if (budget < wcost + 1) {
                    return 0xFFFFFFFFu;  // a budget below one piece's cost never fits
                }
                continue;
            }
            if constexpr (record) {
                if (core == me) {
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
                } else if (core > me) {
                    *nunits = units;
                    return core;
                }
            }
            off += take;
            t -= take;
            rem -= cost(take);
            if (rem <= wcost) {
                ++core;
                rem = budget;
            }
        }
    }
    if constexpr (record) {
        *nunits = units;
    }
    return core + (rem < budget ? 1 : 0);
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
    uint32_t lo = (total + pieces * wcost + ncores - 1) / ncores, hi = total + pieces * wcost + wcost + 1;
    while (lo < hi) {
        const uint32_t mid = (lo + hi) / 2;
        if (deal<false>(tiles, counts, num_experts, max_rows, mt_max, wcost, mid, 0, out, &dummy) <= ncores) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    // the deal is not strictly monotonic in the budget: never return one that needs more cores than there are
    while (deal<false>(tiles, counts, num_experts, max_rows, mt_max, wcost, lo, 0, out, &dummy) > ncores) {
        ++lo;
    }
    uint32_t units = 0;
    deal<true>(tiles, counts, num_experts, max_rows, mt_max, wcost, lo, me, out, &units);
    return units;
}

}  // namespace experts_plan

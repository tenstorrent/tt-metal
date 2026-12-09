// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The deal of the routed rows over the cores, run on device from the token counts (every core runs the same deal and
// keeps its own share, so the host never reads the counts).
//
// Expert e has t_e = ceil(rows_e / 32) row tiles. A piece of k row tiles of one expert on one core costs
// k + w * ceil(k / unit_tiles): its row tiles plus w per weight pass (a unit of at most unit_tiles row tiles). The
// experts are walked in order and cores are filled to a budget B, an expert split wherever a core is full; B is the
// smallest budget for which the deal needs at most ncores cores. So every core's cost is within about one weight pass
// of the others'.

#pragma once

#include <cstdint>

namespace expert_plan {

constexpr uint32_t kUnitWords = 4;  // local expert, first output row, row tiles, valid rows

// Tables in this RISC's L1, written by it (not by the NoC), so plain loads.
struct Experts {
    const uint32_t* rows;   // valid rows of local expert e
    const uint32_t* first;  // its first output row
    const uint32_t* tiles;  // its row tiles
    uint32_t count;
};

template <uint32_t unit_tiles>
FORCE_INLINE uint32_t piece_cost(uint32_t k, uint32_t w) {
    return k + w * ((k + unit_tiles - 1) / unit_tiles);
}

// Cores the deal with budget B needs (B >= piece_cost(1)). With record, core me's units go to out (*nunits: their
// count).
template <bool record, uint32_t unit_tiles>
uint32_t deal(
    const Experts& ex,
    uint32_t w,
    uint32_t budget,
    uint32_t ncores,
    uint32_t me,
    volatile tt_l1_ptr uint32_t* out,
    uint32_t* nunits) {
    uint32_t core = 0, rem = budget, units = 0;
    for (uint32_t e = 0; e < ex.count; ++e) {
        uint32_t t = ex.tiles[e], off = 0;
        while (t > 0) {
            if (piece_cost<unit_tiles>(1, w) > rem) {
                ++core;
                rem = budget;
                if constexpr (record) {
                    if (core > me) {
                        *nunits = units;
                        return core;
                    }
                } else if (core >= ncores) {
                    return ncores + 1;
                }
            }
            uint32_t take = t < rem ? t : rem;
            while (piece_cost<unit_tiles>(take, w) > rem) {
                --take;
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
                }
            }
            off += take;
            t -= take;
            rem -= piece_cost<unit_tiles>(take, w);
        }
    }
    if constexpr (record) {
        *nunits = units;
    }
    return core + (rem < budget ? 1 : 0);
}

// This core's units into out (weight cost w per weight pass); returns their count.
template <uint32_t unit_tiles>
uint32_t make_plan(const Experts& ex, uint32_t w, uint32_t ncores, uint32_t me, volatile tt_l1_ptr uint32_t* out) {
    uint32_t total = 0;
    for (uint32_t e = 0; e < ex.count; ++e) {
        total += piece_cost<unit_tiles>(ex.tiles[e], w);
    }
    if (total == 0) {
        return 0;
    }
    uint32_t unused = 0;
    const auto fits = [&](uint32_t b) {
        return deal<false, unit_tiles>(ex, w, b, ncores, 0, nullptr, &unused) <= ncores;
    };
    // smallest fitting budget: gallop up from the lower bound, then bisect
    uint32_t lo = (total + ncores - 1) / ncores;
    lo = lo > piece_cost<unit_tiles>(1, w) ? lo : piece_cost<unit_tiles>(1, w);
    uint32_t hi = lo;
    for (uint32_t step = 1; !fits(hi); step *= 2) {
        lo = hi + 1;
        hi += step;
    }
    while (lo < hi) {
        const uint32_t mid = (lo + hi) / 2;
        if (fits(mid)) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    uint32_t units = 0;
    deal<true, unit_tiles>(ex, w, hi, ncores, me, out, &units);
    return units;
}

}  // namespace expert_plan

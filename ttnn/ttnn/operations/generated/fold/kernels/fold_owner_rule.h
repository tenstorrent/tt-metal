// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// fold, regime LocalStripes+OwnerPacks: which result rows stage C packs
// straight into this core's own output shard. One rule, included by the compute kernel (its packer) and by the writer
// (which writes every other row), so both sides decide each row-group the same way from the same arguments.
//
// Stage C takes a unit's j-tiles in pairs (2q, 2q + 1): DEST tile = one output row-group il of the pair, 64
// consecutive result rows from q0 = row0 + il * W' + 2q * 32 (row0: the unit's first result row, i_local 0, j 0). The
// packer writes the whole tile (2 KiB) at q0 when:
//   - its 64 rows lie in the own shard [own_first, own_end), and
//   - if the pair is partial (v < 64 valid rows: the last pair of a row), the 64 - v rows past them are row-group
//     il + 1's first rows OF THE SAME UNIT, written later by the same packer (the pairs run in descending order) or by
//     the writer after the entry's push, so the garbage is overwritten.
// q0 grows with il, so the row-groups packed in place are one range [lo, hi), found by two divisions a pair. Every
// other row-group of the pair goes through cb_out and a writer (one write of its v rows).

#pragma once

#include <cstdint>

namespace owner {

struct Range {
    uint32_t lo, hi;
};

inline Range pair_range(
    uint32_t row0,
    uint32_t i_valid,
    uint32_t jt,
    uint32_t out_w,
    uint32_t tile_rows,
    uint32_t own_first,
    uint32_t own_end) {
    const uint32_t jlo = (jt & ~1u) * tile_rows;
    const uint32_t base = row0 + jlo;
    const uint32_t span = 2 * tile_rows;
    const uint32_t v = out_w - jlo < span ? out_w - jlo : span;
    if (own_end < base + span) {
        return {0, 0};
    }
    const uint32_t lo = own_first > base ? (own_first - base + out_w - 1) / out_w : 0;
    uint32_t hi = (own_end - span - base) / out_w + 1;
    const uint32_t cap = v == span ? i_valid : (i_valid > 0 ? i_valid - 1 : 0);
    hi = hi < cap ? hi : cap;
    return lo < hi ? Range{lo, hi} : Range{0, 0};
}

// Whether the pair of j-tile jt has a row-group that goes through cb_out.
inline bool pair_hazard(
    uint32_t row0,
    uint32_t i_valid,
    uint32_t jt,
    uint32_t out_w,
    uint32_t tile_rows,
    uint32_t own_first,
    uint32_t own_end) {
    const Range r = pair_range(row0, i_valid, jt, out_w, tile_rows, own_first, own_end);
    return i_valid > 0 && (r.lo > 0 || r.hi < i_valid);
}

}  // namespace owner

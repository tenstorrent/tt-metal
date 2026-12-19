// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// A tensor held as two row parts (two buffers of one layout: interleaved, the same page size): pages below SPLIT in
// the first part, the rest in the second. split_part picks the part of a page and rebases the page index on it;
// SPLIT = 0: one buffer (lo), page unchanged.
#pragma once

#include <cstdint>

template <uint32_t SPLIT, typename A>
FORCE_INLINE const A& split_part(const A& lo, const A& hi, uint32_t& page) {
    if constexpr (SPLIT != 0) {
        if (page >= SPLIT) {
            page -= SPLIT;
            return hi;
        }
    }
    return lo;
}

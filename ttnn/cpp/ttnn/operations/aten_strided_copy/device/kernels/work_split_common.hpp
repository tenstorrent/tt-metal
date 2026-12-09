// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// aten_strided_copy: each core's share of the dst-major work split, derived on the core from common runtime args
// (host knob CORE_START_FROM_INDEX, aten_strided_copy_program_descriptor.py).
//
// Why: per-core runtime args are written by the dispatcher one core at a time on every call, which made the time per
// call in a trace grow with the core count (measured, Blackhole: an EMPTY two-kernel program costs 2.70 us/call on 16
// cores with per-core args vs 2.08 without; 4.68 vs 2.53 on 64). Common args are multicast once.
//
// Host contract (asserted there): the program's cores are the first `num_cores` of the compute grid in row-major
// order, so a core's position in the split is its linear index y * row_width + x; core i < n1 owns u1 units, cores
// n1 <= i < busy own u2, and cores from busy up (the spare cores of a light view's whole-row core set) own none; a unit
// is `split_unit` consecutive output tiles of the walk. The split args are [row_width, busy, n1, u1, u2, split_unit,
// live_rank], live_rank = 1 + the highest dim of the kernel's walk with extent > 1 (at least 1).
//
// Cost: the derivation runs once, in the prologue, and its price is L1 loads (~13-15 cycles each, uncached), so every
// loop is bounded by live_rank instead of the walk's MAX_WALK_RANK slots, and the top live digit needs no division.

#pragma once

#include <stdint.h>

#if defined(COMPILE_FOR_TRISC)
#include "api/compute/common.h"  // the tile_transpose compute kernel derives its slot count from the same split
#else
#include "api/dataflow/dataflow_api.h"
#endif
#include "aten_strided_copy_args.hpp"

namespace work_split {

constexpr uint32_t SPLIT_ARGS = aten_strided_copy::SPLIT_ARGS;  // [row_width, busy, n1, u1, u2, split_unit, live_rank]

struct CoreShare {
    uint32_t first;      // first output tile of this core in walk order
    uint32_t count;      // output tiles of this core
    uint32_t live_rank;  // walk dims [0, live_rank) can be nonzero
};

FORCE_INLINE CoreShare core_share(const tt_l1_ptr uint32_t* split) {
    const uint32_t i = get_relative_logical_y() * split[0] + get_relative_logical_x();
    const uint32_t n1 = split[2];
    const uint32_t u1 = split[3];
    const uint32_t u2 = split[4];
    const uint32_t unit = split[5];
    if (i >= split[1]) {
        return {0, 0, split[6]};  // a spare core: no tiles
    }
    const uint32_t first_unit = i < n1 ? i * u1 : n1 * u1 + (i - n1) * u2;
    return {first_unit * unit, (i < n1 ? u1 : u2) * unit, split[6]};
}

// Mixed-radix digits of walk position `pos` (dim 0 fastest) over `extent`; `pos` lies inside the walk, so the top live
// digit is what remains (no division), and dims from live_rank up are 0. Extent-1 dims cost no division.
template <uint32_t max_rank>
FORCE_INLINE void walk_digits(uint32_t pos, const tt_l1_ptr uint32_t* extent, uint32_t live_rank, uint32_t* idx) {
    for (uint32_t d = 0; d < max_rank; ++d) {
        idx[d] = 0;
    }
    for (uint32_t d = 0; d + 1 < live_rank; ++d) {
        const uint32_t e = extent[d];
        if (e == 1) {
            continue;
        }
        uint32_t q = pos / e;
        // q opaque to the optimizer: otherwise GCC folds pos - q * e into a second hardware divide (remu), and the
        // divider is iterative — this derivation sits on the reader's critical path, before its first read
        asm("" : "+r"(q));
        idx[d] = pos - q * e;
        pos = q;
    }
    idx[live_rank - 1] = pos;
}

}  // namespace work_split

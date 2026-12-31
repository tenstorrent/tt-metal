// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Statistics (stats.hpp) of 32 rows of logits over this core's tiles, in one pass: each chunk of tiles raises the peaks
// first and is then counted against them. The leader of a tile row merges the parts of its cores.
//
// Compile-time args: 0 PARTS (cores per tile row). Runtime args: 0 first tile column, 1 tiles, 2 leader.

#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "stats_sfpu.hpp"

namespace {
template <uint32_t T>
void add(uint32_t column) {
    MATH(const uint32_t ordinal = __builtin_bit_cast(uint32_t, static_cast<float>(column + T)));
    MATH((SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, sampler_add, (T), 0, VectorMode::RC_custom, ordinal)));
}
}  // namespace

void kernel_main() {
    using namespace sampler;
    constexpr uint32_t PARTS = get_compile_time_arg_val(0);
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t tiles = get_arg_val<uint32_t>(1);
    const bool leader = get_arg_val<uint32_t>(2) != 0;

    compute_kernel_hw_startup(CB_LOGITS, CB_PART);
    copy_init(CB_LOGITS);
    MATH((SFPU_UNARY_INIT(unused)));

    tile_regs_acquire();
    SAMPLER_SFPU(sampler_clear);
    for (uint32_t i = 0; i < tiles; i += CHUNK) {
        const uint32_t n = tiles - i < CHUNK ? tiles - i : CHUNK;
        cb_wait_front(CB_LOGITS, n);
        for (uint32_t t = 0; t < CHUNK; ++t) {
            copy_tile(CB_LOGITS, t < n ? t : 0, DST_LOGITS + t);  // a repeated tile leaves the maximum as it is
        }
        cb_pop_front(CB_LOGITS, n);
        SAMPLER_SFPU(sampler_raise_peaks);
        add<0>(first + i);
        if (n > 1) {
            add<1>(first + i);
        }
        if (n > 2) {
            add<2>(first + i);
        }
        if (n > 3) {
            add<3>(first + i);
        }
    }
    SAMPLER_SFPU(sampler_rows);
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(CB_PART, NUM_STATS);
    for (uint32_t s = 0; s < NUM_STATS; ++s) {
        pack_tile(s, CB_PART);
    }
    cb_push_back(CB_PART, NUM_STATS);
    tile_regs_release();

    if (leader) {
        merge_slots<PARTS, /*ID_STEP=*/0, /*PROBABILITY=*/false>();
    }
}

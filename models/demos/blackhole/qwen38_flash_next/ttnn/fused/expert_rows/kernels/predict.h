// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// expert_rows' guess for the pass's own rows, made in the program two before it (the attention half): the router, on
// the hidden rows that the attention half reads, scores the experts nearly as it will score them on the MoE half's
// rows. An expert's score is its largest logit over the rows, in eighths of the layer's mean deviation from the mean of
// all experts' (both of the last pass), plus its votes (expert_rows.h).  Core i of n cores that program leaves idle
// takes the router columns i, i + n, .. (32 experts each); core 0 leads and rewrites the guess page.  It decides when a
// weight is read, never which are used.
#pragma once
#include "expert_rows.h"

constexpr uint32_t COLUMNS = EXPERTS / 32, PREDICT_CORES = EXPERT_PREDICT_CORES;
constexpr uint32_t SCALE_AT = PAGE_BYTES,
                   FULL_PAGE_BYTES = PAGE_BYTES + 64;  // the page: mean, deviation behind the votes
constexpr uint32_t COLUMN_SLOT = 64, SLOT_SUM = 8, SLOT_DEVIATION = 9, SLOT_MARK = 15;  // 32 byte scores, then words
constexpr uint32_t SCORE_BINS = 256, FIXED_BITS = 8;

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
// Asks for the router's `column` to L1 `to`; common runtime args from `plan`: its pieces' (bank | row << 8).
template <uint32_t tile_bytes>
FORCE_INLINE void router_column(uint32_t column, uint32_t router, uint32_t plan, uint32_t to) {
    constexpr uint32_t run_bytes = RUN_TILES * tile_bytes;
    for (uint32_t q = 0; q < K_QUARTERS; ++q) {
        const uint32_t piece = get_common_arg_val<uint32_t>(plan + column + COLUMNS * q);
        noc_async_read(
            get_noc_addr_from_bank_id<true>(piece & 0xFF, router + (piece >> 8) * run_bytes),
            to + q * run_bytes,
            run_bytes);
    }
}
#endif

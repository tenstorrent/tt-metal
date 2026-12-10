// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// The deal of scaled_dot_product_attention, which rows every cluster and every NEO computes: the same closed form as
// `make_deal` / `Deal.chunk` in scaled_dot_product_attention_program_artifacts.py. Reader, compute and writer
// include it, so the three agree on which row every NEO computes at every step.
//
//   segment  (b, c): the keys and values of kv head c of sequence b, resident in one cluster at a time
//   unit     a query tile-row (h, qt) of the segment's g query heads, or with pair_rows a causal pair of rows
//            (a, S_t-1-a) of one head (equal work: S_t + 1 score tiles)
//   chunk    chunk_units units (whole rounds of C) of one segment; a cluster takes [first_chunk, +num_chunks)
//   NEO t    units first + t, first + t + C, first + t + 2C, ... (n' = ceil(n/C) of them) of a chunk of n units: the
//            NEOs move through the chunk in lockstep, so at every step of a causal chunk their rows differ by less than
//            C score tiles and no NEO runs ahead of the others on the round-robin rings (Q in, O out); a NEO short of
//            n' units recomputes the chunk's last unit (the writer stores it again). With t*n' + k instead (each NEO a
//            contiguous run of units) the NEOs' rows of a causal chunk differ widely in length (at 32 tile-rows of
//            tokens NEO 0 would take rows of 1, 2, 3, 4 and then 29..32 score tiles, NEO 3 rows of 13..20), and a
//            NEO whose rows are short at a step waits for the others on the round-robin rings
//   rows     pair_rows: its pairs' short rows in ascending a, then their long rows in ascending qt (the short
//            rows need only a prefix of the keys, which arrives first); else its rows in unit order
//
// Every compile-time argument read here is set by the host for all three kernels (`deal_args`).

#pragma once

#include <cstdint>

#include "experimental/kernel_args.h"

namespace sdpa {

constexpr uint32_t C = get_arg(args::compute_threads);
constexpr uint32_t S_t = get_arg(args::S_t);
constexpr uint32_t D_t = get_arg(args::D_t);
constexpr uint32_t Hq = get_arg(args::Hq);
constexpr uint32_t Hkv = get_arg(args::Hkv);
constexpr uint32_t group = get_arg(args::group);
constexpr bool pair_rows = get_arg(args::pair_rows) != 0;
constexpr bool is_causal = get_arg(args::is_causal) != 0;
constexpr uint32_t seg_units = get_arg(args::seg_units);
constexpr uint32_t chunk_units = get_arg(args::chunk_units);
constexpr uint32_t chunks_per_seg = get_arg(args::chunks_per_seg);
constexpr uint32_t q_block_tiles = get_arg(args::q_block_tiles);
constexpr uint32_t half = (S_t + 1) / 2;
constexpr uint32_t rows_per_unit = pair_rows ? 2 : 1;
constexpr uint32_t kv_segment_tiles = S_t * D_t;  // K (or V) tiles of one segment

static_assert(C >= 1 && C <= 4, "a cluster has four NEOs");
static_assert(q_block_tiles >= 1, "a block holds at least one query tile-row");

struct Chunk {
    uint32_t seg;    // b * Hkv + c
    uint32_t first;  // first unit of the chunk in its segment
    uint32_t n;      // real units
    uint32_t units_per_neo;  // n' = ceil(n / C)
    uint32_t rows_per_neo;   // n' * rows_per_unit: the same for every NEO of the cluster
};

struct Row {
    uint32_t q_row;  // (b * Hq + h) * S_t + qt: the tile-row of Q and O
    uint32_t qt;     // the query tile-row within its head
};

inline Chunk chunk_of(uint32_t ci) {
    Chunk ch;
    ch.seg = ci / chunks_per_seg;
    ch.first = (ci % chunks_per_seg) * chunk_units;
    const uint32_t left = seg_units - ch.first;
    ch.n = left < chunk_units ? left : chunk_units;
    ch.units_per_neo = (ch.n + C - 1) / C;
    ch.rows_per_neo = ch.units_per_neo * rows_per_unit;
    return ch;
}

// Row r (0 <= r < rows_per_neo) of NEO t in chunk `ch`.
inline Row row_of(const Chunk& ch, uint32_t t, uint32_t r) {
    const uint32_t np = ch.units_per_neo;
    uint32_t k = r;    // which of the NEO's units
    bool long_row = false;
    if constexpr (pair_rows) {
        if (r >= np) {  // the long rows, in ascending qt: the units walked backwards
            k = 2 * np - 1 - r;
            long_row = true;
        }
    }
    const uint32_t local = k * C + t;  // strided: unit k of every NEO in one round
    const uint32_t x = ch.first + (local < ch.n ? local : ch.n - 1);
    const uint32_t b = ch.seg / Hkv;
    const uint32_t c = ch.seg % Hkv;
    uint32_t h, qt;
    if constexpr (pair_rows) {
        h = c * group + x / half;
        const uint32_t a = x % half;
        qt = long_row ? S_t - 1 - a : a;
    } else {
        h = c * group + x / S_t;
        qt = x % S_t;
    }
    return Row{(b * Hq + h) * S_t + qt, qt};
}

// The key tiles a query tile-row attends: all with no mask, those up to and including the diagonal with one.
inline uint32_t kv_valid(uint32_t qt) { return is_causal ? qt + 1 : S_t; }

// Whether chunk ci is the last of its segment on this cluster: the NEOs release the resident keys and values
// after it, and the reader loads the next segment's.
inline bool segment_ends_after(uint32_t ci, uint32_t last_ci) {
    return ci == last_ci || chunk_of(ci + 1).seg != chunk_of(ci).seg;
}

}  // namespace sdpa

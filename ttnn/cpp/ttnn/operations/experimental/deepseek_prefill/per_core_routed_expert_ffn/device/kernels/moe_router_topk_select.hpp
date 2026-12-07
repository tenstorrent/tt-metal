// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

// moe_router top-k selection, run by both data-movement RISCs (reader_ / writer_moe_router_topk.cpp). A unit is half a
// row tile: 16 rows (half h of row tile r of head hd) of the [H, T, E] fp32 TILE scores and biased scores, i.e. faces
// 2 h and 2 h + 1 of each expert tile (2 KB, contiguous). Per row the top_k experts by biased score (integer compares
// of order-preserving keys; ties: the lower expert), in descending order.
namespace moe_topk {

constexpr uint32_t HALF_TILE_BYTES = 2048;  // 16 rows of an fp32 tile: two faces
constexpr uint32_t HALF_TILE_WORDS = 512;

// half-unit u = (head, row tile, half): its rows in the core's units and where they live
struct Unit {
    uint32_t head, row_tile, half;
};
template <uint32_t row_tiles>
FORCE_INLINE Unit unit_of(uint32_t u) {
    const uint32_t tile = u / 2;
    return {tile / row_tiles, tile % row_tiles, u % 2};
}

// fp32 bits -> a key whose unsigned order is the float order
FORCE_INLINE uint32_t order_key(uint32_t bits) {
    return bits ^ (static_cast<uint32_t>(static_cast<int32_t>(bits) >> 31) | 0x80000000u);
}

// Reads the unit's ET half tiles of scores, then of biased scores, to l1 (scores at l1, biased at l1 + ET * 2 KB).
template <uint32_t ET, typename Acc>
FORCE_INLINE void read_unit(
    Noc& noc, const Acc& scores_acc, const Acc& biased_acc, uint32_t tile, uint32_t half, uint32_t l1) {
    for (uint32_t t = 0; t < ET; ++t) {
        noc.async_read(
            scores_acc,
            CoreLocalMem<uint32_t>(l1 + t * HALF_TILE_BYTES),
            HALF_TILE_BYTES,
            {.page_id = tile * ET + t, .offset_bytes = half * HALF_TILE_BYTES},
            {});
        noc.async_read(
            biased_acc,
            CoreLocalMem<uint32_t>(l1 + (ET + t) * HALF_TILE_BYTES),
            HALF_TILE_BYTES,
            {.page_id = tile * ET + t, .offset_bytes = half * HALF_TILE_BYTES},
            {});
    }
    noc.async_read_barrier();
    // Blackhole: this RISC's L1 cache may hold these addresses from the previous unit; the NoC does not update it.
    // (The fence also keeps the plain loads below after it.)
    asm volatile("fence" ::: "memory");
}

// The 16 rows' selections: row i's ids (id_base + expert) at ids[i * ids_row_words + j] and its selected unbiased
// scores in the top_k fp32 tiles at `selected` (choice j: tile j, row 16 half + i, column 0).
template <uint32_t ET, uint32_t top_k>
FORCE_INLINE void select_unit(
    uint32_t l1,
    uint32_t half,
    uint32_t id_base,
    volatile tt_l1_ptr uint32_t* selected,
    volatile tt_l1_ptr uint32_t* ids,
    uint32_t ids_row_words) {
    const uint32_t* scores = reinterpret_cast<const uint32_t*>(l1);
    const uint32_t* biased = scores + ET * HALF_TILE_WORDS;
    for (uint32_t i = 0; i < 16; ++i) {
        uint32_t key[top_k] = {}, id[top_k] = {};
        uint32_t n = 0, threshold = 0;
        for (uint32_t t = 0; t < ET; ++t) {
            for (uint32_t f = 0; f < 2; ++f) {
                // columns 16 f .. 16 f + 15 of the row: face 2 half + f, face row i
                const uint32_t* row = biased + t * HALF_TILE_WORDS + f * 256 + i * 16;
                uint32_t v[16];
#pragma GCC unroll 16
                for (uint32_t c = 0; c < 16; ++c) {
                    v[c] = row[c];
                }
                for (uint32_t c = 0; c < 16; ++c) {
                    const uint32_t k = order_key(v[c]);
                    if (n == top_k && k <= threshold) {
                        continue;
                    }
                    uint32_t p = n < top_k ? n++ : top_k - 1;
                    while (p > 0 && key[p - 1] < k) {
                        key[p] = key[p - 1];
                        id[p] = id[p - 1];
                        --p;
                    }
                    key[p] = k;
                    id[p] = t * 32 + f * 16 + c;
                    threshold = key[top_k - 1];
                }
            }
        }
        for (uint32_t j = 0; j < top_k; ++j) {
            const uint32_t e = id[j];
            ids[i * ids_row_words + j] = id_base + e;
            selected[j * 1024 + half * 512 + i * 16] =
                scores[(e >> 5) * HALF_TILE_WORDS + ((e >> 4) & 1) * 256 + i * 16 + (e & 15)];
        }
    }
}

}  // namespace moe_topk

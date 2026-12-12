// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

// moe_router weights, run by both data-movement RISCs (reader_ / writer_moe_router_topk.cpp). A unit is half a row
// tile: 16 rows (half h of row tile r of head hd) of the [H, T, E] fp32 TILE scores, i.e. faces 2 h and 2 h + 1 of
// each expert tile (2 KB, contiguous), and of ttnn.topk's [H, T, top_k + 1] fp32 values and UINT32 ids (face 2 h).
// ttnn.topk (not stable) gives the top_k + 1 biased scores in descending order; the rule "ties: the lower expert" is
// restored here: equal values among the first top_k are put in expert order, and a row whose top_k-th and
// (top_k + 1)-th values are equal (a tie across the cut, rare) is selected again from its biased scores.
// Per RISC l1 layout: scores ET x 2 KB | ids 1 KB | values 1 KB | biased ET x 2 KB (read only for such rows).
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

constexpr uint32_t unit_bytes(uint32_t ET) { return (2 * ET + 1) * HALF_TILE_BYTES; }

// fp32 bits -> a key whose unsigned order is the float order
FORCE_INLINE uint32_t order_key(uint32_t bits) {
    return bits ^ (static_cast<uint32_t>(static_cast<int32_t>(bits) >> 31) | 0x80000000u);
}

// Reads the unit's ET half tiles of scores, and its ids and values (16 rows x 16 words each, face 2 half).
template <uint32_t ET, typename Acc, typename TopAcc>
FORCE_INLINE void read_unit(
    Noc& noc,
    const Acc& scores_acc,
    const TopAcc& ids_acc,
    const TopAcc& values_acc,
    uint32_t tile,
    uint32_t half,
    uint32_t l1) {
    for (uint32_t t = 0; t < ET; ++t) {
        noc.async_read(
            scores_acc,
            CoreLocalMem<uint32_t>(l1 + t * HALF_TILE_BYTES),
            HALF_TILE_BYTES,
            {.page_id = tile * ET + t, .offset_bytes = half * HALF_TILE_BYTES},
            {});
    }
    const uint32_t top_l1 = l1 + ET * HALF_TILE_BYTES;
    noc.async_read(ids_acc, CoreLocalMem<uint32_t>(top_l1), 1024, {.page_id = tile, .offset_bytes = half * 2048}, {});
    noc.async_read(
        values_acc, CoreLocalMem<uint32_t>(top_l1 + 1024), 1024, {.page_id = tile, .offset_bytes = half * 2048}, {});
    noc.async_read_barrier();
    // Blackhole: this RISC's L1 cache may hold these addresses from the previous unit; the NoC does not update it.
    // (The fence also keeps the plain loads below after it.)
    asm volatile("fence" ::: "memory");
}

// Row i's top_k experts by its biased scores (ties: the lower expert), from the unit's biased half tiles.
template <uint32_t ET, uint32_t top_k>
FORCE_INLINE void select_row(const uint32_t* biased, uint32_t i, uint32_t* id) {
    uint32_t key[top_k] = {};
    uint32_t n = 0, threshold = 0;
    for (uint32_t t = 0; t < ET; ++t) {
        for (uint32_t f = 0; f < 2; ++f) {
            const uint32_t* row = biased + t * HALF_TILE_WORDS + f * 256 + i * 16;
            for (uint32_t c = 0; c < 16; ++c) {
                const uint32_t k = order_key(row[c]);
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
}

// The 16 rows' selections: row i's ids (id_base + expert) at ids[i * ids_row_words + j] and its selected unbiased
// scores in the top_k fp32 tiles at `selected` (choice j: tile j, row 16 half + i, column 0).
template <uint32_t ET, uint32_t top_k, typename Acc>
FORCE_INLINE void select_unit(
    Noc& noc,
    const Acc& biased_acc,
    uint32_t tile,
    uint32_t l1,
    uint32_t half,
    uint32_t id_base,
    volatile tt_l1_ptr uint32_t* selected,
    volatile tt_l1_ptr uint32_t* ids,
    uint32_t ids_row_words) {
    const uint32_t* scores = reinterpret_cast<const uint32_t*>(l1);
    const uint32_t* chosen = scores + ET * HALF_TILE_WORDS;  // face row i: words i * 16 ..
    const uint32_t* values = chosen + 256;
    const uint32_t biased_l1 = l1 + (ET + 1) * HALF_TILE_BYTES;
    bool biased_read = false;
    for (uint32_t i = 0; i < 16; ++i) {
        uint32_t id[top_k];
        // a tie across the cut: select again (top_k 16: the next value is not read, always)
        if (top_k == 16 || values[i * 16 + top_k - 1] == values[i * 16 + top_k]) {
            if (!biased_read) {
                for (uint32_t t = 0; t < ET; ++t) {
                    noc.async_read(
                        biased_acc,
                        CoreLocalMem<uint32_t>(biased_l1 + t * HALF_TILE_BYTES),
                        HALF_TILE_BYTES,
                        {.page_id = tile * ET + t, .offset_bytes = half * HALF_TILE_BYTES},
                        {});
                }
                noc.async_read_barrier();
                asm volatile("fence" ::: "memory");
                biased_read = true;
            }
            select_row<ET, top_k>(reinterpret_cast<const uint32_t*>(biased_l1), i, id);
        } else {
            // the top_k are right; equal values in expert order
            uint32_t key[top_k];
            for (uint32_t j = 0; j < top_k; ++j) {
                const uint32_t c = chosen[i * 16 + j];
                uint32_t p = j;
                const uint32_t k = order_key(values[i * 16 + j]);
                while (p > 0 && key[p - 1] == k && id[p - 1] > c) {
                    key[p] = key[p - 1];
                    id[p] = id[p - 1];
                    --p;
                }
                key[p] = k;
                id[p] = c;
            }
        }
        for (uint32_t j = 0; j < top_k; ++j) {
            const uint32_t e = id[j] < ET * 32 ? id[j] : 0;  // rows past T (tile padding): any expert, not written
            ids[i * ids_row_words + j] = id_base + e;
            selected[j * 1024 + half * 512 + i * 16] =
                scores[(e >> 5) * HALF_TILE_WORDS + ((e >> 4) & 1) * 256 + i * 16 + (e & 15)];
        }
    }
}

}  // namespace moe_topk

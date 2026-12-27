// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_lanes attention: B lanes x R rows, each lane on its own N cores.  A lane's R rows x 6 local heads are the rows
// h * R + j of ONE query tile row, and its cores share the lane's union of selected KV blocks (union.cpp): a KV row is
// read once per lane, and a row that did not select it has -inf in the mask.  Roles of a lane's core p (kernels run on
// every core and take their roles from p):
// - part: its share of the union's blocks, in chunks of 8 (32 KV rows): S = Q K^T / 16 + mask, its row maxima to the
// lane's
//   lead, then with the lane's row maxima m*: P = exp(S - m*), O_t = P V_t (t < 8) and L^T = 1 x P^T.
// - lead (p = LEAD): waits until all N cores have started (their writes land in each other's buffers), releases them,
// and
//   reduces the parts' maxima to m*; the merge cores each fold the maxima of the parts p, p + 8, .. first and hand m*
//   to them.
// - merge (p < 8): sums the parts' O_p and L, divides, multiplies by sigmoid(gate) and writes the lane's rows of the
// six
//   output tiles 8 h + p.
#pragma once
#include <cstdint>

constexpr uint32_t CB_QROWS = 0, CB_KVROWS = 1, CB_MASK = 2, CB_ONES = 3, CB_MSTAR = 4, CB_LISTS = 5, CB_FLAGC = 6;
constexpr uint32_t CB_FLAGW = 7, CB_LAND = 8, CB_GATE = 9, CB_MLAND = 10, CB_SCRATCH = 11, CB_SCALER = 12;
constexpr uint32_t CB_Q = 16, CB_V = 17, CB_K = 24, CB_S = 18, CB_P = 19, CB_O = 20, CB_OUT = 21, CB_SM = 22,
                   CB_MAX = 23;
constexpr uint32_t SEM_GO = 0, SEM_MAX = 1, SEM_LAND = 3;
constexpr uint32_t SEM_SLOT = 4, SEM_HALF = 5;  // KV chunks whose slot is free, chunks whose second half has landed
constexpr uint32_t SEM_O = 6;                   // the partial tiles are ready: the reader sends half of them
constexpr uint32_t HEADS = 6, V_TILES = 8, ROW_TILES = 16, ROW_BYTES = 1024, TILE_BF16 = 2048, O_TILES = V_TILES + 1;
constexpr uint32_t CHUNK_BLOCKS = 8, BLOCK_TOKENS = 4, MERGES = V_TILES, LEAD = MERGES;
// The part number of core p is p - PART_FIRST: with ATTEND_MERGES_APART the merges have no part (and none of its
// buffers, which would lie behind their landing tiles).
#if defined(ATTEND_MERGES_APART)
constexpr uint32_t PART_FIRST = MERGES;
#else
constexpr uint32_t PART_FIRST = 0;
#endif
constexpr uint32_t LIST_HEADER = 16, MAX_SLOT_BYTES = 64;
constexpr uint32_t SHARED_FROM = 2;             // blocks a part from which on the union is split by the parts' shares
constexpr uint32_t KV_SLOTS = ATTEND_KV_SLOTS;  // chunks in CB_KVROWS
// CB_MLAND: on a merge the maxima of its parts, on the lead those of the merges behind them, on every core m* last
template <uint32_t parts>
constexpr uint32_t LEAD_SLOTS = (parts + MERGES - 1) / MERGES;
template <uint32_t parts>
constexpr uint32_t MSTAR_SLOT = LEAD_SLOTS<parts> + MERGES;
constexpr uint32_t MARK = 0x4D415831;  // the last word of a landed maxima slot

// Byte offset of row r, column half (0: 0-15, 1: 16-31) in a bf16 tile.
constexpr uint32_t half_row(uint32_t r, uint32_t half) { return (((r >> 4) << 1) + half) * 512 + (r & 15) * 32; }

// bf16 bits as a 16-bit key ordered as the values (-inf lowest), and back.
constexpr uint32_t order_key(uint32_t bits) { return bits & 0x8000 ? 0xFFFF - bits : bits | 0x8000; }
constexpr uint32_t key_bits(uint32_t key) { return key & 0x8000 ? key & 0x7FFF : 0xFFFF - key; }

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE volatile tt_l1_ptr uint32_t* words_at(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}

// CB_LISTS: the counts of the lane's lists (128 bytes), this core's entries (CHUNK_BLOCKS words a chunk; NONE past the
// union's end), then the pieces of the lists they were read as.
constexpr uint32_t NONE = 0;  // no block: an entry's mask is never empty
constexpr uint32_t COUNTS_BYTES = 128, CHUNK_BYTES = CHUNK_BLOCKS * 4, PIECE_BYTES = CHUNK_BYTES + 16;

FORCE_INLINE const uint32_t* chunk_entries(uint32_t lists_l1, uint32_t chunk) {
    return reinterpret_cast<const uint32_t*>(lists_l1 + COUNTS_BYTES + chunk * CHUNK_BYTES);
}

// The union is the lane's lists in a row; f(chunk, entry in it, list, index in the list, entries) for every piece of
// its `blocks` blocks from `index` on, CHUNK_BLOCKS a chunk, that lies in one list.
template <typename F>
FORCE_INLINE void each_piece(const uint32_t* counts, uint32_t index, uint32_t blocks, F&& f) {
    uint32_t q = 0, passed = 0;
    for (uint32_t done = 0; done < blocks;) {
        while (index >= passed + counts[q]) {
            passed += counts[q++];
        }
        const uint32_t e = done % CHUNK_BLOCKS, left = passed + counts[q] - index;
        uint32_t n = left < CHUNK_BLOCKS - e ? left : CHUNK_BLOCKS - e;
        n = n < blocks - done ? n : blocks - done;
        f(done / CHUNK_BLOCKS, e, q, index - passed, n);
        done += n;
        index += n;
    }
}

// CB_LAND: a tile per part, then the row sums, a row per part of LAND_SUMS tiles (zeros where no part writes one).
constexpr uint32_t PARTS_A_TILE = 32;
constexpr uint32_t sums_tiles(uint32_t parts) { return (parts + PARTS_A_TILE - 1) / PARTS_A_TILE; }

// Of `part`'s partial tiles the four from `first` on, each with the row sums, to the merges of the same numbers;
// `at_merge`(merge, address) their NoC address. Only the rows of the heads' tile, and of the sums' (L^T: a row of
// them).
template <uint32_t tile_rows, uint32_t parts, typename At>
FORCE_INLINE void send_partials(uint32_t o, uint32_t land, uint32_t part, uint32_t first, At&& at_merge) {
    constexpr uint32_t upper = (tile_rows < 16 ? tile_rows : 16) * 32, count = MERGES / 2;
    const uint32_t to = land + part * TILE_BF16, sums = land + (parts + part / PARTS_A_TILE) * TILE_BF16;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t t = first + (part + i) % count, from = o + t * TILE_BF16;  // not all parts to one merge at once
        if constexpr (upper == 512) {
            noc_async_write(from, at_merge(t, to), 1024);
        } else {
            noc_async_write(from, at_merge(t, to), upper);
            noc_async_write(from + 512, at_merge(t, to + 512), upper);
        }
        if constexpr (tile_rows > 16) {
            for (uint32_t face = 2; face < 4; ++face) {
                noc_async_write(from + face * 512, at_merge(t, to + face * 512), (tile_rows - 16) * 32);
            }
        }
        for (uint32_t half = 0; half < (tile_rows > 16 ? 2 : 1); ++half) {
            noc_async_write(
                o + V_TILES * TILE_BF16 + half * 512, at_merge(t, sums + half_row(part % PARTS_A_TILE, half)), 32);
        }
    }
    noc_async_write_barrier();
    for (uint32_t t = first; t < first + count; ++t) {
        noc_semaphore_inc(at_merge(t, get_semaphore(SEM_LAND)), 1);
    }
}

// The blocks of a chunk whose bit in `which` is set: each entry's four KV rows (or zeros) to its place in the slot at
// `slot`; the caller barriers.  The two halves of a chunk are read on the two NoCs: on one, the cores far along it
// starve.
template <typename Tensor>
FORCE_INLINE void read_blocks(
    const Tensor& kv, uint32_t lane_first, const uint32_t* entries, uint32_t which, uint32_t slot) {
    for (uint32_t e = 0; e < CHUNK_BLOCKS; ++e) {
        if (((which >> e) & 1) == 0) {
            continue;
        }
        const uint32_t to = slot + e * BLOCK_TOKENS * ROW_BYTES;
        if (entries[e] != 0) {
            const uint32_t row = lane_first + (entries[e] >> 16) * BLOCK_TOKENS;
            for (uint32_t t = 0; t < BLOCK_TOKENS; ++t) {
                noc_async_read(kv.get_noc_addr(row + t), to + t * ROW_BYTES, ROW_BYTES);
            }
        } else {
            for (uint32_t done = 0; done < BLOCK_TOKENS * ROW_BYTES; done += MEM_ZEROS_SIZE) {
                noc_async_read(get_noc_addr(MEM_ZEROS_BASE), to + done, MEM_ZEROS_SIZE);
            }
        }
    }
}
#endif

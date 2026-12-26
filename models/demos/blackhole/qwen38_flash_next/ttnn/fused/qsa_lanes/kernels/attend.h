// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_lanes attention: B lanes x R rows, each lane on its own N cores.  A lane's R rows x 6 local heads are the rows
// h * R + j of ONE query tile row, and its cores share the lane's union of selected KV blocks (union.cpp): a KV row is
// read once per lane, and a row that did not select it has -inf in the mask.  Roles of a lane's core p (kernels run on
// every core and take their roles from p):
// - part: the union's chunks (8 blocks = 32 KV rows) p, p + N, ...: S = Q K^T / 16 + mask, its row maxima to the lane's
//   lead, then with the lane's row maxima m*: P = exp(S - m*), O_t = P V_t (t < 8) and L = P x 1.
// - lead (p = LEAD): waits until all N cores have started (their writes land in each other's buffers), releases them,
// and
//   reduces the parts' maxima to the tile m*; the merge cores each fold the maxima of the parts p, p + 8, .. first.
// - merge (p < 8): sums the parts' O_p and L, divides, multiplies by sigmoid(gate) and writes the lane's rows of the
// six
//   output tiles 8 h + p.
#pragma once
#include <cstdint>

constexpr uint32_t CB_QROWS = 0, CB_KVROWS = 1, CB_MASK = 2, CB_ONES = 3, CB_MSTAR = 4, CB_LISTS = 5, CB_FLAGC = 6;
constexpr uint32_t CB_FLAGW = 7, CB_LAND = 8, CB_GATE = 9, CB_MLAND = 10, CB_SCRATCH = 11, CB_SCALER = 12;
constexpr uint32_t CB_Q = 16, CB_KVT = 17, CB_S = 18, CB_P = 19, CB_O = 20, CB_OUT = 21, CB_SM = 22, CB_MAX = 23;
constexpr uint32_t SEM_GO = 0, SEM_MAX = 1, SEM_MSTAR = 2, SEM_LAND = 3;
constexpr uint32_t SEM_SLOT = 4, SEM_HALF = 5;  // KV chunks whose slot is free, chunks whose second half has landed
constexpr uint32_t SEM_O = 6;                   // the partial tiles are ready: the reader sends half of them
constexpr uint32_t HEADS = 6, V_TILES = 8, ROW_TILES = 16, ROW_BYTES = 1024, TILE_BF16 = 2048, O_TILES = V_TILES + 1;
constexpr uint32_t CHUNK_BLOCKS = 8, BLOCK_TOKENS = 4, MERGES = V_TILES, LEAD = MERGES;
constexpr uint32_t LIST_HEADER = 16, MAX_SLOT_BYTES = 64;
constexpr uint32_t KV_SLOTS = 3;       // chunks in CB_KVROWS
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
// the chunks p, p + parts, .. that lies in one list.
template <uint32_t lists, typename F>
FORCE_INLINE void each_piece(const uint32_t* counts, uint32_t p, uint32_t parts, uint32_t chunks, F&& f) {
    uint32_t q = 0, passed = 0;
    for (uint32_t c = 0; c < chunks; ++c) {
        uint32_t index = (p + c * parts) * CHUNK_BLOCKS;
        for (uint32_t e = 0; e < CHUNK_BLOCKS;) {
            while (q < lists && index >= passed + counts[q]) {
                passed += counts[q++];
            }
            if (q == lists) {
                return;
            }
            const uint32_t left = passed + counts[q] - index, n = left < CHUNK_BLOCKS - e ? left : CHUNK_BLOCKS - e;
            f(c, e, q, index - passed, n);
            e += n;
            index += n;
        }
    }
}

// The partial tiles [first, last) and L to the merges of the same numbers; `at_merge`(merge, address) their NoC
// address. Only the rows of the heads' tile: its upper faces and the first rows of its lower ones.
template <uint32_t tile_rows, typename At>
FORCE_INLINE void send_partials(uint32_t o, uint32_t land, uint32_t first, uint32_t last, At&& at_merge) {
    const auto send = [&](uint32_t t, uint32_t from, uint32_t to) {
        noc_async_write(from, at_merge(t, to), TILE_BF16 / 2);
        if constexpr (tile_rows > 16) {
            for (uint32_t face = 2; face < 4; ++face) {
                noc_async_write(from + face * 512, at_merge(t, to + face * 512), (tile_rows - 16) * 32);
            }
        }
    };
    for (uint32_t t = first; t < last; ++t) {
        send(t, o + t * TILE_BF16, land);
        send(t, o + V_TILES * TILE_BF16, land + TILE_BF16);
    }
    noc_async_write_barrier();
    for (uint32_t t = first; t < last; ++t) {
        noc_semaphore_inc(at_merge(t, get_semaphore(SEM_LAND)), 1);
    }
}

// Blocks [first, last) of a chunk: each entry's four KV rows (or zeros) to its place in the slot at `slot`; the caller
// barriers.  The two halves of a chunk are read on the two NoCs: on one, the cores far along it starve.
template <typename Tensor>
FORCE_INLINE void read_blocks(
    const Tensor& kv, uint32_t lane_first, const uint32_t* entries, uint32_t first, uint32_t last, uint32_t slot) {
    for (uint32_t e = first; e < last; ++e) {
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

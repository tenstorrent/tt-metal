// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_rows_attend: the sparse attention, output gate and out-projection of R query rows (__init__.py has the data
// flow). Constants shared by its kernels; the Python side mirrors them.
//
// A "query tile" holds the rows of the six local heads as tile rows t = head x MAX_ROWS + r, t < QUERIES; R (1 or
// MAX_ROWS) of each head's are valid, the others zero queries whose results are never used.

#pragma once

#include <cstdint>

namespace attend {

constexpr uint32_t HEADS = 6;
constexpr uint32_t DIM_TILES = 8;                             // 256 columns of a query, key or value head
constexpr uint32_t KV_TILES = 2 * DIM_TILES;                  // a cache row is [V | K]
constexpr uint32_t KV_BYTES = 1024, HALF_BYTES = 512;         // a bf16 cache row, its V or K half
constexpr uint32_t BLOCK = 4, TOPK = 512;                     // cache rows of a block; blocks a row selects
constexpr uint32_t CHUNK = 32, CHUNK_BLOCKS = CHUNK / BLOCK;  // cache rows a part takes at a time
constexpr uint32_t MAX_ROWS = 4,
                   MAX_CHUNKS = 4;  // R at most; a part's chunks (at most R x TOPK + 2 blocks over 65 parts)
constexpr uint32_t QUERIES = MAX_ROWS * HEADS;
constexpr uint32_t OUT_TILES = HEADS * DIM_TILES;  // the gated rows
constexpr uint32_t S16 = MAX_ROWS * 64;            // a gated short tile: four rows of face 0, then of face 1
constexpr uint32_t T16 = 2048, T32 = 4096, FACE16 = 512, FACE32 = 1024;

// CBs
constexpr uint32_t CB_KVROWS = 0;  // parts: a chunk's cache rows, row major
constexpr uint32_t CB_MASK = 1;    // parts: [entry e, row r] = 0 where e is selected by row r, else MASKED
constexpr uint32_t CB_UNIT = 2;    // parts: [t, r] = 1 where t is a query of row r
constexpr uint32_t CB_ONES = 3;    // parts: column 0 all ones
constexpr uint32_t CB_QROWS = 4;   // hub: the queries, row major
constexpr uint32_t CB_PEAKS = 5;   // hub: [part, t] = the part's largest score of query t
constexpr uint32_t CB_SUMS = 6;    // hub: [part, t] = the part's sum of weights
constexpr uint32_t CB_LAND = 7;    // merges: every part's weighted values
constexpr uint32_t CB_GATE = 8;    // merges: the gate's columns as a query tile
constexpr uint32_t CB_IDS = 9;     // parts: scratch of the selection (part_reader.cpp)
constexpr uint32_t CB_COUNT = 10, CB_COUNT_W = 11;  // parts: live chunks, for the compute and the writer
constexpr uint32_t CB_Q = 12;                       // every core: the query tiles (hub's multicast)
constexpr uint32_t CB_PEAK = 13;                    // every core: [t, 0] = query t's largest score, zeros elsewhere
constexpr uint32_t CB_SCALE = 14;                   // every core: [t, 0] = 1 / the sum of query t's weights
constexpr uint32_t CB_TABLE = 15;                   // parts: [block / OWNERS] = the rows (bits) that select the block
constexpr uint32_t CB_KV = 16;                      // parts: tilized chunks
constexpr uint32_t CB_S = 17;  // parts: scores; tile 0's spare rows carry the part's peaks (part_peaks)
constexpr uint32_t CB_S_TOKEN = 18;
constexpr uint32_t CB_P = 19;       // parts: weights
constexpr uint32_t CB_O = 20;       // parts: weighted values
constexpr uint32_t CB_L = 21;       // parts: [t, 0] = the sum of query t's weights
constexpr uint32_t CB_QT = 23;      // hub: the query tiles
constexpr uint32_t CB_FOLDED = 24;  // hub: the peaks, then the scales (folded_word)
constexpr uint32_t CB_GATED = 26;   // merges
constexpr uint32_t CB_SCRATCH = 27;
constexpr uint32_t CB_LIST = 28;  // every core: the selected blocks (entry()), gathered and multicast by the hub
constexpr uint32_t CB_COUNTS =
    29;  // every core: on the hub the parts' block counts, then the parts' offsets, the total

// program semaphores (every core)
constexpr uint32_t SEM_Q = 0, SEM_PEAK = 1, SEM_SCALE = 2;                 // the hub's multicasts landed
constexpr uint32_t SEM_PEAKS = 3, SEM_SUMS = 4, SEM_O = 5, SEM_GATED = 6;  // arrivals
constexpr uint32_t SEM_STAGE = 7, SEM_SELECT = 8;  // the selection: the hub's stage (Stage), the parts' arrivals

// The selection's stages, set by the hub.  RUNNING: every part runs the program; MARKED: every id reached its block's
// owner; COUNTED: the parts' offsets into the list landed; LISTED: the list landed.
enum Stage : uint32_t { RUNNING = 1, MARKED = 2, COUNTED = 3, LISTED = 4 };
constexpr uint32_t OWNERS = 64;  // block b is counted by part b % OWNERS
// a selected block: its index, and the rows that select it whole
constexpr uint32_t ROW_BITS = 24;
constexpr uint32_t entry(uint32_t block, uint32_t rows) { return block | (rows << ROW_BITS); }

constexpr uint32_t MASKED = 0xC81C;          // bf16 -159744: a score no query reaches
constexpr uint32_t NO_PEAK = 0xFF7FFFFF;     // the lowest fp32
constexpr float SCORE_SCALE = 1.0f / 16.0f;  // 256^-1/2, applied with the exponential

// element (row, column) of a 32 x 32 tile
constexpr uint32_t element(uint32_t row, uint32_t column) {
    return ((row >> 4) * 2 + (column >> 4)) * 256 + (row & 15) * 16 + (column & 15);
}
// where part_peaks leaves query t's value in tile 0: rows 24..31, a column per group of four queries
constexpr uint32_t peak_element(uint32_t t) {
    const uint32_t group = t >> 2;
    return element(24 + ((group >> 1) & 1) * 4 + (t & 3), (group >> 2) * 16 + (group & 1));
}
// where hub_fold leaves query t's value: row = (face, column parity), column = the vector lane
constexpr uint32_t folded_element(uint32_t t) { return ((t >> 4) * 2 + (t & 1)) * 16 + (t & 14); }

}  // namespace attend

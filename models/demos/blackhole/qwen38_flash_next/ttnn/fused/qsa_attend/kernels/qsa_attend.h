// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_attend: the QSA decode step's sparse attention over the selected KV rows and the gated output, as one program
// (flash-decode over many cores).  Roles, each one rectangle of logical cores inside the first group of NoC-contiguous
// worker columns (multicasts must not span the DRAM columns; ttnn/fused/qsa_attend/__init__.py):
//   parts  (PARTS cores): part i takes selection entries [i * PART_ENTRIES, +PART_ENTRIES) in CHUNKS chunks of 32,
//          reads those KV rows, scores the six local query heads, sends its row maxima to the max core, then, with the
//          global maxima, P = exp(S - m*) and O_j = P x V_j (j < 8) and O_8 = P x ones (the row sums), each to merge j.
//   max    (1 core): m*[h] = max over parts, multicast to the parts as a tile whose row h holds m*[h] in every column.
//   merges (9 cores): merge j sums the parts' O_j in fp32; merge 8's sum (the softmax denominators) goes to merges 0-7,
//          which divide, multiply by sigmoid(gate) and write rows 0-5 of their tile into row 0 of output tiles 8h + j.
// The global maximum is only the softmax shift: every part uses the same m*, so its precision does not matter.
// Sync: program semaphores as monotonic counters (halfprog's Flag); merges and the max core raise READY on every part
// at start, and parts write into their circular buffers only after all of them have (program overlap).

#pragma once

#include <cstdint>

namespace qsa_attend {

constexpr uint32_t CB_QROWS = 0;     // 32 query rows x 512 bf16, row-major (tilize input; rows 0-5 = the local heads)
constexpr uint32_t CB_KVROWS = 1;    // CHUNKS x 32 packed KV rows [V | K] x 512 bf16, row-major
constexpr uint32_t CB_MASK = 2;      // CHUNKS bf16 tiles: -inf in rows 0-5 of the columns of masked entries
constexpr uint32_t CB_ONES = 3;      // one bf16 tile of ones (the row sums as a matmul)
constexpr uint32_t CB_MSTAR = 4;     // fp32 tile from the max core: row h = m*[h] in every column
constexpr uint32_t CB_ZERO = 5;      // 1 KB of zeros: the rows of masked entries
constexpr uint32_t CB_IDX = 6;       // this part's selection entries (uint32)
constexpr uint32_t CB_MLAND = 7;     // max core: PARTS x 32 B (six fp32 row maxima per part)
constexpr uint32_t CB_LAND = 8;      // merges: PARTS fp32 tiles (O_j of every part)
constexpr uint32_t CB_GATE = 9;      // merges 0-7: bf16 tile, row h = head h's gate columns 32j .. 32j + 31
constexpr uint32_t CB_L = 10;        // merges 0-7: fp32 tile of the summed row sums (from merge 8)
constexpr uint32_t CB_SCRATCH = 11;  // fp32 tile of scratch (max core: the m* tile; parts: the maxima words)
constexpr uint32_t CB_SEL = 12;      // parts (select 1, 2): the selection rows' slices (1 KB)
constexpr uint32_t CB_SCORES = 13;   // parts (select 2): this part's slice of the block scores (bf16)
constexpr uint32_t CB_HIST = 14;     // max core (select 2): the select rounds' histograms and per-part counts
constexpr uint32_t CB_SELCTL = 15;   // parts (select 2): the coordinator's answers
constexpr uint32_t CB_FLAG = 24;     // parts: this part's count of valid entries (0: an empty part), for compute
constexpr uint32_t CB_FLAGW = 28;    // parts: the same count, for the writer (one consumer RISC per CB)
constexpr uint32_t CB_STAMP = 29;    // stage stamps (kernels/stamps.h): 64 B per data-movement RISC
constexpr uint32_t CB_SM = 27;       // parts: a copy of the masked scores for the writer's maxima
constexpr uint32_t CB_PFLAG = 25;    // merges: one word per part, 1 when the part sent its tile
constexpr uint32_t CB_MLIST = 26;    // merges: [live count, live part indices...] for compute
constexpr uint32_t CB_LIST = 23;     // select 2: the 512 top block ids (built on the max core, multicast to the parts)
constexpr uint32_t CB_Q = 16;        // 16 bf16 query tiles
constexpr uint32_t CB_KVT = 17;      // CHUNKS x 16 bf16 KV tiles (0-7 V, 8-15 K per chunk)
constexpr uint32_t CB_S = 18;        // CHUNKS fp32 masked score tiles
constexpr uint32_t CB_P = 19;        // CHUNKS bf16 probability tiles
constexpr uint32_t CB_O = 20;        // 9 fp32 tiles: O_0 .. O_7, row sums
constexpr uint32_t CB_MOUT = 21;     // merges 0-7: the bf16 result tile
constexpr uint32_t CB_ACC = 22;      // merge 8: the fp32 row-sum tile

constexpr uint32_t SEM_READY = 0;   // on parts: local, the writer's READY wait passed (releases the reader, select 2)
constexpr uint32_t SEM_M = 1;       // on the max core: parts' maxima landed
constexpr uint32_t SEM_MSTAR = 2;   // on parts: the m* tile landed
constexpr uint32_t SEM_O = 3;       // on merges: parts' O tiles landed
constexpr uint32_t SEM_LREADY = 4;  // unused (LREADY is a started handshake)
constexpr uint32_t SEM_L = 5;       // on merges 0-7: the row-sum tile landed
constexpr uint32_t SEM_SEL_ARRIVE = 6;  // on the max core (select 2): parts done with a select round
constexpr uint32_t SEM_SEL_GO = 7;      // on parts (select 2): the coordinator's answer to round r landed (= r)

constexpr uint32_t HEADS = 6;
constexpr uint32_t ROW_TILES = 16;  // 512 columns
constexpr uint32_t V_TILES = 8;     // 256 columns of V, the output head dim
constexpr uint32_t O_TILES = V_TILES + 1;
constexpr uint32_t ROW_BYTES = 1024;
constexpr uint32_t TILE_BF16 = 2048;
constexpr uint32_t TILE_FP32 = 4096;
constexpr uint32_t MAXIMA_BYTES = 32;
// fold_landing: a part's maxima row, then 16 B over its words 4-7 ending in this mark (the second write on the same NoC
// to the same core lands after the row), so the max core folds each row as it lands
constexpr uint32_t MLAND_MARK = 0x4D4C4E44u;
constexpr uint32_t MASKED = 0xFFFFFFFFu;
constexpr uint32_t READY_CORES = 10;  // the 9 merges and the max core raise READY on every part
constexpr uint16_t BF16_NEG_INF = 0xFF80;

// Element (r, c) of a 32 x 32 tile in face order, as an element index.
constexpr uint32_t tile_index(uint32_t r, uint32_t c) {
    return ((r >> 4) * 2 + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15);
}

// "Started" handshakes (fused/kernels/started.h, host fused/started.py): READY = merges + max core raise on every
// part, the part's writer waits (then releases its reader through the local SEM_READY); LREADY = merges 0-7 raise on
// merge 8, its writer waits.  Named compile-time args ready_count / ready_calls, lready_count / lready_calls.

// Merge index of logical core (x, y): merges 0-7 fill a w-wide rectangle from (x0, y0), merge 8 sits at (x8, y8).
constexpr uint32_t merge_index(uint32_t x, uint32_t y, uint32_t x0, uint32_t y0, uint32_t w, uint32_t x8, uint32_t y8) {
    return (x == x8 && y == y8) ? 8 : (y - y0) * w + (x - x0);
}

// fp32 bits -> unsigned key with the order of the float values (-inf lowest).
// negative: ~bits; positive: bits | sign (branch free: the sign smeared over the word, or'd with the sign bit)
constexpr uint32_t order_key(uint32_t bits) {
    return bits ^ (static_cast<uint32_t>(static_cast<int32_t>(bits) >> 31) | 0x80000000u);
}

}  // namespace qsa_attend

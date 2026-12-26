// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Slab QSA attention: shared layout. The key / value rows [0, P + rows) of the paged-out cache are cut into chunks of
// CHUNK_ROWS rows; chunk c is read and tilized by feeder core c % feeders and multicast into slot c % KV_SLOTS of every
// attention core: V tiles [key tile][8], then K tiles [8][key tile] (the order of a transposed in1 block).
#pragma once
#include <cstdint>

constexpr uint32_t CHUNK_TILES = 8;  // key tiles of a chunk
constexpr uint32_t CHUNK_ROWS = CHUNK_TILES * 32;
constexpr uint32_t DIM_TILES = 8;                           // head dim 256
constexpr uint32_t KV_TILES = 2 * CHUNK_TILES * DIM_TILES;  // tiles of one chunk
constexpr uint32_t KV_SLOTS = 2;
constexpr uint32_t ROPE_TILES = 2;  // the rotary columns: two tiles, cos and sin rows of the same width
constexpr uint32_t HEADS = 6;

// circular buffers: cb_kv is the first of the program, so it has one address on every core
constexpr uint32_t cb_kv = 0, cb_q_raw = 1, cb_gate = 2, cb_rope = 3, cb_gamma = 4, cb_ones = 5, cb_ctl = 6,
                   cb_mask = 7, cb_flags = 8, cb_q = 9, cb_probs = 10, cb_acc = 11, cb_tmp = 12, cb_sig = 13,
                   cb_qn = 14, cb_out = 16;
constexpr uint32_t cb_fixed = 15;
constexpr uint32_t cb_rm = 17, cb_tiles = 18, cb_scratch = 19, cb_scratch2 = 20;  // feeders; the RISCs' scratch

// cb_mask: per query tile and chunk two tiles (rows x the 32 blocks of four key tiles), 1 where a row does not see a
// block. cb_fixed: what turns them into logits of hidden keys, stored transposed as the keys are: per key tile of a
// group of four its (key x block) tile; the (key x key) tile between two zero tiles; then the keys a row's own open
// block hides from it.
constexpr uint32_t HIDE_TILES = CHUNK_TILES / 4, FIXED_BLOCKS = 0, FIXED_KEYS = 4, FIXED_OPEN = 7, FIXED_TILES = 8;
constexpr uint32_t HIDE_BF16 = 0x4400;  // 512, on negated logits: e^(72 - 512) = 0

constexpr uint32_t chunks_of(uint32_t position, uint32_t rows) {
    return (position + rows + CHUNK_ROWS - 1) / CHUNK_ROWS;
}

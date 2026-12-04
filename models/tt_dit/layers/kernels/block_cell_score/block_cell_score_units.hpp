// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// block_cell_score geometry, shared by the reader, compute and writer so they agree without per-core runtime args.
//
// A cell is 16 tokens, a block is G cells. Per head the device holds QT tile rows of reduced Q (32 local cells each)
// and, per shard, QT column tiles of reduced K (32 key cells each, CT tiles wide). Core ci serves head ci / CPH and
// that head's Q tile rows [first, first + count); every core streams all of its head's K once.
//
// K column tile kc of a shard fills block columns [kc * 32 / G, (kc + 1) * 32 / G) of that shard, so group c (K column
// tiles [G c, G c + G), clipped to QT) fills weight column tile c. Only the column tiles holding a real cell are
// streamed: tiles(real) of them per shard, the last one ragged when real is not a multiple of 32. A group is streamed
// in steps of KS column tiles (the last step of a group may hold fewer), each one batch of KS * CT pages.
//
// Passes: a core runs its rows in pass_count equal shares of at most RP rows (pass_rows, set by the host so that the
// circular buffers of one share fit L1); each pass is the whole program for its rows, with its own K stream.
//
// Exact matmuls (exact_matmuls): the matrix engine adds the products of a matmul in lanes of LANE consecutive inner
// positions and, before the sum, aligns every product of a lane to the lane's largest exponent and rounds it to 10
// fractional bits of that. It is the only place a product loses bits (the four fidelity phases multiply all the bits
// of bf16 operands and the sums of the lanes are accumulated in fp32), and what is lost grows with the spread of the
// products of a lane: with |q| |k| for the scores, with the spread of the exponentials for their sums. So every
// matmul is split into matmuls with one product per lane, which add up in fp32:
//   scores     : the reader stores every Q tile as LANE planes, plane j keeping the columns c with c % LANE == j.
//   block sums : every selector comes as G parts, part a keeping the cell a of every block.
//   row sums   : the all-ones tile comes as LANE parts, part j keeping the rows r with r % LANE == j.

#pragma once

#include <cstdint>

namespace block_cell_score {

// Circular buffers. Pages are tiles (bf16 for q, k, const; fp32 otherwise) but meta (one 64 B page of uint32).
constexpr uint32_t cb_q = 0, cb_k = 1, cb_const = 2, cb_bias = 3, cb_meta = 4, cb_meta_w = 5, cb_p = 6, cb_e = 7,
                   cb_ref = 8, cb_flag = 9, cb_ref_new = 10, cb_alpha = 11, cb_stat = 12, cb_fac = 13, cb_f = 14,
                   cb_ef = 15, cb_w = 16, cb_part = 17, cb_z = 18;
// Constant tiles: zero, SENTINEL, then the G selectors: ksel[i] sums the G cells of a block into column
// i * 32 / G + block. The softmax mode has an all-ones tile after them. With exact matmuls a selector is G tiles (its
// parts, tile KSEL + i * G + a) and the all-ones tile is LANE tiles.
constexpr uint32_t ZERO = 0, SENT = 1, KSEL = 2;
// Meta page words: this shard's real cells, then (from word 8) the real cells of every shard.
constexpr uint32_t META_LOCAL = 0, META_SHARDS = 8, META_BYTES = 64;
constexpr uint32_t BF16_TILE = 2048, FP32_TILE = 4096;
// fp32 bits of -2^100 (a pad key cell's score bias) and +2^100 (a pad query cell's reference).
constexpr uint32_t EXCLUDED = 0xF1800000u, PAD_REF = 0x71800000u;
constexpr uint32_t MAX_ROWS = 4;
constexpr uint32_t LANE = 8;

struct Rows {
    uint32_t head, first, count;
};

template <uint32_t QT, uint32_t CPH>
inline Rows rows_of_core(uint32_t ci) {
    const uint32_t k = ci % CPH;
    const uint32_t first = k * QT / CPH;
    return {ci / CPH, first, (k + 1) * QT / CPH - first};
}

// How many passes a core makes over its count rows (1 <= count <= MAX_ROWS): the fewest equal shares of at most RP.
template <uint32_t RP>
inline uint32_t pass_count(uint32_t count) {
    uint32_t passes = 1;
    while (count % passes != 0 || count / passes > RP) {
        ++passes;
    }
    return passes;
}

// K column tiles of a shard that hold a real cell.
template <uint32_t QT>
inline uint32_t real_tiles(uint32_t real_cells) {
    const uint32_t tiles = (real_cells + 31) / 32;
    return tiles < QT ? tiles : QT;
}

// How many of group c's K column tiles are streamed, given the shard's real tiles.
template <uint32_t G>
inline uint32_t group_tiles(uint32_t tiles, uint32_t c) {
    const uint32_t first = G * c;
    if (tiles <= first) {
        return 0;
    }
    return tiles - first < G ? tiles - first : G;
}

// Whether the last streamed tile of group c is the shard's ragged tile; its real columns are [0, real_cells % 32).
template <uint32_t G>
inline bool group_ragged(uint32_t real_cells, uint32_t tiles, uint32_t c) {
    return (real_cells & 31) != 0 && tiles > G * c && tiles <= G * c + G;
}

// Index of element (r, c) in a 32x32 tile (four 16x16 faces in row-major face order). Column c of a tile is the
// elements whose index is c modulo 16, so the columns of plane j are the indices that are j modulo LANE.
inline uint32_t tile_word(uint32_t r, uint32_t c) {
    const uint32_t face = ((r >> 4) << 1) | (c >> 4);
    return face * 256 + (r & 15) * 16 + (c & 15);
}

}  // namespace block_cell_score

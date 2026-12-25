// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Buffers of attention_ring (tt/vision/attention_ring.py). One region of L1 holds, at different times:
//   projection phase  slots for rows of x and the qkv weight
//   attention         the weights (softmax) of one key chunk
//   output phase      the attention output of all heads for this core's rows, [head][row][2]
// The buffer indices below name the same memory with different page sizes; their pointers never move, tiles are
// addressed from the start, and the token buffers tell when something is there.

#pragma once

#include <cstdint>

namespace layout {
constexpr uint32_t cb_x = 11, cb_wq = 12, cb_g = 13;               // views of the region
constexpr uint32_t cb_ones8 = 10, cb_ones16 = 14, cb_wp = 15;      // tiles that pick the bias rows; proj weight
constexpr uint32_t cb_ones_x = X_BFP8 ? cb_ones8 : cb_ones16;      // the ones tile in the format of x
constexpr uint32_t tok_x = 17, tok_wq = 18, tok_free = 19, tok_own = 20, tok_all = 21, tok_kv = 22, tok_y = 25;
constexpr uint32_t cb_keep = 23, tok_keep = 24;                    // see Keep
constexpr uint32_t SLOTS = X_SLOTS;  // tile rows of x in flight
constexpr uint32_t QKV = 6;    // tile columns of q, k, v of one head
// The qkv weight is Kt + 1 rows of QKV tiles (the last one: the bias); core s of the M cores of a head reads the rows from share(s) to share(s + 1)
constexpr uint32_t share(uint32_t s, uint32_t Kt, uint32_t M) { return (Kt + 1) * s / M; }
// The rows of a group in H pieces, the larger ones first
struct Piece {
    static uint32_t rows(uint32_t n, uint32_t H, uint32_t p) { return n / H + (p < n % H ? 1 : 0); }
    static uint32_t first(uint32_t n, uint32_t H, uint32_t p) { return p * (n / H) + (p < n % H ? p : n % H); }
};
// If a few rows are left over when the rows are shared out, the groups with one row more hand the attention of their last row to
// spare cores (spare_*.cpp), which fetch all they need from a buffer (cb_keep, bfp8 tiles) of the group cores:
//   the core's own keys [2][Kc] and values [Kc][3] | the outputs of the last row [2], written by the spare core | its q [2]
template <uint32_t Kc>
struct Keep {
    static constexpr uint32_t K = 0, V = 2 * Kc, OUT = 5 * Kc, Q = OUT + 2, TILES = Q + 2;
};
constexpr uint32_t sem_kept = 10;    // local: the own chunk is copied, its slot can be used again
constexpr uint32_t sem_result = 11;  // the outputs of the last row are here
constexpr uint32_t sem_base = 12;    // on a spare core: address of cb_keep on the group cores. 0 to 5 there: ready cores per head
constexpr uint32_t SPARE_HEADS = 6, SPARE_ROWS = 2, UNIT = 32;  // heads and rows of a spare core, keys it takes at a time

// The outputs of the heads go around the group: step t (from 1) sends the region part of head (head + 1 - t) mod H to the next core.
constexpr uint32_t sem_own = 13, sem_step = 14;  // local, for the core whose writer sends: its own part is ready; steps sent
}  // namespace layout

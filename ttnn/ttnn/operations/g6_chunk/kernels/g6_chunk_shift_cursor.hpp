// SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_chunk regime "tile_shift" — output-tile cursor shared by its reader and writer, so both
// walk the identical (piece, page, source tiles, shift) sequence.
//
// Page grid of x: [outer, A_d, inner] tile pages around the cut tile axis (H: inner = Wt,
// W: inner = 1). Piece k starts at element k*S of the cut axis; it holds Lt_k tiles along it.
// Output tile g (global over pieces 0..P-1, piece-major) maps to piece k, piece page q =
// (o*Lt_k + t)*inner + c, and is built from source tiles i0 = k*S/32 + t and i0 + 1 along the
// cut axis, shifted by s = k*S mod 32 elements. s == 0 -> the output tile is source tile i0.
// `pair` selects the staging path: true when s != 0, or for every tile when all_pairs (a rank-1
// bfloat8_b x, whose pieces ttnn.chunk returns as bfloat16 even at s == 0).

#pragma once

#include <cstdint>

namespace g6_chunk {

template <
    uint32_t outer,
    uint32_t inner,
    uint32_t A_d,
    uint32_t S,
    uint32_t P,
    uint32_t lt_main,
    uint32_t lt_last,
    bool all_pairs>
struct ShiftCursor {
    static constexpr uint32_t tiles_main = outer * lt_main * inner;  // pages of each piece k < P-1
    uint32_t k, q, shift, src_a, src_b;
    bool pair;

    void decode(uint32_t g) {
        k = g / tiles_main;
        if (k > P - 1) {
            k = P - 1;
        }
        q = g - k * tiles_main;
        const uint32_t lt_k = (k < P - 1) ? lt_main : lt_last;
        const uint32_t slab = lt_k * inner;
        const uint32_t o = q / slab;
        const uint32_t rem = q - o * slab;
        const uint32_t t = rem / inner;
        const uint32_t c = rem - t * inner;
        const uint32_t start = k * S;
        shift = start & 31u;
        pair = all_pairs || shift != 0;
        const uint32_t i0 = (start >> 5) + t;
        src_a = (o * A_d + i0) * inner + c;
        src_b = (i0 + 1 < A_d) ? src_a + inner : src_a;
    }

    // End (exclusive) of the block that starts at g (decoded): at most block_tiles tiles, never
    // past g_end, never past the end of piece k.
    uint32_t block_end(uint32_t g, uint32_t g_end, uint32_t block_tiles) const {
        uint32_t e = g + block_tiles;
        if (k < P - 1 && e > (k + 1) * tiles_main) {
            e = (k + 1) * tiles_main;
        }
        return e < g_end ? e : g_end;
    }
};

}  // namespace g6_chunk

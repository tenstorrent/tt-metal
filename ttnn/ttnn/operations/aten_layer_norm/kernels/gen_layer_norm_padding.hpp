// SPDX-FileCopyrightText: (c) 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_layer_norm: zeroing the tile padding of a partial width (Plan knob SANITIZE_PADDING). Shared by the
// reader (tiles of an interleaved input, as they land) and the combine kernel (a resident shard, in place).
//
// Tile padding may hold anything -- inf or NaN after an op such as log -- and the masks of the statistics are
// multiplications, which keep neither out of a sum. Zeroed at the source, once, every phase behind sees the zero
// padding it sees for a tensor that came from the host.
//
// Only the padding lanes are written. Float32 / Float16_b tiles are 4 faces of 16 x 16 values, row-major inside a
// face; faces 0 / 1 are the left / right half of element rows 0..15, faces 2 / 3 of rows 16..31. A face right of
// the valid columns is one contiguous run (zero_padding_faces: the NoC's zero source moves it, or the RISC); a
// face the valid columns end in is a short run per row (zero_padding_rows: word stores). A block-float tile
// holds no inf or NaN (its values share an exponent per row of 16): nothing is done for it.

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"

namespace gen_layer_norm {

constexpr uint32_t padding_faces = 4;
constexpr uint32_t padding_face_dim = 16;

template <uint32_t cb>
constexpr bool padding_has_lanes =
    get_dataformat(cb) == DataFormat::Float32 || get_dataformat(cb) == DataFormat::Float16_b;
template <uint32_t cb>
constexpr uint32_t padding_value_bytes = get_dataformat(cb) == DataFormat::Float32 ? 4 : 2;
template <uint32_t cb>
constexpr uint32_t padding_face_bytes = padding_face_dim * padding_face_dim * padding_value_bytes<cb>;

// `words` zero words at `p`: eight stores per loop iteration, the rest (the whole of a short run) without a loop.
FORCE_INLINE void zero_words(volatile tt_l1_ptr uint32_t* p, uint32_t words) {
    for (; words >= 8; words -= 8, p += 8) {
        p[0] = 0;
        p[1] = 0;
        p[2] = 0;
        p[3] = 0;
        p[4] = 0;
        p[5] = 0;
        p[6] = 0;
        p[7] = 0;
    }
    switch (words) {
        case 7: p[6] = 0; [[fallthrough]];
        case 6: p[5] = 0; [[fallthrough]];
        case 5: p[4] = 0; [[fallthrough]];
        case 4: p[3] = 0; [[fallthrough]];
        case 3: p[2] = 0; [[fallthrough]];
        case 2: p[1] = 0; [[fallthrough]];
        case 1: p[0] = 0; [[fallthrough]];
        default: break;
    }
}

// The faces of a tile that lie wholly behind `valid_columns`: zero(face_offset_bytes) for each.
template <typename Zero>
FORCE_INLINE void for_each_padding_face(uint32_t valid_columns, uint32_t face_bytes, Zero&& zero) {
    for (uint32_t face = 0; face < padding_faces; ++face) {
        if (valid_columns <= (face % 2) * padding_face_dim) {
            zero(face * face_bytes);
        }
    }
}

// Whole padding faces of the tile `tile_offset_bytes` behind the write pointer of `cb`, over the NoC's zero
// source. The caller issues noc.write_zeros_l1_barrier() behind the last one.
template <uint32_t cb>
FORCE_INLINE void zero_padding_faces_noc(const Noc& noc, uint32_t tile_offset_bytes, uint32_t valid_columns) {
    if constexpr (padding_has_lanes<cb>) {
        CircularBuffer buffer(cb);
        for_each_padding_face(valid_columns, padding_face_bytes<cb>, [&](uint32_t face_offset) {
            noc.async_write_zeros(buffer, padding_face_bytes<cb>, {.offset_bytes = tile_offset_bytes + face_offset});
        });
    }
}

// The same faces by word stores.
template <uint32_t cb>
FORCE_INLINE void zero_padding_faces(uint32_t tile_l1, uint32_t valid_columns) {
    if constexpr (padding_has_lanes<cb>) {
        for_each_padding_face(valid_columns, padding_face_bytes<cb>, [&](uint32_t face_offset) {
            zero_words(
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_l1 + face_offset),
                padding_face_bytes<cb> / sizeof(uint32_t));
        });
    }
}

// The padding columns of the faces the valid columns end in (none when valid_columns is a multiple of 16).
// `halves`: which of the two such faces -- the tile's upper element rows 0..15, its lower rows 16..31 -- so two
// RISCs can share a tile.
constexpr uint32_t padding_upper_half = 1;
constexpr uint32_t padding_lower_half = 2;
constexpr uint32_t padding_both_halves = padding_upper_half | padding_lower_half;
template <uint32_t cb>
FORCE_INLINE void zero_padding_rows(uint32_t tile_l1, uint32_t valid_columns, uint32_t halves = padding_both_halves) {
    if constexpr (padding_has_lanes<cb>) {
        constexpr uint32_t value_bytes = padding_value_bytes<cb>;
        constexpr uint32_t row_words = padding_face_dim * value_bytes / sizeof(uint32_t);
        const uint32_t start = valid_columns % padding_face_dim;
        if (start == 0) {
            return;
        }
        const uint32_t first_face = valid_columns / padding_face_dim;  // 0 or 1; its twin is two faces on
        for (uint32_t face = first_face; face < padding_faces; face += 2) {
            if ((halves & (face < 2 ? padding_upper_half : padding_lower_half)) == 0) {
                continue;
            }
            const uint32_t face_l1 = tile_l1 + face * padding_face_bytes<cb>;
            for (uint32_t r = 0; r < padding_face_dim; ++r) {
                const uint32_t row_l1 = face_l1 + r * padding_face_dim * value_bytes;
                uint32_t first_word = start * value_bytes / sizeof(uint32_t);
                if constexpr (value_bytes == 2) {
                    if (start & 1u) {  // an odd first column shares its word with a valid one
                        reinterpret_cast<volatile tt_l1_ptr uint16_t*>(row_l1)[start] = 0;
                        ++first_word;
                    }
                }
                zero_words(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(row_l1) + first_word, row_words - first_word);
            }
        }
    }
}

// Columns [valid_columns, 32) of the tile at `tile_l1` (a page of `cb`), all by word stores.
template <uint32_t cb>
FORCE_INLINE void zero_padding_columns(uint32_t tile_l1, uint32_t valid_columns) {
    zero_padding_faces<cb>(tile_l1, valid_columns);
    zero_padding_rows<cb>(tile_l1, valid_columns);
}

}  // namespace gen_layer_norm

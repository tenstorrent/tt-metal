// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <climits>
#include "api/tile_constants.h"
#include "ttnn/cpp/ttnn/operations/experimental/kda/prepare_chunk_recurrence/device/kernels/multi_update.hpp"

namespace kda_prep::multi_update {

namespace tile = tt::constants;
constexpr uint32_t bf16_per_word = sizeof(uint32_t) / sizeof(uint16_t);
constexpr uint32_t face_row_words = tile::FACE_WIDTH / bf16_per_word;
constexpr uint32_t face_words = tile::FACE_HW / bf16_per_word;
constexpr uint32_t tile_words = tile::TILE_HW / bf16_per_word;
constexpr uint32_t tile_bytes = tile_words * sizeof(uint32_t);

// Load one face row before writing it. Interleaved L1 loads and dependent
// stores stall both data movement cores on each of the BF16 pairs.
__attribute__((always_inline)) inline void row_burst(volatile uint32_t* dst, const volatile uint32_t* src) {
    uint32_t values[face_row_words];
#pragma GCC unroll face_row_words
    for (uint32_t j = 0; j < face_row_words; ++j) {
        values[j] = src[j];
    }
#pragma GCC unroll face_row_words
    for (uint32_t j = 0; j < face_row_words; ++j) {
        dst[j] = values[j];
    }
}

// The burst addresses words. The scalar gate and beta paths address BF16 elements.
constexpr uint32_t row_start(uint32_t row) {
    return (row / tile::FACE_HEIGHT) * (tile::TILE_WIDTH / tile::FACE_WIDTH) * face_words +
           (row % tile::FACE_HEIGHT) * face_row_words;
}
constexpr uint32_t column_start(uint32_t col) {
    return (col / tile::FACE_WIDTH) * tile::FACE_HW + col % tile::FACE_WIDTH;
}

// Read one chunk of updates from a token tile. The caller clears
// absent query rows, unused V columns and invalid tails before the row copies.
template <Field field, Layout layout>
inline void expand(
    volatile uint32_t* dst, const volatile uint32_t* src, uint32_t head, uint32_t chunk, uint32_t valid) {
    const uint32_t first = chunk % layout.updates * tile::TILE_HEIGHT;
    if constexpr (field == Field::gate || field == Field::beta) {
        const auto* scalars = reinterpret_cast<const volatile uint16_t*>(src);
        for (uint32_t row = 0; row < tile::TILE_HEIGHT; ++row) {
            const uint32_t step = (first + row) % layout.updates;
            const uint32_t offset = row_start((first + row) / layout.updates) * bf16_per_word + column_start(head);
            if constexpr (field == Field::gate) {
                // Broadcast the first update's scalar. Later updates apply zero log decay.
                const uint32_t g = row < valid && step == 0 ? scalars[offset] : 0;
                const uint32_t pair = g | (g << (sizeof(uint16_t) * CHAR_BIT));
                auto* out = dst + row_start(row);
#pragma GCC unroll face_row_words
                for (uint32_t j = 0; j < face_row_words; ++j) {
                    out[j] = pair;
                    out[j + face_words] = pair;
                }
            } else {
                // The FP32 beta sigmoid consumes row zero, followed by a transpose.
                auto* beta = reinterpret_cast<volatile uint16_t*>(dst);
                beta[column_start(row)] = row < valid ? scalars[step * tile::TILE_HW + offset] : 0;
            }
        }
    } else {
        constexpr bool query = field == Field::q;
        constexpr uint32_t columns = field == Field::v ? layout.value_tiles : layout.key_tiles;
        // Match ordinary prep, including Q on padded rows. Only the padded outputs see those queries.
        const uint32_t stop = query ? tile::TILE_HEIGHT : valid;
        const uint32_t start = query ? layout.updates - 1 - first % layout.updates : 0;
        for (uint32_t row = start; row < stop; row += query ? layout.updates : 1) {
            const uint32_t step = query ? 0 : (first + row) % layout.updates;
            const auto* in = src + step * columns * tile_words + row_start((first + row) / layout.updates);
            auto* out = dst + row_start(row);
            for (uint32_t col = 0; col < columns; ++col) {
                row_burst(out + col * tile_words, in + col * tile_words);
                row_burst(out + col * tile_words + face_words, in + col * tile_words + face_words);
            }
        }
    }
}
}  // namespace kda_prep::multi_update

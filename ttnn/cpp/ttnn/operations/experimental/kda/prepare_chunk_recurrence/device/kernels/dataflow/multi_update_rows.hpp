// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/cpp/ttnn/operations/experimental/kda/prepare_chunk_recurrence/device/kernels/multi_update.hpp"

namespace kda_prep::multi_update {

// Load one face row before writing it. Interleaved L1 loads and dependent
// stores stall both data movement cores on each of the eight BF16 pairs.
__attribute__((always_inline)) inline void row_burst(volatile uint32_t* dst, const volatile uint32_t* src) {
    uint32_t values[8];
#pragma GCC unroll 8
    for (uint32_t j = 0; j < 8; ++j) {
        values[j] = src[j];
    }
#pragma GCC unroll 8
    for (uint32_t j = 0; j < 8; ++j) {
        dst[j] = values[j];
    }
}

// Index a row in pairs of BF16 values. Each tile has four 16x16 faces.
constexpr uint32_t row_start(uint32_t row) { return row / 16 * 256 + row % 16 * 8; }

// Read one 32-update chunk out of a 32-token source group. The caller clears
// absent query rows, unused V columns and invalid tails before the row copies.
template <Field field, Layout layout>
inline void expand(
    volatile uint32_t* dst, const volatile uint32_t* src, uint32_t head, uint32_t chunk, uint32_t valid) {
    constexpr uint32_t words = tile_bytes / sizeof(uint32_t);
    const uint32_t first = chunk % layout.updates * 32;
    if constexpr (field == Field::gate || field == Field::beta) {
        const auto* scalars = reinterpret_cast<const volatile uint16_t*>(src);
        for (uint32_t row = 0; row < 32; ++row) {
            const uint32_t step = (first + row) % layout.updates;
            const uint32_t offset = row_start((first + row) / layout.updates) * 2 + (head / 16) * 256 + head % 16;
            if constexpr (field == Field::gate) {
                // Broadcast the first update's scalar. Later updates apply zero log decay.
                const uint32_t g = row < valid && step == 0 ? scalars[offset] : 0;
                const uint32_t pair = g | (g << 16);
                auto* out = dst + row_start(row);
#pragma GCC unroll 8
                for (uint32_t j = 0; j < 8; ++j) {
                    out[j] = pair;
                    out[j + 128] = pair;
                }
            } else {
                // The FP32 beta sigmoid consumes row zero, followed by a transpose.
                auto* beta = reinterpret_cast<volatile uint16_t*>(dst);
                beta[row / 16 * 256 + row % 16] = row < valid ? scalars[step * 2 * words + offset] : 0;
            }
        }
    } else {
        constexpr bool query = field == Field::q;
        constexpr uint32_t columns = field == Field::v ? layout.value_tiles : layout.key_tiles;
        // Match ordinary prep, including Q on padded rows. Only the padded outputs see those queries.
        const uint32_t stop = query ? 32 : valid;
        const uint32_t start = query ? layout.updates - 1 - first % layout.updates : 0;
        for (uint32_t row = start; row < stop; row += query ? layout.updates : 1) {
            const uint32_t step = query ? 0 : (first + row) % layout.updates;
            const auto* in = src + step * columns * words + row_start((first + row) / layout.updates);
            auto* out = dst + row_start(row);
            for (uint32_t col = 0; col < columns; ++col) {
                row_burst(out + col * words, in + col * words);
                row_burst(out + col * words + 128, in + col * words + 128);
            }
        }
    }
}
}  // namespace kda_prep::multi_update

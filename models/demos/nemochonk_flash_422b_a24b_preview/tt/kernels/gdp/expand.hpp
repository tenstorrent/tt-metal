// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ttnn/cpp/ttnn/operations/experimental/kda/prepare_chunk_recurrence/device/kernels/dataflow/gdp_rows.hpp"

// Q lives on the third update, the scalar log-decay on the first. K, V and
// beta use the first three. Inactive and padded rows are identity steps.
// Each data movement core handles one horizontal half of each input tile.
// Two 16x16 faces contain 8 BF16 pairs per row, separated by 128 words.
namespace flash_scan {
// One sequence shard, all four groups of three heads. Relay states are square.
constexpr uint32_t q_tiles = 48;
constexpr uint32_t v_tiles = 48;
constexpr uint32_t k_start = q_tiles;
constexpr uint32_t v_start = k_start + q_tiles;
constexpr uint32_t decay_start = v_start + v_tiles;
constexpr uint32_t beta_start = decay_start + 1;
constexpr uint32_t tiles = beta_start + 1;
// Balance the three-source K/V columns and the cheaper Q/decay columns on
// every data movement core. Reader and writer retain the same logical tile ID.
constexpr uint32_t column(uint32_t i) {
    const uint32_t c = i % tiles;
    return c >= decay_start ? c : (c % 3) * q_tiles + c / 3;
}

constexpr bool pad_value(uint32_t col) { return col >= v_start && col < decay_start && col % 4 >= 2; }

using kda_prep::gdp::row_burst;

template <bool query, bool gate>
inline void expand(uint32_t address, uint32_t half, uint32_t tokens) {
    const auto* src = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(address) + half * 256;
    auto* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address) + 3 * 512 + half * 768;
    for (uint32_t row = 0; row < 16 && row < tokens; ++row) {
#pragma GCC unroll 2
        for (uint32_t face = 0; face < 256; face += 128) {
            const auto* from = src + face + row * 8;
            // Three consecutive updates span 48 rows per half-tile. A token
            // can cross a face or tile boundary between its individual steps.
            auto target = [&](uint32_t update) {
                const uint32_t r = row * 3 + update;
                return dst + face + (r / 16) * 256 + (r % 16) * 8;
            };
            if constexpr (gate) {
                row_burst(target(0), from);
            } else if constexpr (query) {
                row_burst(target(2), from);
            } else {
                row_burst(target(0), from);
                row_burst(target(1), from + 512);
                row_burst(target(2), from + 1024);
            }
        }
    }
}

inline void pack(uint32_t address, uint32_t half, uint32_t t, uint32_t col, uint32_t length) {
    const uint32_t first = t * 32 + half * 16;
    const uint32_t tokens = length > first ? length - first : 0;
    if (col < k_start) {
        expand<true, false>(address, half, tokens);
    } else if (col >= decay_start && col < beta_start) {
        expand<false, true>(address, half, tokens);
    } else {
        expand<false, false>(address, half, pad_value(col) ? 0 : tokens);
    }
}
}  // namespace flash_scan

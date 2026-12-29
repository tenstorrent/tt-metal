// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/tile_constants.h"
#include "tt-train/sources/ttml/metal/common/dataflow_utils.hpp"
#include "tt-train/sources/ttml/metal/ops/relay_sdpa_bw/device/relay_schedule.hpp"

namespace relay_dataflow {

constexpr uint32_t kFaceRows = tt::constants::FACE_HEIGHT;
constexpr uint32_t kFaceElems = tt::constants::FACE_HW;
constexpr uint32_t kTileRows = tt::constants::TILE_HEIGHT;
constexpr uint16_t kBf16MinusInf = 0xFF80U;
constexpr uint32_t kFp32Sign = 0x80000000U;

// Six rows of BF16 values: (score_seed, -D) interleaved by part, high to low.
constexpr uint32_t kStatBlockBytes = ttml::metal::ops::relay_sdpa_bw::kStatBlockBytes;

template <typename Accessor>
void read_pages(const Accessor& tensor, uint32_t first, uint32_t l1, uint32_t count, uint32_t tile_bytes) {
    for (uint32_t k = 0U; k < count; ++k) {
        noc_async_read_page(first + k, tensor, l1 + k * tile_bytes);
    }
}

template <typename Accessor>
void write_pages(const Accessor& tensor, uint32_t first, uint32_t l1, uint32_t count, uint32_t tile_bytes) {
    for (uint32_t k = 0U; k < count; ++k) {
        noc_async_write_page(first + k, tensor, l1 + k * tile_bytes);
    }
}

using ttml::metal::ops::relay_sdpa_bw::split_statistic;

// One row tile's statistic block, from column 0 of the precomputed fp32 score seed and D tiles.
inline void gather_statistic_block(uint32_t seed_l1, uint32_t d_l1, uint32_t block_l1) {
    volatile tt_l1_ptr uint32_t* seed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(seed_l1);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(d_l1);
    volatile tt_l1_ptr uint16_t* h = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(block_l1);
    for (uint32_t r = 0; r < kTileRows; ++r) {
        const uint32_t idx = get_tilized_idx(r, 0U);
        uint16_t hi = 0U;
        uint16_t mid = 0U;
        uint16_t lo = 0U;
        split_statistic(seed[idx], hi, mid, lo);
        h[r] = hi;
        h[2U * kTileRows + r] = mid;
        h[4U * kTileRows + r] = lo;
        split_statistic(d[idx] ^ kFp32Sign, hi, mid, lo);
        h[kTileRows + r] = hi;
        h[3U * kTileRows + r] = mid;
        h[5U * kTileRows + r] = lo;
    }
}

// Copy each packed row into the two top faces of its BF16 broadcast tile, two values per word.
inline void expand_statistic_block(
    uint32_t block_l1,
    uint32_t seed_hi,
    uint32_t neg_d_hi,
    uint32_t seed_mid,
    uint32_t neg_d_mid,
    uint32_t seed_lo,
    uint32_t neg_d_lo) {
    auto* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(block_l1);
    const uint32_t tiles[] = {seed_hi, neg_d_hi, seed_mid, neg_d_mid, seed_lo, neg_d_lo};
    static_assert(sizeof(tiles) / sizeof(tiles[0]) * kTileRows * sizeof(uint16_t) == kStatBlockBytes);
    for (uint32_t tile : tiles) {
        auto* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile);
        for (uint32_t r = 0; r < kFaceRows / 2U; ++r) {
            dst[r] = src[r];
            dst[kFaceElems / 2U + r] = src[kFaceRows / 2U + r];
        }
        src += kTileRows / 2U;
    }
}

}  // namespace relay_dataflow

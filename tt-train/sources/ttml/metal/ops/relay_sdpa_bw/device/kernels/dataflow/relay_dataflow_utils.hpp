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

// Per row tile of a packet, in bf16 halves: 0..31 score_seed hi, 32..63 -D hi, 64..95 score_seed mid, 96..127 -D lo,
// 128..159 score_seed lo.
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
        h[64U + r] = mid;
        h[128U + r] = lo;
        split_statistic(d[idx] ^ kFp32Sign, hi, mid, lo);
        h[32U + r] = hi;
        h[96U + r] = mid;
    }
}

// The block into row 0 of the five bf16 statistic tiles (all row-broadcast into FP32 DEST).
// The rest of each tile stays zero from the start-of-kernel fill.
inline void expand_statistic_block(
    uint32_t block_l1, uint32_t seed_hi, uint32_t neg_d_hi, uint32_t seed_mid, uint32_t neg_d_lo, uint32_t seed_lo) {
    volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(block_l1);
    volatile tt_l1_ptr uint32_t* sh0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(seed_hi);
    volatile tt_l1_ptr uint32_t* sh1 = sh0 + kFaceElems / 2U;
    volatile tt_l1_ptr uint32_t* dh0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(neg_d_hi);
    volatile tt_l1_ptr uint32_t* dh1 = dh0 + kFaceElems / 2U;
    volatile tt_l1_ptr uint32_t* sm0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(seed_mid);
    volatile tt_l1_ptr uint32_t* sm1 = sm0 + kFaceElems / 2U;
    volatile tt_l1_ptr uint32_t* dl0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(neg_d_lo);
    volatile tt_l1_ptr uint32_t* dl1 = dl0 + kFaceElems / 2U;
    volatile tt_l1_ptr uint32_t* sl0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(seed_lo);
    volatile tt_l1_ptr uint32_t* sl1 = sl0 + kFaceElems / 2U;
    for (uint32_t r = 0; r < kFaceRows / 2U; ++r) {
        sh0[r] = w[r];
        sh1[r] = w[8U + r];
        dh0[r] = w[16U + r];
        dh1[r] = w[24U + r];
        sm0[r] = w[32U + r];
        sm1[r] = w[40U + r];
        dl0[r] = w[48U + r];
        dl1[r] = w[56U + r];
        sl0[r] = w[64U + r];
        sl1[r] = w[72U + r];
    }
}

}  // namespace relay_dataflow

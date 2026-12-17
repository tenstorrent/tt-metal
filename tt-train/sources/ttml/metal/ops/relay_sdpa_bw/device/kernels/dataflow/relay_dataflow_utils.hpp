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

// The reader pushes one page once a DRAM-loaded packet's L and D are in L1.
constexpr uint32_t kStatsReadyCb = ttml::metal::ops::relay_sdpa_bw::cb::kStatsReady;

// Per row tile of a packet: halves 0..31 score_seed hi, 32..63 -D hi, 64..95 score_seed lo, 96..127 -D lo (all bf16).
constexpr uint32_t kStatBlockBytes = ttml::metal::ops::relay_sdpa_bw::kStatBlockBytes;

// Bit b is 1 when NOC_1 (-x) is horizontally shorter than NOC_0 (+x) from this core to DRAM bank b.
inline uint32_t shortest_dram_noc_mask() {
    const uint32_t sx = my_x[0];
    uint32_t mask = 0U;
    for (uint32_t bank = 0U; bank < NUM_DRAM_BANKS; ++bank) {
        const uint32_t bx = NOC_UNICAST_ADDR_X(get_noc_addr_from_bank_id<true>(bank, 0U, 0U));
        const uint32_t dist_noc0 = bx >= sx ? bx - sx : noc_size_x - sx + bx;
        const uint32_t dist_noc1 = noc_size_x - dist_noc0;
        if (dist_noc1 < dist_noc0) {
            mask |= (1U << bank);
        }
    }
    return mask;
}

template <typename Accessor>
inline uint8_t dram_noc_for_page(uint32_t page_id, uint32_t noc_mask) {
    if constexpr (!Accessor::DSpec::is_dram || !Accessor::DSpec::is_interleaved) {
        return noc_index;
    } else {
        const uint32_t bank_off = interleaved_addr_gen::get_bank_offset_index<true>(page_id);
        const uint32_t bank = interleaved_addr_gen::get_bank_index<true>(page_id, bank_off);
        return static_cast<uint8_t>((noc_mask >> bank) & 1U);
    }
}

inline void dual_noc_read_barrier() {
    noc_async_read_barrier(0U);
    noc_async_read_barrier(1U);
}

inline void dual_noc_write_barrier() {
    noc_async_write_barrier(0U);
    noc_async_write_barrier(1U);
}

template <typename Accessor>
void read_pages_dual_noc(
    const Accessor& tensor, uint32_t first, uint32_t l1, uint32_t count, uint32_t tile_bytes, uint32_t noc_mask) {
    for (uint32_t k = 0U; k < count; ++k) {
        const uint32_t page = first + k;
        noc_async_read_page(page, tensor, l1 + k * tile_bytes, 0U, dram_noc_for_page<Accessor>(page, noc_mask));
    }
}

template <typename Accessor>
void write_pages_dual_noc(
    const Accessor& tensor, uint32_t first, uint32_t l1, uint32_t count, uint32_t tile_bytes, uint32_t noc_mask) {
    for (uint32_t k = 0U; k < count; ++k) {
        const uint32_t page = first + k;
        noc_async_write_page(page, tensor, l1 + k * tile_bytes, 0U, 0U, dram_noc_for_page<Accessor>(page, noc_mask));
    }
}

template <bool UseBarrier = true, typename Accessor>
inline void write_tiles_by_row_dual_noc(
    uint32_t cb_idx,
    const Accessor& addr_gen,
    uint32_t start_idx,
    uint32_t num_tiles_to_write,
    uint32_t tile_bytes,
    uint32_t num_tiles_to_pop,
    uint32_t noc_mask) {
    cb_wait_front(cb_idx, num_tiles_to_pop);
    write_pages_dual_noc(addr_gen, start_idx, get_read_ptr(cb_idx), num_tiles_to_write, tile_bytes, noc_mask);
    if constexpr (UseBarrier) {
        dual_noc_write_barrier();
        cb_pop_front(cb_idx, num_tiles_to_pop);
    }
}

// Sequence tiles of 1-based block i before the sequence end; the rest of the block reads as zero.
constexpr uint32_t live_block_tiles(uint32_t i, uint32_t block_tiles, uint32_t seq_tiles) {
    const uint32_t first = (i - 1U) * block_tiles;
    if (first >= seq_tiles) {
        return 0U;
    }
    return seq_tiles - first < block_tiles ? seq_tiles - first : block_tiles;
}

template <typename Accessor>
void read_pages_zero_padded(
    const Accessor& tensor, uint32_t first, uint32_t l1, uint32_t live, uint32_t total, uint32_t tile_bytes) {
    for (uint32_t k = 0; k < live; ++k) {
        noc_async_read_page(first + k, tensor, l1 + k * tile_bytes);
    }
    fill_tile_zeros(l1 + live * tile_bytes, (total - live) * tile_bytes);
}

template <typename Accessor>
void read_pages_zero_padded_dual_noc(
    const Accessor& tensor,
    uint32_t first,
    uint32_t l1,
    uint32_t live,
    uint32_t total,
    uint32_t tile_bytes,
    uint32_t noc_mask) {
    read_pages_dual_noc(tensor, first, l1, live, tile_bytes, noc_mask);
    fill_tile_zeros(l1 + live * tile_bytes, (total - live) * tile_bytes);
}

inline uint32_t column0_index(uint32_t r) {
    return (r < kFaceRows ? 0U : 2U) * kFaceElems + (r % kFaceRows) * kFaceRows;
}

// Compute forms S^T, so the diagonal tile is live where the key index (row) is at most the query index (column).
inline void fill_transposed_causal_mask_tile(uint32_t l1_addr) {
    uint16_t* p = reinterpret_cast<uint16_t*>(l1_addr);
    for (uint32_t face = 0; face < 4U; ++face) {
        const uint32_t row0 = face >= 2U ? kFaceRows : 0U;
        const uint32_t col0 = (face & 1U) != 0U ? kFaceRows : 0U;
        for (uint32_t h = 0; h < kFaceRows; ++h) {
            for (uint32_t w = 0; w < kFaceRows; ++w) {
                *p++ = col0 + w >= row0 + h ? uint16_t{0} : kBf16MinusInf;
            }
        }
    }
}

// Split an fp32 value into two bf16 halves (hi + lo = x to 15 mantissa bits) using integer bit ops.
// Keeping both halves in bf16 eliminates all FP32<->BF16 SrcB format reconfigs inside compute_scores.
inline void split_statistic(uint32_t x, uint16_t& hi, uint16_t& lo) {
    const uint32_t sign = x & kFp32Sign;
    const uint32_t mag = x & ~kFp32Sign;
    const uint32_t e = mag >> 23;
    if (e < 8U) {
        hi = static_cast<uint16_t>(x >> 16);
        lo = 0U;
        return;
    }
    const uint32_t hi32 =
        sign | ((mag & 0x7F0000U) != 0U ? (mag & 0xFFFF0000U) - 0x10000U : ((e - 1U) << 23) | 0x7E0000U);
    const uint32_t lo32 = sign | ((e - 7U) << 23) | ((mag & 0xFFFFU) << 7);
    hi = static_cast<uint16_t>(hi32 >> 16);
    lo = static_cast<uint16_t>((lo32 + 0x8000U) >> 16);
}

// One row tile's statistic block, from column 0 of the precomputed fp32 score seed and D tiles.
inline void gather_statistic_block(uint32_t seed_l1, uint32_t d_l1, uint32_t block_l1) {
    volatile tt_l1_ptr uint32_t* seed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(seed_l1);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(d_l1);
    uint16_t* h = reinterpret_cast<uint16_t*>(block_l1);
    for (uint32_t r = 0; r < kTileRows; ++r) {
        const uint32_t idx = column0_index(r);
        uint16_t hi = 0U;
        uint16_t lo = 0U;
        split_statistic(seed[idx], hi, lo);
        h[r] = hi;
        h[64U + r] = lo;
        split_statistic(d[idx] ^ kFp32Sign, hi, lo);
        h[32U + r] = hi;
        h[96U + r] = lo;
    }
}

// The block into row 0 of the four bf16 hi/lo tiles (all row-broadcast into FP32 DEST).
// The rest of each tile stays zero from the start-of-kernel fill.
inline void expand_statistic_block(
    uint32_t block_l1, uint32_t seed_hi, uint32_t neg_d_hi, uint32_t seed_lo, uint32_t neg_d_lo) {
    volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(block_l1);
    uint32_t* sh0 = reinterpret_cast<uint32_t*>(seed_hi);
    uint32_t* sh1 = sh0 + kFaceElems / 2U;
    uint32_t* dh0 = reinterpret_cast<uint32_t*>(neg_d_hi);
    uint32_t* dh1 = dh0 + kFaceElems / 2U;
    uint32_t* sl0 = reinterpret_cast<uint32_t*>(seed_lo);
    uint32_t* sl1 = sl0 + kFaceElems / 2U;
    uint32_t* dl0 = reinterpret_cast<uint32_t*>(neg_d_lo);
    uint32_t* dl1 = dl0 + kFaceElems / 2U;
    for (uint32_t r = 0; r < kFaceRows / 2U; ++r) {
        sh0[r] = w[r];
        sh1[r] = w[8U + r];
        dh0[r] = w[16U + r];
        dh1[r] = w[24U + r];
        sl0[r] = w[32U + r];
        sl1[r] = w[40U + r];
        dl0[r] = w[48U + r];
        dl1[r] = w[56U + r];
    }
}

}  // namespace relay_dataflow

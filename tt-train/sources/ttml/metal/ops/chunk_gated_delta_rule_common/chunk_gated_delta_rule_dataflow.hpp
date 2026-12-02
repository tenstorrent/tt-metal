// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Dataflow-kernel helpers shared by the forward and backward chunk_gated_delta_rule readers.  Kernel
// only (it needs the dataflow API), unlike chunk_gated_delta_rule_common.hpp, which the host includes too.

#pragma once

#include <cstdint>

#include "tt-train/sources/ttml/metal/common/dataflow_utils.hpp"

namespace chunk_gated_delta_rule_common {

constexpr uint32_t FP32_NEG_ONE_BITS = 0xBF800000;  // -1.0f

// A square [nt*32, nt*32] fp32 constant, written as nt * nt tiles in row-major tile order into `cb_id`
// starting at tile `tile_offset` of the reserved region.  Row r of the whole matrix is `one_bits` in
// columns [lo, hi) of `ones(r, n, lo, hi)` (n = nt*32) and zero elsewhere.  The tiles are zero-filled
// over the NoC, then each run of ones is stored a face row (16 contiguous lanes) at a time: a per-lane
// predicate with a tilized index costs ~15 cycles a lane, ~225 us per core for the five chunk-64 masks.
// Waits for the zero fill, so the caller needs no barrier of its own.
template <typename Ones>
inline void build_cc(uint32_t cb_id, uint32_t tile_offset, uint32_t nt, Ones ones, uint32_t one_bits = FP32_ONE_BITS) {
    const uint32_t tile_bytes = get_tile_size(cb_id);
    const uint32_t base = get_write_ptr(cb_id) + tile_offset * tile_bytes;
    fill_tile_zeros(base, nt * nt * tile_bytes);
    noc_async_read_barrier();
    const uint32_t n = nt * 32U;
    for (uint32_t row = 0; row < n; ++row) {
        uint32_t lo = 0, hi = 0;
        ones(row, n, lo, hi);
        const uint32_t r = row % 32U;
        // Face (r/16, c/16) of a tile is 256 lanes, row-major 16 x 16.
        const uint32_t row_base = base + (row / 32U) * nt * tile_bytes + ((r / 16U) * 512U + (r % 16U) * 16U) * 4U;
        for (uint32_t col = lo; col < hi;) {
            const uint32_t end = (col | 15U) + 1U < hi ? (col | 15U) + 1U : hi;
            const uint32_t c = col % 32U;
            volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                row_base + (col / 32U) * tile_bytes + ((c / 16U) * 256U + c % 16U) * 4U);
            for (; col < end; ++col) {
                *p++ = one_bits;
            }
        }
    }
}

}  // namespace chunk_gated_delta_rule_common

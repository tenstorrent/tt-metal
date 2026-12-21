// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — shared pieces of the matmul cores' dataflow kernels: the entry table and the DRAM reads of
// one K-block window of each operand.
//
// Entry table (common runtime args, one copy per half, 3 words per entry):
//   w0 = row_off | col_off << 16  (the piece's first tile row / column in the chip's M x N partial)
//   w1 = rows | cols << 16        (the piece's extent in tiles)
//   w2 = role | send_dir << 2 | arrival mask << 4 | piece id << 8
// Every core of a half computes a bm x bn block of each piece: band i of the rows, band j of the columns; tiles past
// the piece are garbage that is never stored.

#pragma once

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

// Per-stage device zones (permanent). Compiled in only with MRS_PERF_ZONES (host: MRS_ZONES=1): the ccl_perf protocol
// holds 600 programs per profiler read, which per-entry zones would overflow, so headline numbers run without them.
#ifndef MaybeDeviceZoneScope
#if defined(MRS_PERF_ZONES)
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#else
#define MaybeDeviceZoneScope(name)
#endif
#endif

namespace mrs {

constexpr uint32_t ROLE_START = 0, ROLE_RELAY = 1, ROLE_FINAL = 2;

struct Entry {
    uint32_t row_off, col_off, rows, cols, role, send_dir, arr_mask, gid;
};

FORCE_INLINE Entry entry(uint32_t table_base, uint32_t half, uint32_t num_entries, uint32_t e) {
    const uint32_t i = table_base + 3 * (half * num_entries + e);
    const uint32_t w0 = get_common_arg_val<uint32_t>(i);
    const uint32_t w1 = get_common_arg_val<uint32_t>(i + 1);
    const uint32_t w2 = get_common_arg_val<uint32_t>(i + 2);
    return Entry{w0 & 0xFFFF, w0 >> 16, w1 & 0xFFFF, w1 >> 16, w2 & 0x3, (w2 >> 2) & 0x1, (w2 >> 4) & 0x3, w2 >> 8};
}

// Set bits of a word (no Zbb on the RISCs: the bit trick, no libgcc call).
FORCE_INLINE uint32_t popcount32(uint32_t x) {
    x = x - ((x >> 1) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
    x = (x + (x >> 4)) & 0x0F0F0F0Fu;
    return (x * 0x01010101u) >> 24;
}

// Tiles of band b (width w) inside an extent of n tiles.
FORCE_INLINE uint32_t band_valid(uint32_t n, uint32_t b, uint32_t w) {
    const uint32_t lo = b * w;
    return n > lo ? ((n - lo) < w ? (n - lo) : w) : 0;
}

// A window of K-block blk: rows [row0, row0 + nrows) x K tiles [blk kb, +kb), row-major (r * kb + k).
template <typename Accessor>
FORCE_INLINE void read_act_window(
    const Accessor& act,
    uint32_t row0,
    uint32_t nrows,
    uint32_t blk,
    uint32_t kb,
    uint32_t Kt,
    uint32_t l1,
    uint32_t tile_bytes) {
    for (uint32_t r = 0; r < nrows; ++r) {
        const uint32_t page0 = (row0 + r) * Kt + blk * kb;
        for (uint32_t k = 0; k < kb; ++k) {
            noc_async_read_page(page0 + k, act, l1 + (r * kb + k) * tile_bytes);
        }
    }
}

// W window of K-block blk: K tiles [blk kb, +kb) x columns [col0, col0 + ncols), k-major (k * bn + c).
template <typename Accessor>
FORCE_INLINE void read_wgt_window(
    const Accessor& wgt,
    uint32_t col0,
    uint32_t ncols,
    uint32_t blk,
    uint32_t kb,
    uint32_t Nt,
    uint32_t bn,
    uint32_t l1,
    uint32_t tile_bytes) {
    for (uint32_t k = 0; k < kb; ++k) {
        const uint32_t page0 = (blk * kb + k) * Nt + col0;
        for (uint32_t c = 0; c < ncols; ++c) {
            noc_async_read_page(page0 + c, wgt, l1 + (k * bn + c) * tile_bytes);
        }
    }
}

}  // namespace mrs

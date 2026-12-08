// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// swa_halo_attention: chunk geometry, derived on the device from the start / end scalars (dataflow kernels only).
//
// A chunk of 2W positions starting at s (s % 32 == 0) is block-cyclic over SP = 2 in W-row blocks: block b of
// positions [bW, (b+1)W) lives on SP row b % 2. With b0 = s / W, o = s % W:
//   row b0 % 2 : run 0 = [s, (b0+1)W) (local rows 0 .. W-o-1), run 1 = [(b0+2)W, s+2W) (local rows W-o ..) if o > 0
//   other row  : run 0 = [(b0+1)W, (b0+2)W)
// Scratch tile-row slots (bf16 k | v of one 32-position tile, per kv head):
//   0..3   ring-old: positions [s-128, s) (copied from the ring by the ring core)
//   4..11  halo: 4 + 4X + k = the peer's rows before this chip's run X (position P_X - 128 + 32k)
//   12..16 ring-new: 12 + j = position tile T_j = floor(lo_w / 32) * 32 + 32 j, lo_w = max(s, end - 128)

#pragma once

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace swa {

constexpr uint32_t TILE = 32;
constexpr uint32_t SLOT_RING_OLD = 0;
constexpr uint32_t SLOT_HALO = 4;
constexpr uint32_t SLOT_RING_NEW = 12;
constexpr uint32_t HALO_ROWS = 4;
constexpr uint32_t RING_NEW_TILES = 5;
constexpr uint32_t WINDOW = HALO_ROWS * TILE;

struct Chunk {
    int32_t s;           // chunk start
    int32_t end;         // first pad position (clamped to the chunk)
    int32_t W;           // rows per chip
    int32_t o;           // s % W
    int32_t b0;          // s / W
    uint32_t first_row;  // SP row holding position s

    uint32_t num_runs(uint32_t q) const { return (q == first_row && o != 0) ? 2 : 1; }
    int32_t run_start(uint32_t q, uint32_t x) const {
        if (q == first_row) {
            return x == 0 ? s : (b0 + 2) * W;
        }
        return (b0 + 1) * W;
    }
    int32_t run_first_row(uint32_t q, uint32_t x) const { return (q == first_row && x == 1) ? W - o : 0; }
    uint32_t run_of_row(uint32_t q, int32_t i) const { return (q == first_row && o != 0 && i >= W - o) ? 1 : 0; }
    int32_t pos_of_row(uint32_t q, int32_t i) const {
        const uint32_t x = run_of_row(q, i);
        return run_start(q, x) + i - run_first_row(q, x);
    }
    uint32_t row_of_pos(int32_t t) const { return static_cast<uint32_t>((t / W) % 2); }
    // local row of position t, which must lie on SP row q inside the chunk
    int32_t local_row_of_pos(uint32_t q, int32_t t) const {
        if (q == first_row) {
            return t < (b0 + 1) * W ? t - s : t - s - W;
        }
        return t - (b0 + 1) * W;
    }
    int32_t lo_write() const {
        const int32_t a = end - static_cast<int32_t>(WINDOW);
        return a > s ? a : s;
    }
    int32_t ring_new_tile(uint32_t j) const { return (lo_write() / TILE) * TILE + static_cast<int32_t>(j * TILE); }
};

inline Chunk make_chunk(uint32_t start, uint32_t end, uint32_t rows) {
    Chunk c;
    c.s = static_cast<int32_t>(start);
    c.W = static_cast<int32_t>(rows);
    const int32_t chunk_end = c.s + 2 * c.W;
    c.end = static_cast<int32_t>(end) < chunk_end ? static_cast<int32_t>(end) : chunk_end;
    c.o = c.s % c.W;
    c.b0 = c.s / c.W;
    c.first_row = static_cast<uint32_t>(c.b0 % 2);
    return c;
}

// Read the first uint32 of a one-page device scalar into L1 (slot of 64 B) and return it.
template <typename Accessor>
FORCE_INLINE void issue_scalar_read(const Accessor& acc, uint32_t l1_addr) {
    noc_async_read(acc.get_noc_addr(0), l1_addr, 64);
}
FORCE_INLINE uint32_t scalar_at(uint32_t l1_addr) { return *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_addr); }

}  // namespace swa

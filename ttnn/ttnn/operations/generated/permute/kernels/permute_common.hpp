// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Shared by the permute kernels: a 4-level odometer over a unit grid, and the byte offset of a tile row's
// face rows. Every size and stride comes from the host (permute_program_artifacts.py).
//
// The regime ids are not restated here: the host defines PERMUTE_<REGIME> for every regime from the order of
// regimes.REGIMES (REGIME_DEFINES), and PERMUTE_REGIME as the id of the call's regime.

#pragma once

#include <cstdint>

#if !defined(PERMUTE_REGIME) || !defined(PERMUTE_PAGE_COPY) || !defined(PERMUTE_TILE_ROW_GATHER) ||   \
    !defined(PERMUTE_ROW_TRANSPOSE) || !defined(PERMUTE_TILE_TRANSPOSE) || !defined(PERMUTE_TILE_SLAB_TRANSPOSE)
#error "the regime defines must come from the host (permute_program_artifacts.py, REGIME_DEFINES)"
#endif

namespace permute {

// Coordinates (c0, c1, c2, c3) of a unit index over a grid (*, d1, d2, d3), c3 fastest. `seek` divides once;
// `step` walks one unit on with carries, so a hart that strides over units pays no division per unit.
struct Odometer4 {
    uint32_t d1, d2, d3;
    uint32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;

    Odometer4() : d1(1), d2(1), d3(1) {}
    Odometer4(uint32_t d1_, uint32_t d2_, uint32_t d3_) : d1(d1_), d2(d2_), d3(d3_) {}

    void seek(uint32_t idx) {
        c3 = idx % d3;
        idx /= d3;
        c2 = idx % d2;
        idx /= d2;
        c1 = idx % d1;
        c0 = idx / d1;
    }

    void step() {
        if (++c3 == d3) {
            c3 = 0;
            if (++c2 == d2) {
                c2 = 0;
                if (++c1 == d1) {
                    c1 = 0;
                    ++c0;
                }
            }
        }
    }

    void advance(uint32_t n) {
        for (uint32_t k = 0; k < n; ++k) {
            step();
        }
    }
};

// Byte offset in a tile of face row `f` (0 .. faces_per_row-1) of tile row `r`: a tile row lies in the
// faces (r / face_rows) * faces_per_row + f, at row r % face_rows of each.
template <uint32_t face_rows, uint32_t faces_per_row, uint32_t face_bytes, uint32_t face_row_bytes>
constexpr uint32_t face_row_offset(uint32_t r, uint32_t f) {
    return ((r / face_rows) * faces_per_row + f) * face_bytes + (r % face_rows) * face_row_bytes;
}

constexpr uint32_t min_u32(uint32_t a, uint32_t b) { return a < b ? a : b; }

// Whole-page transfers on an EXPLICIT-sync STRIDED ring, in ops of up to K entries on one tile counter.
//
// The ring's runtime (tt-2xx dataflow_buffer.inl) posts or acks an op of n entries on the hart's CURRENT tile
// counter and then steps to its next one (dfb_dm_advance_slot): a hart with S counters ("slots") feeds or drains
// the other side's threads lane0, lane0 + lane_step, ... in turn, one op each. Slot j's thread takes the cluster's
// units lane0 + j*lane_step + unit_stride * m (m = 0, 1, ...): the compute's dealing (unit u to NEO u mod C), or, on
// a DM -> DM ring, the hart pair's own units. Entry i of an op lies ring.get_stride_size() bytes after entry i-1.
// Unit counts per lane do not increase with the lane, so the op sequence stops at the first slot with nothing
// left and never needs to skip a slot. An op never straddles the counter's end: K divides the per-counter
// capacity (host check), and every op but a lane's last is K entries.
struct Lanes {
    uint32_t cnt[4];
};

template <uint32_t SLOTS>
inline Lanes lane_counts(uint32_t lane0, uint32_t lane_step, uint32_t unit_stride, uint32_t num_units) {
    static_assert(SLOTS >= 1 && SLOTS <= 4, "a hart feeds at most 4 threads of the other side");
    Lanes l{};
    for (uint32_t j = 0; j < SLOTS; ++j) {
        const uint32_t lane = lane0 + j * lane_step;
        l.cnt[j] = lane < num_units ? (num_units - lane + unit_stride - 1) / unit_stride : 0;
    }
    return l;
}

// TileTransposeInPlace: NEO t's DEST blocks, the same in the compute kernel (which packs them) and the writer
// (which drains them; with W = r C harts, NEO t posts its blocks to its r tile counters in turn, block j to the
// counter of hart t + C (j mod r)). NEO t transposes per_neo + (t < extra_neos) tiles, its k-th the bank's slot
// t + C k, in blocks of `block`; the slot past the ring (k = per_neo, NEO t < extra_neos) closes the last block, which
// is then block + 1 tiles when per_neo is a multiple of block. The host keeps block + 1 within a DEST section and
// computes the same blocks (permute_program_artifacts._in_place_blocks).
template <uint32_t per_neo, uint32_t extra_neos, uint32_t block>
struct InPlaceSchedule {
    uint32_t tiles, extra, blocks;

    explicit InPlaceSchedule(uint32_t t) :
        tiles(per_neo + (t < extra_neos ? 1u : 0u)),
        extra(t < extra_neos ? 1u : 0u),
        blocks(extra && per_neo % block == 0 ? per_neo / block : (tiles + block - 1) / block) {}

    uint32_t size(uint32_t j) const { return j + 1 < blocks ? block : tiles - j * block; }
    // The block's tiles that are ring entries (the slot past the ring is not one).
    uint32_t regular(uint32_t j) const { return size(j) - (j + 1 == blocks ? extra : 0u); }
};

}  // namespace permute

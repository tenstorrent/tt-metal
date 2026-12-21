// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d, regime LANES: an engine's products of a pass (conv2d_lanes_compute.cpp).
//
// An engine holds rows x 2 accumulators in DEST for a pass: (tile-row i of the pass, the engine's channel tile d); with
// the spread it can hold ONE accumulator of one more tile-row beside those of three. For K tile k it adds
// In[i, k] . W[k, d] to each: the input tile into SrcB (a tiled tile, where it lies: in the cluster's shard, or for a
// tile-row of another cluster's shard where the cluster's mover has read it), the weight tile from the engine's lane
// into SrcA.
//
// A SWEEP (sweep_loads, sweep_products) is a pass's products along K: conv2d_sweep.hpp has the loop, for every engine
// that takes it. The accumulators lie in DEST in the order the products take them (dest_tile), tile-row after
// tile-row; a tile-row's input tile serves its two products and is unpacked once, and so are the two weight tiles of
// a K tile, which lie in SrcA's two banks. Here are the sweep's loads for an engine of LANES, whose weight tiles of a
// K tile lie side by side in the store, and its lead channel tile.
//
// The walk of one K tile (k_step_in) is what the engines of the column streams take, which write the Dest address and
// release the source registers a product: the products go in a snake, so that consecutive products share one operand
// and the fresh side alternates: each unpacker loads one tile for every two products. A path and the same path from
// its other end are taken in turn, K tile by K tile, so that both unpackers stay equally busy across a K tile's end;
// three tile-rows have a walk A of their own, one tile-row a single walk.
//
// Both threads run the same loop: the unpack thread issues the loads, the math thread the products.

#pragma once

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/experimental/matmul_tilize_in0.h"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_sweep.hpp"
#ifdef TRISC_MATH
#include "experimental/llk_dest_tile_chain.h"
#include "experimental/llk_math_matmul_reuse.h"
#endif
#ifdef TRISC_UNPACK
#include "experimental/llk_unpack_matmul_tilize_in0.h"
#endif

namespace lanes_walk {

constexpr uint32_t kCols = 2;      // an engine's channel tiles
constexpr uint32_t kMostRows = 4;  // rows x kCols accumulators are half of DEST at most
// SETRWC's clear masks: the source register(s) a product releases for the next one's load.
constexpr uint32_t kReleaseWeight = 1, kReleaseInput = 2, kReleaseBoth = 3;

// A PATH is the order in which a walk takes an engine's accumulators: its `cells`, cell j the accumulator
// (row(j), col(j)); `holds` says which accumulators the engine has, and `input_first` which unpacker loads first
// for the path's first product, which takes both operands fresh: the one that did not load the last tile of the path
// before it.

// Walk A of three tile-rows: across to the second channel tile, down its tile-rows, across again and back up.
constexpr uint32_t kThreeRowsWalkA[6][2] = {{0, 0}, {0, 1}, {1, 1}, {2, 1}, {2, 0}, {1, 0}};

// The path over `rows` tile-rows: walk A, or walk B, the same snake from its other end. (Walk A follows a walk B,
// which ends on a weight load: the input first.)
template <uint32_t rows, bool walk_a>
struct Rows {
    static constexpr uint32_t cells = rows * kCols;
    static constexpr bool input_first = walk_a;
    static constexpr bool holds(uint32_t i, uint32_t d) { return i < rows && d < kCols; }
    static constexpr uint32_t row(uint32_t j) {
        if (rows == 3 && walk_a) {
            return kThreeRowsWalkA[j][0];
        }
        return (walk_a ? (j + 1) >> 1 : j >> 1) % rows;
    }
    static constexpr uint32_t col(uint32_t j) {
        if (rows == 3 && walk_a) {
            return kThreeRowsWalkA[j][1];
        }
        return (walk_a ? j >> 1 : (j + 1) >> 1) % kCols;
    }
};

// Whether the path takes each of the engine's accumulators once, every product sharing exactly one operand with the
// one before it.
template <typename Path>
constexpr bool is_snake() {
    uint32_t taken = 0;
    for (uint32_t j = 0; j < Path::cells; ++j) {
        const uint32_t i = Path::row(j), d = Path::col(j);
        const uint32_t bit = 1u << (i * kCols + d);
        if (!Path::holds(i, d) || (taken & bit)) {
            return false;
        }
        taken |= bit;
        if (j != 0 && (Path::row(j - 1) != i) == (Path::col(j - 1) != d)) {
            return false;
        }
    }
    return true;
}

// SrcB <- the tile `tile` of the buffer on unpacker 1's descriptor `bfd` (a buffer in tile layout).
// LLK direct: no compute-API call loads a TILED in0 tile at a tile index for a product that releases one register
// (mm_tilize_in0_unpack_in0 tilizes a row-major one).
ALWI void load_input([[maybe_unused]] uint32_t bfd, [[maybe_unused]] uint32_t tile) {
#ifdef TRISC_UNPACK
    TTI_SET_DST_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_SEL, ckernel::p_unpacr::UNP_B, 0 /*Value*/);
    TT_SET_SRC_TILE_FACE_ROW_IDX(ckernel::p_set_inc_sel::TILE_SEL, ckernel::p_unpacr::UNP_B, tile);
    // A product that reads this tile takes no wait on SrcB's valid bit: see llk_math_matmul_reuse.h.
    TT_UNPACR1_TILE_INC(0 /*Dst_Tile_Idx_Inc*/, 0 /*Src_Tile_Idx_Inc*/, bfd, 1 /*SetDatValid*/);
#endif
}

// Where the input tiles of one K tile lie, by the engine's accumulator row.
// In the cluster's shard, on unpacker 1's first descriptor: row i's at tile in0 + i * in_pitch.
struct ShardInput {
    uint32_t in0, in_pitch;
    ALWI void load([[maybe_unused]] uint32_t row) const {
#ifdef TRISC_UNPACK
        load_input(ckernel::trisc::BFD_ID_UNP1, in0 + row * in_pitch);
#endif
    }
};
// In the cluster's shard where the input is ROW-MAJOR (a stick's channels back to back, stick after stick), on
// unpacker 1's first descriptor: the tile of tile-row i and K tile k is the 32 sticks from stick 32 i on, 32 channels
// wide from channel 32 k; its place is `in0 + i * in_pitch` tile widths from the shard's start, and the load tilizes
// it (the kernel's init gives the unpacker the sticks' pitch).
// LLK direct: mm_tilize_in0_unpack_in0 names a dataflow buffer; the shard is a tensor's, with no buffer.
struct RowMajorInput {
    uint32_t in0, in_pitch;
    ALWI void load([[maybe_unused]] uint32_t row) const {
#ifdef TRISC_UNPACK
        _llk_unpack_matmul_tilize_in0_load_in0_(
            ckernel::DEFAULT_TENSOR_SHAPE, ckernel::trisc::BFD_ID_UNP1, in0 + row * in_pitch);
#endif
    }
};
// Row by row: K tile k of row i is tile tile0[i] + k of the buffer on unpacker 1's descriptor bfd[i] (the cluster's
// shard, or the place a tile-row of another shard was read into).
struct Inputs {
    uint32_t bfd[kMostRows];
    uint32_t tile0[kMostRows];
};
struct RowInput {
    const Inputs& rows;
    uint32_t k;
    ALWI void load(uint32_t row) const { load_input(rows.bfd[row], rows.tile0[row] + k); }
};

// SrcA <- the tile `tile` of the buffer on unpacker 0's descriptor (the store).
// LLK direct: mm_tilize_in0_unpack_in1 names a dataflow buffer; the store is a region of L1 with no buffer.
ALWI void load_weight(uint32_t tile) {
#ifdef TRISC_UNPACK
    _llk_unpack_matmul_tilize_in0_load_in1_(ckernel::trisc::BFD_ID_UNP0, tile);
#endif
}

// DEST tile `idst` += SrcB . SrcA, then the register(s) in `release` are freed for the next load.
ALWI void product(uint32_t idst, uint32_t release) {
#ifdef TRISC_MATH
    _llk_math_matmul_reuse_tile_(idst, release);
#endif
}

// The products of one K tile along a path: the input tiles from `in`, the weight tiles w0 + d (channel tile d).
template <typename Path, typename In>
ALWI void walk(const In& in, uint32_t w0) {
    static_assert(is_snake<Path>(), "the walk does not take every accumulator once as a snake");
    constexpr uint32_t P = Path::cells;
    if constexpr (Path::input_first) {
        in.load(Path::row(0));
        load_weight(w0 + Path::col(0));
    } else {
        load_weight(w0 + Path::col(0));
        in.load(Path::row(0));
    }
#pragma GCC unroll 8
    for (uint32_t j = 0; j < P; ++j) {
        const uint32_t i = Path::row(j), d = Path::col(j);
        if (j + 1 == P) {
            product(i * kCols + d, kReleaseBoth);
        } else if (Path::row(j + 1) != i) {
            in.load(Path::row(j + 1));
            product(i * kCols + d, kReleaseInput);
        } else {
            load_weight(w0 + Path::col(j + 1));
            product(i * kCols + d, kReleaseWeight);
        }
    }
}

// One K tile of an engine with `rows` tile-rows, `turn` the K tiles walked before.
template <uint32_t rows, typename In>
ALWI void k_step_of(uint32_t turn, const In& in, uint32_t w0) {
    constexpr bool has_a = is_snake<Rows<rows, true>>();
    constexpr bool has_b = is_snake<Rows<rows, false>>();
    static_assert(has_a || has_b, "no walk takes every accumulator once");
    if constexpr (has_a && has_b) {
        if (turn & 1) {
            walk<Rows<rows, false>>(in, w0);
        } else {
            walk<Rows<rows, true>>(in, w0);
        }
    } else if constexpr (has_a) {
        walk<Rows<rows, true>>(in, w0);
    } else {
        walk<Rows<rows, false>>(in, w0);
    }
}

template <typename In>
ALWI void k_step_in(uint32_t rows, uint32_t turn, const In& in, uint32_t w0) {
    switch (rows) {
        case 1: k_step_of<1>(turn, in, w0); break;
        case 2: k_step_of<2>(turn, in, w0); break;
        case 3: k_step_of<3>(turn, in, w0); break;
        default: k_step_of<4>(turn, in, w0); break;
    }
}

// --- A sweep: a pass's products along K (conv2d_sweep.hpp), for an engine whose weight tiles of a K tile lie side by
// side in a store: the tile of W[k, channel tile 0] on unpacker 0's descriptor, channel tile 1's behind it ---

static_assert(kCols == conv2d_sweep::kCols && kMostRows == conv2d_sweep::kMostRows, "the sweep's accumulators");

// The tile-rows of an engine that also holds ONE accumulator of the tile-row after them.
constexpr uint32_t kHalfRows = conv2d_sweep::kHalfRows;

// The channel tile of a sweep's first product: the products go down the tile-rows first, second, second, first, ...,
// so an engine with one accumulator of the tile-row after its kHalfRows, of its channel tile `one_col`, leads with the
// other channel tile: that last product then takes the weight tile the one before it took.
constexpr uint32_t lead_of(bool one, uint32_t one_col) { return one ? one_col ^ 1 : 0; }

// The Dest tile of the accumulator (tile-row i of the pass, channel tile d) in a sweep that leads with channel tile
// `lead`: the place of its product among a K tile's. (The sweep's own channel tile 0 is the lead one.)
constexpr uint32_t dest_tile(uint32_t i, uint32_t d, uint32_t lead) { return conv2d_sweep::dest_tile(i, d ^ lead); }
static_assert(
    dest_tile(0, 0, 0) == 0 && dest_tile(0, 1, 0) == 1 && dest_tile(1, 1, 0) == 2 && dest_tile(1, 0, 0) == 3 &&
        dest_tile(kHalfRows, 1, lead_of(true, 1)) == kHalfRows * kCols &&
        dest_tile(kHalfRows, 0, lead_of(true, 0)) == kHalfRows * kCols,
    "the accumulators lie in the order of a K tile's products, the one of a half row last");

// What a pass leaves out of a sweep's loads (sweep_loads' released and next).
using NoRelease = conv2d_sweep::NoRelease;
using NoNext = conv2d_sweep::NoNext;

#ifdef TRISC_UNPACK
// The loads of a sweep of `rows` tile-rows (and with `one` the one accumulator of the tile-row after them) over
// k_tiles K tiles, the lead channel tile `lead` (conv2d_sweep::loads_of has the stream). What the pass gives:
//   await_weights(k)   holds the thread until K tile k's weight tiles are whole in the store;
//   weights(k)         the store's tile of W[k, channel tile 0] on unpacker 0's descriptor (channel tile 1 follows);
//   await_inputs(k)    holds the thread until K tile k's input tiles are where load takes them from;
//   load(k, i)         SrcB <- the input tile of tile-row i (rows: the tile-row of the one accumulator) and K tile k;
// and what it may add: released(k, q), head, next() (conv2d_sweep::loads_of). The store keeps a K tile's weight tiles
// for the call, so a hand-back can unpack a tile's first row again.
template <
    uint32_t rows,
    bool one,
    typename AwaitWeights,
    typename Weights,
    typename AwaitInputs,
    typename Load,
    typename Released = NoRelease,
    typename Next = NoNext>
ALWI void sweep_loads_of(
    uint32_t k_tiles,
    uint32_t lead,
    const AwaitWeights& await_weights,
    const Weights& weights,
    const AwaitInputs& await_inputs,
    const Load& load,
    const Released& released = Released{},
    bool head = true,
    const Next& next = Next{}) {
    // (the sweep's channel tile d is the store's tile lead ^ d of the K tile's two, from its first tile w0 on)
    const auto load_weight_of = [lead](uint32_t w0, uint32_t d)
                                    __attribute__((always_inline)) { load_weight(w0 + (lead ^ d)); };
    // LLK direct: no compute-API call hands a source register back without unpacking a whole tile into it.
    const auto keep_weight_of = [lead](uint32_t w0, uint32_t d) __attribute__((always_inline)) {
        _llk_unpack_matmul_tilize_in0_rewrite_in1_(ckernel::trisc::BFD_ID_UNP0, w0 + (lead ^ d));
    };
    conv2d_sweep::loads_of<rows, one>(
        k_tiles, await_weights, weights, load_weight_of, keep_weight_of, await_inputs, load, released, head, next);
}

template <
    typename AwaitWeights,
    typename Weights,
    typename AwaitInputs,
    typename Load,
    typename Released = NoRelease,
    typename Next = NoNext>
ALWI void sweep_loads(
    uint32_t rows,
    bool one,
    uint32_t k_tiles,
    uint32_t lead,
    const AwaitWeights& await_weights,
    const Weights& weights,
    const AwaitInputs& await_inputs,
    const Load& load,
    const Released& released = Released{},
    bool head = true,
    const Next& next = Next{}) {
    if (head) {
        conv2d_sweep::loads_start();
    }
    if (one) {
        sweep_loads_of<kHalfRows, true>(
            k_tiles, lead, await_weights, weights, await_inputs, load, released, head, next);
        return;
    }
    switch (rows) {
        case 1:
            sweep_loads_of<1, false>(k_tiles, lead, await_weights, weights, await_inputs, load, released, head, next);
            break;
        case 2:
            sweep_loads_of<2, false>(k_tiles, lead, await_weights, weights, await_inputs, load, released, head, next);
            break;
        case 3:
            sweep_loads_of<3, false>(k_tiles, lead, await_weights, weights, await_inputs, load, released, head, next);
            break;
        default:
            sweep_loads_of<4, false>(k_tiles, lead, await_weights, weights, await_inputs, load, released, head, next);
            break;
    }
}
#endif

#ifdef TRISC_MATH
// The start of a sweep's accumulators and its products (conv2d_sweep::pass_of): the bias rows of the pass's two
// channel tiles lie in SrcB, the lead one's in row 0.
template <uint32_t products>
ALWI void sweep_products_of(uint32_t k_tiles, DataFormat format) {
    conv2d_sweep::pass_of<products>(k_tiles, format);
}
static_assert(
    dest_tile(0, 1, 1) == 0 && dest_tile(1, 0, 1) == 2,
    "Dest tile q holds the lead channel tile where q ^ (q >> 1) is even");

// --- A sweep of a pass that keeps the Dest address itself (conv2d_lanes_compute.cpp, the seam) ---
//
// Such a pass's accumulators are a block of Dest tiles from Dest row dest_row on, in either half of Dest: the pass
// points the Dest address there and issues the row broadcast's wait and end itself. What it takes from here: the
// copies of the bias rows alone (sweep_bias_tiles), and the K tiles' products (sweep_products_at): those of
// sweep_products_of in the same order. `closes`: the block-closing address modifier is programmed for this pass's
// accumulators (mm_tilize_in0_block_rel_init); where it is not, a pass of another shape than the modifier's, a K
// tile's last product closes as any other and one instruction takes the Dest address back to the block: nothing is
// stored between passes of different shapes.
// Both are one loop for every shape of a pass, not a case a shape, which keeps the kernel's image small. They are a
// second text of the order that conv2d_sweep::pass_of has: a change of that order is made in both.

// The copies of the pass's `products` accumulators: the rows the tiles take, in the order of the Dest tiles, are
// lead, other, other, lead, ..., and a pass's tiles are the first of them.
ALWI void sweep_bias_tiles(uint32_t products) {
    static_assert(kCols == 2 && kMostRows == 4 && kHalfRows == 3, "the tiles' rows are written out for these shapes");
    _llk_math_matmul_reuse_bcast_rows_tile_<DST_ACCUM_MODE, 0>();
    _llk_math_matmul_reuse_bcast_rows_tile_<DST_ACCUM_MODE, 1>();
    if (products == 1 * kCols) {
        return;
    }
    _llk_math_matmul_reuse_bcast_rows_tile_<DST_ACCUM_MODE, 1>();
    _llk_math_matmul_reuse_bcast_rows_tile_<DST_ACCUM_MODE, 0>();
    if (products == 2 * kCols) {
        return;
    }
    _llk_math_matmul_reuse_bcast_rows_tile_<DST_ACCUM_MODE, 0>();
    _llk_math_matmul_reuse_bcast_rows_tile_<DST_ACCUM_MODE, 1>();
    if (products == kHalfRows * kCols) {
        return;
    }
    _llk_math_matmul_reuse_bcast_rows_tile_<DST_ACCUM_MODE, 1>();
    if (products == kHalfRows * kCols + 1) {
        return;
    }
    _llk_math_matmul_reuse_bcast_rows_tile_<DST_ACCUM_MODE, 0>();
}

// The products of a sweep of `rows` tile-rows (and with `one` the one accumulator of the tile-row after them): a
// tile-row's first product releases the weight, its second the input, the K tile's last both.
// `handed`: the accumulators, from the first, that the thread hands to the pack thread itself as their last products
// are issued, in the sweep's last K tile (the Dest tile chain, llk_dest_tile_chain.h): a unit of ACC_DONE each, issued
// behind the closing instruction of the NEXT product, so that the accumulator's last result is written when the pack
// thread learns of it. Each is one instruction of the thread between two products.
// LLK direct: the tile chain's hand-overs have no compute-API call.
ALWI void sweep_products_at(
    uint32_t rows, bool one, uint32_t k_tiles, DataFormat format, uint32_t dest_row, bool closes, uint32_t handed) {
    for (uint32_t k = 0; k < k_tiles; ++k) {
        const uint32_t hand = k + 1 == k_tiles ? handed : 0;
        for (uint32_t i = 0; i < rows; ++i) {
            _llk_math_matmul_reuse_next_tile_<MATH_FIDELITY>(
                format, format, ckernel::p_setrwc::CLR_A, false /*block_done*/);
            if (kCols * i <= hand && i != 0) {
                _llk_dest_tile_chain_post_<ckernel::dest_tile_chain::ACC_DONE>();
            }
            if (one || i + 1 != rows) {
                _llk_math_matmul_reuse_next_tile_<MATH_FIDELITY>(
                    format, format, ckernel::p_setrwc::CLR_B, false /*block_done*/);
            } else {
                _llk_math_matmul_reuse_next_tile_<MATH_FIDELITY>(format, format, ckernel::p_setrwc::CLR_AB, closes);
            }
            if (kCols * i < hand) {
                _llk_dest_tile_chain_post_<ckernel::dest_tile_chain::ACC_DONE>();
            }
        }
        if (one) {
            _llk_math_matmul_reuse_next_tile_<MATH_FIDELITY>(format, format, ckernel::p_setrwc::CLR_AB, closes);
        }
        if (!closes) {
            mm_tilize_in0_block_at(dest_row);
        }
    }
}

// The bias rows and the products of a sweep of `rows` tile-rows (and with `one` the one accumulator of the tile-row
// after them), into the Dest section's tiles from the first on.
ALWI void sweep_products(uint32_t rows, bool one, uint32_t k_tiles, DataFormat format) {
    if (one) {
        sweep_products_of<kHalfRows * kCols + 1>(k_tiles, format);
        return;
    }
    switch (rows) {
        case 1: sweep_products_of<1 * kCols>(k_tiles, format); break;
        case 2: sweep_products_of<2 * kCols>(k_tiles, format); break;
        case 3: sweep_products_of<3 * kCols>(k_tiles, format); break;
        default: sweep_products_of<4 * kCols>(k_tiles, format); break;
    }
}
#endif

}  // namespace lanes_walk

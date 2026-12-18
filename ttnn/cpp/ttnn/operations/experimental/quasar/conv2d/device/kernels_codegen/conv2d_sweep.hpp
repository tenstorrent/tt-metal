// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d: a SWEEP, the products of a pass along K with nothing written between two of them, for an engine
// whose pass is `rows` tile-rows x two channel tiles of accumulators in DEST (and, where the engine has it, ONE
// accumulator of the tile-row after them). The kernel gives every load itself; this file is the one definition of
// the loop for every engine that takes it.
//
// For K tile k a pass adds In[i, k] . W[k, d] to its accumulator (tile-row i, channel tile d): the input tile in SrcB,
// the weight tile in SrcA. The accumulators lie in DEST in the order a K tile's products take them (dest_tile):
// tile-row after tile-row, and a tile-row's two in the order in which the math thread holds their weight tiles, which
// is first, second | second, first | first, second | ... down the tile-rows. A product's closing instruction then
// moves the Dest address on to the next accumulator and releases the register whose next tile the unpack thread has
// ready, and a K tile's last product takes the address back to the first accumulator. So the math thread writes no
// Dest address and issues no instruction of its own for a release: its products queue one behind the other.
//
// A tile-row's input tile serves its two products and is loaded once. A K tile's two weight tiles are loaded once
// too: they lie in SrcA's two banks; the product of a tile-row's first accumulator releases the bank it read, the
// math thread goes on to the other bank, and the unpack thread hands the released bank back with its tile for the
// tile-row after. Each of the unpack thread's loads and hand-backs waits for a product's release, and they stand in
// the order of those releases (loads_of).
//
// The accumulators start from their channel tile's bias row (pass_of): SrcB holds both rows at once, and each
// accumulator takes its own, in the order of the Dest tiles.
//
// The unpack thread issues the loads, the math thread the bias rows and the products; the valid-sets of SrcA on the one
// (two loads and rows - 1 hand-backs a K tile) are the releases of SrcA on the other (rows + 1), so the two threads'
// banks stay in step.

#pragma once

#include <cstdint>

#include "api/compute/common.h"
#ifdef TRISC_MATH
#include "experimental/llk_math_matmul_reuse.h"
#endif
#ifdef TRISC_UNPACK
#include "experimental/llk_unpack_matmul_tilize_in0.h"
#endif

namespace conv2d_sweep {

constexpr uint32_t kCols = 2;      // a pass's channel tiles
constexpr uint32_t kMostRows = 4;  // rows x kCols accumulators are half of a double-buffered DEST at most
// The tile-rows of a pass that also holds ONE accumulator of the tile-row after them.
constexpr uint32_t kHalfRows = kMostRows - 1;

// The Dest tile of the accumulator (tile-row i of the pass, channel tile d of the pass's two): the place of its
// product among a K tile's. (Channel tile 0 is the one whose weight tile the math thread reads first; the one
// accumulator of a tile-row behind kHalfRows is of channel tile 1 and lies at Dest tile kHalfRows * kCols.)
constexpr uint32_t dest_tile(uint32_t i, uint32_t d) { return i * kCols + ((d ^ i) & 1); }

// The channel tile, of the pass's two, of the accumulator at Dest tile q.
constexpr uint32_t channel_of(uint32_t q) { return (q ^ (q >> 1)) & 1; }

// Whether dest_tile lays the accumulators of `rows` tile-rows out in the order of a K tile's products: a tile-row's
// two side by side, channel_of the inverse, and where one tile-row follows another the channel tile kept (its weight
// tile is the one the math thread holds).
constexpr bool is_product_order(uint32_t rows) {
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t d = 0; d < kCols; ++d) {
            const uint32_t q = dest_tile(i, d);
            if (q / kCols != i || channel_of(q) != d) {
                return false;
            }
        }
        if (i != 0 && channel_of(i * kCols) != channel_of(i * kCols - 1)) {
            return false;
        }
    }
    return channel_of(0) == 0;
}
static_assert(is_product_order(kMostRows), "the accumulators do not lie in the order of a K tile's products");
static_assert(
    channel_of(kHalfRows * kCols) == 1 && dest_tile(kHalfRows, 1) == kHalfRows * kCols,
    "the one accumulator behind kHalfRows tile-rows takes the weight tile the product before it took");

// How a sweep hands a weight's bank back to the math thread, and where in the unpack thread's stream the hand-backs
// stand (loads_of): the hand-over is made by unpacking the first row of the bank's tile again, each AHEAD of the input
// tile of the tile-row two on: the unpacker takes a hand-back as it takes a load, and the stream's instructions stand
// in the order of the releases they wait for.

// What a sweep's loads call where a pass adds nothing (loads_of's released and next), and where a kernel names a K
// tile's weight tiles by the K tile's number (loads_of's weights_of).
struct NoRelease {
    ALWI void operator()(uint32_t, uint32_t) const {}
};
struct NoNext {
    ALWI bool operator()() const { return false; }
};
struct KTile {
    ALWI uint32_t operator()(uint32_t k) const { return k; }
};

#ifdef TRISC_UNPACK
// Clears unpacker 0's counters for the hand-backs: once ahead of a pass's loads (loads_of takes them clear; loads
// does it).
ALWI void loads_start() { _llk_unpack_matmul_tilize_in0_rewrite_in1_init_(); }

// The loads of a sweep of `rows` tile-rows (and with `one` the one accumulator of the tile-row after them) over
// k_tiles K tiles. What the kernel gives:
//   await_weights(k)    holds the loads issued after it until K tile k's weight tiles are where load_weight takes them;
//   weights_of(k)       K tile k's weight tiles as the kernel names them to the next two (KTile: by k itself): asked
//                       once ahead of the K tile's two loads and once ahead of its hand-backs, so what naming them
//                       costs the kernel is paid twice a K tile, not at every load and hand-back;
//   load_weight(w, d)   SrcA <- the weight tile of the K tile that weights_of named w and the pass's channel tile d;
//   keep_weight(w, d)   SrcA's released bank handed back with that same tile, by unpacking the tile's first row into
//                       it again (the tile must still lie where load_weight took it from);
//   await_inputs(k)     the same wait for K tile k's input tiles;
//   load_input(k, i)    SrcB <- the input tile of the pass's tile-row i (rows: the tile-row of the one accumulator)
//                       and K tile k.
// A K tile's weight tiles go channel tile 0 first: into the bank the math thread reads first.
//
// A K tile's products take its weight tiles first, second, second, first, ...: the product of a tile-row's first
// accumulator releases the weight's bank, and the hand-back that follows makes that bank's tile valid again for the
// tile-row after; the tile-row's second product releases the input's bank, which the input tile of the tile-row two
// on takes. An instruction that waits for a release holds the thread meanwhile. Every one of them is an unpack,
// which its unpacker starts on while the bank is still read, and they stand in the order of their releases:
// hand-back, input tile two on, hand-back, ...; the next K tile's weights follow this K tile's last hand-back and
// the input tile behind it, which is the next K tile's first.
// `weights_first` takes that one input tile out of the releases' order: the next K tile's weights follow the last
// hand-back, and its first input tiles follow them. For an engine whose input tile can be several unpacks: the
// thread stays at each of them while the inputs' unpacker is on the one before, the weights behind them would start
// that much later, and the weights' unpacker is free meanwhile.
//
// What a pass may add, each with a default that leaves the sweep alone:
//   released(k, q)     called behind an input tile's load or a hand-back of the K loop: the instruction ahead of it
//                      waited for the release that product q of K tile k makes (an input tile's load for the last
//                      product of the tile-row two back, a hand-back for the product it hands back after);
//   head               false: the loads ahead of the K loop (K tile 0's weight tiles and its first input tiles) were
//                      issued already, as a K tile that followed the sweep before;
//   next()             asked once, ahead of the first instruction that would be of a K tile behind the sweep's last
//                      one: true = one follows, and the kernel is asked for it as K tile k_tiles.
template <
    uint32_t rows,
    bool one,
    bool weights_first = false,
    typename AwaitWeights,
    typename WeightsOf,
    typename LoadWeight,
    typename KeepWeight,
    typename AwaitInputs,
    typename LoadInput,
    typename Released = NoRelease,
    typename Next = NoNext>
ALWI void loads_of(
    uint32_t k_tiles,
    const AwaitWeights& await_weights,
    const WeightsOf& weights_of,
    const LoadWeight& load_weight,
    const KeepWeight& keep_weight,
    const AwaitInputs& await_inputs,
    const LoadInput& load_input,
    const Released& released = Released{},
    bool head = true,
    const Next& next = Next{}) {
    constexpr uint32_t inputs = rows + (one ? 1 : 0);    // a K tile's input tiles, in the order its products take them
    constexpr uint32_t ahead = inputs < 2 ? inputs : 2;  // those of them issued before the K tile's own turn
    constexpr uint32_t keeps = rows - 1;                 // a K tile's hand-backs
    static_assert(
        rows >= 1 && rows <= kMostRows && (!one || rows == kHalfRows), "a sweep's accumulators: half of DEST");
    // Whether a K tile's hand-backs stand ahead of the next K tile's input tiles, which then follow its weights.
    constexpr bool next_behind = weights_first && keeps != 0;
    // The input tiles that stand with a K tile's hand-backs: those of the tile-rows two on, its own alone or not.
    constexpr uint32_t with_keeps = next_behind && keeps + 2 > inputs ? inputs : keeps + 2;
    // Both weight tiles of K tile k, channel tile 0's into the bank the math thread reads first.
    auto load_weights = [&](uint32_t k) __attribute__((always_inline)) {
        await_weights(k);
        const auto w = weights_of(k);
        load_weight(w, 0);
        load_weight(w, 1);
    };
    if (head) {
        load_weights(0);
        await_inputs(0);
#pragma GCC unroll 2
        for (uint32_t i = 0; i < ahead; ++i) {
            load_input(0, i);
        }
    }
    for (uint32_t k = 0; k < k_tiles; ++k) {
        // Whether a K tile follows K tile k: behind the sweep's last one, what `next` says when first asked.
        bool more = k + 1 < k_tiles, asked = more;
        auto follows = [&]() __attribute__((always_inline)) {
            if (!asked) {
                more = next();
                asked = true;
            }
            return more;
        };
        // Input tile m of the stream from K tile k's first on: its own, then the next K tile's first ones. Its load
        // takes the bank of the tile two back: with two tiles a K tile or more that is K tile k's tile-row m - 2,
        // which its last product releases.
        auto input = [&](uint32_t m) __attribute__((always_inline)) {
            if (m < inputs) {
                load_input(k, m);
            } else if (follows()) {
                if (m == inputs) {
                    await_inputs(k + 1);
                }
                load_input(k + 1, m - inputs);
            } else {
                return;
            }
            if (m >= 2) {
                released(k, m - 2 < rows ? 2 * (m - 2) + 1 : 2 * rows);
            }
        };
        // (hand-back j is of the tile the K tile's product 2 j released: channel tile 0's, 1's, 0's)
        [[maybe_unused]] const auto w = keeps != 0 ? weights_of(k) : decltype(weights_of(k)){};
#pragma GCC unroll 4
        for (uint32_t j = 0; j < keeps; ++j) {
            keep_weight(w, j & 1);
            released(k, 2 * j);
            if (j + 2 < with_keeps) {
                input(j + 2);
            }
        }
        if (follows()) {
            load_weights(k + 1);
        }
#pragma GCC unroll 4
        for (uint32_t m = keeps != 0 ? with_keeps : ahead; m < inputs + ahead; ++m) {
            input(m);
        }
    }
}

// The same for a pass of `rows` tile-rows, 1 .. `most` of them (without the one accumulator of a tile-row more): each
// count is its own stream, the one of `rows` chosen here. The kernel's load_weight and keep_weight take the K tile's
// number (KTile).
template <
    uint32_t most,
    bool weights_first,
    typename AwaitWeights,
    typename LoadWeight,
    typename KeepWeight,
    typename AwaitInputs,
    typename LoadInput>
ALWI void loads_from(
    uint32_t rows,
    uint32_t k_tiles,
    const AwaitWeights& await_weights,
    const LoadWeight& load_weight,
    const KeepWeight& keep_weight,
    const AwaitInputs& await_inputs,
    const LoadInput& load_input) {
    if constexpr (most == 1) {
        loads_of<1, false, weights_first>(
            k_tiles, await_weights, KTile{}, load_weight, keep_weight, await_inputs, load_input);
    } else {
        if (rows == most) {
            loads_of<most, false, weights_first>(
                k_tiles, await_weights, KTile{}, load_weight, keep_weight, await_inputs, load_input);
        } else {
            loads_from<most - 1, weights_first>(
                rows, k_tiles, await_weights, load_weight, keep_weight, await_inputs, load_input);
        }
    }
}
template <
    uint32_t most,
    bool weights_first = false,
    typename AwaitWeights,
    typename LoadWeight,
    typename KeepWeight,
    typename AwaitInputs,
    typename LoadInput>
ALWI void loads(
    uint32_t rows,
    uint32_t k_tiles,
    const AwaitWeights& await_weights,
    const LoadWeight& load_weight,
    const KeepWeight& keep_weight,
    const AwaitInputs& await_inputs,
    const LoadInput& load_input) {
    loads_start();
    loads_from<most, weights_first>(
        rows, k_tiles, await_weights, load_weight, keep_weight, await_inputs, load_input);
}
#endif

#ifdef TRISC_MATH
// The accumulators' start and a sweep's products, of a pass of `products` accumulators (two a tile-row; an odd count:
// with the one accumulator of a tile-row more). SrcB holds the bias rows of the pass's two channel tiles, channel
// tile 0's in row 0, and each accumulator takes its channel tile's row down its 32 rows, in the order of the Dest
// tiles. Then of every K tile one product for each accumulator, in the same order: a tile-row's first product
// releases the weight (the math thread goes on to the other bank's tile), its second the input; the K tile's last
// releases both and takes the Dest address back to the first accumulator.
// LLK direct: no compute-API call copies a row into the Dest tile the one before it left the address at, or runs a
// product there.
template <uint32_t products>
ALWI void pass_of(uint32_t k_tiles, DataFormat format) {
    static_assert(products >= 1 && products <= kMostRows * kCols, "a sweep's accumulators: half of DEST at most");
    _llk_math_matmul_reuse_bcast_rows_start_<DST_ACCUM_MODE>();
#pragma GCC unroll 8
    for (uint32_t q = 0; q < products; ++q) {
        if (channel_of(q) == 0) {
            _llk_math_matmul_reuse_bcast_rows_tile_<DST_ACCUM_MODE, 0>();
        } else {
            _llk_math_matmul_reuse_bcast_rows_tile_<DST_ACCUM_MODE, 1>();
        }
    }
    _llk_math_matmul_reuse_bcast_rows_done_<DST_ACCUM_MODE>();
    for (uint32_t k = 0; k < k_tiles; ++k) {
#pragma GCC unroll 8
        for (uint32_t q = 0; q < products; ++q) {
            const bool last = q + 1 == products;
            _llk_math_matmul_reuse_next_tile_<MATH_FIDELITY>(
                format,
                format,
                last           ? ckernel::p_setrwc::CLR_AB
                : (q & 1) != 0 ? ckernel::p_setrwc::CLR_B
                               : ckernel::p_setrwc::CLR_A,
                last);
        }
    }
}

// The same for a pass of `rows` tile-rows, 1 .. `most` of them. The thread's stream of a pass is immediates, the
// stream of `rows` chosen here, once a pass: what the thread computes between two products, the FPU idles.
template <uint32_t most>
ALWI void pass(uint32_t rows, uint32_t k_tiles, DataFormat format) {
    if constexpr (most == 1) {
        pass_of<kCols>(k_tiles, format);
    } else {
        if (rows == most) {
            pass_of<most * kCols>(k_tiles, format);
        } else {
            pass<most - 1>(rows, k_tiles, format);
        }
    }
}
#endif

}  // namespace conv2d_sweep

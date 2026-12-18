// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d, regime NEO_CHANNELS (split WS2D+NEO_CHANNELS+WMC+FUSED2): a cluster's NEOs dealt over N.
//
// A cluster takes whole UNITS of output tile-rows (row-pairs, or single tile-rows where an odd count of them leaves
// the busiest cluster less work: the host's Plan::m_b) and all of the output's N_b channel tiles; its C NEOs all work
// on the same tile-rows, NEO t on its own N_neo = N_b / C channel tiles (columns t * N_neo ...), so one row-pair
// engages a whole cluster (the M-dealt fused unit needs a round of 2 C tile-rows for that). The window is a
// 1x1 at stride 1 on whole channel tiles: output position p reads input stick p, so the cluster's band (cb_band, an ALL
// ring filled once by conv2d_neo_channels_band_reader.cpp, row-pair by row-pair in order) is the sticks of its
// tile-rows back to back, and window tile (tile-row r, K tile k) is UNPACR_TILIZE straight from it at stick 32 r, tile
// column k, row pitch one stick: no gather, no tilize, no window ring a NEO. The first pass waits for the sticks of the
// row-pair it is about to start, not for the whole band. With the band in place (the host's Plan::band_in_place)
// cb_band is the cluster's own shard of the input, which the band reader's hart hands over whole at its start.
//
// A NEO's work is PASSES of R tile-rows x N_sub channel tiles: R x N_sub accumulators in DEST over the whole K, the
// snake product with walks A and B in turn (the op's one-entry fused two-tile-row unit, conv2d_compute.cpp,
// CONV2D_MB2_ONE), the bias row broadcast into DEST first, the ReLU by the packer. R is one row-pair (N_sub up to
// DEST / 2 channel tiles: P = N_neo / N_sub passes a row-pair), or as many of the cluster's tile-rows as fit DEST two
// channel tiles wide (the WIDE pass, below). The passes run PASS-MAJOR: pass p of every R tile-rows, then pass p + 1,
// because the weight slice is laid out pass-major in cb_weight (the host's order of the ring's slots;
// conv2d_weight_reader.cpp, CONV2D_WSLOT): slot (p K_t + k) G + t N_sub + d holds weight tile (k, column
// t N_neo + p N_sub + d), G = C N_sub. So the first 1 / P of the slice is everything every NEO's pass 0 needs: pass 0
// of the cluster's first R tile-rows follows the WMC wave's shares k-outer as they land, pass 0 of the others runs
// under the later shares, and the tail after the last share is what is left of the last pass group, not every pass but
// the first (the K-major slice of the M-dealt unit needs the LAST share for its first pass).
//
// The WIDE pass: N_sub = 2 and R = DEST / 2 tile-rows (all of a cluster that has no more), where DEST is what a pass
// has of the double-buffered register; or R = every tile-row of the cluster, where they fit the single-buffered
// register and not half of it (the host's Plan::dest_whole, which builds the NEOs with a single-buffered DEST and the
// band in place: five to eight tile-rows a cluster, a 16-bit accumulator). The cluster is then ONE pass group of one
// pass each: it walks every tile-row for each K tile, so it has no second pass that waits for the first to leave
// DEST, and its math thread waits for the packer only once, at its end. The snake is the same path
// turned: a K tile's 2 R products walk the R x 2 accumulators so that consecutive products share one operand and the
// fresh side alternates (walk A: (0,0) (1,0) (1,1) (2,1) (2,0) (3,0) (3,1) (0,1), the window fresh at the odd products;
// walk B: (0,0) (0,1) (1,1) (1,0) (2,0) (2,1) (3,1) (3,0), the weight), 2 R + 1 tile loads for 2 R products, both
// operands fresh only at a K tile's first. What it buys: (1) with N_neo = 2 a row-pair's pass is 2 x 2, HALF of DEST
// and four products a K tile (5 loads for 4 products: the unpackers' stream is then slower than the math); eight
// products a K tile pay the double fetch half as often; (2) a pass that holds every tile-row of its cluster runs every
// product of K tile k as soon as k has landed, and the tail after the wave's last share is that share's own products,
// where a second row-pair can only start once the first has left DEST, i.e. after the whole slice; (3) with N_neo > 2
// pass g needs exactly 1 / P of the slice (P = N_neo / 2 groups), so nothing but the last group's last share is left
// after the wave. A cluster's last pass holds what its passes of R leave: one row-pair of a cluster of row-pairs (the
// 2 x 2 snake, the same code at two rows), any count below R of a cluster dealt single tile-rows (so does the one pass
// of the plan's last cluster, which may hold fewer tile-rows than the others). Three tile-rows are a
// snake of six products with a walk A of their own (THREE_ROWS_WALK_A below); one tile-row, which a cluster of 4 n + 1
// tile-rows is left with, is two products on one window tile.
//
// The output: cb_out_tiles is the cluster's own output shard (borrowed), BLOCKED with a block of N_neo tiles: block
// b from NEO b mod C, so NEO t's blocks are its column block of tile-row 0, 1, ... of the cluster, N_b tiles apart.
// The ring holds every tile-row of the cluster (no slot is reused), so a NEO packs any of its tiles at an index from
// its cursor (pack_tile with an output index: tile-row r, column c of its block at r * N_b + c) and pushes a pass's
// tile-rows (one block each) after their last pass; the writer (conv2d_writer.cpp, CONV2D_OUT_DIRECT) only returns the
// credits.
//
// Several N groups (CONV2D_NEO_CHANNELS_GROUPS: the host's Plan::g_n > 1): the cluster takes only its N group's N_b of
// the output's n_tiles channel tiles (col_start on), so only that part of the weight slice and of the bias; the
// clusters of the other N groups work on the same tile-rows and stage the same band. The shard of the tile-rows is on
// N group 0's cluster, which packs in place as above (a tile-row of the shard is n_tiles wide). Any other cluster has
// the ring at the same address of its own L1 and packs there what its writer sends to the shard
// (conv2d_neo_channels_writer.cpp). A block is N_sub tiles: what one pass packs of one tile-row.
// Through the writer (CONV2D_NEO_CHANNELS_OUT_NATIVE with the above, the host's Plan::out_through_writer; one N group
// too): the output lies in the native op's shards, which no cluster of the plan packs. cb_out_tiles is then a ring of
// the program on every cluster, and every cluster packs block by block what its writer sends to the output's pages.
//
// The product runs on the experimental compute API matmul_tilize_in0.h, as the op's fused units: the unpacker
// tilizes the matmul's in0 straight from the band (one resident ring shared by the cluster's NEOs) at any row, and
// each product releases only the source register the next one reloads. The helpers' split (WS2D+WMC, one tile-row a
// NEO, compute_kernel_lib::tilize + matmul_tiles) takes clearly longer for the same products.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/kernel_thread_globals.h"
#include "experimental/kernel_args.h"
#include "api/compute/experimental/matmul_tilize_in0.h"
#include "api/compute/experimental/unpack_wait_stream.h"
#include "ttnn/cpp/ttnn/kernel_lib/dest_helpers.hpp"

constexpr uint32_t ACT_NONE = 0, ACT_RELU = 1;

// One row of 32 datums in L1 is two face rows: the unit of the tilize row pitch (32x32 tiles).
constexpr uint32_t FACE_ROWS_A_TILE_ROW = 2;

// --- the op's one-entry fused unit's walks (conv2d_compute.cpp, CONV2D_MB2_ONE), over rows x n_b accumulators:
// (tile-row i, channel tile d) at DEST tile i * n_b + d. Product j of a K tile's walk is at i = (A: (j + 1) / 2,
// B: j / 2) mod rows, d = (A: j / 2, B: (j + 1) / 2) mod n_b: the op's snake where rows = 2 (the tile-row alternates,
// the channel tile advances), the same path turned where n_b = 2 (the channel tile alternates, the tile-row advances).
// Consecutive products share one operand: the other one is the product's fresh operand, the window (SrcB) where the
// tile-row changes and the weight (SrcA) where the channel tile does. In walk A that is the window at the odd products
// and the weight at the even ones; in walk B the other way round.
// A walk wraps the index along the side that is not the two it alternates along (B: the channel tile of two rows; A:
// the tile-row of two channel tiles), so it takes every product once only for an even length there. Three tile-rows
// of two channel tiles have a walk A of their own (THREE_ROWS_WALK_A); any other odd length has one walk. ---

// Walk A of three tile-rows x two channel tiles, (tile-row, channel tile) of each product: across to the second
// channel tile, down its three tile-rows, across again and back up. It loads the window four times and the weight
// three times, walk B the weight four times and the window three: in turn they keep both unpackers equally busy, as
// the walks of an even length do.
constexpr uint32_t THREE_ROWS_WALK_A[6][2] = {{0, 0}, {0, 1}, {1, 1}, {2, 1}, {2, 0}, {1, 0}};

template <uint32_t rows, uint32_t n_b, bool walk_a>
constexpr uint32_t walk_row(uint32_t j) {
    if (rows == 3 && n_b == 2 && walk_a) {
        return THREE_ROWS_WALK_A[j][0];
    }
    return (walk_a ? (j + 1) >> 1 : j >> 1) % rows;
}

template <uint32_t rows, uint32_t n_b, bool walk_a>
constexpr uint32_t walk_col(uint32_t j) {
    if (rows == 3 && n_b == 2 && walk_a) {
        return THREE_ROWS_WALK_A[j][1];
    }
    return (walk_a ? j >> 1 : (j + 1) >> 1) % n_b;
}

// Whether the walk takes each of the rows x n_b accumulators once, every product sharing exactly one operand with the
// product before it.
template <uint32_t rows, uint32_t n_b, bool walk_a>
constexpr bool walk_is_snake() {
    uint32_t taken = 0;  // a bit an accumulator
    for (uint32_t j = 0; j < rows * n_b; ++j) {
        const uint32_t i = walk_row<rows, n_b, walk_a>(j);
        const uint32_t d = walk_col<rows, n_b, walk_a>(j);
        const uint32_t bit = 1u << (i * n_b + d);
        if (taken & bit) {
            return false;
        }
        taken |= bit;
        if (j != 0 && (walk_row<rows, n_b, walk_a>(j - 1) != i) == (walk_col<rows, n_b, walk_a>(j - 1) != d)) {
            return false;
        }
    }
    return true;
}

// The most products of a walk: the accumulators of a single-buffered DEST with a 16-bit accumulator. The walks' loops
// are unrolled whole (the count of their unroll pragmas).
constexpr uint32_t WALK_MOST_PRODUCTS = 16;

template <uint32_t rows, uint32_t n_b, bool walk_a>
ALWI void math_walk() {
    static_assert(rows == 2 || n_b == 2, "the snake alternates along a side of two");
    static_assert((walk_is_snake<rows, n_b, walk_a>()), "the walk does not take every accumulator once as a snake");
    constexpr uint32_t P = rows * n_b;
    static_assert(P <= WALK_MOST_PRODUCTS, "a walk's products are unrolled whole");
#pragma GCC unroll 16
    for (uint32_t j = 0; j < P; ++j) {
        const uint32_t i = walk_row<rows, n_b, walk_a>(j);
        const uint32_t d = walk_col<rows, n_b, walk_a>(j);
        // The register the next product reloads: the window's where its tile-row is another, else the weight's.
        const MatmulRelease release = j + 1 == P                                ? MatmulRelease::Both
                                      : walk_row<rows, n_b, walk_a>(j + 1) != i ? MatmulRelease::In0
                                                                                : MatmulRelease::In1;
        mm_tilize_in0_math(i * n_b + d, release);
    }
}

// A K tile's walk. A window load tilizes the tile of the pass's tile-row i at K tile k: win0 plus i tile-rows of the
// band (32 sticks of C_in_t tiles' width each, in L1 rows one tile wide).
// A K tile's first product takes both operands fresh: the unpacker that did NOT load the last tile of the walk before
// is the idle one and goes first (walk A follows a walk B, which ends on a weight load: the window first). The same
// operand first in both walks, either one, is slower.
// win0: window tile (the pass's first tile-row, K tile k), in L1 rows one tile wide; w0: the weight tile of the pass's
// first channel tile (the next one's s_wt on).
template <uint32_t rows, uint32_t n_b, bool walk_a>
ALWI void unpack_walk(uint32_t win0, uint32_t w0, uint32_t s_wt) {
    static_assert(rows == 2 || n_b == 2, "the snake alternates along a side of two");
    static_assert((walk_is_snake<rows, n_b, walk_a>()), "the walk does not take every accumulator once as a snake");
    constexpr uint32_t P = rows * n_b;
    static_assert(P <= WALK_MOST_PRODUCTS, "a walk's products are unrolled whole");
    constexpr uint32_t tile_row = 32 * get_arg(args::in_c_tiles);  // a tile-row of the band, in L1 rows one tile wide
    if constexpr (walk_a) {
        mm_tilize_in0_unpack_in0(dfb::cb_band, win0);
        mm_tilize_in0_unpack_in1(dfb::cb_weight, w0);
    } else {
        mm_tilize_in0_unpack_in1(dfb::cb_weight, w0);
        mm_tilize_in0_unpack_in0(dfb::cb_band, win0);
    }
#pragma GCC unroll 16
    for (uint32_t j = 1; j < P; ++j) {
        const uint32_t i = walk_row<rows, n_b, walk_a>(j);
        const uint32_t d = walk_col<rows, n_b, walk_a>(j);
        if (walk_row<rows, n_b, walk_a>(j - 1) != i) {
            mm_tilize_in0_unpack_in0(dfb::cb_band, win0 + i * tile_row);
        } else {
            mm_tilize_in0_unpack_in1(dfb::cb_weight, w0 + d * s_wt);
        }
    }
}

// One K tile of a pass of rows x n_b accumulators: walks A and B in turn where both take every accumulator once,
// else the one that does at every K tile. Each thread runs its own half (the other compiles to nothing) and counts
// the walks itself, in step.
template <uint32_t rows, uint32_t n_b>
ALWI void walk_k(uint32_t walk, uint32_t win0, uint32_t w0, uint32_t s_wt) {
    constexpr bool has_a = walk_is_snake<rows, n_b, true>();
    constexpr bool has_b = walk_is_snake<rows, n_b, false>();
    static_assert(has_a || has_b, "no walk takes every accumulator of the pass once");
    if constexpr (has_a && has_b) {
        if (walk == 0) {
            unpack_walk<rows, n_b, true>(win0, w0, s_wt);
            math_walk<rows, n_b, true>();
        } else {
            unpack_walk<rows, n_b, false>(win0, w0, s_wt);
            math_walk<rows, n_b, false>();
        }
    } else if constexpr (has_a) {
        unpack_walk<rows, n_b, true>(win0, w0, s_wt);
        math_walk<rows, n_b, true>();
    } else {
        unpack_walk<rows, n_b, false>(win0, w0, s_wt);
        math_walk<rows, n_b, false>();
    }
}

// One K tile of a pass of `rows` tile-rows of two channel tiles, 1 .. `most` of them: each count is its own unrolled
// walk, the one of `rows` chosen here.
template <uint32_t most>
ALWI void short_k(uint32_t walk, uint32_t rows, uint32_t win0, uint32_t w0, uint32_t s_wt) {
    if constexpr (most == 1) {
        walk_k<1, 2>(walk, win0, w0, s_wt);
    } else {
        if (rows == most) {
            walk_k<most, 2>(walk, win0, w0, s_wt);
        } else {
            short_k<most - 1>(walk, rows, win0, w0, s_wt);
        }
    }
}

// One K tile of a pass of `rows` tile-rows x n_b channel tiles: a row-pair (R = 2), or R tile-rows of two channel
// tiles, fewer in a cluster's last pass.
template <uint32_t R, uint32_t n_b>
ALWI void product_k(uint32_t walk, uint32_t rows, uint32_t win0, uint32_t w0, uint32_t s_wt) {
    if constexpr (R == 2) {
        walk_k<2, n_b>(walk, win0, w0, s_wt);
    } else {
        static_assert(n_b == 2, "a pass of more than a row-pair is two channel tiles wide");
        if (rows != R) {
            short_k<R - 1>(walk, rows, win0, w0, s_wt);
        } else {
            walk_k<R, 2>(walk, win0, w0, s_wt);
        }
    }
}

void kernel_main() {
    constexpr uint32_t C = get_arg(args::compute_threads);
    constexpr uint32_t M_b = get_arg(args::unit_tile_rows);
    static_assert(M_b == 2 || M_b == 1, "the cluster's tile-rows are dealt in row-pairs or one by one");
    constexpr uint32_t R = get_arg(args::pass_tile_rows);  // a pass's tile-rows
    constexpr uint32_t K_t = get_arg(args::k_tiles);
    constexpr uint32_t C_in_t = get_arg(args::in_c_tiles);
    static_assert(K_t == C_in_t, "a 1x1 window: K tile k is tile column k of the stick");
    constexpr uint32_t N_b = get_arg(args::n_block_tiles);  // the cluster's channel tiles (the whole C_out)
    constexpr uint32_t N_neo = get_arg(args::n_neo_tiles);  // a NEO's channel tiles
    static_assert(N_b == C * N_neo, "the cluster's channel tiles are dealt evenly to its NEOs");
    constexpr uint32_t N_sub = get_arg(args::n_subblock_tiles);
    static_assert(N_neo % N_sub == 0, "a NEO's channel tiles are whole passes");
    static_assert(
        R == 2 || (R > 2 && N_sub == 2),
        "a pass is one row-pair x N_sub channel tiles, or more tile-rows x two channel tiles");
    static_assert(M_b == 2 || R > 2, "tile-rows dealt one by one go to passes two channel tiles wide");
    constexpr uint32_t num_pass = N_neo / N_sub;
    constexpr uint32_t out_block = get_arg(args::out_block_tiles);  // a block of cb_out_tiles (the host's binding)
#ifdef CONV2D_NEO_CHANNELS_GROUPS
    constexpr uint32_t n_tiles = get_arg(args::n_tiles);  // the output's channel tiles: a tile-row of its shard
#ifdef CONV2D_NEO_CHANNELS_OUT_NATIVE
    static_assert(n_tiles % N_b == 0, "the output's channel tiles are whole N groups");
#else
    static_assert(n_tiles % N_b == 0 && n_tiles > N_b, "the output's channel tiles are several N groups");
#endif
    static_assert(out_block == N_sub, "with several N groups a block is what a pass packs of one tile-row");
#else
    static_assert(out_block == N_neo, "a block is a NEO's channel tiles of one tile-row");
#endif
    constexpr uint32_t blk = R * N_sub;  // a pass's accumulators: (i, d) at DEST tile i * N_sub + d
    static_assert(blk <= compute_kernel_lib::DEST_AUTO_LIMIT, "a pass's R x N_sub accumulators must fit DEST");
    constexpr uint32_t G = C * N_sub;  // cb_weight slots of one K tile of a pass group (every NEO's N_sub)
    constexpr uint32_t T = K_t * N_b;  // the slice
    static_assert(T == num_pass * K_t * G, "the slice is its pass groups");
    constexpr uint32_t band_entries = get_arg(args::band_entries);
    // A unit's sticks in cb_band entries (32 sticks of C_in channels are C_in_t tiles' bytes).
    constexpr uint32_t unit_entries = M_b * C_in_t;
    static_assert(band_entries % unit_entries == 0, "a band is whole units");
    constexpr uint32_t activation = get_arg(args::activation);
    static_assert(activation <= ACT_RELU, "unknown activation code");
    constexpr uint32_t tag_threads = get_arg(args::tag_threads);  // a test hook: NEO t adds every product t + 1 times

    const uint32_t num_units = get_arg(args::num_units);  // the cluster's units (0: a pad of the wave)
    const uint32_t rows_all = num_units * M_b;            // its tile-rows
#ifndef CONV2D_NEO_CHANNELS_ROWWAIT
    const uint32_t S = get_arg(args::wmc_shares);  // the wave's shares
#endif
#ifdef CONV2D_NEO_CHANNELS_GROUPS
    // The cluster's N group: its first channel tile. N group 0's clusters hold the output's shard.
    [[maybe_unused]] const uint32_t col_start = get_arg(args::col_start);
#ifdef CONV2D_NEO_CHANNELS_OUT_NATIVE
    // Through the writer no cluster holds the output's shard in its ring: each packs its blocks for its writer.
    constexpr bool holds_shard = false;
#else
    const bool holds_shard = col_start == 0;
#endif
    uint32_t pushed = 0;  // the blocks this NEO has pushed: its cursor is that many blocks of every NEO on
#endif
    const uint32_t neo = get_my_thread_id();
    const uint32_t reps = tag_threads ? neo + 1 : 1;
    uint32_t walk = 0;  // the next K tile's walk: A and B in turn

    DataflowBuffer band(dfb::cb_band);
    DataflowBuffer weight(dfb::cb_weight);
    DataflowBuffer out(dfb::cb_out_tiles);
#ifdef CONV2D_HAS_BIAS
    DataflowBuffer bias(dfb::cb_bias);
#endif
    const uint32_t s_wt = weight.get_consumer_stride_tiles();

    compute_kernel_hw_startup<SrcOrder::Reverse>(dfb::cb_band, dfb::cb_weight, dfb::cb_out_tiles);
    if constexpr (activation == ACT_RELU) {
        pack_relu_config(ReluConfig::zero());  // the ReLU by the packer: every pack of this kernel is an output tile
    }
    // The product is set up once for the kernel, on the unpackers' formats of the startup above: nothing between two
    // passes changes it (the bias broadcast runs under it). The row pitch is one stick of the band (C_in_t tiles wide).
    mm_tilize_in0_init(dfb::cb_band, dfb::cb_weight, C_in_t * FACE_ROWS_A_TILE_ROW);
#ifdef CONV2D_HAS_BIAS
    mm_tilize_in0_bcast_row_init(dfb::cb_band, dfb::cb_weight, dfb::cb_bias);
#endif

#ifdef CONV2D_HAS_BIAS
    bias.wait_front(N_b);
#endif
    if (num_units != 0) {
        // The packer aims at the output for the whole kernel (nothing else is packed here); the NEO's blocks are
        // addressed from its cursor, which moves only when tile-rows are pushed (in the last pass group).
        pack_reconfig_data_format(dfb::cb_out_tiles);
        pack_init(dfb::cb_out_tiles);
        out.reserve_back(out_block);
    }
#ifdef CONV2D_NEO_CHANNELS_ROWWAIT
    static_assert(T < 1024, "the wait's tile count in the instruction's ten bits");
#else
    uint32_t q = 0, landed = 0;  // the wave's shares waited for
#endif
    for (uint32_t p = 0; p < num_pass; ++p) {
        const uint32_t col0 = neo * N_neo + p * N_sub;  // the pass's first channel tile
        for (uint32_t row = 0; row < rows_all; row += R) {
            // The pass's tile-rows: R, or in the cluster's last pass what is left: a row-pair of a cluster of
            // row-pairs (never where R is the row-pair), any count below R of one dealt single tile-rows.
            const uint32_t rows = (R == 2 || rows_all - row >= R) ? R : M_b == 2 ? M_b : rows_all - row;
            tile_regs_acquire();
#ifdef CONV2D_HAS_BIAS
            // The bias row broadcast down the 32 rows of every accumulator: an exact copy, onto which the product adds.
            // A channel tile's bias is loaded once for the accumulators of all the pass's tile-rows, and the product's
            // set-up stays as it is: the window's unpacker reads the bias in between.
            mm_tilize_in0_bcast_row_begin(dfb::cb_bias);
            for (uint32_t d = 0; d < N_sub; ++d) {
                mm_tilize_in0_bcast_row(dfb::cb_bias, col0 + d, d, N_sub, rows);
            }
            mm_tilize_in0_bcast_row_end(dfb::cb_band);
#endif
            // Where the pass's operands lie, taken once a pass: its first tile-row of the band in L1 rows one tile wide
            // (C_in_t a stick, 32 sticks a tile-row), and the pass group's slots of this NEO in cb_weight.
            const uint32_t win0 = mm_tilize_in0_front_row(dfb::cb_band) + row * 32 * C_in_t;
            const uint32_t w0 = mm_tilize_in0_in1_front(dfb::cb_weight) + (p * K_t * G + neo * N_sub) * s_wt;
            // The band comes row-pair by row-pair, in order (conv2d_neo_channels_band_reader.cpp): the first pass group
            // waits for the sticks of the tile-rows it is about to start, under its bias broadcast; the ring is
            // ALL and nothing is popped before the end, so the count is the ring's units through the pass's last
            // tile-row. The wait holds the unpacker's instruction stream alone (unpack_wait_front_stream): the
            // window's unpacks queue behind it, and this thread reads nothing of the band itself, so a wait_front a
            // row-pair would only stall the NEO's products each time.
            if (p == 0) {
                unpack_wait_front_stream(dfb::cb_band, (row + rows) / M_b * unit_entries);
            }
            for (uint32_t k = 0; k < K_t; ++k) {
#ifdef CONV2D_NEO_CHANNELS_ROWWAIT
                // The head-first wave's plans (neo_channels_head_wave, conv2d_codegen_neo_channels.cpp; every other
                // plan compiles the wait_front of the #else below): the pass group's first tile-rows follow the wave K
                // tile by K tile, whatever its shares are. The G slots of K tile k are waited for by the unpacker's
                // instruction stream alone (this thread reads nothing of the ring itself, so it does not block):
                // PADGRID's wait (conv2d_padgrid_compute.cpp, CONV2D_PADGRID_ROWWAIT). Not weight.wait_front: that
                // also blocks the thread until every unpack queued before it has run.
                if (row == 0) {
                    unpack_wait_front_stream(dfb::cb_weight, (p * K_t + k + 1) * G);
                }
#else
                if (row == 0) {  // the pass group's first tile-rows follow the wave: the share holding its K tile k
                    const uint32_t need = (p * K_t + k + 1) * G;
                    if (need > landed) {
                        while ((q + 1) * T / S < need) {
                            ++q;
                        }
                        landed = (q + 1) * T / S;
                        // (the op's fused units wait with unpack_wait_front_stream here: in this kernel that
                        // gains nothing, so the helper)
                        weight.wait_front(landed);
                    }
                }
#endif
                for (uint32_t rp = 0; rp < reps; ++rp) {
                    product_k<R, N_sub>(walk, rows, win0 + k, w0 + k * G * s_wt, s_wt);
                    walk ^= 1;
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            // The pass at its place in the NEO's blocks: tile-row (row + i) of the cluster, column p * N_sub + d of
            // the NEO's block. The cursor is at the cluster's tile-row 0 until the last pass group, which completes
            // its tile-rows: there each one's block is pushed as soon as its tiles are packed, so the cursor is at
            // the tile-row being packed, and the writer's hart returns the blocks' credits (one wait and pop a block)
            // under the packs of the next tile-rows instead of after the pass's last.
            const bool done = p + 1 == num_pass;
#ifdef CONV2D_NEO_CHANNELS_GROUPS
            // Several N groups: the shard's tile-rows are n_tiles wide and a block is the pass's N_sub tiles of one
            // tile-row. The cursor of this NEO is at tile (pushed * C + neo) * out_block of the ring. A cluster that
            // holds the shard packs in place, tile-row (row + i) at the NEO's columns of the shard, which lie at or
            // past the cursor (it pushes one block a tile-row, in the last pass group, and a tile-row of the shard is
            // more than a block of every NEO). Any other cluster packs every pass's tiles of a tile-row into its next
            // block and pushes it: its writer sends the block to the shard (conv2d_neo_channels_writer.cpp), pass by
            // pass, so the cluster's output is not all on the NoC after its last products.
            for (uint32_t i = 0; i < rows; ++i) {
                if (holds_shard) {
                    const uint32_t at = (row + i) * n_tiles + neo * N_neo + p * N_sub - (pushed * C + neo) * out_block;
                    for (uint32_t d = 0; d < N_sub; ++d) {
                        pack_tile<true>(i * N_sub + d, dfb::cb_out_tiles, at + d);
                    }
                    if (done) {
                        out.push_back(out_block);
                        ++pushed;
                    }
                } else {
                    for (uint32_t d = 0; d < N_sub; ++d) {
                        pack_tile<true>(i * N_sub + d, dfb::cb_out_tiles, d);
                    }
                    out.push_back(out_block);
                }
            }
#else
            for (uint32_t i = 0; i < rows; ++i) {
                const uint32_t at = (done ? 0 : row + i) * N_b + p * N_sub;
                for (uint32_t d = 0; d < N_sub; ++d) {
                    pack_tile<true>(i * N_sub + d, dfb::cb_out_tiles, at + d);
                }
                if (done) {
                    out.push_back(out_block);
                }
            }
#endif
            tile_regs_release();
        }
    }
    if (num_units == 0) {  // a pad of the wave (no tile-rows) holds the same rings: it frees them below
        weight.wait_front(T);
        // Nothing unpacks these entries here: dummy_unpack orders each pop after its wait (TEN-4746: a pop that
        // follows its wait with no unpack of the buffer in between may retire tiles the wait has not seen land).
        dummy_unpack(dfb::cb_weight);
#ifdef CONV2D_HAS_BIAS
        dummy_unpack(dfb::cb_bias);
#endif
    }
    weight.pop_front(T);
#ifdef CONV2D_HAS_BIAS
    bias.pop_front(N_b);
#endif
    // The rest of the ring: a pad's, and the tile-rows a last cluster does not have (pushed unread behind its own).
    if (num_units * unit_entries != band_entries) {
        band.wait_front(band_entries);
        dummy_unpack(dfb::cb_band);  // nothing unpacks the rest of the ring: order its pop after the wait
    }
    band.pop_front(band_entries);
}

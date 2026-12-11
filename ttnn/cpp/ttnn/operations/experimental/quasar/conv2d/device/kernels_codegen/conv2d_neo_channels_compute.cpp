// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d, regime NEO_CHANNELS (split WS2D+NEO_CHANNELS+WMC+FUSED2): a cluster's NEOs dealt over N.
//
// A cluster takes whole ROW-PAIRS (units of two output tile-rows) and all of the output's N_b channel tiles; its C
// NEOs all work on the same row-pairs, NEO t on its own N_neo = N_b / C channel tiles (columns t * N_neo ...), so one
// row-pair engages a whole cluster (the M-dealt fused unit needs a round of 2 C tile-rows for that). The window is a
// 1x1 at stride 1 on whole channel tiles: output position p reads input stick p, so the cluster's band (cb_band, an ALL
// ring filled once by conv2d_neo_channels_band_reader.cpp, row-pair by row-pair in order) is the sticks of its
// tile-rows back to back, and window tile (tile-row r, K tile k) is UNPACR_TILIZE straight from it at stick 32 r, tile
// column k, row pitch one stick: no gather, no tilize, no window ring a NEO. The first pass waits for the sticks of the
// row-pair it is about to start, not for the whole band.
//
// A NEO's work is PASSES of R tile-rows x N_sub channel tiles: R x N_sub accumulators in DEST over the whole K, the
// snake product with walks A and B in turn (the op's one-entry fused two-tile-row unit, conv2d_compute.cpp,
// CONV2D_MB2_ONE), the bias row broadcast into DEST first, the ReLU by the packer. R is one row-pair (N_sub up to
// DEST / 2 channel tiles: P = N_neo / N_sub passes a row-pair), or, where the host finds that ALL of the cluster's
// tile-rows fit DEST two channel tiles wide, all of them (the WIDE pass, below). The passes run
// PASS-MAJOR: pass p of every R tile-rows, then pass p + 1, because the weight slice is laid out pass-major in
// cb_weight (the host's order of the ring's slots; conv2d_weight_reader.cpp, CONV2D_WSLOT): slot (p K_t + k) G +
// t N_sub + d holds weight tile (k, column t N_neo + p N_sub + d), G = C N_sub. So the first 1 / P of the slice is
// everything every NEO's pass 0 needs: pass 0 of the cluster's first R tile-rows follows the WMC wave's shares k-outer
// as they land, pass 0 of the others runs under the later shares, and the tail after the last share is what is left of
// the last pass group, not every pass but the first (the K-major slice of the M-dealt unit needs the LAST share for
// its first pass).
//
// The WIDE pass: R = the cluster's two row-pairs, N_sub = 2. The snake is the same path turned: a K tile's 2 R
// products walk the R x 2 accumulators so that consecutive products share one operand and the fresh side alternates
// (walk A: (0,0) (1,0) (1,1) (2,1) (2,0) (3,0) (3,1) (0,1), the window fresh at the odd products; walk B: (0,0) (0,1)
// (1,1) (1,0) (2,0) (2,1) (3,1) (3,0), the weight), 2 R + 1 tile loads for 2 R products, both operands fresh only at
// a K tile's first. What it buys: (1) with N_neo = 2 a row-pair's pass is 2 x 2, HALF of DEST and four products a K
// tile (5 loads for 4 products: the unpackers' stream is then slower than the math); eight products a K tile pay the
// double fetch half as often; (2) one pass holds every tile-row of the cluster, so every product of K tile k runs as
// soon as k has landed and the tail after the wave's last share is that share's own products, where a second row-pair
// can only start once the first has left DEST, i.e. after the whole slice; (3) with N_neo > 2 pass g needs exactly
// 1 / P of the slice (P = N_neo / 2 groups) and covers all tile-rows, so nothing but the last group's last share is
// left after the wave. A cluster's last pass may hold one row-pair alone (a cluster of an odd count of row-pairs, the
// call's last cluster): the 2 x 2 snake, the same code at two rows.
//
// The output: cb_out_tiles is the cluster's own output shard (borrowed), BLOCKED with a block of N_neo tiles: block
// b from NEO b mod C, so NEO t's blocks are its column block of tile-row 0, 1, ... of the cluster, N_b tiles apart.
// The ring holds every tile-row of the cluster (no slot is reused), so a NEO packs any of its tiles at an index from
// its cursor (pack_tile with an output index: tile-row r, column c of its block at r * N_b + c) and pushes a pass's
// tile-rows (one block each) after their last pass; the writer (conv2d_writer.cpp, CONV2D_OUT_DIRECT) only returns the
// credits.
//
// The product runs on the experimental compute API matmul_tilize_in0.h, as the op's fused units: the unpacker
// tilizes the matmul's in0 straight from the band (one resident ring shared by the cluster's NEOs) at any row, steps
// its source Z counter from one tile-row of the band to the next (mm_tilize_in0_unpack_in0_z: one instruction a window
// load), and each product releases only the source register the next one reloads. The helpers' split (WS2D+WMC, one
// tile-row a NEO, compute_kernel_lib::tilize + matmul_tiles) takes clearly longer for the same products.

#include <cstdint>

#include "api/compute/bcast.h"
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

// One row of 32 datums in L1 is two face rows: the unit of the tilize row pitch and Z stride (32x32 tiles).
constexpr uint32_t FACE_ROWS_A_TILE_ROW = 2;

// --- the op's one-entry fused unit's walks (conv2d_compute.cpp, CONV2D_MB2_ONE), over rows x n_b accumulators:
// (tile-row i, channel tile d) at DEST tile i * n_b + d. Product j of a K tile's walk is at i = (A: (j + 1) / 2,
// B: j / 2) mod rows, d = (A: j / 2, B: (j + 1) / 2) mod n_b: the op's snake where rows = 2 (the tile-row alternates,
// the channel tile advances), the same path turned where n_b = 2 (the channel tile alternates, the tile-row advances).
// In walk A the window (SrcB) is the fresh operand of the odd products and the weight (SrcA) of the even ones; in walk
// B the other way round. ---
template <uint32_t rows, uint32_t n_b, bool walk_a>
ALWI void math_walk() {
    static_assert(rows == 2 || n_b == 2, "the snake alternates along a side of two");
    constexpr uint32_t P = rows * n_b;
#pragma GCC unroll 8
    for (uint32_t j = 0; j < P; ++j) {
        const uint32_t i = (walk_a ? (j + 1) >> 1 : j >> 1) % rows;
        const uint32_t d = (walk_a ? j >> 1 : (j + 1) >> 1) % n_b;
        const MatmulRelease release = j + 1 == P                   ? MatmulRelease::Both
                                      : (((j & 1) == 0) == walk_a) ? MatmulRelease::In0
                                                                   : MatmulRelease::In1;
        mm_tilize_in0_math(i * n_b + d, release);
    }
}

// A K tile's walk. Its window tiles are taken in the order of the pass's tile-rows, 0, 1, ..., rows - 1 and round
// again (both walks, either way the snake is turned), so a window load is ONE instruction: the tile at the Z counter's
// tile-row, which then steps to the next tile-row or goes back to the first (the tile-row was the last, or the load is
// the walk's last, so that the next K tile starts at tile-row 0). The position of (tile-row 0, K tile k) is set once a
// K tile, before its first window load. (A window load that sets the position is three more config writes: the unpack
// thread's own instructions would then set the pace of a K tile, not the math.)
// A K tile's first product takes both operands fresh: the unpacker that did NOT load the last tile of the walk before
// is the idle one and goes first (walk A follows a walk B, which ends on a weight load: the window first). The same
// operand first in both walks, either one, is slower.
// win0: window tile (the pass's first tile-row, K tile k), in L1 rows one tile wide; w0: the weight tile of the pass's
// first channel tile (the next one's s_wt on).
template <uint32_t rows, uint32_t n_b, bool walk_a>
ALWI void unpack_walk(uint32_t win0, uint32_t w0, uint32_t s_wt) {
    static_assert(rows == 2 || n_b == 2, "the snake alternates along a side of two");
    constexpr uint32_t P = rows * n_b;
    constexpr uint32_t last_win = walk_a ? P - 1 : P - 2;  // the walk's last product with a fresh window
    if constexpr (walk_a) {
        mm_tilize_in0_set_in0_row(dfb::cb_band, win0);
        mm_tilize_in0_unpack_in0_z(dfb::cb_band, false /*rewind*/);
        mm_tilize_in0_unpack_in1(dfb::cb_weight, w0);
    } else {
        mm_tilize_in0_unpack_in1(dfb::cb_weight, w0);
        mm_tilize_in0_set_in0_row(dfb::cb_band, win0);
        mm_tilize_in0_unpack_in0_z(dfb::cb_band, false /*rewind*/);
    }
#pragma GCC unroll 8
    for (uint32_t j = 1; j < P; ++j) {
        const uint32_t i = (walk_a ? (j + 1) >> 1 : j >> 1) % rows;
        const uint32_t d = (walk_a ? j >> 1 : (j + 1) >> 1) % n_b;
        if (((j & 1) == 1) == walk_a) {
            mm_tilize_in0_unpack_in0_z(dfb::cb_band, j == last_win || i + 1 == rows);
        } else {
            mm_tilize_in0_unpack_in1(dfb::cb_weight, w0 + d * s_wt);
        }
    }
}

// One K tile of a pass of `rows` tile-rows (R, or one row-pair: a cluster's last pass) x n_b channel tiles.
// A walk wraps the index along its longer side (B: the channel tile of two rows; A: the tile-row of two channel tiles),
// so it takes every product once only for an even length there: an odd one takes the other walk at every K tile.
// Each thread runs its own half (the other compiles to nothing) and counts the walks itself, in step.
template <uint32_t R, uint32_t n_b>
ALWI void product_k(uint32_t walk, uint32_t rows, uint32_t win0, uint32_t w0, uint32_t s_wt) {
    if (R == 2 || rows == 2) {
        if (n_b % 2 == 1 || walk == 0) {
            unpack_walk<2, n_b, true>(win0, w0, s_wt);
            math_walk<2, n_b, true>();
        } else {
            unpack_walk<2, n_b, false>(win0, w0, s_wt);
            math_walk<2, n_b, false>();
        }
    } else if (R % 2 == 0 && walk == 0) {
        unpack_walk<R, 2, true>(win0, w0, s_wt);
        math_walk<R, 2, true>();
    } else {
        unpack_walk<R, 2, false>(win0, w0, s_wt);
        math_walk<R, 2, false>();
    }
}

void kernel_main() {
    constexpr uint32_t C = get_arg(args::compute_threads);
    constexpr uint32_t M_b = get_arg(args::unit_tile_rows);
    static_assert(M_b == 2, "the cluster's tile-rows are dealt in row-pairs");
    constexpr uint32_t R = get_arg(args::pass_tile_rows);  // a pass's tile-rows
    constexpr uint32_t K_t = get_arg(args::k_tiles);
    constexpr uint32_t C_in_t = get_arg(args::in_c_tiles);
    static_assert(K_t == C_in_t, "a 1x1 window: K tile k is tile column k of the stick");
    static_assert(C_in_t < 512, "a tile-row of the band (32 sticks, two face columns a tile) fits the Z stride");
    constexpr uint32_t N_b = get_arg(args::n_block_tiles);  // the cluster's channel tiles (the whole C_out)
    constexpr uint32_t N_neo = get_arg(args::n_neo_tiles);  // a NEO's channel tiles
    static_assert(N_b == C * N_neo, "the cluster's channel tiles are dealt evenly to its NEOs");
    constexpr uint32_t N_sub = get_arg(args::n_subblock_tiles);
    static_assert(N_neo % N_sub == 0, "a NEO's channel tiles are whole passes");
    static_assert(
        R == M_b || (R == 2 * M_b && N_sub == 2),
        "a pass is one row-pair x N_sub channel tiles, or two row-pairs x two channel tiles");
    constexpr uint32_t num_pass = N_neo / N_sub;
    constexpr uint32_t blk = R * N_sub;  // a pass's accumulators: (i, d) at DEST tile i * N_sub + d
    static_assert(blk <= compute_kernel_lib::DEST_AUTO_LIMIT, "a pass's R x N_sub accumulators must fit DEST");
    constexpr uint32_t G = C * N_sub;  // cb_weight slots of one K tile of a pass group (every NEO's N_sub)
    constexpr uint32_t T = K_t * N_b;  // the slice
    static_assert(T == num_pass * K_t * G, "the slice is its pass groups");
    constexpr uint32_t band_entries = get_arg(args::band_entries);
    // A row-pair's sticks in cb_band entries (32 sticks of C_in channels are C_in_t tiles' bytes): what the band reader
    // hands over at a time, in order.
    constexpr uint32_t unit_entries = M_b * C_in_t;
    static_assert(band_entries % unit_entries == 0, "a band is whole row-pairs");
    constexpr uint32_t activation = get_arg(args::activation);
    static_assert(activation <= ACT_RELU, "unknown activation code");
    constexpr uint32_t tag_threads = get_arg(args::tag_threads);  // a test hook: NEO t adds every product t + 1 times

    const uint32_t num_units = get_arg(args::num_units);  // the cluster's row-pairs (0: a pad of the wave)
    const uint32_t rows_all = num_units * M_b;            // its tile-rows
#ifndef CONV2D_NEO_CHANNELS_ROWWAIT
    const uint32_t S = get_arg(args::wmc_shares);  // the wave's shares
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

#ifdef CONV2D_HAS_BIAS
    bias.wait_front(N_b);
#endif
    if (num_units != 0) {
        // The packer aims at the output for the whole kernel (nothing else is packed here); the NEO's blocks are
        // addressed from its cursor, which moves only when tile-rows are pushed (in the last pass group).
        pack_reconfig_data_format(dfb::cb_out_tiles);
        pack_init(dfb::cb_out_tiles);
        out.reserve_back(N_neo);
    }
#ifdef CONV2D_NEO_CHANNELS_ROWWAIT
    static_assert(T < 1024, "the wait's tile count in the instruction's ten bits");
#else
    uint32_t q = 0, landed = 0;  // the wave's shares waited for
#endif
    for (uint32_t p = 0; p < num_pass; ++p) {
        const uint32_t col0 = neo * N_neo + p * N_sub;  // the pass's first channel tile
        for (uint32_t row = 0; row < rows_all; row += R) {
            // The pass's tile-rows: R, or the cluster's last row-pair alone (never where R is the row-pair).
            const uint32_t rows = (R == M_b || rows_all - row >= R) ? R : M_b;
            tile_regs_acquire();
#ifdef CONV2D_HAS_BIAS
            // The bias row broadcast down the 32 rows of every accumulator: an exact copy, onto which the product adds.
            unary_bcast_init<BroadcastType::ROW>(dfb::cb_bias);
            for (uint32_t i = 0; i < rows; ++i) {
                for (uint32_t d = 0; d < N_sub; ++d) {
                    unary_bcast<BroadcastType::ROW>(dfb::cb_bias, col0 + d, i * N_sub + d);
                }
            }
#endif
            reconfig_data_format<SrcOrder::Reverse>(dfb::cb_band, dfb::cb_weight);
            // The row pitch is one stick of the band; the Z stride one TILE-ROW of it (32 sticks), not one tile of the
            // stick: the walk sets the K tile of the pass's first tile-row once a K tile, and the Z counter steps down
            // the pass's tile-rows (unpack_walk).
            mm_tilize_in0_init(
                dfb::cb_band, dfb::cb_weight, C_in_t * FACE_ROWS_A_TILE_ROW, 32 * C_in_t * FACE_ROWS_A_TILE_ROW);
            // Where the pass's operands lie, taken once a pass: its first tile-row of the band in L1 rows one tile wide
            // (C_in_t a stick, 32 sticks a tile-row), and the pass group's slots of this NEO in cb_weight.
            const uint32_t win0 = mm_tilize_in0_front_row(dfb::cb_band) + row * 32 * C_in_t;
            const uint32_t w0 = mm_tilize_in0_in1_front(dfb::cb_weight) + (p * K_t * G + neo * N_sub) * s_wt;
            // The band comes row-pair by row-pair, in order (conv2d_neo_channels_band_reader.cpp): the first pass group
            // waits for the sticks of the tile-rows it is about to start, under its bias preload and inits; the ring is
            // ALL and nothing is popped before the end, so the count is the ring's row-pairs through the pass's last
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
            for (uint32_t i = 0; i < rows; ++i) {
                const uint32_t at = (done ? 0 : row + i) * N_b + p * N_sub;
                for (uint32_t d = 0; d < N_sub; ++d) {
                    pack_tile<true>(i * N_sub + d, dfb::cb_out_tiles, at + d);
                }
                if (done) {
                    out.push_back(N_neo);
                }
            }
            tile_regs_release();
        }
    }
    if (num_units == 0) {  // a pad of the wave (no row-pairs) holds the same rings: it frees them below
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
    // The rest of the ring: a pad's, and the row-pairs a last cluster does not have (pushed unread behind its own).
    if (num_units * unit_entries != band_entries) {
        band.wait_front(band_entries);
        dummy_unpack(dfb::cb_band);  // nothing unpacks the rest of the ring: order its pop after the wait
    }
    band.pop_front(band_entries);
}

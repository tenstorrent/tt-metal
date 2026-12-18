// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d, regime PLANES (split PLANES+WMC+FUSED2): every window tile unpacked in place from tap planes the host laid
// out in this cluster's L1.
//
// The input came from the host, and the op uploaded it as TAP PLANES (planes_upload): for row class r = a mod s_h
// of the window's rows (r < min(kH, s_h)) and window column b, plane (r, b) holds
//     X[i', j] = in[i' s_h - pt + r, j s_w - pl + b d_w]     (zero outside the image), i' < H_out + Q_r, j < W_out,
// Q_r = (kH - 1 - r) / s_h. Tap (a, b) of output position p = i W_out + j reads in[i s_h - pt + a, j s_w - pl + b d_w]
// = X_(a mod s_h, b)[i + a / s_h, j]: stick p + (a / s_h) W_out of its plane. So the 32 positions of an output tile-row
// (row-major over H_out x W_out, crossing image-row ends freely) are 32 CONSECUTIVE sticks of the plane: window tile
// (tile-row, a, b, c) is UNPACR_TILIZE straight from the plane at that stick, tile column c, row pitch one stick. No
// gather, no band staged, no padded output grid, no zero written, no mask.
//
// The cluster (M group m, N group n) holds, in ONE L1 shard of the uploaded tensor (cb_band borrowed from it: an ALL
// ring the writer hart pushes once; the shard may be longer than the ring, whose base alone is used: the unpacker's
// source offset spans 2^20 face rows), for every plane the sticks from its own first output position on: G = 32
// cluster_tile_rows of them (the most output positions a cluster of the plan takes) and the Q_r plane rows its taps
// reach past them: plane (r, b) is L_r = G + Q_r W_out sticks, the planes back to back in (r, b) order. The weight
// slice W[all K, N group n's N_b channel tiles] is cb_weight (ALL, K-major: entry k N_b + j), filled by the op's wave
// (conv2d_weight_reader.cpp).
//
// The cluster's `pl_rows` output tile-rows (a run-time argument: the host deals the call's tile-rows to the clusters of
// an N group as evenly as whole rows allow) are dealt to its NEOs and cut into passes by conv2d_planes_rows.hpp, the
// one definition the host and the writer share: NEO t takes a run of consecutive tile-rows, the runs differing by at
// most one row and the longer ones last, and every NEO of the cluster cuts its run into the same number of passes:
// passes of pass_tile_rows tile-rows (the plan's: two, or one) for the cluster's longest run, whose odd row joins its
// last pass where a block of the output ring holds three tile-rows (block_tile_rows) and is a pass of its own
// otherwise. A NEO's full passes come first. A NEO without rows computes nothing.
//
// A pass is its tile-rows x N_sub channel tiles x the whole K, the accumulators in DEST (tile-row i, channel tile d at
// DEST tile i N_sub + d), the bias row broadcast into DEST first, the ReLU by the packer. A NEO runs its passes
// tile-rows first, and for each run of tile-rows the N_b / N_sub runs of channel tiles. The products of a K tile are a
// walk over the pass's accumulators in which consecutive products share one operand, so that each product loads one
// tile, and only a K tile's first product two (the walks below; the op's one-entry fused two-tile-row unit,
// conv2d_compute.cpp, CONV2D_MB2_ONE, is the walk of two tile-rows). The NEO's first pass runs k-outer as the wave's
// shares land. A pass's tiles are one block of cb_out_tiles (BLOCKED: every NEO pushes `neo_passes` x N_b / N_sub
// blocks of block_tile_rows x N_sub tiles, block (p N_b / N_sub + s) C + t from NEO t; a pass of fewer tile-rows
// leaves the block's last tiles unwritten, and a pass without rows the whole block), which the writer stores to DRAM
// (conv2d_planes_writer.cpp).
//
// The product runs on the experimental compute API matmul_tilize_in0.h, as the op's fused unit: its unpacker tilizes
// the matmul's in0 straight from the plane shard at any row (mm_tilize_in0_unpack_in0), and each product releases only
// the source register the next one reloads (mm_tilize_in0_math). compute_kernel_lib::tilize + matmul_tiles would
// stage every window tile through DEST and a tiled ring, and fetch both operands for every product.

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
#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_planes_rows.hpp"

constexpr uint32_t ACT_NONE = 0, ACT_RELU = 1;

// One row of 32 datums in L1 is two face rows: the unit of the tilize row pitch (32x32 tiles).
constexpr uint32_t FACE_ROWS_A_TILE_ROW = 2;

// A tile-row of the plane shard in L1 rows one tile wide: 32 sticks of C_in_t tiles' width each.
constexpr uint32_t TILE_ROW = 32 * get_arg(args::in_c_tiles);

// --- The walks of a K tile over a pass's accumulators, (tile-row i, channel tile d) at DEST tile i * n_b + d. Each is
// a math half and an unpack half issuing the same products in the same order: each thread runs its own half (the other
// compiles to nothing). A product releases the source register(s) the next product reloads: the window's (SrcB:
// MatmulRelease::In0) where the next product is on another tile-row, the weight's (SrcA: In1) where it is on another
// channel tile, both after the walk's last. win0: the window tile of the pass's first tile-row at this K tile (the
// next tile-row's is TILE_ROW further on); w0: the weight tile of the pass's first channel tile (the next one's s_wt
// on). ---

// Two tile-rows x n_b channel tiles, the op's one-entry fused unit's snake (conv2d_compute.cpp, CONV2D_MB2_ONE): walk
// A takes the window fresh after an even product and the weight after an odd one, walk B the other way round.
template <uint32_t n_b, bool walk_a>
ALWI void math_walk() {
    constexpr uint32_t P = 2 * n_b;
#pragma GCC unroll 8
    for (uint32_t j = 0; j < P; ++j) {
        const uint32_t i = walk_a ? ((j + 1) >> 1) & 1 : (j >> 1) & 1;
        const uint32_t d = walk_a ? j >> 1 : ((j + 1) >> 1) % n_b;
        const MatmulRelease release = j + 1 == P                   ? MatmulRelease::Both
                                      : (((j & 1) == 0) == walk_a) ? MatmulRelease::In0
                                                                   : MatmulRelease::In1;
        mm_tilize_in0_math(i * n_b + d, release);
    }
}

// The unpacks of math_walk in its order: product 0 takes both operands, every later one the operand the one before
// released.
// Of product 0's two loads the first goes to the unpacker that did not load the last tile of the K tile before, which
// is free while the other still works: walk A ends on a window load and walk B on a weight load, so where the walks
// take turns (an even n_b) walk A starts with the window and walk B with the weight; where every K tile takes walk A
// (an odd n_b) it starts with the weight.
template <uint32_t n_b, bool walk_a>
ALWI void unpack_walk(uint32_t win0, uint32_t w0, uint32_t s_wt) {
    constexpr uint32_t P = 2 * n_b;
    if constexpr (walk_a && n_b % 2 == 0) {
        mm_tilize_in0_unpack_in0(dfb::cb_band, win0);
        mm_tilize_in0_unpack_in1(dfb::cb_weight, w0);
    } else {
        mm_tilize_in0_unpack_in1(dfb::cb_weight, w0);
        mm_tilize_in0_unpack_in0(dfb::cb_band, win0);
    }
#pragma GCC unroll 8
    for (uint32_t j = 1; j < P; ++j) {
        const uint32_t i = walk_a ? ((j + 1) >> 1) & 1 : (j >> 1) & 1;
        const uint32_t d = walk_a ? j >> 1 : ((j + 1) >> 1) % n_b;
        if (((j & 1) == 1) == walk_a) {
            mm_tilize_in0_unpack_in0(dfb::cb_band, win0 + i * TILE_ROW);
        } else {
            mm_tilize_in0_unpack_in1(dfb::cb_weight, w0 + d * s_wt);
        }
    }
}

// Three tile-rows x two channel tiles: six products, seven loads. No walk loads each operand three and a half times,
// so two walks take turns and the unpackers share the loads over two K tiles: the weight-heavy one starts with the
// weight and ends on a weight load, the window-heavy one starts with the window and ends on a window load, so each
// starts on the unpacker the other left free.
constexpr uint32_t THREE_ROWS = 3, THREE_ROWS_CHANNEL_TILES = 2;
constexpr uint32_t THREE_ROWS_PRODUCTS = THREE_ROWS * THREE_ROWS_CHANNEL_TILES;
struct WalkStep {
    uint32_t row, col;
};
// weight-heavy: the channel tile changes after every even product, the tile-row after every odd one
constexpr WalkStep THREE_ROWS_WEIGHT_WALK[THREE_ROWS_PRODUCTS] = {{0, 0}, {0, 1}, {1, 1}, {1, 0}, {2, 0}, {2, 1}};
// window-heavy: the channel tile changes after products 0 and 3, the tile-row after the others
constexpr WalkStep THREE_ROWS_WINDOW_WALK[THREE_ROWS_PRODUCTS] = {{0, 0}, {0, 1}, {1, 1}, {2, 1}, {2, 0}, {1, 0}};

template <bool window_heavy>
ALWI void math_walk_three_rows() {
    constexpr const WalkStep* walk = window_heavy ? THREE_ROWS_WINDOW_WALK : THREE_ROWS_WEIGHT_WALK;
#pragma GCC unroll 8
    for (uint32_t j = 0; j < THREE_ROWS_PRODUCTS; ++j) {
        const MatmulRelease release = j + 1 == THREE_ROWS_PRODUCTS     ? MatmulRelease::Both
                                      : walk[j + 1].row != walk[j].row ? MatmulRelease::In0
                                                                       : MatmulRelease::In1;
        mm_tilize_in0_math(walk[j].row * THREE_ROWS_CHANNEL_TILES + walk[j].col, release);
    }
}

template <bool window_heavy>
ALWI void unpack_walk_three_rows(uint32_t win0, uint32_t w0, uint32_t s_wt) {
    constexpr const WalkStep* walk = window_heavy ? THREE_ROWS_WINDOW_WALK : THREE_ROWS_WEIGHT_WALK;
    if constexpr (window_heavy) {
        mm_tilize_in0_unpack_in0(dfb::cb_band, win0);
        mm_tilize_in0_unpack_in1(dfb::cb_weight, w0);
    } else {
        mm_tilize_in0_unpack_in1(dfb::cb_weight, w0);
        mm_tilize_in0_unpack_in0(dfb::cb_band, win0);
    }
#pragma GCC unroll 8
    for (uint32_t j = 1; j < THREE_ROWS_PRODUCTS; ++j) {
        if (walk[j].row != walk[j - 1].row) {
            mm_tilize_in0_unpack_in0(dfb::cb_band, win0 + walk[j].row * TILE_ROW);
        } else {
            mm_tilize_in0_unpack_in1(dfb::cb_weight, w0 + walk[j].col * s_wt);
        }
    }
}

// One line of accumulators: `rows` tile-rows of one channel tile (every product takes a new window tile and keeps the
// weight) or one tile-row of n_b channel tiles (a new weight tile, the window kept). One of the two is 1.
template <uint32_t rows, uint32_t n_b>
ALWI void math_walk_line() {
    static_assert(rows == 1 || n_b == 1, "a line of accumulators is one tile-row or one channel tile");
    constexpr uint32_t P = rows * n_b;
#pragma GCC unroll 8
    for (uint32_t j = 0; j < P; ++j) {
        mm_tilize_in0_math(j, j + 1 == P ? MatmulRelease::Both : n_b == 1 ? MatmulRelease::In0 : MatmulRelease::In1);
    }
}

template <uint32_t rows, uint32_t n_b>
ALWI void unpack_walk_line(uint32_t win0, uint32_t w0, uint32_t s_wt) {
    static_assert(rows == 1 || n_b == 1, "a line of accumulators is one tile-row or one channel tile");
    constexpr uint32_t P = rows * n_b;
    mm_tilize_in0_unpack_in1(dfb::cb_weight, w0);
    mm_tilize_in0_unpack_in0(dfb::cb_band, win0);
#pragma GCC unroll 8
    for (uint32_t j = 1; j < P; ++j) {
        if constexpr (n_b == 1) {
            mm_tilize_in0_unpack_in0(dfb::cb_band, win0 + j * TILE_ROW);
        } else {
            mm_tilize_in0_unpack_in1(dfb::cb_weight, w0 + j * s_wt);
        }
    }
}

// One K tile of a pass of `rows` tile-rows (1 to 3) x n_b channel tiles. `walk` counts the K tiles: the snake and the
// three-row walks come in two forms that take turns (the snake's walk B wraps its channel index, so an odd n_b takes
// walk A at every K tile). Each thread counts the walks itself, in step.
template <uint32_t rows, uint32_t n_b>
ALWI void product_k(uint32_t walk, uint32_t win0, uint32_t w0, uint32_t s_wt) {
    if constexpr (rows == 1 || n_b == 1) {
        unpack_walk_line<rows, n_b>(win0, w0, s_wt);
        math_walk_line<rows, n_b>();
    } else if constexpr (rows == 2) {
        if (n_b % 2 == 1 || walk == 0) {
            unpack_walk<n_b, true>(win0, w0, s_wt);
            math_walk<n_b, true>();
        } else {
            unpack_walk<n_b, false>(win0, w0, s_wt);
            math_walk<n_b, false>();
        }
    } else {
        static_assert(
            rows == THREE_ROWS && n_b == THREE_ROWS_CHANNEL_TILES,
            "a pass of three tile-rows walks two channel tiles (or one, as a line)");
        if (walk == 0) {
            unpack_walk_three_rows<true>(win0, w0, s_wt);
            math_walk_three_rows<true>();
        } else {
            unpack_walk_three_rows<false>(win0, w0, s_wt);
            math_walk_three_rows<false>();
        }
    }
}

// The pass's first and last steps over its accumulators, for a pass of `rows` tile-rows x n_b channel tiles.
#ifdef CONV2D_HAS_BIAS
// The bias row broadcast down the 32 rows of every accumulator: an exact copy, onto which the products add. A channel
// tile's bias is loaded once for the accumulators of all the pass's tile-rows, and the product's set-up stays as it
// is: the window's unpacker reads the bias in between. col0: the pass's first channel tile.
template <uint32_t rows, uint32_t n_b>
ALWI void bias_rows(uint32_t col0) {
    mm_tilize_in0_bcast_row_begin(dfb::cb_bias);
    for (uint32_t d = 0; d < n_b; ++d) {
        mm_tilize_in0_bcast_row(dfb::cb_bias, col0 + d, d, n_b, rows);
    }
    mm_tilize_in0_bcast_row_end(dfb::cb_band);
}
#endif

// The accumulators packed into the pass's block of cb_out_tiles, tile-row by tile-row.
template <uint32_t rows, uint32_t n_b>
ALWI void pack_rows() {
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t d = 0; d < n_b; ++d) {
            pack_tile<true>(i * n_b + d, dfb::cb_out_tiles, i * n_b + d);
        }
    }
}

// A pass's tile-rows as a type: kernel_main's pass is compiled once for each row count a pass can have, so that its
// walks, its bias broadcast and its packs have constant indices and its K loop chooses nothing.
template <uint32_t rows>
struct PassRows {
    static constexpr uint32_t value = rows;
};

// Runs kernel_main's pass for a pass of `rows` tile-rows from the cluster's tile-row first_row, over the channel tiles
// from col0: the instance of its row count, among those a block of most_rows tile-rows can hold (no other is
// compiled).
template <uint32_t most_rows, typename Pass>
ALWI void run_pass(const Pass& pass, uint32_t rows, uint32_t first_row, uint32_t col0) {
    if (rows == 1) {
        pass(PassRows<1>{}, first_row, col0);
    } else if (rows == 2) {
        if constexpr (most_rows >= 2) {
            pass(PassRows<2>{}, first_row, col0);
        }
    } else if (rows == THREE_ROWS) {
        if constexpr (most_rows >= THREE_ROWS) {
            pass(PassRows<THREE_ROWS>{}, first_row, col0);
        }
    }
}

// The stick of tap (a, b)'s first row in the cluster's plane shard, for the shard's first output position: the planes
// before plane (a mod s_h, b), then the tap's a / s_h plane rows (see the head comment and the host's plane_classes).
constexpr uint32_t tap_stick(
    uint32_t a,
    uint32_t b,
    uint32_t kernel_h,
    uint32_t kernel_w,
    uint32_t stride_h,
    uint32_t w_out,
    uint32_t group_sticks) {
    const uint32_t r = a % stride_h;
    uint32_t base = 0;
    for (uint32_t rr = 0; rr < r; ++rr) {
        base += kernel_w * (group_sticks + ((kernel_h - 1 - rr) / stride_h) * w_out);
    }
    return base + b * (group_sticks + ((kernel_h - 1 - r) / stride_h) * w_out) + (a / stride_h) * w_out;
}

void kernel_main() {
    constexpr uint32_t C = get_arg(args::compute_threads);
    constexpr uint32_t K_t = get_arg(args::k_tiles);
    constexpr uint32_t C_in_t = get_arg(args::in_c_tiles);
    constexpr uint32_t kernel_w = get_arg(args::kernel_w);
    constexpr uint32_t taps = get_arg(args::taps);
    constexpr uint32_t kernel_h = taps / kernel_w;
    static_assert(K_t == taps * C_in_t, "K tile k = tap (a * kW + b), tile column c: the prepared weight's rows");
    constexpr uint32_t stride_h = get_arg(args::stride_h);
    constexpr uint32_t w_out = get_arg(args::out_w);
    constexpr uint32_t group_sticks = get_arg(args::cluster_tile_rows) * 32;  // G: a cluster's most output positions
    constexpr uint32_t band_entries = get_arg(args::band_entries);            // cb_band: the ring over the shard's head
    constexpr uint32_t N_b = get_arg(args::n_block_tiles);
    constexpr uint32_t N_sub = get_arg(args::n_subblock_tiles);
    static_assert(N_b % N_sub == 0, "a cluster's channel tiles are whole runs of N_sub");
    constexpr uint32_t num_sub = N_b / N_sub;
    // The dealing's parameters (conv2d_planes_rows.hpp): the tile-rows of a pass, the most a pass takes (a block of
    // cb_out_tiles) and the blocks a NEO pushes for each run of channel tiles (the passes of the plan's busiest NEO).
    constexpr uint32_t pass_rows = get_arg(args::pass_tile_rows);
    constexpr uint32_t block_rows = get_arg(args::block_tile_rows);
    constexpr uint32_t neo_passes = get_arg(args::neo_passes);
    static_assert(pass_rows >= 1, "a pass takes at least one tile-row");
    static_assert(block_rows >= 1 && block_rows <= THREE_ROWS, "the walks take passes of one to three tile-rows");
    static_assert(
        block_rows < THREE_ROWS || N_sub == 1 || N_sub == THREE_ROWS_CHANNEL_TILES,
        "a pass of three tile-rows walks one or two channel tiles");
    constexpr uint32_t blk = block_rows * N_sub;
    static_assert(blk <= compute_kernel_lib::DEST_AUTO_LIMIT, "a pass's accumulators must fit DEST");
    constexpr uint32_t activation = get_arg(args::activation);
    static_assert(activation <= ACT_RELU, "unknown activation code");
    constexpr uint32_t T = K_t * N_b;

    const uint32_t rows = get_arg(args::pl_rows);  // the cluster's output tile-rows (0: a cluster without rows)
#ifndef CONV2D_PLANES_ROWWAIT
    const uint32_t S = get_arg(args::wmc_shares);  // the wave's shares
#endif
    const uint32_t neo = get_my_thread_id();
    // This NEO's tile-rows of the cluster's, and their cut into the cluster's passes.
    const conv2d_planes::RowRun mine = conv2d_planes::neo_cut(rows, C).part(neo);
    const uint32_t passes = conv2d_planes::cluster_passes(rows, C, pass_rows, block_rows);
    const conv2d_planes::PassCut cut(mine.count, passes, pass_rows, block_rows);
    uint32_t walk = 0;  // the next K tile's walk: the two forms in turn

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
    // passes changes it (the bias broadcast runs under it). The row pitch is one stick of a plane (C_in_t tiles wide).
    mm_tilize_in0_init(dfb::cb_band, dfb::cb_weight, C_in_t * FACE_ROWS_A_TILE_ROW);
#ifdef CONV2D_HAS_BIAS
    mm_tilize_in0_bcast_row_init(dfb::cb_band, dfb::cb_weight, dfb::cb_bias);
#endif
    if (mine.count != 0) {
        // The packer aims at the output for the whole kernel: nothing else is packed here.
        pack_reconfig_data_format(dfb::cb_out_tiles);
        pack_init(dfb::cb_out_tiles);
    }

    band.wait_front(band_entries);  // the plane shard, once (every NEO: ALL)
#ifndef CONV2D_PLANES_ROWWAIT
    uint32_t q_sh = 0, landed = 0;  // the wave's shares waited for
#endif
    bool bias_seen = false, slice_seen = false;
    // One pass: PassRows<rows> tile-rows from the cluster's tile-row `first_row`, x the N_sub channel tiles from col0.
    const auto pass = [&](auto pass_rows_type, uint32_t first_row, uint32_t col0) {
        constexpr uint32_t pass_tile_rows = decltype(pass_rows_type)::value;
        out.reserve_back(blk);  // the pass's block of cb_out_tiles
        tile_regs_acquire();
#ifdef CONV2D_HAS_BIAS
        bias_rows<pass_tile_rows, N_sub>(col0);
#endif
        // Where the pass's operands lie, taken once a pass: its first tile-row, 32 sticks a tile-row from the
        // cluster's first position (in L1 rows one tile wide: C_in_t a stick), and the weight at the pass's first
        // channel tile.
        const uint32_t win0 = mm_tilize_in0_front_row(dfb::cb_band) + first_row * TILE_ROW;
        const uint32_t w0 = mm_tilize_in0_in1_front(dfb::cb_weight) + col0 * s_wt;
        uint32_t k = 0;
        for (uint32_t a = 0; a < kernel_h; ++a) {
            for (uint32_t b = 0; b < kernel_w; ++b) {
                // tap (a, b): its 32 rows start tap_stick sticks after the tile-row's base
                const uint32_t tap_rows = tap_stick(a, b, kernel_h, kernel_w, stride_h, w_out, group_sticks) * C_in_t;
                for (uint32_t c = 0; c < C_in_t; ++c, ++k) {
#ifdef CONV2D_PLANES_ROWWAIT
                    // The head-first wave's plans (the weight reader's CONV2D_WMC_HEAD): the NEO's first pass follows
                    // the wave K tile-row by K tile-row, whatever its shares are: tile-row k's N_b weight tiles are
                    // waited for by the unpacker's instruction stream alone (this thread reads nothing of the ring
                    // itself, so it does not block: PADGRID's wait, conv2d_padgrid_compute.cpp,
                    // CONV2D_PADGRID_ROWWAIT).
                    if (!slice_seen) {
                        unpack_wait_front_stream(dfb::cb_weight, (k + 1) * N_b);
                    }
#else
                    if ((k + 1) * N_b > landed) {  // the NEO's first pass: the share holding weight tile-row k
                        while ((q_sh + 1) * T / S < (k + 1) * N_b) {
                            ++q_sh;
                        }
                        landed = (q_sh + 1) * T / S;
                        weight.wait_front(landed);
                    }
#endif
                    product_k<pass_tile_rows, N_sub>(walk, win0 + tap_rows + c, w0 + k * N_b * s_wt, s_wt);
                    walk ^= 1;
                }
            }
        }
        slice_seen = true;  // the whole slice has landed: every later pass runs on it
        tile_regs_commit();
        tile_regs_wait();
        pack_rows<pass_tile_rows, N_sub>();
        tile_regs_release();
    };
    uint32_t next_row = mine.first;  // the first tile-row of this NEO's next pass, of the cluster's
    for (uint32_t p = 0; p < neo_passes; ++p) {
        // The pass's tile-rows. None: a pass of a NEO with fewer tile-rows than the cluster has passes, or a block
        // past the cluster's last pass (the ring's blocks are those of the plan's busiest cluster).
        const uint32_t pass_tile_rows = p < passes ? cut.count(p) : 0;
#ifdef CONV2D_HAS_BIAS
        if (pass_tile_rows != 0 && !bias_seen) {
            bias.wait_front(N_b);
            bias_seen = true;
        }
#endif
        for (uint32_t s = 0; s < num_sub; ++s) {
            const uint32_t col0 = s * N_sub;
            run_pass<block_rows>(pass, pass_tile_rows, next_row, col0);
            // (after a pass without rows too: its block is pushed unwritten, without the packer's wait for free
            // space: the ring holds every block of the cluster, and a wait with no pack behind it is one the push
            // could pass)
            out.push_back(blk);
        }
        next_row += pass_tile_rows;
    }
    // A NEO without rows (a cluster of fewer tile-rows than NEOs, a cluster without rows) still frees what it holds.
    if (!slice_seen) {
        weight.wait_front(T);
        // Nothing unpacks these entries here: dummy_unpack orders each pop after its wait (TEN-4746: a pop that
        // follows its wait with no unpack of the buffer in between may retire tiles the wait has not seen land).
        dummy_unpack(dfb::cb_weight);
        dummy_unpack(dfb::cb_band);  // waited for at the top like on every NEO
    }
    weight.pop_front(T);
#ifdef CONV2D_HAS_BIAS
    if (!bias_seen) {
        bias.wait_front(N_b);
        dummy_unpack(dfb::cb_bias);
    }
    bias.pop_front(N_b);
#endif
    band.pop_front(band_entries);
}

// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d compute: block operations `tilize_window_block`, `wait_weight_slice` and `product_block`. One NEO of C: it
// sees its own slice of the STRIDED rings (cb_window_rows, cb_window_tiles, cb_out_tiles) and every tile of the ALL
// rings (cb_weight, cb_bias), so this is the single-threaded kernel over this NEO's units: one unit per round of the
// cluster. (With the window in place, CONV2D_WINDOW_IN_PLACE below, cb_window_rows is an ALL ring too: the cluster's
// shard of the input, of which every NEO unpacks its own units' tile-rows.)
//
// Per unit (M_b output tile-rows x the cluster's N_b channel tiles x the whole window K_t):
//   tilize_window_block  row_entries x M_b entries of cb_window_rows (row-major, entry_tiles tiles' bytes each) ->
//                        M_b x K_t tiles of cb_window_tiles, one tilize init and one uninit per unit (kernel library
//                        `tilize`, InitOnly / Neither / UninitOnly). An entry is one tap of a tile-row (32 sticks x
//                        C_in, entry_tiles = C_in_t, tile k = tap * C_in_t + c), or with DENSE (C_in not a multiple
//                        of 32) the tile-row's whole window (32 dense rows of K_t*32 values, entry_tiles = K_t).
//   wait_weight_slice    the first unit only: the resident K_t x N_b weight slice and N_b bias tiles. With WMC's wave
//                        (CONV2D_WMC_PROGRESSIVE: one tile-row a unit, one subblock, one weight ring) unit 0's
//                        product runs k-outer instead and waits for the slice share by share as the multicast lands,
//                        so its products run under the wave instead of behind it.
//                        That unit is not tilized at all (CONV2D_FUSED_TILIZE). Its product unpacks the window
//                        straight from the row-major entries of cb_window_rows (UNPACR_TILIZE into SrcB,
//                        k_tile_block below), entry by entry as the readers push them, so the tilizes, their
//                        init / uninit, the packer's re-aim and the wait for the whole window leave the NEO's chain.
//                        (Not where a tile-row's window is one entry, a 1x1 window or DENSE, which keeps the
//                        tilize: nothing to overlap there; the host's fused_tilize.)
//                        A wave plan whose unit has SEVERAL subblocks (N_b > N_sub; not the fused unit; CONV2D_WMC_SUB,
//                        the host's wmc_sub_major) has no such unit 0, DEST holding one subblock's
//                        accumulators. Its slice lies N-subblock-major in the rings (subblock s's K x N_sub tiles
//                        together, K-major inside it: slot (s * K + k) * N_sub + d of its ring; the weight reader reads
//                        it so and the wave's shares are runs of slots, so it lands subblock by subblock), and every
//                        unit's product_block runs a subblock k-outer, unit 0 waiting share by share for the tiles a K
//                        tile reads (wait_slice below): the subblocks' passes run under the wave, where a wait for
//                        the whole slice before the first product would leave them behind it. The products go into the
//                        same accumulators in the same K order as with a K-major slice: the same result, bit for bit.
//   product_block        per tile-row i and subblock s of N_sub channel tiles, in DEST:
//                          bias row broadcast into DEST (unary_bcast<ROW>), then
//                          DEST[d] += sum_k window(i, k) x weight(k, s*N_sub + d), the whole K in one pass, then
//                          one pack of N_sub tiles, the fused activation (ReLU after the bias) applied
//                          by the packer on the way out of DEST (see out_relu below).
//
// The compute API's matmul (matmul_tiles) for the product, NOT the kernel library's helper:
//   * compute_kernel_lib::matmul_block (matmul_block_helpers.hpp) does not compile for Quasar: buffer_compat.hpp:20
//     and sfpu_activation_helpers.hpp:86-180; an op must not edit them.
//   * compute_kernel_lib::add_bias_bcast_rows (bias_add_helpers.hpp) includes those two headers.
//   * the eltwise chain opens its own DEST window, so it cannot add a broadcast bias to, apply an activation to, or
//     pack a DEST the matmul filled; using it would spill each sum to L1 and read it back.
//   What would close the gap: a Quasar-compiling matmul helper with a stride-aware unpack and a bias preload.
//
// The Quasar matmul unpack adds a tile index to the ring cursor WITHOUT the ring's stride (unlike llk_unpack_A,
// which the bias broadcast uses, and the packer): every matmul index into a ring is scaled by its
// get_consumer_stride_tiles() (cb_window_tiles is STRIDED over the C NEOs; the ALL weight ring's stride is 1).
//
// The fused units (the progressive unit 0, CONV2D_FUSED_TILIZE; the two-tile-row units, CONV2D_MB2 and
// CONV2D_MB2_ONE) run their product on the experimental compute API matmul_tilize_in0.h: the matmul's in0 unpacker
// tilizes the window from the row-major entries of cb_window_rows itself (UNPACR_TILIZE into SrcB, the instruction
// compute_kernel_lib::tilize's unpack issues into SrcA), at the entry's row pitch or, with TAPS, a stick's. They load
// one operand a product and release only the source register the next product reloads (mm_tilize_in0_unpack_in0 /
// _in1, mm_tilize_in0_math): the progressive unit keeps a K tile's window tile in SrcB against its N_b weight tiles
// (k_tile_block: the order of matmul_block with ct_dim = N_b), the two-tile-row units walk a snake over their 2 x N_b
// accumulators. compute_kernel_lib::tilize can only tilize into a ring (through DEST and the packer), and both
// matmul_tiles and matmul_block unpack in0 only from a tiled ring.
// The two-tile-row units take their bias through the same API (mm_tilize_in0_bcast_row: a channel tile's bias loaded
// once for the accumulators of both tile-rows, under the product's set-up), so they set the product up once a kernel
// and a pass begins with its bias and goes straight on to its products. unary_bcast<ROW> loads the bias once an
// accumulator and needs an init of its own and the product's again after it, every pass.
//
// The output ring (Conv2dCodegenProgramFactory): with the output in L1, cb_out_tiles is BLOCKED; with g_n = 1 it is the
// output's own shard (borrowed), a block = one unit, and the NEOs pack the output in place: with several subblocks or
// tile-rows a unit (CONV2D_OUT_UNIT) the unit is reserved once, each subblock packed at its place in it (pack_tile with
// an output index), and the unit pushed once. With g_n > 1 (CONV2D_OUT_SHADOW) cb_out_tiles is borrowed from the output
// on every cluster, laid out as M group m's shard: a block = one unit's M_b tile-rows across the whole C_out (N_t tiles
// each), and each NEO packs its N_b columns at col_start in it, in place on N group 0's cluster (which holds the
// shard), at the same offsets of the output's (lockstep, unused) L1 elsewhere, from where the writer stores them into
// the shard.
//
// Pack target: the tilize aims the packer at cb_window_tiles, so each unit re-aims it at cb_out_tiles with pack_init
// before its first pack (pack_reconfig_data_format alone keeps the old target). The fused two-tile-row units pack
// nothing but output tiles: they aim it, and turn the ReLU on, once before the first unit.
//
// tag_threads (a test hook, compile-time): NEO t accumulates every product t + 1 times, so a test reads from the
// output which NEO computed which tile-row (a correct result alone does not show that the threads ran).

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/experimental/matmul_tilize_in0.h"
#include "api/compute/experimental/pack_relu_drained.h"
#include "api/compute/experimental/unpack_wait_stream.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/kernel_thread_globals.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/dest_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#ifdef CONV2D_CELL_RUNS
#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_cell_runs.hpp"
#endif
#ifdef CONV2D_UNBAND
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"
#endif
#ifdef CONV2D_SPANS
#include <numeric>

#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_taps_spans.hpp"
#if !defined(CONV2D_TAPS) || !defined(CONV2D_MB2_ONE) || defined(CONV2D_WINDOW_IN_PLACE)
#error "CONV2D_SPANS: the one-entry fused unit of TAPS over a gathered window"
#endif
#endif

constexpr uint32_t ACT_NONE = 0, ACT_RELU = 1;  // Conv2dCodegenActivation

// The ReLU by the packer (its ZERO_RELU mode, pack_relu_config: tt-metal's own Quasar binary ops apply their ReLU the
// same way) on the way out of DEST, instead of relu_tile on the math thread before the commit: the same max(x, 0), bit
// for bit, off the math thread's chain after the last product.
// The mode is a packer config register, so it is switched with the packer drained (pack_relu_config_drained): on
// before a unit's first output pack, off after its last when a tilize (a pack that must not clamp) follows. The next
// program's compute_kernel_hw_startup sets it back to none.
ALWI void out_relu(bool on) { pack_relu_config_drained(on ? ReluConfig::zero() : ReluConfig::none()); }

// The weight's own K split (k_weight_split_tiles): the slice in cb_weight (KW_lo K tiles) and cb_weight_hi (the rest)
// while the window stays in one ring (CONV2D_SPLIT_W without CONV2D_SPLIT_K: a slice larger than a ring, e.g. the
// whole weight resident with g_n = 1). With the window's split the host defines both and the weight splits at the same
// tile (the CONV2D_SPLIT_K paths below). Without CONV2D_SPLIT_W the slice is in cb_weight alone.
#if defined(CONV2D_SPLIT_W) && !defined(CONV2D_SPLIT_K)
#define CONV2D_W_ONLY 1
#endif

// tilize_window_block's runs: `count` entries of cb_window_rows (entry_tiles tiles wide each)
// into the ring out_dfb, with one tilize init and one uninit for the run (the init aims the packer at out_dfb).
template <uint32_t entry_tiles, uint32_t out_dfb, typename In, typename Out>
ALWI void tilize_entries(In& rows, Out& tiles, uint32_t count) {
    using compute_kernel_lib::tilize_config::InitUninitMode;
    if (count == 1) {
        compute_kernel_lib::tilize<entry_tiles, dfb::cb_window_rows, out_dfb>(rows, tiles, 1, 1);
        return;
    }
    compute_kernel_lib::tilize<entry_tiles, dfb::cb_window_rows, out_dfb, InitUninitMode::InitOnly>(rows, tiles, 1, 1);
    for (uint32_t e = 1; e + 1 < count; ++e) {
        compute_kernel_lib::tilize<entry_tiles, dfb::cb_window_rows, out_dfb, InitUninitMode::Neither>(
            rows, tiles, 1, 1);
    }
    compute_kernel_lib::tilize<entry_tiles, dfb::cb_window_rows, out_dfb, InitUninitMode::UninitOnly>(
        rows, tiles, 1, 1);
}

// --- TAPS (CONV2D_TAPS): the one-entry fused unit over a window gathered at the STICK's pitch ---
// For C_in a multiple of 16 that is not a multiple of 32 the reader fills ONE cb_window_rows entry a tile-row,
// tap-major: the taps' blocks back to back, each the tile-row's 32 sticks back to back, C_in values apart (not padded
// to a tile).
// The fused unit's UNPACR_TILIZE reads it with STRIDE_OFFSET_0 = C_in / 16 faces (window_row_faces) in place of the
// entry's width: K tile k = (tap e, tile column c) starts e * C_in + c L1 rows (one tile wide) into the entry, and its
// tile row r is values [r * C_in + 32 c, r * C_in + 32 c + 32) of the tap's block, i.e. stick r's channels 32 c .. and,
// in the tap's last column, the first ceil32(C_in) - C_in values of what follows stick r (stick r + 1; for r = 31 the
// next tap's first stick, or the reader's zeroed slack behind the last tap). The prepared weight has every tap padded
// to whole tiles (rows (a*kW + b) * ceil32(C_in) + c, zero for c >= C_in), so those foreign values are multiplied by
// zero rows. Everything else is the one-entry fused unit as it is below (CONV2D_MB2_ONE).
// compute_kernel_lib::tilize (tilize_window_block) + matmul_tiles, the path of DENSE, this channel count's other
// regime, cannot read it: compute_kernel_lib::tilize takes its row pitch from the ring's entry (full_ct_dim tiles), so
// with it the window must be gathered as dense im2col rows, one NoC read per (position, window row). The fused unit's
// mm_tilize_in0_init takes the row pitch of its row-major source.
//
// TAPS with spans (CONV2D_SPANS; conv2d_taps_spans.hpp): a unit whose tile-rows each lie in one output row reads its
// window rows as spans, where they lie in the cluster's band: the 32 + kW - 1 consecutive sticks of an input row that
// the tile-row's 32 positions' window row reads. The band is the ring cb_band (an ALL ring that the gather reader's
// threads stage and the writer hart pushes round by round: a round is one row of each NEO's input rows, the rows a
// whole number of L1 rows apart), of which a NEO waits, before a unit as spans, for the rounds that hold the unit's
// rows, and which every NEO waits for whole and pops at the end. At the stick's pitch, tile row r of the tile that
// starts j L1 rows into a span is values [32 j, 32 j + 32) of position r's window row: K tile j of the window row,
// every value of it a value of the window (a window row is whole K tiles). The prepared weight has these dense K tiles
// first (rows (a*kW + b) * C_in + c, unpadded: span_tiles tiles), then the padded taps. A unit as spans runs its
// products over the dense K tiles, half as many where C_in is 16; any other unit over the padded taps, as TAPS does,
// from the entries the reader gathers for it: there the reader gathers a tile-row that lies in one output row as shared
// runs (the taps of a window row with b of one parity in one run of sticks), and such a tile-row's K tiles start at the
// tap's first stick in its run, the other tile-row's at the tap's block. Both sources are read at the stick's pitch,
// and which a unit is follows from its tile-rows alone, by the rule the reader skips or gathers it by.
// A cluster's tile-rows are dealt to its NEOs in runs, and a NEO's units are pairs of its run's tile-rows by kind
// (conv2d_spans::Run). The product has one source of window tiles a set-up, so a NEO runs all its units as spans
// first, then sets the product up again for cb_window_rows and runs the others, each kind in the run's order (its
// reader thread gathers the others in that order meanwhile). cb_out_tiles, the cluster's own shard of the output, is
// BLOCKED by a NEO's run (CONV2D_OUT_RUN), which the NEO reserves before its first unit, packs every unit's tile-rows
// at their places in, and pushes after its last.
#if defined(CONV2D_FUSED_TILIZE) || defined(CONV2D_MB2)
// One row of 32 datums in L1 is two face rows: the unit of the tilize row pitch (32x32 tiles).
constexpr uint32_t FACE_ROWS_A_TILE_ROW = 2;

// The fused units' in0 row pitch, in face rows: one stick of the entry (entry_tiles tiles wide), or with TAPS the
// stick's own C_in values (window_row_faces = C_in / 16: tile row r of a tile column reads 32 values from stick r on,
// see TAPS above).
template <uint32_t entry_tiles>
constexpr uint32_t window_row_pitch() {
#ifdef CONV2D_TAPS
    return get_arg(args::window_row_faces);
#else
    return entry_tiles * FACE_ROWS_A_TILE_ROW;
#endif
}
#endif

#ifdef CONV2D_FUSED_TILIZE
// One K tile of the progressive unit 0: the window tile at in0_row against the N_b weight tiles of in1_cb from in1_tile
// on (s_w: the ring's stride), accumulated into DEST tiles 0 .. N_b - 1. The window tile stays in SrcB across the N_b
// products (each releases SrcA only), the last product releases both.
template <uint32_t N_b>
ALWI void k_tile_block(uint32_t in1_cb, uint32_t in0_row, uint32_t in1_tile, uint32_t s_w) {
    mm_tilize_in0_unpack_in0(dfb::cb_window_rows, in0_row);
    for (uint32_t d = 0; d < N_b; ++d) {
        mm_tilize_in0_unpack_in1(in1_cb, in1_tile + d * s_w);
        mm_tilize_in0_math(d, d + 1 < N_b ? MatmulRelease::In1 : MatmulRelease::Both);
    }
}
#endif

#ifdef CONV2D_MB2
// --- FUSED2 (CONV2D_MB2): the fused two-tile-row unit (see the head comment) ---
// A unit is M_b = 2 output tile-rows x N_b channel tiles x the whole K. Its window is never tilized into a ring: per K
// tile k (tap e, column c of the tap's entries) the in0 unpacker tilizes tile-row i's tile straight from its row-major
// entry of cb_window_rows (UNPACR_TILIZE into SrcB, as the progressive unit 0 does), and the 2 x N_b products of k run
// as a snake over the accumulators, so consecutive products share one operand and the fresh side alternates. The math
// releases one source register a product (SETRWC CLR_B / CLR_A, CLR_AB at the end of k), so each unpacker has two
// products' time for its tile and the math sets the pace; with one side fresh at every product that side's unpacker
// would set it. The reader pushes the unit's entries tap-major, (tap, i) for i < 2 side by side, so the pair of a tap
// is the front two entries of this NEO's slice of the ring.
// The walk. A K tile's 2 x N_b products need 2 N_b + 1 loads: both operands for the first product, one for every other.
// Walk A changes the window side first, (0,0),(1,0),(1,1),(0,1),(0,2),... in (tile-row, channel): N_b + 1 window loads
// and N_b weight loads, the first and the last window tile used by one product each. Walk B changes the weight side
// first, (0,0),(0,1),(1,1),(1,2),(0,2),...,(1,0): N_b + 1 weight loads and N_b window loads. One walk for every K tile
// makes one unpacker stream three tiles in a row around every K boundary (the last tile of k, then the first two of
// k + 1) while the other idles: that unpacker, not the math, sets the pace. With A and B in turn every K boundary has
// one such tile on each side and the two unpackers stream side by side. The accumulators, the products added to each
// and their order in K are the same: the result is bit for bit the one walk's. (N_b = 1 has no walk B: its two
// products a K tile take a fresh window tile each.)
// Both fused units (this several-entry one and the one-entry one, CONV2D_MB2_ONE) run the walks A and B in turn, take
// their operands' addresses once a unit and a tap (the one-entry unit: once a unit) instead of once a K
// tile (the unpack thread issues a K tile's loads back to back: what it computes between them is on the chain), and
// issue the window load without its row-index resets.
//
// The walks run on matmul_tilize_in0.h (see the head comment): mm_tilize_in0_unpack_in0 / _in1 load one operand,
// mm_tilize_in0_math multiplies and releases the source register(s) the next product reloads. matmul_tiles fetches
// both operands for every product and llk_math_matmul_block streams one operand side for the whole block.
// The fused units' ring waits on the unpack thread (unpack_wait_front_stream): DataflowBuffer::wait_front's wait
// without holding the RISC until it resolves. A fused unit reads no entry from the RISC (the unpackers do, behind the
// wait in the same stream, and a load's L1 offset is set in the stream too), so the stream alone is gated and the RISC
// queues the next K tile's loads meanwhile. Used for a tap's entries and a share of the weight (the several-entry
// unit: nine taps and up to g_m shares a unit) and the one-entry unit's pair and shares; not for the bias, whose
// preload is followed by RISC-side configuration writes. On the other threads DataflowBuffer::wait_front of these
// rings is a no-op, so the wait is the unpack thread's alone.
namespace mb2 {
// The 2 x n_b products of one K tile as a snake; accumulator (i, d) at DEST tile i * n_b + d. Product j of walk A
// takes tile-row i = ((j + 1) >> 1) & 1 and channel d = j >> 1: the window (SrcB) is fresh after an even product, the
// weight (SrcA) after an odd one. Product j of walk B takes i = (j >> 1) & 1 and d = ((j + 1) >> 1) % n_b: the other
// way round. Both operands are fresh at the next K tile.
template <uint32_t n_b, bool walk_a>
ALWI void math_walk() {
    constexpr uint32_t P = 2 * n_b;
#pragma GCC unroll 8
    for (uint32_t j = 0; j < P; ++j) {
        const uint32_t i = walk_a ? ((j + 1) >> 1) & 1 : (j >> 1) & 1;
        const uint32_t d = walk_a ? j >> 1 : ((j + 1) >> 1) % n_b;
        const MatmulRelease release = j + 1 == P                   ? MatmulRelease::Both  // the next K tile
                                      : (((j & 1) == 0) == walk_a) ? MatmulRelease::In0   // the other tile-row
                                                                   : MatmulRelease::In1;  // the next channel
        mm_tilize_in0_math(i * n_b + d, release);
    }
}

// The unpacks of math_walk in its order: product 0 takes both operands; after it walk A takes the window (SrcB) at an
// odd product and the weight (SrcA) at an even one, walk B the other way round.
// win0 / win1: tile-row 0's / 1's tile of the K tile in win_cb, the ring the product is set up for (cb_window_rows:
// mm_tilize_in0_front_row plus the column); w_cb, w0: the weight ring and its tile of (k, channel 0); s_wt: the
// ring's stride.
template <uint32_t n_b, bool walk_a, uint32_t win_cb = dfb::cb_window_rows>
ALWI void unpack_walk(uint32_t win0, uint32_t win1, uint32_t w_cb, uint32_t w0, uint32_t s_wt) {
    constexpr uint32_t P = 2 * n_b;
    mm_tilize_in0_unpack_in1(w_cb, w0);
    mm_tilize_in0_unpack_in0(win_cb, win0);
#pragma GCC unroll 8
    for (uint32_t j = 1; j < P; ++j) {
        const uint32_t i = walk_a ? ((j + 1) >> 1) & 1 : (j >> 1) & 1;
        const uint32_t d = walk_a ? j >> 1 : ((j + 1) >> 1) % n_b;
        if (((j & 1) == 1) == walk_a) {
            mm_tilize_in0_unpack_in0(win_cb, i ? win1 : win0);
        } else {
            mm_tilize_in0_unpack_in1(w_cb, w0 + d * s_wt);
        }
    }
}

// One K tile: walk A (walk = 0) or walk B. Walk B's channel index wraps, so it takes every product once only for an
// even n_b: an odd n_b takes walk A at every K tile (walk A's channel index does not wrap). Each thread runs its own
// half (the other compiles to nothing) and counts the walks itself, in step: both make the same calls in the same
// order.
template <uint32_t n_b, uint32_t win_cb = dfb::cb_window_rows>
ALWI void product_k(uint32_t walk, uint32_t win0, uint32_t win1, uint32_t w_cb, uint32_t w0, uint32_t s_wt) {
    if (n_b % 2 == 1 || walk == 0) {
        unpack_walk<n_b, true, win_cb>(win0, win1, w_cb, w0, s_wt);
        math_walk<n_b, true>();
    } else {
        unpack_walk<n_b, false, win_cb>(win0, win1, w_cb, w0, s_wt);
        math_walk<n_b, false>();
    }
}
}  // namespace mb2
#endif  // CONV2D_MB2

#ifdef CONV2D_WINDOW_IN_PLACE
namespace mb2 {
// A wide pass: rows x 2 accumulators, (tile-row i, channel tile d) at DEST tile i * 2 + d. Its walks are the snake
// turned (the channel tile alternates, the tile-row advances), as conv2d_neo_channels_compute.cpp has them for its wide
// pass. Product j of walk A is at i = ((j + 1) / 2) mod rows, d = (j / 2) mod 2; product j of walk B at i = j / 2,
// d = ((j + 1) / 2) mod 2. Consecutive products share one operand: the other one is the product's fresh operand, the
// window (SrcB) where the tile-row changes and the weight (SrcA) where the channel tile does. Walk A's tile-row index
// wraps, so its formula takes every product once only for an even number of tile-rows: three tile-rows have a walk A
// of their own (WIDE_THREE_ROWS_WALK_A).
constexpr uint32_t wide_columns = 2;

// Walk A of three tile-rows, (tile-row, channel tile) of each product: across to the second channel tile, down its
// three tile-rows, across again and back up. It loads the window four times and the weight three times, walk B the
// weight four times and the window three: in turn they keep both unpackers equally busy, as the walks of an even
// number of tile-rows do.
constexpr uint32_t WIDE_THREE_ROWS_WALK_A[6][2] = {{0, 0}, {0, 1}, {1, 1}, {2, 1}, {2, 0}, {1, 0}};

template <uint32_t rows, bool walk_a>
constexpr uint32_t wide_row(uint32_t j) {
    if (rows == 3 && walk_a) {
        return WIDE_THREE_ROWS_WALK_A[j][0];
    }
    return (walk_a ? (j + 1) >> 1 : j >> 1) % rows;
}

template <uint32_t rows, bool walk_a>
constexpr uint32_t wide_col(uint32_t j) {
    if (rows == 3 && walk_a) {
        return WIDE_THREE_ROWS_WALK_A[j][1];
    }
    return (walk_a ? j >> 1 : (j + 1) >> 1) % wide_columns;
}

// Whether the walk takes each of the rows x 2 accumulators once, every product sharing exactly one operand with the
// product before it.
template <uint32_t rows, bool walk_a>
constexpr bool wide_walk_is_snake() {
    uint32_t taken = 0;  // a bit an accumulator
    for (uint32_t j = 0; j < rows * wide_columns; ++j) {
        const uint32_t i = wide_row<rows, walk_a>(j);
        const uint32_t d = wide_col<rows, walk_a>(j);
        const uint32_t bit = 1u << (i * wide_columns + d);
        if (taken & bit) {
            return false;
        }
        taken |= bit;
        if (j != 0 && (wide_row<rows, walk_a>(j - 1) != i) == (wide_col<rows, walk_a>(j - 1) != d)) {
            return false;
        }
    }
    return true;
}

template <uint32_t rows, bool walk_a>
ALWI void wide_math_walk() {
    constexpr uint32_t P = rows * wide_columns;
    static_assert(P <= compute_kernel_lib::DEST_AUTO_LIMIT, "a pass's accumulators must fit DEST");
    static_assert((wide_walk_is_snake<rows, walk_a>()), "the walk does not take every accumulator once as a snake");
#pragma GCC unroll 8
    for (uint32_t j = 0; j < P; ++j) {
        const uint32_t i = wide_row<rows, walk_a>(j);
        const uint32_t d = wide_col<rows, walk_a>(j);
        // The register the next product reloads: the window's where its tile-row is another, else the weight's.
        const MatmulRelease release = j + 1 == P                           ? MatmulRelease::Both  // the next K tile
                                      : wide_row<rows, walk_a>(j + 1) != i ? MatmulRelease::In0
                                                                           : MatmulRelease::In1;
        mm_tilize_in0_math(i * wide_columns + d, release);
    }
}

// The unpacks of wide_math_walk in its order. A K tile's first product takes both operands fresh: walk A the window
// first, walk B the weight first (with the walks in turn, the unpacker that did not load the last tile of the walk
// before goes first).
// win0: the pass's first tile-row's tile of the K tile in cb_window_rows, in L1 rows one tile wide; row_step: from a
// tile-row's tile to the next tile-row's; w_cb, w0: the weight ring and its tile of (k, the pass's first channel);
// s_wt: the ring's stride.
template <uint32_t rows, bool walk_a>
ALWI void wide_unpack_walk(uint32_t win0, uint32_t row_step, uint32_t w_cb, uint32_t w0, uint32_t s_wt) {
    constexpr uint32_t P = rows * wide_columns;
    static_assert((wide_walk_is_snake<rows, walk_a>()), "the walk does not take every accumulator once as a snake");
    if constexpr (walk_a) {
        mm_tilize_in0_unpack_in0(dfb::cb_window_rows, win0);
        mm_tilize_in0_unpack_in1(w_cb, w0);
    } else {
        mm_tilize_in0_unpack_in1(w_cb, w0);
        mm_tilize_in0_unpack_in0(dfb::cb_window_rows, win0);
    }
#pragma GCC unroll 8
    for (uint32_t j = 1; j < P; ++j) {
        const uint32_t i = wide_row<rows, walk_a>(j);
        const uint32_t d = wide_col<rows, walk_a>(j);
        if (wide_row<rows, walk_a>(j - 1) != i) {
            mm_tilize_in0_unpack_in0(dfb::cb_window_rows, win0 + i * row_step);
        } else {
            mm_tilize_in0_unpack_in1(w_cb, w0 + d * s_wt);
        }
    }
}

// One K tile of a wide pass of `rows` tile-rows: walks A and B in turn. `walk` counts the turns.
template <uint32_t rows>
ALWI void wide_k(uint32_t& walk, uint32_t win0, uint32_t row_step, uint32_t w_cb, uint32_t w0, uint32_t s_wt) {
    if (walk == 0) {
        wide_unpack_walk<rows, true>(win0, row_step, w_cb, w0, s_wt);
        wide_math_walk<rows, true>();
    } else {
        wide_unpack_walk<rows, false>(win0, row_step, w_cb, w0, s_wt);
        wide_math_walk<rows, false>();
    }
    walk ^= 1;
}

// One K tile of a pass of one tile-row x n_sub accumulators: its products share the window tile and take a fresh
// weight tile each.
template <uint32_t n_sub>
ALWI void one_row_k(uint32_t win0, uint32_t w_cb, uint32_t w0, uint32_t s_wt) {
    mm_tilize_in0_unpack_in1(w_cb, w0);
    mm_tilize_in0_unpack_in0(dfb::cb_window_rows, win0);
#pragma GCC unroll 8
    for (uint32_t d = 1; d < n_sub; ++d) {
        mm_tilize_in0_unpack_in1(w_cb, w0 + d * s_wt);
    }
#pragma GCC unroll 8
    for (uint32_t d = 0; d < n_sub; ++d) {
        mm_tilize_in0_math(d, d + 1 == n_sub ? MatmulRelease::Both : MatmulRelease::In1);
    }
}

// One K tile of a pass of `rows` tile-rows (at most pass_rows) x n_sub channel tiles; win0 is the tile of the pass's
// first tile-row and row_step leads from a tile-row's tile to the next tile-row's. Two tile-rows run the snake
// (product_k), one tile-row one_row_k, three or four the wide pass's walks, A and B in turn. `walk` counts the K tiles'
// turns; each thread runs its own half and takes the same branch.
template <uint32_t pass_rows, uint32_t n_sub>
ALWI void pass_k(
    uint32_t rows, uint32_t& walk, uint32_t win0, uint32_t row_step, uint32_t w_cb, uint32_t w0, uint32_t s_wt) {
    static_assert(
        pass_rows == 2 || pass_rows == 4, "pass_k has the walks of passes of up to two or up to four tile-rows");
    if (rows == 2) {
        product_k<n_sub>(walk, win0, win0 + row_step, w_cb, w0, s_wt);
        walk ^= 1;
        return;
    }
    if (rows == 1) {
        one_row_k<n_sub>(win0, w_cb, w0, s_wt);
        return;
    }
    if constexpr (pass_rows == 4) {
        static_assert(n_sub == wide_columns, "a pass of more than two tile-rows is a wide pass");
        if (rows == 3) {
            wide_k<3>(walk, win0, row_step, w_cb, w0, s_wt);
        } else {
            wide_k<4>(walk, win0, row_step, w_cb, w0, s_wt);
        }
    }
}
}  // namespace mb2
#endif  // CONV2D_WINDOW_IN_PLACE

#if defined(CONV2D_CELL_RUNS)
// --- The window in place, dealing cells (CONV2D_CELL_RUNS, the host's Plan::cells_dealt; conv2d_cell_runs.hpp) ---
// The cluster's shard of the input and of the output are the rings of the window in place below
// (CONV2D_WINDOW_IN_PLACE): cb_window_rows the input's shard, waited for once and popped at the end, cb_out_tiles the
// output's shard BLOCKED by a NEO's run. (With a gathered window, the host's Plan::window_gathered, cb_window_rows is
// a block of the same form that the gather reader fills: an entry a tile-row of the cluster, in order, and as many
// slots of slack as make it window_ring_rows entries; its cells are dealt by channel tiles, CONV2D_CELL_COLUMNS
// below, and cb_out_tiles is BLOCKED by a NEO's channel tiles of one tile-row.) What differs is what a NEO takes. A
// cell is one output tile, cell e of the cluster = (tile-row e / N_b, channel tile e % N_b), tile e of the output's
// shard. NEO t takes the run of cells [t q, (t + 1) q), q = neo_run_tiles, a quarter of a full cluster's tiles whatever
// its tile-rows, where runs of whole tile-rows give every NEO the tile-rows of the busiest. The call's last cluster
// holds what is left (window_rows tile-rows): its last NEO with work may have fewer cells and the NEOs after it none.
// A run is cut into passes of at most DEST's accumulators (conv2d_cells::run_cut): a pass is a set of the run's cells,
// on two or more tile-rows and any of the channel tiles, which at every K tile it takes in the order of its walk:
// product j into DEST tile j, one source register reloaded a product, the weight's and the window's in turn, as the
// snake of the two-tile-row unit does on its rectangle. A pass is a trail, whose one walk keeps both unpackers in step
// across the K tiles, or a circuit, whose walk is started at its first product and at its second at alternate K tiles
// for the same (conv2d_cell_runs.hpp).
// Every pass's walk is worked out once, into a table (cells::Pass), before the first product: between two passes a
// thread only reads its table. A whole pass runs the compile-time walks (cells::math_alt, cells::unpack_alt); a pass
// of the last cluster that lacks some of its cells runs the table's walk (cells::math_k, cells::unpack_k). The NEO's
// first pass waits for the WMC wave's shares as they land; the bias row is broadcast under the product's set-up; a
// pass's tiles are packed at their places in the NEO's block of the output.
namespace cells {
// The cuts of the cluster's NEOs' runs, worked out at compile time, each on its own.
constexpr uint32_t kNeos = 4;
constexpr uint32_t kColumns = get_arg(args::n_block_tiles);
constexpr uint32_t kRunCells = get_arg(args::neo_run_tiles);
#ifdef CONV2D_CELL_COLUMNS
// The cells dealt by channel tiles (the host's Plan::window_gathered): NEO t takes kNeoStrips strips of channel tiles,
// those from t kNeoStrips on, on all the cluster's tile-rows.
constexpr uint32_t kNeoStrips = kColumns / (kNeos * conv2d_cells::kStripColumns);
static_assert(
    kNeoStrips >= 1 && kNeoStrips * kNeos * conv2d_cells::kStripColumns == kColumns && kRunCells % kNeoStrips == 0,
    "a NEO's channel tiles are whole strips");
// The block's tile-rows lie in groups (conv2d_cells::group_rows); a strip's cells on a group are cut on their own.
constexpr uint32_t kBlockRows = kNeos * kRunCells / kColumns;
constexpr uint32_t kGroups = conv2d_cells::block_groups(kBlockRows);
template <uint32_t group>
constexpr conv2d_cells::RunCut group_cut = conv2d_cells::run_cut(
    0,
    conv2d_cells::group_rows(group, kBlockRows) * conv2d_cells::kStripColumns,
    conv2d_cells::kStripColumns,
    compute_kernel_lib::DEST_AUTO_LIMIT);

ALWI const conv2d_cells::RunCut& cut_of(uint32_t group) {
    return group == 0 ? group_cut<0> : group == 1 ? group_cut<1> : group == 2 ? group_cut<2> : group_cut<3>;
}
#else
constexpr uint32_t kNeoStrips = 1;  // a run's passes are cut once, strips and all
template <uint32_t neo>
constexpr conv2d_cells::RunCut neo_cut = conv2d_cells::run_cut(
    conv2d_cells::run_first_col(neo, kRunCells, kColumns), kRunCells, kColumns, compute_kernel_lib::DEST_AUTO_LIMIT);

ALWI const conv2d_cells::RunCut& cut_of(uint32_t neo) {
    return neo == 0 ? neo_cut<0> : neo == 1 ? neo_cut<1> : neo == 2 ? neo_cut<2> : neo_cut<3>;
}
#endif

// Over the NEOs' cuts: whether each has one, the most passes, the most cells of a pass, and the cells of their
// trails and of their circuits (bit N: some pass of N cells).
struct Cuts {
    bool found = true;
    uint32_t passes = 0;
    uint32_t most = 0;
    uint32_t trails = 0;
    uint32_t circuits = 0;

    constexpr void add(const conv2d_cells::RunCut& cut) {
        found = found && cut.found;
        passes = cut.passes > passes ? cut.passes : passes;
        most = cut.most > most ? cut.most : most;
        for (uint32_t u = 0; u < cut.passes; ++u) {
            (cut.pass[u].kind == conv2d_cells::PieceKind::Circuit ? circuits : trails) |= 1u << cut.pass[u].count;
        }
    }
};

constexpr Cuts all_cuts() {
    Cuts all;
#ifdef CONV2D_CELL_COLUMNS
    uint32_t passes = 0;  // of a strip, over the groups
    if (kGroups > 0) {
        all.add(group_cut<0>);
        passes += group_cut<0>.passes;
    }
    if (kGroups > 1) {
        all.add(group_cut<1>);
        passes += group_cut<1>.passes;
    }
    if (kGroups > 2) {
        all.add(group_cut<2>);
        passes += group_cut<2>.passes;
    }
    if (kGroups > 3) {
        all.add(group_cut<3>);
        passes += group_cut<3>.passes;
    }
    all.passes = passes * kNeoStrips;
#else
    all.add(neo_cut<0>);
    all.add(neo_cut<1>);
    all.add(neo_cut<2>);
    all.add(neo_cut<3>);
#endif
    return all;
}
constexpr Cuts kCuts = all_cuts();

// How a pass walks its cells at every K tile: by its masks, or a compile-time walk of a whole trail or circuit.
enum class WalkKind : uint32_t { Table, Trail, Circuit };

// A pass of at most L cells as its loop reads it, by product j: win[j] its tile-row (the first stick's offset in the
// shard, in L1 rows one tile wide), wt[j] its channel tile scaled by the weight ring's stride, dst[j] its accumulator
// in DEST, out[j] its tile's place in the cluster's shard of the output. The accumulators of a channel tile follow one
// another in DEST: one load of its bias for all of them, bias_col[i] the i-th of the pass's channel tiles,
// bias_dst[i] its first accumulator and bias_cells[i] their count. Bit j of the masks is product j (fresh_*: the
// operand it loads afresh; clr_*: the source registers it releases).
template <uint32_t L>
struct Pass {
    uint32_t win[L];
    uint32_t wt[L];
    uint8_t dst[L];
    uint16_t out[L];
    uint8_t bias_col[conv2d_cells::kStripColumns];
    uint8_t bias_dst[conv2d_cells::kStripColumns];
    uint8_t bias_cells[conv2d_cells::kStripColumns];
    uint8_t bias_loads;
    uint8_t count;
    uint8_t fresh_wt, fresh_win, clr_ab, clr_b;
    WalkKind walk;
};

// A pass after the NEO's first loads the weight tile of its first product ahead of its bias: the weight's unpacker is
// free from the pass before, and the tile is in SrcA when the broadcasts, which take the window's unpacker and SrcB
// only, are done. Not with a 32-bit accumulator, whose broadcast takes SrcA too.
constexpr bool kWeightAhead = !compute_kernel_lib::get_fp32_dest_acc_enabled();

// The bytes the passes' table may take on a thread's stack: a budget of this kernel's. The table cannot be a global,
// which the cluster's NEOs would share.
constexpr uint32_t kPassTableBytes = 1024;

// A whole pass of N cells. Its walk as the table has it takes a fresh weight tile at its second product and the
// two sides in turn from there; `turned` (a circuit's other start) is the walk started one product later, at the
// table's entry 1, which takes a fresh window tile at its second product. The product of the table's entry j goes
// into DEST tile dst[j] either way.
template <uint32_t N, bool turned>
ALWI void math_alt(const uint8_t* dst) {
#pragma GCC unroll 8
    for (uint32_t j = 0; j < N; ++j) {
        const MatmulRelease release = j + 1 == N                         ? MatmulRelease::Both
                                      : ((((j + 1) & 1) == 1) != turned) ? MatmulRelease::In1  // a fresh weight next
                                                                         : MatmulRelease::In0;
        mm_tilize_in0_math(dst[turned ? (j + 1) % N : j], release);
    }
}

// Its loads: both operands for the first product, then the operand of each product's fresh side, no branch on the
// pass's table. Of the first product's two loads the first is the one whose unpacker did not load the last tile of the
// K tile before, the other unpacker being still busy with that tile: a trail and a circuit's walk as the table has it
// follow a walk that ended on a fresh window tile, a circuit's turned walk one that ended on a fresh weight tile.
// wt_k: the weight ring's tile of (k, channel 0); win_k: the K tile's column of the shard's first tile-row;
// wt_loaded: the first product's weight tile is loaded already (the pass's first K tile, see kWeightAhead).
template <uint32_t N, bool turned>
ALWI void unpack_alt(const uint32_t* wt, uint32_t wt_k, const uint32_t* win, uint32_t win_k, bool wt_loaded) {
    constexpr uint32_t first = turned ? 1 % N : 0;
    if constexpr (turned) {
        mm_tilize_in0_unpack_in0(dfb::cb_window_rows, win_k + win[first]);
        mm_tilize_in0_unpack_in1(dfb::cb_weight, wt_k + wt[first]);
    } else {
        if (!wt_loaded) {
            mm_tilize_in0_unpack_in1(dfb::cb_weight, wt_k + wt[first]);
        }
        mm_tilize_in0_unpack_in0(dfb::cb_window_rows, win_k + win[first]);
    }
#pragma GCC unroll 8
    for (uint32_t j = 1; j < N; ++j) {
        const uint32_t at = turned ? (j + 1) % N : j;
        if (((j & 1) == 1) != turned) {
            mm_tilize_in0_unpack_in1(dfb::cb_weight, wt_k + wt[at]);
        } else {
            mm_tilize_in0_unpack_in0(dfb::cb_window_rows, win_k + win[at]);
        }
    }
}

// Any other pass, by its masks: product j into DEST tile dst[j], then the register(s) product j + 1 reloads released
// (bit j of clr_ab both, the last product or a break; else of clr_b the window's, SrcB; else the weight's, SrcA).
template <uint32_t L>
ALWI void math_k(uint32_t count, uint32_t clr_ab, uint32_t clr_b, const uint8_t* dst) {
#pragma GCC unroll 8
    for (uint32_t j = 0; j < L; ++j) {
        if (j < count) {
            const MatmulRelease release = ((clr_ab >> j) & 1)  ? MatmulRelease::Both
                                          : ((clr_b >> j) & 1) ? MatmulRelease::In0
                                                               : MatmulRelease::In1;
            mm_tilize_in0_math(dst[j], release);
        }
    }
}

// Its loads: for product j the weight tile if its channel tile is new, the window tile if its tile-row is.
template <uint32_t L>
ALWI void unpack_k(
    uint32_t count,
    uint32_t fresh_wt,
    uint32_t fresh_win,
    const uint32_t* wt,
    uint32_t wt_k,
    const uint32_t* win,
    uint32_t win_k) {
#pragma GCC unroll 8
    for (uint32_t j = 0; j < L; ++j) {
        if (j < count) {
            if ((fresh_wt >> j) & 1) {
                mm_tilize_in0_unpack_in1(dfb::cb_weight, wt_k + wt[j]);
            }
            if ((fresh_win >> j) & 1) {
                mm_tilize_in0_unpack_in0(dfb::cb_window_rows, win_k + win[j]);
            }
        }
    }
}

// The K tiles of a pass, each k_tile(the weight ring's tile of (k, channel 0), the K tile's column of the shard's
// first tile-row, whether the first product's weight tile is loaded already) `reps` times, behind the pass's bias: the
// bias row broadcast down the 32 rows of every accumulator, its own channel tile's, an exact copy onto which the
// products add, under the product's set-up (the window's unpacker reads the bias in between).
// With `shares` (the NEO's first pass) a K tile waits for the wave's share that holds its weight tile-row, as the
// shares land; the passes after it find the whole slice.
// The first product's window tile follows the last bias row through the same unpacker, and what the unpack thread
// computes between the two is on the NEO's chain: which walk the pass takes is decided before k_tiles, and here
// nothing but the loop's own start lies between them.
// Each thread runs its own half (the other's compiles to nothing), and both take the same branches.
template <uint32_t L, typename KTile>
ALWI void k_tiles(
    const Pass<L>& pass,
    bool shares,
    uint32_t reps,
    uint32_t weight_front,
    uint32_t front,
    uint32_t s_wt,
    KTile&& k_tile) {
    constexpr uint32_t K_t = get_arg(args::k_tiles);
    constexpr uint32_t T = K_t * kColumns;
    const uint32_t S = get_arg(args::wmc_shares);  // the wave's shares; 1 on a plan without the wave
    uint32_t q = 0, landed = shares ? 0 : T;
    uint32_t wt_k = weight_front;
    bool wt_loaded = kWeightAhead && !shares;
    if (wt_loaded) {
        mm_tilize_in0_unpack_in1(dfb::cb_weight, weight_front + pass.wt[0]);
    }
#ifdef CONV2D_HAS_BIAS
    mm_tilize_in0_bcast_row_begin(dfb::cb_bias);
    for (uint32_t i = 0; i < pass.bias_loads; ++i) {
        mm_tilize_in0_bcast_row(dfb::cb_bias, pass.bias_col[i], pass.bias_dst[i], 1, pass.bias_cells[i]);
    }
    mm_tilize_in0_bcast_row_end(dfb::cb_window_rows);
#endif
    for (uint32_t k = 0; k < K_t; ++k) {
        if ((k + 1) * kColumns > landed) {  // the share holding weight tile-row k
            while ((q + 1) * T / S < (k + 1) * kColumns) {
                ++q;
            }
            landed = (q + 1) * T / S;
            unpack_wait_front_stream(dfb::cb_weight, landed);
        }
        for (uint32_t rp = 0; rp < reps; ++rp) {
            k_tile(wt_k, front + k, wt_loaded);
            wt_loaded = false;
        }
        wt_k += kColumns * s_wt;
    }
}

// The K tiles of a whole pass, if it is one of N cells and some NEO's cut has such a pass: a trail's one walk, a
// circuit's two starts at alternate K tiles.
template <uint32_t N, uint32_t L>
ALWI bool whole_pass(
    const Pass<L>& pass, bool shares, uint32_t reps, uint32_t weight_front, uint32_t front, uint32_t s_wt) {
    if constexpr (N <= L && (((kCuts.trails | kCuts.circuits) >> N) & 1)) {
        if (pass.count != N) {
            return false;
        }
        if constexpr ((kCuts.circuits >> N) & 1) {
            uint32_t turn = 0;
            k_tiles(pass, shares, reps, weight_front, front, s_wt, [&](uint32_t wt_k, uint32_t win_k, bool wt_loaded) {
                if (turn) {
                    unpack_alt<N, true>(pass.wt, wt_k, pass.win, win_k, false);
                    math_alt<N, true>(pass.dst);
                } else {
                    unpack_alt<N, false>(pass.wt, wt_k, pass.win, win_k, wt_loaded);
                    math_alt<N, false>(pass.dst);
                }
                turn ^= 1;
            });
        } else {
            k_tiles(pass, shares, reps, weight_front, front, s_wt, [&](uint32_t wt_k, uint32_t win_k, bool wt_loaded) {
                unpack_alt<N, false>(pass.wt, wt_k, pass.win, win_k, wt_loaded);
                math_alt<N, false>(pass.dst);
            });
        }
        return true;
    } else {
        return false;
    }
}

// The K tiles of a pass. L: the cells of the cuts' largest pass.
template <uint32_t L>
ALWI void pass_k_tiles(
    const Pass<L>& pass, bool shares, uint32_t reps, uint32_t weight_front, uint32_t front, uint32_t s_wt) {
    static_assert(
        conv2d_cells::kMinTrailCells == 3 && conv2d_cells::kMaxPassCells == 8,
        "the whole passes below are those of 3 to 8 cells");
    if (pass.walk != WalkKind::Table && (whole_pass<3, L>(pass, shares, reps, weight_front, front, s_wt) ||
                                         whole_pass<4, L>(pass, shares, reps, weight_front, front, s_wt) ||
                                         whole_pass<5, L>(pass, shares, reps, weight_front, front, s_wt) ||
                                         whole_pass<6, L>(pass, shares, reps, weight_front, front, s_wt) ||
                                         whole_pass<7, L>(pass, shares, reps, weight_front, front, s_wt) ||
                                         whole_pass<8, L>(pass, shares, reps, weight_front, front, s_wt))) {
        return;
    }
    k_tiles(pass, shares, reps, weight_front, front, s_wt, [&](uint32_t wt_k, uint32_t win_k, bool wt_loaded) {
        // every walk's first product takes a fresh weight tile: bit 0
        unpack_k<L>(pass.count, pass.fresh_wt & ~(wt_loaded ? 1u : 0u), pass.fresh_win, pass.wt, wt_k, pass.win, win_k);
        math_k<L>(pass.count, pass.clr_ab, pass.clr_b, pass.dst);
    });
}
}  // namespace cells

void kernel_main() {
    constexpr uint32_t C = get_arg(args::compute_threads);
    constexpr uint32_t row_entries = get_arg(args::row_entries);
    constexpr uint32_t entry_tiles = get_arg(args::entry_tiles);
    constexpr uint32_t K_t = get_arg(args::k_tiles);
    static_assert(row_entries == 1 && K_t == entry_tiles, "one entry a tile-row: the tile-row's whole window");
    constexpr uint32_t N_b = get_arg(args::n_block_tiles);
    static_assert(get_arg(args::n_tiles) == N_b, "the cluster packs whole tile-rows of the output in place");
    static_assert(
        N_b > conv2d_cells::kStripColumns &&
            (N_b <= conv2d_cells::kMaxColumns || cells::kNeoStrips * C * conv2d_cells::kStripColumns == N_b),
        "the plan rule deals cells over more than one strip of channel tiles");
    constexpr uint32_t activation = get_arg(args::activation);
    static_assert(activation <= ACT_RELU, "unknown activation code");
    constexpr uint32_t tag_threads = get_arg(args::tag_threads);
#if defined(CONV2D_SPLIT_K) || defined(CONV2D_SPLIT_W) || defined(CONV2D_TAPS) || defined(CONV2D_OUT_SHADOW) || \
    defined(CONV2D_OUT_UNIT)
    static_assert(false, "a window in place: a unit-stride 1x1 window, the output's shard blocked by the NEOs' runs");
#endif
    constexpr uint32_t T = K_t * N_b;
    constexpr uint32_t window_ring_rows = get_arg(args::window_ring_rows);  // cb_window_rows: the shard's tile-rows
    // From a tile-row's entry to the next in the shard, in L1 rows one tile wide: 32 sticks of entry_tiles tiles.
    constexpr uint32_t tile_row_step = 32 * entry_tiles;
    // The dealing (conv2d_cell_runs.hpp): a NEO's run of the cluster's cells, its block of the borrowed output shard,
    // cut into max_passes passes (the host's count) of at most L cells.
    constexpr uint32_t run_cells = get_arg(args::neo_run_tiles);
    static_assert(
        C * run_cells % N_b == 0 && C * run_cells / N_b <= window_ring_rows,
        "a full cluster's cells are one run for each NEO, on tile-rows the ring holds");
    static_assert(C <= cells::kNeos, "the cuts are worked out for the cluster's NEOs");
    static_assert(run_cells == cells::kRunCells && N_b == cells::kColumns, "the cuts are of this run");
    static_assert(cells::kCuts.found, "every NEO's run must have a cut into passes: the plan rule checks it");
    constexpr uint32_t max_passes = cells::kCuts.passes;
    static_assert(max_passes == get_arg(args::cell_passes), "the host's cut of a run has other passes");
    constexpr uint32_t L = cells::kCuts.most;
    static_assert(L <= compute_kernel_lib::DEST_AUTO_LIMIT, "a pass's accumulators must fit DEST");
    static_assert(L <= conv2d_cells::kMaxPassCells, "a pass's products are the bits of its eight-bit masks");
    static_assert(
        C * run_cells <= UINT16_MAX + 1, "a tile's place in the shard must fit the pass table's sixteen bits");
    static_assert(
        max_passes * sizeof(cells::Pass<L>) <= cells::kPassTableBytes,
        "the passes' table must stay within its budget of the thread's stack");

    const uint32_t neo = get_my_thread_id();
    // This NEO's cells: those of its run that the cluster has (window_rows tile-rows of them, 0 on a pad).
#ifdef CONV2D_CELL_COLUMNS
    const uint32_t cluster_rows = get_arg(args::window_rows);  // the cluster's tile-rows (0 on a pad)
#else
    const conv2d_cells::CellRun run = conv2d_cells::neo_run(neo, run_cells, get_arg(args::window_rows) * N_b);
#endif
#ifdef CONV2D_CELL_COLUMNS
    // The output's ring is BLOCKED by a NEO's channel tiles of one tile-row: this NEO's blocks lie a tile-row apart,
    // and a pass's tile is packed at its place from the block of its group's first tile-row on.
    constexpr uint32_t neo_columns = N_b / C;
    constexpr uint32_t block_first = 0;
    const uint32_t out_col_base = neo * neo_columns;
#else
    // The first tile of this NEO's block of the output's shard, its run: a tile is packed at its place from there on.
    const uint32_t block_first = neo * run_cells;
    constexpr uint32_t out_col_base = 0;
#endif
    const uint32_t reps = tag_threads ? neo + 1 : 1;

    DataflowBuffer rows(dfb::cb_window_rows);
    DataflowBuffer weight(dfb::cb_weight);
    DataflowBuffer out(dfb::cb_out_tiles);
#ifdef CONV2D_HAS_BIAS
    DataflowBuffer bias(dfb::cb_bias);
#endif
    const uint32_t s_wt = weight.get_consumer_stride_tiles();

    // Matmul maps in0 (the windows) to SrcB and in1 (the weight) to SrcA.
    compute_kernel_hw_startup<SrcOrder::Reverse>(dfb::cb_window_rows, dfb::cb_weight, dfb::cb_out_tiles);
    // The packer aims at the output for the whole kernel: every pack is an output tile.
    pack_reconfig_data_format(dfb::cb_out_tiles);
    pack_init(dfb::cb_out_tiles);
    if constexpr (activation == ACT_RELU) {
        out_relu(true);  // the packer's ReLU, never turned off
    }
    // The product is set up once for the kernel, on the unpackers' formats of the startup above: nothing between two
    // passes changes it (the bias broadcast runs under it).
    mm_tilize_in0_init(dfb::cb_window_rows, dfb::cb_weight, window_row_pitch<entry_tiles>());
#ifdef CONV2D_HAS_BIAS
    mm_tilize_in0_bcast_row_init(dfb::cb_window_rows, dfb::cb_weight, dfb::cb_bias);
#endif

    // The passes of this NEO's cells, worked out before the shard is waited for: of each pass of its cut the cells
    // its run has, in the walk's order. A pass with all its cells keeps its walk's kind.
    // A cell of a cut is a place in the NEO's run of the cluster's cells; with the cells dealt by channel tiles a place
    // in one of the NEO's strips on one group of the block's tile-rows (row_base its first tile-row, col_base the
    // strip's first channel tile), the passes group by group: group_pass[g] is group g's first.
    cells::Pass<L> passes[max_passes];
    uint32_t num_passes = 0;
#ifdef CONV2D_CELL_COLUMNS
    uint32_t group_pass[conv2d_cells::kMaxGroups + 1] = {};
    for (uint32_t group = 0; group < cells::kGroups; ++group) {
        group_pass[group] = num_passes;
        const conv2d_cells::RunCut& cut = cells::cut_of(group);
        const uint32_t row_base = conv2d_cells::group_first(group);
        const uint32_t group_rows = conv2d_cells::group_rows(group, cells::kBlockRows);
        const uint32_t have_rows = cluster_rows > row_base ? cluster_rows - row_base : 0;
        const conv2d_cells::CellRun run = {
            0, (have_rows < group_rows ? have_rows : group_rows) * conv2d_cells::kStripColumns};
        for (uint32_t strip = 0; strip < cells::kNeoStrips; ++strip) {
            const uint32_t col_base = (neo * cells::kNeoStrips + strip) * conv2d_cells::kStripColumns;
            const auto cell_row = [](uint32_t place) { return place / conv2d_cells::kStripColumns; };
            const auto cell_col = [](uint32_t place) { return place % conv2d_cells::kStripColumns; };
#else
    {
        const conv2d_cells::RunCut& cut = cells::cut_of(neo);
        constexpr uint32_t row_base = 0;
        {
            constexpr uint32_t col_base = 0;
            const auto cell_row = [&](uint32_t place) { return (run.first + place) / N_b; };
            const auto cell_col = [&](uint32_t place) { return (run.first + place) % N_b; };
#endif
            for (uint32_t u = 0; u < cut.passes; ++u) {
                const conv2d_cells::PassCells& cells_u = cut.pass[u];
                cells::Pass<L>& pass = passes[num_passes];
                uint32_t fresh_wt = 0, fresh_win = 0, clr_ab = 0, clr_b = 0;
                uint32_t last_row = ~0u, last_col = ~0u;
                // The pass's accumulators by channel tile: the cells of each, then the first accumulator of each, and
                // the pass's channel tiles (those of one strip) for its bias.
                uint8_t col_cells[conv2d_cells::kMaxColumns] = {};
                for (uint32_t j = 0; j < cells_u.count; ++j) {
                    if (cells_u.cell[j] < run.count) {
                        ++col_cells[cell_col(cells_u.cell[j])];
                    }
                }
                uint8_t next_dst[conv2d_cells::kMaxColumns];
                pass.bias_loads = 0;
                for (uint32_t c = 0, at = 0; c < conv2d_cells::kMaxColumns; ++c) {
                    next_dst[c] = at;
                    if (col_cells[c] != 0 && pass.bias_loads < conv2d_cells::kStripColumns) {
                        pass.bias_col[pass.bias_loads] = col_base + c;
                        pass.bias_dst[pass.bias_loads] = at;
                        pass.bias_cells[pass.bias_loads] = col_cells[c];
                        ++pass.bias_loads;
                    }
                    at += col_cells[c];
                }
                uint32_t count = 0;
                for (uint32_t j = 0; j < cells_u.count; ++j) {
                    const uint32_t place = cells_u.cell[j];  // the cell's place in the run
                    if (place >= run.count) {
                        continue;
                    }
                    const uint32_t r = cell_row(place);
                    const uint32_t c = cell_col(place);
                    pass.win[count] = r * tile_row_step;
                    pass.wt[count] = (col_base + c) * s_wt;
                    pass.dst[count] = next_dst[c]++;
#ifdef CONV2D_CELL_COLUMNS
                    pass.out[count] = r * N_b + col_base - out_col_base + c;  // from the group's first block on
#else
                    pass.out[count] = (row_base + r) * N_b + col_base + c;
#endif
                    fresh_wt |= (c != last_col ? 1u : 0u) << count;
                    fresh_win |= (r != last_row ? 1u : 0u) << count;
                    last_row = r;
                    last_col = c;
                    ++count;
                }
                if (count == 0) {
                    continue;
                }
                for (uint32_t j = count; j < L; ++j) {
                    pass.win[j] = pass.wt[j] = 0;
                    pass.dst[j] = pass.out[j] = 0;
                }
                for (uint32_t j = 0; j < count; ++j) {
                    const uint32_t next_wt = j + 1 < count ? (fresh_wt >> (j + 1)) & 1 : 1;
                    const uint32_t next_win = j + 1 < count ? (fresh_win >> (j + 1)) & 1 : 1;
                    clr_ab |= (next_wt & next_win) << j;
                    clr_b |= next_win << j;
                }
                pass.walk = count != cells_u.count                             ? cells::WalkKind::Table
                            : cells_u.kind == conv2d_cells::PieceKind::Circuit ? cells::WalkKind::Circuit
                                                                               : cells::WalkKind::Trail;
                pass.count = count;
                pass.fresh_wt = fresh_wt;
                pass.fresh_win = fresh_win;
                pass.clr_ab = clr_ab;
                pass.clr_b = clr_b;
                ++num_passes;
            }
        }
    }
#ifdef CONV2D_CELL_COLUMNS
    for (uint32_t group = cells::kGroups; group <= conv2d_cells::kMaxGroups; ++group) {
        group_pass[group] = num_passes;
    }
#endif

    // The cluster's shard, once: the ring's cursor does not move before the pop at the kernel's end, so the first
    // tile-row's place in it and the weight ring's front are taken once. A gathered block is taken group by group, in
    // the ring's order: a gather thread's slots are waited for, the group's passes unpack from them, and they are
    // popped (a thread's slots without a tile-row of this cluster's are waited for and popped all the same).
    const uint32_t weight_front = mm_tilize_in0_in1_front(dfb::cb_weight);
#ifndef CONV2D_CELL_COLUMNS
    if (num_passes != 0) {
        out.reserve_back(run_cells);  // this NEO's block of the borrowed output shard: its run
    }
#endif
#ifdef CONV2D_CELL_COLUMNS
    constexpr uint32_t group_slots = window_ring_rows / cells::kGroups;
    static_assert(
        group_slots == conv2d_cells::group_depth(cells::kBlockRows) && group_slots * cells::kGroups == window_ring_rows,
        "a gather thread's slots hold the largest group of the block's tile-rows");
    for (uint32_t group = 0; group < cells::kGroups; ++group) {
        rows.wait_front(group_slots);
        const uint32_t front = mm_tilize_in0_front_row(dfb::cb_window_rows);
        if (group_pass[group] == group_pass[group + 1]) {
            dummy_unpack(dfb::cb_window_rows);  // nothing unpacks these slots: the pop is ordered after the wait
        } else {
            out.reserve_back(neo_columns);  // the block of the group's first tile-row
        }
        for (uint32_t u = group_pass[group]; u < group_pass[group + 1]; ++u) {
#else
    rows.wait_front(window_ring_rows);
    const uint32_t front = mm_tilize_in0_front_row(dfb::cb_window_rows);
    {
        for (uint32_t u = 0; u < num_passes; ++u) {
#endif
#ifdef CONV2D_HAS_BIAS
        if (u == 0) {
            bias.wait_front(N_b);
        }
#endif
        const cells::Pass<L>& pass = passes[u];
        const uint32_t count = pass.count;
        tile_regs_acquire();
        cells::pass_k_tiles<L>(pass, u == 0, reps, weight_front, front, s_wt);
        tile_regs_commit();
        // the borrowed output shard: every tile of the pass at its place in this NEO's block
        tile_regs_wait();
        for (uint32_t j = 0; j < count; ++j) {
            pack_tile<true>(pass.dst[j], dfb::cb_out_tiles, pass.out[j] - block_first);
        }
        tile_regs_release();
    }
#ifdef CONV2D_CELL_COLUMNS
    // The group's tile-rows that the cluster has: a block of the output each, packed above.
    if (group_pass[group] != group_pass[group + 1]) {
        const uint32_t row_base = conv2d_cells::group_first(group);
        const uint32_t group_rows = conv2d_cells::group_rows(group, cells::kBlockRows);
        const uint32_t have_rows = cluster_rows - row_base < group_rows ? cluster_rows - row_base : group_rows;
        for (uint32_t i = 0; i < have_rows; ++i) {
            if (i != 0) {
                out.reserve_back(neo_columns);
                dummy_pack(dfb::cb_out_tiles);  // its tiles are packed already: the push is ordered after the wait
            }
            out.push_back(neo_columns);
        }
    }
    rows.pop_front(group_slots);
#endif
    }
#ifndef CONV2D_CELL_COLUMNS
    if (num_passes != 0) {
        out.push_back(run_cells);
    }
#endif
    // A NEO without a cell (a pad, which only receives the wave; a NEO whose run the cluster's tile-rows do not reach)
    // waits for the resident rings like any other and frees them below.
    if (num_passes == 0) {
        weight.wait_front(T);
#ifdef CONV2D_HAS_BIAS
        bias.wait_front(N_b);
#endif
        // Nothing unpacks these entries here: dummy_unpack orders each pop after its wait (TEN-4746: a pop that
        // follows its wait with no unpack of the buffer in between may retire tiles the wait has not seen land).
        dummy_unpack(dfb::cb_weight);
#ifdef CONV2D_HAS_BIAS
        dummy_unpack(dfb::cb_bias);
#endif
#ifndef CONV2D_CELL_COLUMNS
        dummy_unpack(dfb::cb_window_rows);  // the shard's ring, waited for at the top
#endif
    }
    weight.pop_front(T);
#ifdef CONV2D_HAS_BIAS
    bias.pop_front(N_b);
#endif
#ifndef CONV2D_CELL_COLUMNS
    rows.pop_front(window_ring_rows);
#endif
}
#elif defined(CONV2D_MB2_ONE)
// --- The fused two-tile-row unit for a window of ONE cb_window_rows entry a tile-row (CONV2D_MB2_ONE:
// a 1x1 window, or DENSE: entry_tiles == K_t) ---
// The unit's two entries (tile-row 0's and tile-row 1's whole windows, pushed in that order by the reader's own loop)
// are waited for once and stay at the front of this NEO's slice of the ring for the whole unit. What that changes
// against the several-entry unit above:
//   * N subblocks inside the unit: the 2 x N_sub accumulators of a subblock in DEST over the whole K, then the next
//     subblock over the same two entries (the window is unpacked from L1 again, never gathered again), so a wide output
//     needs no extra N group (N_sub = the largest divisor of N_b up to DEST / 2).
//   * the second entry is addressed with the ring's wrap (as dfb_step_slot steps the cursor) and the pair is popped one
//     entry at a time, so any number of slots a NEO from two up serves (three 65 KB entries of a 1,024-channel 1x1).
//   * the weight: unit 0's first subblock waits for the slice share by share (the WMC wave), or once for the whole
//     resident slice where the plan has no wave (the host then passes one share).
// The window in place (CONV2D_WINDOW_IN_PLACE, the host's Plan::window_in_place): cb_window_rows is the cluster's own
// shard of the input, an ALL ring of one entry a tile-row of the cluster (window_ring_rows of them) that the writer
// hart pushes whole. The sticks of a unit-stride 1x1 window are the output positions, so tile-row r of the cluster is
// entry r as it lies in the shard and nothing is gathered. Every NEO waits for the ring once, unpacks its tile-rows at
// their places in it and pops it once at the end. What that changes in the unit:
//   * the cluster's tile-rows are dealt in runs: NEO t takes tile-rows [t q, (t + 1) q) of the cluster, q =
//     neo_tile_rows. The call's last cluster holds what is left (window_rows of them, any number): its last NEO with
//     work may have fewer than q and the NEOs after it none.
//   * a unit is up to pass_tile_rows of the NEO's tile-rows: the NEO's tile-rows are cut into as few units as hold
//     them, of sizes at most one apart (seven tile-rows in units of up to four: four and three).
//   * a pass holds the unit's tile-rows x N_sub accumulators (mb2::pass_k above). A unit of two tile-rows runs the
//     snake's walks A and B; three or four tile-rows over two channel tiles run the wide pass's walks, which also
//     reload one operand a product, the fresh side alternating; one tile-row takes a fresh weight tile a product.
//   * the output: cb_out_tiles is the cluster's own shard BLOCKED by a NEO's run (block t from NEO t). A NEO reserves
//     its block before its first unit, packs every pass's tiles at their places in it and pushes it after its last.
// The walks of the unit above (mb2::product_k), not what the one-tile-row unit runs such a window through:
// compute_kernel_lib::tilize (one pass of the entry through DEST and the packer into cb_window_tiles, one init/uninit
// a unit) + matmul_tiles (both operands fetched for every product).
void kernel_main() {
    constexpr uint32_t M_b = get_arg(args::unit_tile_rows);
    static_assert(M_b == 2, "the fused unit is written for two tile-rows");
    constexpr uint32_t row_entries = get_arg(args::row_entries);
    constexpr uint32_t entry_tiles = get_arg(args::entry_tiles);
    constexpr uint32_t K_t = get_arg(args::k_tiles);
#ifdef CONV2D_TAPS
#ifdef CONV2D_SPANS
    // Spans: the weight's first span_tiles K tiles are the window's dense ones, span_row_tiles a window row, which a
    // unit as spans multiplies with; the padded taps follow. Dense K tile k is tile column k % span_row_tiles of the
    // span of window row k / span_row_tiles, which lies span_row_step L1 rows (dil_h input rows of the band) after
    // the span of the window row before it.
    constexpr uint32_t span_row_tiles = conv2d_spans::row_tiles(get_arg(args::kernel_w), get_arg(args::in_c));
    constexpr uint32_t span_tiles = get_arg(args::taps) / get_arg(args::kernel_w) * span_row_tiles;
    static_assert(
        conv2d_spans::window_rows_are_tiles(get_arg(args::kernel_w), get_arg(args::in_c)) &&
            get_arg(args::window_row_faces) * 16 == get_arg(args::in_c) && span_tiles < K_t,
        "spans: window rows of whole K tiles read at the stick's pitch");
    // The band (cb_band): band_entries entries, rows band_row_sticks sticks apart, laid out by thread: a round of
    // the band is one row of each NEO's input rows (conv2d_spans::band_row), band_round_tiles whole tiles, so a NEO's
    // consecutive input rows lie a round apart. A span starts on an L1 row of 32 values: the band's rows are whole L1
    // rows apart, and so is every tile-row's first output column from the row's first stick (the columns are
    // multiples of column_step).
    constexpr uint32_t band_entries = get_arg(args::band_entries);
    constexpr uint32_t band_row_sticks = get_arg(args::band_row_sticks);
    constexpr uint32_t column_step = std::gcd(conv2d_spans::TILE, get_arg(args::out_w));
    static_assert(
        band_row_sticks * get_arg(args::in_c) % conv2d_spans::TILE == 0 &&
            column_step * get_arg(args::in_c) % conv2d_spans::TILE == 0,
        "spans: the band's rows and the tile-rows' first columns are whole L1 rows of 32 values");
    static_assert(
        conv2d_spans::band_rounds_are_tiles(get_arg(args::compute_threads), band_row_sticks, get_arg(args::in_c)),
        "spans: a round of the band is whole tiles");
    constexpr uint32_t band_round_tiles =
        conv2d_spans::band_round_tiles(get_arg(args::compute_threads), band_row_sticks, get_arg(args::in_c));
    constexpr uint32_t band_push_rounds = get_arg(args::band_push_rounds);
    static_assert(band_push_rounds >= 1, "spans: the band is pushed in rounds");
    constexpr uint32_t span_row_step = get_arg(args::dil_h) * get_arg(args::compute_threads) * band_row_sticks *
                                       get_arg(args::in_c) / conv2d_spans::TILE;
    constexpr uint32_t spans_kernel_w = get_arg(args::kernel_w);
    constexpr uint32_t spans_kernel_h = get_arg(args::taps) / spans_kernel_w;
    static_assert(
        get_arg(args::window_depth_blocks) % M_b == 0, "spans: a NEO's slots of the window ring are whole units");
    constexpr uint32_t spans_out_w = get_arg(args::out_w);
    // Where each tap's 32 sticks start in an entry gathered as shared runs, in L1 rows of 32 values: worked out here
    // once, not for every K tile of every unit.
    struct SharedTapRows {
        uint32_t of[get_arg(args::taps)];
    };
    static constexpr SharedTapRows shared_tap_rows = [] {
        SharedTapRows rows{};
        for (uint32_t tap = 0; tap < get_arg(args::taps); ++tap) {
            rows.of[tap] = conv2d_spans::shared_tap_first_stick(
                               spans_kernel_h, spans_kernel_w, tap / spans_kernel_w, tap % spans_kernel_w) *
                           get_arg(args::in_c) / conv2d_spans::TILE;
        }
        return rows;
    }();
    constexpr uint32_t spans_positions = get_arg(args::out_positions);
    constexpr uint32_t spans_m_tiles = get_arg(args::m_tiles);
    constexpr uint32_t spans_threads = get_arg(args::compute_threads);
    // A NEO's run of the cluster's tile-rows (conv2d_spans::Run) and its block of the borrowed output shard.
    constexpr uint32_t neo_rows = get_arg(args::neo_tile_rows);
    constexpr uint32_t run_tiles = neo_rows * get_arg(args::n_block_tiles);
    static_assert(run_tiles == get_arg(args::neo_run_tiles), "the writer takes the same block for a NEO's run");
#else
    constexpr uint32_t span_tiles = 0;
#endif
    // TAPS: K tile k (of the padded taps, which follow the spans' dense K tiles) is tile column k % tap_cols of tap
    // k / tap_cols, whose block of 32 sticks starts tap_block_rows L1 rows (one tile wide) after the block of the tap
    // before it (32 sticks x C_in values = C_in rows of 32 values).
    constexpr uint32_t tap_cols = (K_t - span_tiles) / get_arg(args::taps);
    constexpr uint32_t tap_block_rows = get_arg(args::window_row_faces) * 16;
    static_assert(
        row_entries == 1 && K_t == span_tiles + tap_cols * get_arg(args::taps) && tap_block_rows < tap_cols * 32 &&
            entry_tiles * 32 >= get_arg(args::taps) * tap_block_rows,
        "TAPS: one entry a tile-row, its taps' blocks of 32 sticks back to back");
#else
    static_assert(row_entries == 1 && K_t == entry_tiles, "one entry a tile-row: the tile-row's whole window");
#endif
    constexpr uint32_t N_b = get_arg(args::n_block_tiles);
    constexpr uint32_t N_sub = get_arg(args::n_subblock_tiles);
    static_assert(N_b % N_sub == 0, "a unit's channel tiles are whole subblocks");
    constexpr uint32_t num_sub = N_b / N_sub;
#ifdef CONV2D_WINDOW_IN_PLACE
    // The most tile-rows of a unit: a pass holds up to pass_rows x N_sub accumulators, (i, d) at DEST tile
    // i * N_sub + d.
    constexpr uint32_t pass_rows = get_arg(args::pass_tile_rows);
    static_assert(pass_rows >= M_b, "a unit is up to two tile-rows or more");
    static_assert(pass_rows * N_sub <= compute_kernel_lib::DEST_AUTO_LIMIT, "a pass's accumulators must fit DEST");
    static_assert(get_arg(args::n_tiles) == N_b, "the cluster packs whole tile-rows of the output in place");
    constexpr uint32_t neo_rows = get_arg(args::neo_tile_rows);  // a NEO's run of the cluster's tile-rows
    constexpr uint32_t run_tiles = neo_rows * N_b;               // its block of the borrowed output shard
    static_assert(run_tiles == get_arg(args::neo_run_tiles), "the writer takes the same block for a NEO's run");
#else
    constexpr uint32_t blk = M_b * N_sub;  // a subblock's accumulators: (i, d) at DEST tile i * N_sub + d
    static_assert(blk <= compute_kernel_lib::DEST_AUTO_LIMIT, "a subblock's 2 x N_sub accumulators must fit DEST");
#endif
#ifdef CONV2D_OUT_SHADOW
    constexpr uint32_t N_t = get_arg(args::n_tiles);  // a block of the borrowed output spans the whole C_out
    const uint32_t col_start = get_arg(args::col_start);
#endif
    constexpr uint32_t activation = get_arg(args::activation);
    static_assert(activation <= ACT_RELU, "unknown activation code");
    constexpr uint32_t tag_threads = get_arg(args::tag_threads);
#if defined(CONV2D_SPLIT_K) || defined(CONV2D_SPLIT_W)
    static_assert(false, "a one-entry window has no tap boundary to split a ring at");
#endif
    constexpr uint32_t T = K_t * N_b;
#ifdef CONV2D_WINDOW_IN_PLACE
    constexpr uint32_t window_ring_rows = get_arg(args::window_ring_rows);  // cb_window_rows: the shard's tile-rows
    // From a tile-row's entry to the next in the shard, in L1 rows one tile wide: 32 sticks of entry_tiles tiles.
    constexpr uint32_t tile_row_step = 32 * entry_tiles;
#if defined(CONV2D_TAPS) || defined(CONV2D_OUT_SHADOW) || defined(CONV2D_OUT_UNIT)
    static_assert(false, "a window in place: a unit-stride 1x1 window, the output's shard blocked by the NEOs' runs");
#endif
#endif

    const uint32_t S = get_arg(args::wmc_shares);  // the wave's shares; 1 on a plan without the wave
    const uint32_t neo = get_my_thread_id();
#ifdef CONV2D_WINDOW_IN_PLACE
    // This NEO's tile-rows: those of its run that the cluster has (window_rows of them, 0 on a pad), in num_units
    // units.
    const uint32_t cluster_rows = get_arg(args::window_rows);
    const uint32_t run_first = neo * neo_rows;
    const uint32_t run_left = cluster_rows > run_first ? cluster_rows - run_first : 0;
    const uint32_t own_rows = run_left < neo_rows ? run_left : neo_rows;
    const uint32_t num_units = (own_rows + pass_rows - 1) / pass_rows;
#elif defined(CONV2D_SPANS)
    // This NEO's run of the cluster's tile-rows, the one its gather reader thread gathers, and its units.
    const uint32_t round_start = get_arg(args::round_start);  // the cluster's first round
    const uint32_t run_first = round_start * spans_threads * M_b + neo * neo_rows;
    const uint32_t own_rows = conv2d_spans::thread_run_rows(
        neo,
        neo_rows,
        conv2d_spans::cluster_tile_rows(round_start, get_arg(args::num_rounds), spans_threads, M_b, spans_m_tiles));
    const uint32_t num_units = conv2d_spans::run_units(own_rows);
    // The run's units, laid out here once, in the order the NEO takes them: the units as spans, then the others, each
    // kind in the run's order (the rule walks the run's tile-rows, and what a thread computes between a unit's last
    // product and the next unit's first load is on the NEO's chain). span_win: where each tile-row of a unit as spans
    // has window row 0's span in the band, in L1 rows of 32 values from the band's first stick: the tile-row's first
    // position reads its input row (conv2d_spans::position_input_row), which lies in this NEO's row of a round of the
    // band, from its output column on. span_need: the band's tiles that hold every row the units as spans up to this
    // one read, in the steps in which the writer hart pushes the ring (band_push_rounds rounds; all of it at the end).
    conv2d_spans::Unit units[conv2d_spans::run_units(neo_rows)];
    uint32_t span_win[conv2d_spans::run_units(neo_rows)][M_b];
    uint32_t span_need[conv2d_spans::run_units(neo_rows)];
    uint32_t num_span_units = 0;
    {
        constexpr uint32_t window_reach_rows = get_arg(args::dil_h) * (spans_kernel_h - 1);
        const conv2d_spans::InputRows own_band = conv2d_spans::run_input_rows(
            run_first,
            own_rows,
            spans_positions,
            get_arg(args::out_h),
            spans_out_w,
            get_arg(args::in_h),
            get_arg(args::stride_h),
            window_reach_rows);
        uint32_t need_rounds = 0;
        uint32_t laid = 0;
        for (uint32_t kind = 0; kind < 2; ++kind) {
            const bool as_spans = kind == 0;
            conv2d_spans::Run run = conv2d_spans::run_of(run_first, own_rows, spans_out_w);
            for (uint32_t u = 0; u < num_units; ++u) {
                const conv2d_spans::Unit unit = conv2d_spans::next_unit(run, spans_positions, spans_out_w);
                if (conv2d_spans::unit_as_spans(unit) != as_spans) {
                    continue;
                }
                if (as_spans) {
                    for (uint32_t i = 0; i < M_b; ++i) {
                        const uint32_t position = unit.row[i] * conv2d_spans::TILE;
                        const uint32_t own_row = conv2d_spans::position_input_row(
                                                     position,
                                                     get_arg(args::out_h),
                                                     spans_out_w,
                                                     get_arg(args::in_h),
                                                     get_arg(args::stride_h)) -
                                                 own_band.first;
                        span_win[laid][i] = conv2d_spans::band_stick(
                                                conv2d_spans::band_row(own_row, neo, spans_threads),
                                                conv2d_spans::tile_row_column(unit.row[i], spans_out_w),
                                                band_row_sticks) *
                                            get_arg(args::in_c) / conv2d_spans::TILE;
                        while (need_rounds < own_row + window_reach_rows + 1) {
                            need_rounds += band_push_rounds;
                        }
                    }
                    const uint32_t need = need_rounds * band_round_tiles;
                    span_need[laid] = need < band_entries ? need : band_entries;
                }
                units[laid++] = unit;
            }
            if (as_spans) {
                num_span_units = laid;
            }
        }
    }
#else
    const uint32_t num_units = get_arg(args::num_rounds);  // one unit a round of the cluster
#endif
    const uint32_t reps = tag_threads ? neo + 1 : 1;
    // The next K tile's walk (mb2::product_k): A and B in turn. The unpack and the math thread each count their own,
    // in step: both make the same calls in the same order.
    uint32_t walk = 0;

    DataflowBuffer rows(dfb::cb_window_rows);
    DataflowBuffer weight(dfb::cb_weight);
    DataflowBuffer out(dfb::cb_out_tiles);
#ifdef CONV2D_HAS_BIAS
    DataflowBuffer bias(dfb::cb_bias);
#endif
#ifdef CONV2D_SPANS
    DataflowBuffer band(dfb::cb_band);
#endif
    const uint32_t s_wt = weight.get_consumer_stride_tiles();

    // Matmul maps in0 (the windows) to SrcB and in1 (the weight) to SrcA.
    compute_kernel_hw_startup<SrcOrder::Reverse>(dfb::cb_window_rows, dfb::cb_weight, dfb::cb_out_tiles);
    // The packer aims at the output for the whole kernel: no tilize packs here, every pack is an output tile.
    pack_reconfig_data_format(dfb::cb_out_tiles);
    pack_init(dfb::cb_out_tiles);
    if constexpr (activation == ACT_RELU) {
        out_relu(true);  // the packer's ReLU, never turned off
    }
    // The product is set up once for the kernel, on the unpackers' formats of the startup above: nothing between two
    // passes changes it (the bias broadcast runs under it). With spans it is set up for the band first, where the NEO
    // has a unit as spans, and once more for cb_window_rows before the NEO's first other unit (both rings hold the
    // input's sticks, read at the same pitch).
#ifdef CONV2D_SPANS
    if (num_span_units != 0) {
        mm_tilize_in0_init(dfb::cb_band, dfb::cb_weight, window_row_pitch<entry_tiles>());
    } else {
        mm_tilize_in0_init(dfb::cb_window_rows, dfb::cb_weight, window_row_pitch<entry_tiles>());
    }
#else
    mm_tilize_in0_init(dfb::cb_window_rows, dfb::cb_weight, window_row_pitch<entry_tiles>());
#endif
#ifdef CONV2D_HAS_BIAS
    mm_tilize_in0_bcast_row_init(dfb::cb_window_rows, dfb::cb_weight, dfb::cb_bias);
#endif
#ifdef CONV2D_SPANS
    // The cluster's band: the ring's cursor does not move before the pop at the kernel's end, so the band's first
    // stick's place is taken once. band_landed: the tiles of it that a unit as spans has waited for (the writer hart
    // pushes the ring round by round, and a unit waits for the rounds that hold its rows).
    const uint32_t band_front = mm_tilize_in0_front_row(dfb::cb_band);
    uint32_t band_landed = 0;
#endif

#ifdef CONV2D_WINDOW_IN_PLACE
    // The cluster's shard, once: the ring's cursor does not move before the pop at the kernel's end, so the first
    // tile-row's place in it is taken once.
    rows.wait_front(window_ring_rows);
    const uint32_t run_win = mm_tilize_in0_front_row(dfb::cb_window_rows) + run_first * tile_row_step;
    uint32_t unit_first = 0;  // the unit's first tile-row, counted in this NEO's run
    if (num_units != 0) {
        out.reserve_back(run_tiles);  // this NEO's block of the borrowed output shard: its run
    }
#endif
#ifdef CONV2D_OUT_RUN
    if (num_units != 0) {
        out.reserve_back(run_tiles);  // this NEO's block of the borrowed output shard: its run
    }
#endif
    uint32_t q = 0, landed = 0;  // the wave's shares waited for (unit 0, subblock 0)
    for (uint32_t u = 0; u < num_units; ++u) {
#ifdef CONV2D_HAS_BIAS
        if (u == 0) {
            bias.wait_front(N_b);
        }
#endif
#if defined(CONV2D_SPANS)
        // The unit's tile-rows and which of them lie in one output row, by the rule the reader skips or gathers them
        // by. A unit as spans reads the band; the others, after them, the entries the reader gathered: both
        // tile-rows' windows.
        const conv2d_spans::Unit& unit = units[u];
        const bool* const row_in_output_row = unit.in_output_row;
        const bool unit_as_spans = u < num_span_units;
        if (unit_as_spans) {
            if (span_need[u] > band_landed) {
                band_landed = span_need[u];
                unpack_wait_front_stream(dfb::cb_band, band_landed);
            }
        } else {
            if (u == num_span_units && u != 0) {
                mm_tilize_in0_init(dfb::cb_window_rows, dfb::cb_weight, window_row_pitch<entry_tiles>());
            }
            unpack_wait_front_stream(dfb::cb_window_rows, M_b);
        }
#elif !defined(CONV2D_WINDOW_IN_PLACE)
        unpack_wait_front_stream(dfb::cb_window_rows, M_b);  // both tile-rows' windows
#endif
#if defined(CONV2D_OUT_SHADOW)
        out.reserve_back(M_b * N_t);  // the unit's block of the borrowed output, across the whole C_out
#elif defined(CONV2D_OUT_UNIT)
        out.reserve_back(M_b * N_b);  // the unit's block of the borrowed output shard
#endif
        // Where the unit's operands lie, taken once a unit and not once a pass or a K tile (the ring cursors do not
        // move inside a unit): the unit's tile-rows, and the weight ring's front. The unpack thread issues a K tile's
        // loads back to back, and what it computes between them is on the NEO's chain: reading these again for every
        // pass or K tile would slow the unit's products.
#ifdef CONV2D_WINDOW_IN_PLACE
        // The unit's tile-rows, back to back in the run: the first own_rows % num_units units take one more than the
        // others.
        const uint32_t unit_rows = own_rows / num_units + (u < own_rows % num_units ? 1 : 0);
        const uint32_t unit_win0 = run_win + unit_first * tile_row_step;
#elif defined(CONV2D_SPANS)
        // A unit as spans: its tile-rows' spans of window row 0 in the band. Any other unit: this NEO's front entry
        // and the one a pop of it leads to.
        constexpr uint32_t unit_rows = M_b;
        uint32_t unit_win0, unit_win1;
        if (unit_as_spans) {
            unit_win0 = band_front + span_win[u][0];
            unit_win1 = band_front + span_win[u][1];
        } else {
            unit_win0 = mm_tilize_in0_front_row(dfb::cb_window_rows);
            unit_win1 = mm_tilize_in0_next_row(dfb::cb_window_rows, 1);
        }
#else
        // This NEO's front entry and the one a pop of it leads to.
        constexpr uint32_t unit_rows = M_b;
        const uint32_t unit_win0 = mm_tilize_in0_front_row(dfb::cb_window_rows);
        const uint32_t unit_win1 = mm_tilize_in0_next_row(dfb::cb_window_rows, 1);
#endif
        const uint32_t unit_w0 = mm_tilize_in0_in1_front(dfb::cb_weight);
        for (uint32_t s = 0; s < num_sub; ++s) {
            const uint32_t col0 = s * N_sub;
            tile_regs_acquire();
#ifdef CONV2D_HAS_BIAS
            // The bias row broadcast down the 32 rows of every accumulator: an exact copy, onto which the product adds.
            // A channel tile's bias is loaded once for the accumulators of all the unit's tile-rows, and the product's
            // set-up stays as it is: the window's unpacker reads the bias in between.
            mm_tilize_in0_bcast_row_begin(dfb::cb_bias);
            for (uint32_t d = 0; d < N_sub; ++d) {
                mm_tilize_in0_bcast_row(dfb::cb_bias, col0 + d, d, N_sub, unit_rows);
            }
#ifdef CONV2D_SPANS
            mm_tilize_in0_bcast_row_end(unit_as_spans ? dfb::cb_band : dfb::cb_window_rows);
#else
            mm_tilize_in0_bcast_row_end(dfb::cb_window_rows);
#endif
#endif
            const uint32_t pass_w0 = unit_w0 + col0 * s_wt;  // the weight at the pass's first channel
#ifdef CONV2D_SPANS
            // The share of the wave that holds weight tile-row k, where no unit has waited for it yet: any unit may be
            // the first to read a K tile (the unit's are the dense ones or the padded taps).
            auto wait_share = [&](uint32_t k) __attribute__((always_inline)) {
                if ((k + 1) * N_b > landed) {
                    while ((q + 1) * T / S < (k + 1) * N_b) {
                        ++q;
                    }
                    landed = (q + 1) * T / S;
                    unpack_wait_front_stream(dfb::cb_weight, landed);
                }
            };
            if (unit_as_spans) {
                // The dense K tiles: K tile k of each tile-row from its span in the band.
                for (uint32_t k = 0; k < span_tiles; ++k) {
                    wait_share(k);
                    const uint32_t col = (k / span_row_tiles) * span_row_step + k % span_row_tiles;
                    for (uint32_t rp = 0; rp < reps; ++rp) {
                        mb2::product_k<N_sub, dfb::cb_band>(
                            walk, unit_win0 + col, unit_win1 + col, dfb::cb_weight, pass_w0 + k * N_b * s_wt, s_wt);
                        walk ^= 1;
                    }
                }
            } else {
                // The padded taps: K tile k is a tile column of a tap, from the tap's block in the tile-row's entry
                // or, in a tile-row gathered as shared runs, from the tap's first stick in its run.
                for (uint32_t k = span_tiles; k < K_t; ++k) {
                    wait_share(k);
                    const uint32_t tap = (k - span_tiles) / tap_cols;
                    const uint32_t tap_col = (k - span_tiles) % tap_cols;
                    uint32_t col[M_b];
                    for (uint32_t i = 0; i < M_b; ++i) {
                        col[i] = (row_in_output_row[i] ? shared_tap_rows.of[tap] : tap * tap_block_rows) + tap_col;
                    }
                    for (uint32_t rp = 0; rp < reps; ++rp) {
                        mb2::product_k<N_sub>(
                            walk,
                            unit_win0 + col[0],
                            unit_win1 + col[1],
                            dfb::cb_weight,
                            pass_w0 + k * N_b * s_wt,
                            s_wt);
                        walk ^= 1;
                    }
                }
            }
#else
            for (uint32_t k = 0; k < K_t; ++k) {
                if (u == 0 && s == 0 && (k + 1) * N_b > landed) {  // the share holding weight tile-row k
                    while ((q + 1) * T / S < (k + 1) * N_b) {
                        ++q;
                    }
                    landed = (q + 1) * T / S;
                    unpack_wait_front_stream(dfb::cb_weight, landed);
                }
#if defined(CONV2D_TAPS)
                // K tile k: tile column k % tap_cols of tap k / tap_cols' block
                const uint32_t col = (k / tap_cols) * tap_block_rows + k % tap_cols;
#else
                const uint32_t col = k;  // K tile k: tile column k of the entry
#endif
                for (uint32_t rp = 0; rp < reps; ++rp) {
#ifdef CONV2D_WINDOW_IN_PLACE
                    mb2::pass_k<pass_rows, N_sub>(
                        unit_rows,
                        walk,
                        unit_win0 + col,
                        tile_row_step,
                        dfb::cb_weight,
                        pass_w0 + k * N_b * s_wt,
                        s_wt);
#else
                    mb2::product_k<N_sub>(
                        walk, unit_win0 + col, unit_win1 + col, dfb::cb_weight, pass_w0 + k * N_b * s_wt, s_wt);
                    walk ^= 1;
#endif
                }
            }
#endif
            tile_regs_commit();
#if defined(CONV2D_WINDOW_IN_PLACE)
            // the borrowed output shard: the pass at its place in this NEO's block, (unit_first + i, col0 + d)
            tile_regs_wait();
            for (uint32_t i = 0; i < unit_rows; ++i) {
                for (uint32_t d = 0; d < N_sub; ++d) {
                    pack_tile<true>(i * N_sub + d, dfb::cb_out_tiles, (unit_first + i) * N_b + col0 + d);
                }
            }
            tile_regs_release();
#elif defined(CONV2D_OUT_SHADOW)
            // the borrowed output (g_n > 1): the subblock at its place in the unit's block, (i, col_start + col0 + d)
            tile_regs_wait();
            for (uint32_t i = 0; i < M_b; ++i) {
                for (uint32_t d = 0; d < N_sub; ++d) {
                    pack_tile<true>(i * N_sub + d, dfb::cb_out_tiles, i * N_t + col_start + col0 + d);
                }
            }
            tile_regs_release();
#elif defined(CONV2D_OUT_RUN)
            // the borrowed output shard (g_n = 1): the subblock at its tile-rows' places in this NEO's block
            tile_regs_wait();
            for (uint32_t i = 0; i < M_b; ++i) {
                for (uint32_t d = 0; d < N_sub; ++d) {
                    pack_tile<true>(i * N_sub + d, dfb::cb_out_tiles, (unit.row[i] - run_first) * N_b + col0 + d);
                }
            }
            tile_regs_release();
#elif defined(CONV2D_OUT_UNIT)
            // the borrowed output shard (g_n = 1): the subblock at its place in the unit's block, (i, col0 + d)
            tile_regs_wait();
            for (uint32_t i = 0; i < M_b; ++i) {
                for (uint32_t d = 0; d < N_sub; ++d) {
                    pack_tile<true>(i * N_sub + d, dfb::cb_out_tiles, i * N_b + col0 + d);
                }
            }
            tile_regs_release();
#elif defined(CONV2D_OUT_BLOCKED)
            // cb_out_tiles BLOCKED by subblock (output in L1, g_n > 1): one block a tile-row of the subblock, in the
            // writer's order (round, subblock, tile-row, NEO: CONV2D_SUB_MAJOR).
            tile_regs_wait();
            for (uint32_t i = 0; i < M_b; ++i) {
                out.reserve_back(N_sub);
                for (uint32_t d = 0; d < N_sub; ++d) {
                    pack_tile(i * N_sub + d, dfb::cb_out_tiles);
                }
                out.push_back(N_sub);
            }
            tile_regs_release();
#else
            // STRIDED tiles (the output in DRAM): the subblock's tiles tile-row major, the writer's order
            out.reserve_back(blk);
            tile_regs_wait();
            for (uint32_t d = 0; d < blk; ++d) {
                pack_tile(d, dfb::cb_out_tiles);
            }
            tile_regs_release();
            out.push_back(blk);
#endif
        }
#if defined(CONV2D_OUT_SHADOW)
        out.push_back(M_b * N_t);
#elif defined(CONV2D_OUT_UNIT)
        out.push_back(M_b * N_b);
#endif
#ifdef CONV2D_WINDOW_IN_PLACE
        unit_first += unit_rows;
#else
#ifdef CONV2D_SPANS
        if (!unit_as_spans) {
            rows.pop_front(M_b);  // the unit's entries in one pop: this NEO's slots are whole units, so they never wrap
        }
#else
        rows.pop_front(1);  // one entry at a time: the pair may wrap around this NEO's slots
        rows.pop_front(1);
#endif
#endif
    }
#if defined(CONV2D_WINDOW_IN_PLACE) || defined(CONV2D_OUT_RUN)
    if (num_units != 0) {
        out.push_back(run_tiles);
    }
#endif
#ifdef CONV2D_SPANS
    // A NEO whose units were all read as spans has waited for the dense K tiles alone: it waits for the rest of the
    // slice before it frees it below (and dummy_unpack orders the pop after this wait, as for a NEO without a unit).
    if (num_units != 0 && landed < T) {
        weight.wait_front(T);
        dummy_unpack(dfb::cb_weight);
    }
    // A NEO whose units as spans have not waited for the whole band (one without such a unit has waited for none of
    // it) waits for the rest of it before it frees it below, its pop ordered after this wait the same way.
    if (band_landed < band_entries) {
        band.wait_front(band_entries);
        dummy_unpack(dfb::cb_band);
    }
#endif
#if defined(CONV2D_WMC_PADS) || defined(CONV2D_WINDOW_IN_PLACE) || defined(CONV2D_SPANS)
    // A NEO without a unit (a pad, which only receives the wave; with the cluster's tile-rows dealt in runs also a
    // NEO whose run the cluster's tile-rows do not reach) waits for the resident rings like any other and frees them
    // below.
    if (num_units == 0) {
        weight.wait_front(T);
#ifdef CONV2D_HAS_BIAS
        bias.wait_front(N_b);
#endif
        // Nothing unpacks these entries here: dummy_unpack orders each pop after its wait (TEN-4746: a pop that
        // follows its wait with no unpack of the buffer in between may retire tiles the wait has not seen land).
        dummy_unpack(dfb::cb_weight);
#ifdef CONV2D_HAS_BIAS
        dummy_unpack(dfb::cb_bias);
#endif
#ifdef CONV2D_WINDOW_IN_PLACE
        dummy_unpack(dfb::cb_window_rows);  // the shard's ring, waited for at the top
#endif
    }
    {
#else
    if (num_units != 0) {
#endif
        weight.pop_front(T);
#ifdef CONV2D_HAS_BIAS
        bias.pop_front(N_b);
#endif
#ifdef CONV2D_WINDOW_IN_PLACE
        rows.pop_front(window_ring_rows);
#endif
#ifdef CONV2D_SPANS
        band.pop_front(band_entries);
#endif
    }
}
#elif defined(CONV2D_MB2)
// FUSED2 over a window of several entries a tile-row (one a tap): every unit is the fused two-tile-row unit (see
// above). Unit 0 waits for the WMC wave's shares as they land.
void kernel_main() {
    constexpr uint32_t M_b = get_arg(args::unit_tile_rows);
    static_assert(M_b == 2, "the fused unit is written for two tile-rows");
    constexpr uint32_t row_entries = get_arg(args::row_entries);
    constexpr uint32_t entry_tiles = get_arg(args::entry_tiles);
    constexpr uint32_t K_t = get_arg(args::k_tiles);
    static_assert(K_t == row_entries * entry_tiles && row_entries > 1, "one entry a tap, several taps");
    constexpr uint32_t N_b = get_arg(args::n_block_tiles);
    constexpr uint32_t N_sub = get_arg(args::n_subblock_tiles);
    static_assert(N_sub == N_b, "one subblock: the unit's 2 x N_b accumulators stay in DEST over the whole K");
    constexpr uint32_t blk = M_b * N_b;
    static_assert(blk <= compute_kernel_lib::DEST_AUTO_LIMIT, "the unit's accumulators must fit DEST");
    constexpr uint32_t activation = get_arg(args::activation);
    static_assert(activation <= ACT_RELU, "unknown activation code");
    constexpr uint32_t tag_threads = get_arg(args::tag_threads);
#ifdef CONV2D_SPLIT_K
    static_assert(false, "the fused unit has no window ring to split");
#endif
#ifdef CONV2D_W_ONLY
    constexpr uint32_t KW_lo = get_arg(args::kw_lo_tiles);
#else
    constexpr uint32_t KW_lo = K_t;
#endif
    constexpr uint32_t T = K_t * N_b;
    constexpr uint32_t T_lo = KW_lo * N_b;

    const uint32_t num_rounds = get_arg(args::num_rounds);
    const uint32_t S = get_arg(args::wmc_shares);
    const uint32_t neo = get_my_thread_id();
    const uint32_t reps = tag_threads ? neo + 1 : 1;
    // The next K tile's walk (mb2::product_k): A and B in turn. The unpack and the math thread each count their own,
    // in step: both make the same calls in the same order.
    uint32_t walk = 0;

    DataflowBuffer rows(dfb::cb_window_rows);
    DataflowBuffer weight(dfb::cb_weight);
    DataflowBuffer out(dfb::cb_out_tiles);
#ifdef CONV2D_HAS_BIAS
    DataflowBuffer bias(dfb::cb_bias);
#endif
    const uint32_t s_wt = weight.get_consumer_stride_tiles();
#ifdef CONV2D_W_ONLY
    DataflowBuffer weight_hi(dfb::cb_weight_hi);
    const uint32_t s_wt_hi = weight_hi.get_consumer_stride_tiles();
#endif

    // Matmul maps in0 (the windows) to SrcB and in1 (the weight) to SrcA.
    compute_kernel_hw_startup<SrcOrder::Reverse>(dfb::cb_window_rows, dfb::cb_weight, dfb::cb_out_tiles);
    // The packer aims at the output for the whole kernel: no tilize packs here, every pack is an output tile.
    pack_reconfig_data_format(dfb::cb_out_tiles);
    pack_init(dfb::cb_out_tiles);
    if constexpr (activation == ACT_RELU) {
        out_relu(true);  // the packer's ReLU, never turned off
    }
    // The product is set up once for the kernel, on the unpackers' formats of the startup above (and again where a
    // unit's high K tiles re-aimed the weight's unpacker, below): the bias broadcast runs under it.
    mm_tilize_in0_init(dfb::cb_window_rows, dfb::cb_weight, window_row_pitch<entry_tiles>());
#ifdef CONV2D_HAS_BIAS
    mm_tilize_in0_bcast_row_init(dfb::cb_window_rows, dfb::cb_weight, dfb::cb_bias);
#endif

    uint32_t q = 0, landed = 0;  // the wave's shares waited for (unit 0)
    for (uint32_t u = 0; u < num_rounds; ++u) {
#ifdef CONV2D_HAS_BIAS
        if (u == 0) {
            bias.wait_front(N_b);
        }
#endif
        tile_regs_acquire();
#ifdef CONV2D_W_ONLY
        if (u != 0) {  // the unit before ended on the slice's high ring: the unpackers back at cb_weight
            mm_tilize_in0_init(dfb::cb_window_rows, dfb::cb_weight, window_row_pitch<entry_tiles>());
        }
#endif
#ifdef CONV2D_HAS_BIAS
        // The bias row broadcast down the 32 rows of every accumulator: an exact copy, onto which the product adds.
        // A channel tile's bias is loaded once for the accumulators of both tile-rows, and the product's set-up stays
        // as it is: the window's unpacker reads the bias in between.
        mm_tilize_in0_bcast_row_begin(dfb::cb_bias);
        for (uint32_t d = 0; d < N_b; ++d) {
            mm_tilize_in0_bcast_row(dfb::cb_bias, d, d, N_b, M_b);
        }
        mm_tilize_in0_bcast_row_end(dfb::cb_window_rows);
#endif
        // Where the unit's weight lies, taken once a unit (the tap's entries once a tap) and not once a K tile, as in
        // the one-entry unit: the weight ring in use (its front, its stride, the K tile of its first
        // tile). The ring cursors move with the pops alone: the window's after a tap, the weight's at the kernel's end.
        uint32_t w_cb = dfb::cb_weight, w_stride = s_wt, w_k0 = 0;
        uint32_t w_cur = mm_tilize_in0_in1_front(dfb::cb_weight);
        for (uint32_t e = 0; e < row_entries; ++e) {
            unpack_wait_front_stream(dfb::cb_window_rows, M_b);  // tap e of both tile-rows
            // the tap's pair: this NEO's front entry and its next one, in L1 rows one tile wide
            const uint32_t tap0 = mm_tilize_in0_front_row(dfb::cb_window_rows, 0);
            const uint32_t tap1 = mm_tilize_in0_front_row(dfb::cb_window_rows, 1);
            for (uint32_t c = 0; c < entry_tiles; ++c) {
                const uint32_t k = e * entry_tiles + c;
                if (u == 0 && (k + 1) * N_b > landed) {  // the wave's share holding weight tile-row k
                    // cb_weight is not waited for in full yet: a wait once it is adds nothing, and with only
                    // cb_weight_hi unpacked after it (the high K tiles) would leave its pop unordered (TEN-4746)
                    const bool lo_open = landed < T_lo;
                    while ((q + 1) * T / S < (k + 1) * N_b) {
                        ++q;
                    }
                    landed = (q + 1) * T / S;
                    if (lo_open) {
                        unpack_wait_front_stream(dfb::cb_weight, landed < T_lo ? landed : T_lo);
                    }
#ifdef CONV2D_W_ONLY
                    if (landed > T_lo) {
                        unpack_wait_front_stream(dfb::cb_weight_hi, landed - T_lo);
                    }
#endif
                }
#ifdef CONV2D_W_ONLY
                if (k == KW_lo) {  // the slice's high ring: the unpackers re-aimed at it
                    mm_tilize_in0_init(dfb::cb_window_rows, dfb::cb_weight_hi, window_row_pitch<entry_tiles>());
                    w_cb = dfb::cb_weight_hi;
                    w_cur = mm_tilize_in0_in1_front(dfb::cb_weight_hi);
                    w_stride = s_wt_hi;
                    w_k0 = KW_lo;
                }
#endif
                for (uint32_t rp = 0; rp < reps; ++rp) {
                    mb2::product_k<N_b>(walk, tap0 + c, tap1 + c, w_cb, w_cur + (k - w_k0) * N_b * w_stride, w_stride);
                    walk ^= 1;
                }
            }
            rows.pop_front(M_b);
        }
        tile_regs_commit();
#if defined(CONV2D_OUT_SHADOW)
        // the borrowed output (g_n > 1): the unit's block, M_b tile-rows across the whole C_out; this NEO's N_b columns
        // at col_start
        {
            constexpr uint32_t N_t = get_arg(args::n_tiles);
            const uint32_t col_start = get_arg(args::col_start);
            out.reserve_back(M_b * N_t);
            tile_regs_wait();
            for (uint32_t i = 0; i < M_b; ++i) {
                for (uint32_t d = 0; d < N_b; ++d) {
                    pack_tile<true>(i * N_b + d, dfb::cb_out_tiles, i * N_t + col_start + d);
                }
            }
            tile_regs_release();
            out.push_back(M_b * N_t);
        }
#elif defined(CONV2D_OUT_BLOCKED) && !defined(CONV2D_OUT_UNIT)
        // cb_out_tiles BLOCKED by subblock (output in L1, g_n > 1): one block a tile-row (N_sub = N_b tiles), in the
        // writer's order (round, tile-row, NEO).
        tile_regs_wait();
        for (uint32_t i = 0; i < M_b; ++i) {
            out.reserve_back(N_b);
            for (uint32_t d = 0; d < N_b; ++d) {
                pack_tile(i * N_b + d, dfb::cb_out_tiles);
            }
            out.push_back(N_b);
        }
        tile_regs_release();
#else
        // the unit at once: STRIDED tiles (output in DRAM), or one block a unit of the borrowed shard (g_n = 1)
        out.reserve_back(blk);
        tile_regs_wait();
        for (uint32_t d = 0; d < blk; ++d) {  // tile-row major: the writer's order (i, d), the shard's order
            pack_tile(d, dfb::cb_out_tiles);
        }
        tile_regs_release();
        out.push_back(blk);
#endif
    }
#ifdef CONV2D_WMC_PADS
    // A pad (no rounds: it only receives the wave) waits for the resident rings like any member and frees them below.
    if (num_rounds == 0) {
        weight.wait_front(T_lo);
#ifdef CONV2D_W_ONLY
        weight_hi.wait_front(T - T_lo);
#endif
#ifdef CONV2D_HAS_BIAS
        bias.wait_front(N_b);
#endif
        // Nothing unpacks these entries here: dummy_unpack orders each pop after its wait (TEN-4746: a pop that
        // follows its wait with no unpack of the buffer in between may retire tiles the wait has not seen land).
        dummy_unpack(dfb::cb_weight);
#ifdef CONV2D_W_ONLY
        dummy_unpack(dfb::cb_weight_hi);
#endif
#ifdef CONV2D_HAS_BIAS
        dummy_unpack(dfb::cb_bias);
#endif
    }
    {
#else
    if (num_rounds != 0) {
#endif
        weight.pop_front(T_lo);
#ifdef CONV2D_W_ONLY
        weight_hi.pop_front(T - T_lo);
#endif
#ifdef CONV2D_HAS_BIAS
        bias.pop_front(N_b);
#endif
    }
}
#else
void kernel_main() {
    constexpr uint32_t M_b = get_arg(args::unit_tile_rows);
    constexpr uint32_t row_entries = get_arg(args::row_entries);  // entries a tile-row: taps, or 1 (DENSE)
    constexpr uint32_t entry_tiles = get_arg(args::entry_tiles);  // the tilize block: C_in_t, or K_t (DENSE)
    constexpr uint32_t K_t = get_arg(args::k_tiles);
    static_assert(K_t == row_entries * entry_tiles, "a tile-row's window is its entries' tiles");
    constexpr uint32_t N_b = get_arg(args::n_block_tiles);
    constexpr uint32_t N_sub = get_arg(args::n_subblock_tiles);
    static_assert(N_b % N_sub == 0, "a unit's channel tiles are whole subblocks");
    static_assert(N_sub <= compute_kernel_lib::DEST_AUTO_LIMIT, "a subblock's accumulators must fit DEST");
    constexpr uint32_t num_sub = N_b / N_sub;
    constexpr uint32_t activation = get_arg(args::activation);
    static_assert(activation <= ACT_RELU, "unknown activation code");
    constexpr bool pack_relu = activation == ACT_RELU;
#ifdef CONV2D_OUT_SHADOW
    constexpr uint32_t N_t = get_arg(args::n_tiles);  // a block of the borrowed output spans the whole C_out
    const uint32_t col_start = get_arg(args::col_start);
#endif
    constexpr uint32_t tag_threads = get_arg(args::tag_threads);
    // The K split (k_ring_split_tiles): taps [0, taps_lo) of a tile-row in cb_window_tiles (K_lo tiles), the rest in
    // cb_window_tiles_hi (K_hi tiles); the weight slice likewise in cb_weight / cb_weight_hi. K_hi = 0: one ring each.
    constexpr uint32_t K_lo = get_arg(args::k_lo_tiles);
    constexpr uint32_t K_hi = K_t - K_lo;
    static_assert(K_lo % entry_tiles == 0 && K_lo != 0, "the split is at an entry boundary");
    constexpr uint32_t entries_lo = K_lo / entry_tiles;
    constexpr uint32_t entries_hi = row_entries - entries_lo;
    constexpr uint32_t unit_tiles = M_b * K_lo;     // cb_window_tiles tiles of a unit
    constexpr uint32_t unit_tiles_hi = M_b * K_hi;  // cb_window_tiles_hi tiles of a unit
#ifndef CONV2D_SPLIT_K
    static_assert(K_hi == 0, "the high rings exist with the K split only");
#endif
#ifdef CONV2D_W_ONLY
    constexpr uint32_t KW_lo = get_arg(args::kw_lo_tiles);  // K tiles of cb_weight; the rest in cb_weight_hi
    constexpr uint32_t KW_hi = K_t - KW_lo;
    static_assert(KW_lo != 0 && KW_hi != 0, "the weight's own split cuts K");
#endif

    const uint32_t num_rounds = get_arg(args::num_rounds);
    const uint32_t neo = get_my_thread_id();
    const uint32_t reps = tag_threads ? neo + 1 : 1;

    DataflowBuffer rows(dfb::cb_window_rows);
    DataflowBuffer tiles(dfb::cb_window_tiles);
    DataflowBuffer weight(dfb::cb_weight);
    DataflowBuffer out(dfb::cb_out_tiles);
#ifdef CONV2D_HAS_BIAS
    DataflowBuffer bias(dfb::cb_bias);
#endif
    const uint32_t s_win = tiles.get_consumer_stride_tiles();
    const uint32_t s_wt = weight.get_consumer_stride_tiles();
#ifdef CONV2D_SPLIT_K
    DataflowBuffer tiles_hi(dfb::cb_window_tiles_hi);
    DataflowBuffer weight_hi(dfb::cb_weight_hi);
    const uint32_t s_win_hi = tiles_hi.get_consumer_stride_tiles();
    const uint32_t s_wt_hi = weight_hi.get_consumer_stride_tiles();
#endif
#ifdef CONV2D_W_ONLY
    DataflowBuffer weight_hi(dfb::cb_weight_hi);
    const uint32_t s_wt_hi = weight_hi.get_consumer_stride_tiles();
#endif

    // Matmul maps in0 (the windows) to SrcB and in1 (the weight) to SrcA.
    compute_kernel_hw_startup<SrcOrder::Reverse>(dfb::cb_window_tiles, dfb::cb_weight, dfb::cb_out_tiles);

#ifdef CONV2D_UNBAND
    // --- untilize_band (UNBAND, a TILE input): this NEO's band_rows tile-rows of the cluster's band (in_c_tiles
    // tiles each, from its reader thread through cb_band_tiles) into cb_band_rows, one block of 32 row-major sticks
    // a tile-row; the readers gather the windows from there. Before the first unit: every unit's windows may read
    // any row of the band. ---
    {
        constexpr uint32_t in_c_tiles = get_arg(args::in_c_tiles);
        const uint32_t band_rows_n = get_arg(args::band_rows);
        if (band_rows_n != 0) {
            DataflowBuffer band_tiles(dfb::cb_band_tiles);
            DataflowBuffer band_rows(dfb::cb_band_rows);
            compute_kernel_lib::untilize<in_c_tiles, dfb::cb_band_tiles, dfb::cb_band_rows>(
                band_tiles, band_rows, band_rows_n);
        }
    }
#endif

#ifdef CONV2D_WMC_SUB
    // --- WMC wave, a unit of several subblocks (CONV2D_WMC_SUB): the slice N-subblock-major ---
    // Subblock s's K x N_sub tiles lie together in their ring, K-major inside it (each ring so with a K split), and
    // the wave delivers the slice in that order (its tiles [0, SL_T_lo) are cb_weight, the rest cb_weight_hi; share q
    // is its tiles [q * T / S, (q + 1) * T / S), the host's split, pushed whole). wait_slice(need): the slice's tiles
    // [0, need) have landed; the share holding tile need - 1 is waited for once, so unit 0 makes one wait a share.
    constexpr uint32_t SL_T = K_t * N_b;
#ifdef CONV2D_W_ONLY
    constexpr uint32_t KR_lo = KW_lo;  // K tiles of cb_weight
#else
    constexpr uint32_t KR_lo = K_lo;
#endif
    constexpr uint32_t SL_T_lo = KR_lo * N_b;
    const uint32_t wmc_S = get_arg(args::wmc_shares);
    uint32_t wmc_q = 0, wmc_landed = 0;
    auto wait_slice = [&](uint32_t need) __attribute__((always_inline)) {
        if (need > wmc_landed) {
            const bool lo_open = wmc_landed < SL_T_lo;  // cb_weight is not waited for in full yet
            while ((wmc_q + 1) * SL_T / wmc_S < need) {
                ++wmc_q;
            }
            wmc_landed = (wmc_q + 1) * SL_T / wmc_S;
            if (lo_open) {
                weight.wait_front(wmc_landed < SL_T_lo ? wmc_landed : SL_T_lo);
            }
#if defined(CONV2D_SPLIT_K) || defined(CONV2D_W_ONLY)
            if (wmc_landed > SL_T_lo) {
                weight_hi.wait_front(wmc_landed - SL_T_lo);
            }
#endif
        }
    };
#endif

    for (uint32_t u = 0; u < num_rounds; ++u) {
        // --- tilize_window_block: one entry (one tap of one tile-row) a call, one init/uninit per ring run ---
#ifdef CONV2D_SPLIT_K
        for (uint32_t i = 0; i < M_b; ++i) {
            tilize_entries<entry_tiles, dfb::cb_window_tiles>(rows, tiles, entries_lo);
            tilize_entries<entry_tiles, dfb::cb_window_tiles_hi>(rows, tiles_hi, entries_hi);
        }
#else
#ifdef CONV2D_FUSED_TILIZE
        if (u != 0)  // the progressive unit 0 tilizes in its product's unpack
#endif
            tilize_entries<entry_tiles, dfb::cb_window_tiles>(rows, tiles, M_b * row_entries);
#endif

#ifdef CONV2D_WMC_PROGRESSIVE
#ifdef CONV2D_FUSED_TILIZE
        // --- WMC wave: unit 0's product k-outer, each weight tile-row waited for as the shares land (one tile-row,
        // one subblock: the N_b accumulators stay in DEST across the whole K), each window entry as the readers push
        // it, tilized by the product's own unpack (no cb_window_tiles) ---
        if (u == 0) {
            static_assert(M_b == 1 && num_sub == 1 && K_hi == 0, "progressive unit 0: one tile-row, one subblock");
#ifdef CONV2D_HAS_BIAS
            bias.wait_front(N_b);
#endif
            // The packer: aimed at cb_out_tiles (an UNBAND untilize may have aimed it elsewhere).
            pack_reconfig_data_format(dfb::cb_out_tiles);
            pack_init(dfb::cb_out_tiles);
            tile_regs_acquire();
#ifdef CONV2D_HAS_BIAS
            unary_bcast_init<BroadcastType::ROW>(dfb::cb_bias);
            for (uint32_t d = 0; d < N_sub; ++d) {
                unary_bcast<BroadcastType::ROW>(dfb::cb_bias, d, d);
            }
#endif
            reconfig_data_format<SrcOrder::Reverse>(dfb::cb_window_rows, dfb::cb_weight);
            mm_tilize_in0_init(dfb::cb_window_rows, dfb::cb_weight, window_row_pitch<entry_tiles>());
            // The weight ring's front, taken once (its cursor does not move before the unit's pop).
            const uint32_t w0 = mm_tilize_in0_in1_front(dfb::cb_weight);
#ifdef CONV2D_W_ONLY
            uint32_t w0_hi = 0;
#endif
            // The wave's shares: share q is slice tiles [q * T / S, (q + 1) * T / S) (the host's split), pushed whole;
            // wait at share boundaries only (one wait a share, not a tile-row). With the weight's own split the
            // slice's tiles [0, T_lo) are in cb_weight, the rest in cb_weight_hi: the weight reader pushes each ring
            // up to every share's end, so a share that straddles the cut is waited for on both rings.
            constexpr uint32_t T = K_t * N_b;
#ifdef CONV2D_W_ONLY
            constexpr uint32_t T_lo = KW_lo * N_b;
#else
            constexpr uint32_t T_lo = T;
#endif
            const uint32_t S = get_arg(args::wmc_shares);
            uint32_t q = 0, landed = 0;
            for (uint32_t e = 0; e < row_entries; ++e) {
                rows.wait_front(1);
                const uint32_t row0 = mm_tilize_in0_front_row(dfb::cb_window_rows);  // the entry's tile column 0
                for (uint32_t c = 0; c < entry_tiles; ++c) {
                    const uint32_t k = e * entry_tiles + c;
                    if ((k + 1) * N_b > landed) {
                        // cb_weight is not waited for in full yet: a wait once it is adds nothing, and with only
                        // cb_weight_hi unpacked after it (the high K tiles) would leave its pop unordered (TEN-4746)
                        const bool lo_open = landed < T_lo;
                        while ((q + 1) * T / S < (k + 1) * N_b) {
                            ++q;
                        }
                        landed = (q + 1) * T / S;
                        if (lo_open) {
                            weight.wait_front(landed < T_lo ? landed : T_lo);
                        }
#ifdef CONV2D_W_ONLY
                        if (landed > T_lo) {
                            weight_hi.wait_front(landed - T_lo);
                        }
#endif
                    }
#ifdef CONV2D_W_ONLY
                    if (k == KW_lo) {  // the slice's high ring: the unpackers re-aimed at it
                        mm_tilize_in0_init(dfb::cb_window_rows, dfb::cb_weight_hi, window_row_pitch<entry_tiles>());
                        w0_hi = mm_tilize_in0_in1_front(dfb::cb_weight_hi);
                    }
                    const bool hi = k >= KW_lo;
#endif
                    for (uint32_t r = 0; r < reps; ++r) {
#ifdef CONV2D_W_ONLY
                        if (hi) {
                            k_tile_block<N_b>(
                                dfb::cb_weight_hi, row0 + c, w0_hi + (k - KW_lo) * N_b * s_wt_hi, s_wt_hi);
                        } else
#endif
                        {
                            k_tile_block<N_b>(dfb::cb_weight, row0 + c, w0 + k * N_b * s_wt, s_wt);
                        }
                    }
                }
                rows.pop_front(1);
            }
            tile_regs_commit();
            if constexpr (pack_relu) {
                out_relu(true);
            }
#ifdef CONV2D_OUT_SHADOW
            // the borrowed output (g_n > 1): the unit's block, one tile-row across the whole C_out, N_b at col_start
            out.reserve_back(N_t);
            tile_regs_wait();
            for (uint32_t d = 0; d < N_sub; ++d) {
                pack_tile<true>(d, dfb::cb_out_tiles, col_start + d);
            }
            tile_regs_release();
            out.push_back(N_t);
#else
            out.reserve_back(N_sub);
            tile_regs_wait();
            for (uint32_t d = 0; d < N_sub; ++d) {
                pack_tile(d, dfb::cb_out_tiles);
            }
            tile_regs_release();
            out.push_back(N_sub);
#endif
            if constexpr (pack_relu) {
                if (u + 1 < num_rounds) {
                    out_relu(false);
                }
            }
            continue;
        }
#else  // a window of one entry: nothing for the fused unpack to overlap, so unit 0 is tilized like the others
       // --- WMC wave: unit 0's product k-outer, each weight tile-row waited for as the shares land (one tile-row,
       // one subblock: the N_b accumulators stay in DEST across the whole K) ---
        if (u == 0) {
            static_assert(M_b == 1 && num_sub == 1 && K_hi == 0, "progressive unit 0: one tile-row, one subblock");
#ifdef CONV2D_HAS_BIAS
            bias.wait_front(N_b);
#endif
            tiles.wait_front(unit_tiles);
            pack_reconfig_data_format(dfb::cb_out_tiles);
            pack_init(dfb::cb_out_tiles);
            tile_regs_acquire();
#ifdef CONV2D_HAS_BIAS
            unary_bcast_init<BroadcastType::ROW>(dfb::cb_bias);
            for (uint32_t d = 0; d < N_sub; ++d) {
                unary_bcast<BroadcastType::ROW>(dfb::cb_bias, d, d);
            }
#endif
            reconfig_data_format<SrcOrder::Reverse>(dfb::cb_window_tiles, dfb::cb_weight);
            matmul_init(dfb::cb_window_tiles, dfb::cb_weight, 0);
            // The wave's shares: share q is slice tiles [q * T / S, (q + 1) * T / S) (the host's split), pushed whole;
            // wait at share boundaries only (one wait a share, not a tile-row).
#ifdef CONV2D_W_ONLY
            // The slice's tiles [0, T_lo) in cb_weight, the rest in cb_weight_hi: the weight reader pushes each ring
            // up to every share's end, so a share that straddles the cut is waited for on both rings.
            constexpr uint32_t T = K_t * N_b;
            constexpr uint32_t T_lo = KW_lo * N_b;
            const uint32_t S = get_arg(args::wmc_shares);
            uint32_t q = 0, landed = 0;
            for (uint32_t k = 0; k < KW_lo; ++k) {
                if ((k + 1) * N_b > landed) {
                    while ((q + 1) * T / S < (k + 1) * N_b) {
                        ++q;
                    }
                    landed = (q + 1) * T / S;
                    weight.wait_front(landed < T_lo ? landed : T_lo);
                }
                for (uint32_t d = 0; d < N_sub; ++d) {
                    for (uint32_t r = 0; r < reps; ++r) {
                        matmul_tiles(dfb::cb_window_tiles, dfb::cb_weight, k * s_win, (k * N_b + d) * s_wt, d);
                    }
                }
            }
            mm_uninit(dfb::cb_window_tiles, dfb::cb_weight);
            matmul_init(dfb::cb_window_tiles, dfb::cb_weight_hi, 0);
            if (landed > T_lo) {
                weight_hi.wait_front(landed - T_lo);
            }
            for (uint32_t k = KW_lo; k < K_t; ++k) {
                if ((k + 1) * N_b > landed) {
                    while ((q + 1) * T / S < (k + 1) * N_b) {
                        ++q;
                    }
                    landed = (q + 1) * T / S;
                    weight_hi.wait_front(landed - T_lo);
                }
                for (uint32_t d = 0; d < N_sub; ++d) {
                    for (uint32_t r = 0; r < reps; ++r) {
                        matmul_tiles(
                            dfb::cb_window_tiles, dfb::cb_weight_hi, k * s_win, ((k - KW_lo) * N_b + d) * s_wt_hi, d);
                    }
                }
            }
            mm_uninit(dfb::cb_window_tiles, dfb::cb_weight_hi);
#else
            constexpr uint32_t T = K_lo * N_b;
            const uint32_t S = get_arg(args::wmc_shares);
            uint32_t q = 0, landed = 0;
            for (uint32_t k = 0; k < K_lo; ++k) {
                if ((k + 1) * N_b > landed) {
                    while ((q + 1) * T / S < (k + 1) * N_b) {
                        ++q;
                    }
                    landed = (q + 1) * T / S;
                    weight.wait_front(landed);
                }
                for (uint32_t d = 0; d < N_sub; ++d) {
                    for (uint32_t r = 0; r < reps; ++r) {
                        matmul_tiles(dfb::cb_window_tiles, dfb::cb_weight, k * s_win, (k * N_b + d) * s_wt, d);
                    }
                }
            }
            mm_uninit(dfb::cb_window_tiles, dfb::cb_weight);
#endif
            tile_regs_commit();
            if constexpr (pack_relu) {
                out_relu(true);
            }
#ifdef CONV2D_OUT_SHADOW
            // the borrowed output (g_n > 1): the unit's block, one tile-row across the whole C_out, N_b at col_start
            out.reserve_back(N_t);
            tile_regs_wait();
            for (uint32_t d = 0; d < N_sub; ++d) {
                pack_tile<true>(d, dfb::cb_out_tiles, col_start + d);
            }
            tile_regs_release();
            out.push_back(N_t);
#else
            out.reserve_back(N_sub);
            tile_regs_wait();
            for (uint32_t d = 0; d < N_sub; ++d) {
                pack_tile(d, dfb::cb_out_tiles);
            }
            tile_regs_release();
            out.push_back(N_sub);
#endif
            if constexpr (pack_relu) {
                if (u + 1 < num_rounds) {
                    out_relu(false);
                }
            }
            tiles.pop_front(unit_tiles);
            continue;
        }
#endif
#endif
        // --- wait_weight_slice: once; unit 0's gather and tilize ran under the slice's DRAM read ---
        if (u == 0) {
#ifndef CONV2D_WMC_SUB  // with it the slice is waited for share by share inside unit 0's product (wait_slice)
#ifdef CONV2D_W_ONLY
            weight.wait_front(KW_lo * N_b);
            weight_hi.wait_front(KW_hi * N_b);
#else
            weight.wait_front(K_lo * N_b);
#endif
#ifdef CONV2D_SPLIT_K
            weight_hi.wait_front(K_hi * N_b);
#endif
#endif
#ifdef CONV2D_HAS_BIAS
            bias.wait_front(N_b);
#endif
        }

        // --- product_block ---
        tiles.wait_front(unit_tiles);
#ifdef CONV2D_SPLIT_K
        tiles_hi.wait_front(unit_tiles_hi);
#endif
        pack_reconfig_data_format(dfb::cb_out_tiles);
        pack_init(dfb::cb_out_tiles);
#if defined(CONV2D_OUT_SHADOW)
        out.reserve_back(M_b * N_t);  // the unit's block of the borrowed output, across the whole C_out
#elif defined(CONV2D_OUT_UNIT)
        out.reserve_back(M_b * N_b);
#endif
        for (uint32_t i = 0; i < M_b; ++i) {
            for (uint32_t s = 0; s < num_sub; ++s) {
                const uint32_t col0 = s * N_sub;
                tile_regs_acquire();
#ifdef CONV2D_HAS_BIAS
                // The bias row broadcast down the 32 rows: an exact copy, onto which the product accumulates.
                unary_bcast_init<BroadcastType::ROW>(dfb::cb_bias);
                for (uint32_t d = 0; d < N_sub; ++d) {
                    unary_bcast<BroadcastType::ROW>(dfb::cb_bias, col0 + d, d);
                }
#endif
                // The preload reprogrammed the unpacker and the math engine: back to the matmul.
                reconfig_data_format<SrcOrder::Reverse>(dfb::cb_window_tiles, dfb::cb_weight);
                matmul_init(dfb::cb_window_tiles, dfb::cb_weight, 0);
#ifdef CONV2D_WMC_SUB
                // the slice N-subblock-major, k-outer: K tile k of subblock s is slots [row, row + N_sub) of cb_weight
                for (uint32_t k = 0; k < KR_lo; ++k) {
                    const uint32_t row = (s * KR_lo + k) * N_sub;
                    if (u == 0) {
                        wait_slice(row + N_sub);
                    }
                    const uint32_t a_index = (i * K_lo + k) * s_win;
                    for (uint32_t d = 0; d < N_sub; ++d) {
                        for (uint32_t r = 0; r < reps; ++r) {
                            matmul_tiles(dfb::cb_window_tiles, dfb::cb_weight, a_index, (row + d) * s_wt, d);
                        }
                    }
                }
#else
                for (uint32_t d = 0; d < N_sub; ++d) {
#ifdef CONV2D_W_ONLY
                    for (uint32_t k = 0; k < KW_lo; ++k) {  // the low loop stops at the weight's cut
#else
                    for (uint32_t k = 0; k < K_lo; ++k) {
#endif
                        const uint32_t a_index = (i * K_lo + k) * s_win;
                        const uint32_t b_index = (k * N_b + col0 + d) * s_wt;
                        for (uint32_t r = 0; r < reps; ++r) {
                            matmul_tiles(dfb::cb_window_tiles, dfb::cb_weight, a_index, b_index, d);
                        }
                    }
                }
#endif
#ifdef CONV2D_SPLIT_K
                // The rest of K onto the same accumulators. The matmul init programs each operand's buffer
                // descriptor (its ring's base), so the high pair takes an init of its own.
                mm_uninit(dfb::cb_window_tiles, dfb::cb_weight);
                matmul_init(dfb::cb_window_tiles_hi, dfb::cb_weight_hi, 0);
#ifdef CONV2D_WMC_SUB
                for (uint32_t k = 0; k < K_hi; ++k) {  // slots [row, row + N_sub) of cb_weight_hi
                    const uint32_t row = (s * K_hi + k) * N_sub;
                    if (u == 0) {
                        wait_slice(SL_T_lo + row + N_sub);
                    }
                    const uint32_t a_index = (i * K_hi + k) * s_win_hi;
                    for (uint32_t d = 0; d < N_sub; ++d) {
                        for (uint32_t r = 0; r < reps; ++r) {
                            matmul_tiles(dfb::cb_window_tiles_hi, dfb::cb_weight_hi, a_index, (row + d) * s_wt_hi, d);
                        }
                    }
                }
#else
                for (uint32_t d = 0; d < N_sub; ++d) {
                    for (uint32_t k = 0; k < K_hi; ++k) {
                        const uint32_t a_index = (i * K_hi + k) * s_win_hi;
                        const uint32_t b_index = (k * N_b + col0 + d) * s_wt_hi;
                        for (uint32_t r = 0; r < reps; ++r) {
                            matmul_tiles(dfb::cb_window_tiles_hi, dfb::cb_weight_hi, a_index, b_index, d);
                        }
                    }
                }
#endif
                mm_uninit(dfb::cb_window_tiles_hi, dfb::cb_weight_hi);
#elif defined(CONV2D_W_ONLY)
                // The window in one ring, the slice in two: the rest of K onto the same accumulators, the window at its
                // absolute K tile, the weight from cb_weight_hi (its own init: the operand's ring base).
                mm_uninit(dfb::cb_window_tiles, dfb::cb_weight);
                matmul_init(dfb::cb_window_tiles, dfb::cb_weight_hi, 0);
#ifdef CONV2D_WMC_SUB
                for (uint32_t k = KW_lo; k < K_t; ++k) {  // slots [row, row + N_sub) of cb_weight_hi
                    const uint32_t row = (s * KW_hi + k - KW_lo) * N_sub;
                    if (u == 0) {
                        wait_slice(SL_T_lo + row + N_sub);
                    }
                    const uint32_t a_index = (i * K_lo + k) * s_win;
                    for (uint32_t d = 0; d < N_sub; ++d) {
                        for (uint32_t r = 0; r < reps; ++r) {
                            matmul_tiles(dfb::cb_window_tiles, dfb::cb_weight_hi, a_index, (row + d) * s_wt_hi, d);
                        }
                    }
                }
#else
                for (uint32_t d = 0; d < N_sub; ++d) {
                    for (uint32_t k = KW_lo; k < K_t; ++k) {
                        const uint32_t a_index = (i * K_lo + k) * s_win;
                        const uint32_t b_index = ((k - KW_lo) * N_b + col0 + d) * s_wt_hi;
                        for (uint32_t r = 0; r < reps; ++r) {
                            matmul_tiles(dfb::cb_window_tiles, dfb::cb_weight_hi, a_index, b_index, d);
                        }
                    }
                }
#endif
                mm_uninit(dfb::cb_window_tiles, dfb::cb_weight_hi);
#else
                mm_uninit(dfb::cb_window_tiles, dfb::cb_weight);
#endif
                tile_regs_commit();
                if constexpr (pack_relu) {
                    if (i == 0 && s == 0) {
                        out_relu(true);
                    }
                }
#if defined(CONV2D_OUT_SHADOW)
                tile_regs_wait();
                for (uint32_t d = 0; d < N_sub; ++d) {
                    pack_tile<true>(d, dfb::cb_out_tiles, i * N_t + col_start + col0 + d);
                }
                tile_regs_release();
#elif defined(CONV2D_OUT_UNIT)
                tile_regs_wait();
                for (uint32_t d = 0; d < N_sub; ++d) {
                    pack_tile<true>(d, dfb::cb_out_tiles, i * N_b + col0 + d);
                }
                tile_regs_release();
#else
                out.reserve_back(N_sub);
                tile_regs_wait();
                for (uint32_t d = 0; d < N_sub; ++d) {
                    pack_tile(d, dfb::cb_out_tiles);
                }
                tile_regs_release();
                out.push_back(N_sub);
#endif
                if constexpr (pack_relu) {
                    if (i + 1 == M_b && s + 1 == num_sub && u + 1 < num_rounds) {
                        out_relu(false);
                    }
                }
            }
        }
#if defined(CONV2D_OUT_SHADOW)
        out.push_back(M_b * N_t);
#elif defined(CONV2D_OUT_UNIT)
        out.push_back(M_b * N_b);
#endif
        tiles.pop_front(unit_tiles);
#ifdef CONV2D_SPLIT_K
        tiles_hi.pop_front(unit_tiles_hi);
#endif
    }
#ifdef CONV2D_WMC_PADS
    // A pad (wmc_pad_groups: a core with no rounds that only receives the wave) waits for the resident rings like any
    // member and frees them below: a ring left holding entries at the program's end keeps the cluster from finishing.
    if (num_rounds == 0) {
#ifdef CONV2D_W_ONLY
        weight.wait_front(KW_lo * N_b);
        weight_hi.wait_front(KW_hi * N_b);
#else
        weight.wait_front(K_lo * N_b);
#endif
#ifdef CONV2D_SPLIT_K
        weight_hi.wait_front(K_hi * N_b);
#endif
#ifdef CONV2D_HAS_BIAS
        bias.wait_front(N_b);
#endif
        // Nothing unpacks these entries here: dummy_unpack orders each pop after its wait (TEN-4746: a pop that
        // follows its wait with no unpack of the buffer in between may retire tiles the wait has not seen land).
        dummy_unpack(dfb::cb_weight);
#if defined(CONV2D_W_ONLY) || defined(CONV2D_SPLIT_K)
        dummy_unpack(dfb::cb_weight_hi);
#endif
#ifdef CONV2D_HAS_BIAS
        dummy_unpack(dfb::cb_bias);
#endif
    }
    {
#else
    if (num_rounds != 0) {
#endif
#ifdef CONV2D_W_ONLY
        weight.pop_front(KW_lo * N_b);
        weight_hi.pop_front(KW_hi * N_b);
#else
        weight.pop_front(K_lo * N_b);
#endif
#ifdef CONV2D_SPLIT_K
        weight_hi.pop_front(K_hi * N_b);
#endif
#ifdef CONV2D_HAS_BIAS
        bias.pop_front(N_b);
#endif
    }
}
#endif  // CONV2D_MB2

// SPDX-FileCopyrightText: (c) 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_layer_norm compute kernel, regimes `row_resident` and `width_split_combine`.
//
// A block is this_block_height tile-rows x block_width_tiles tiles, resident in L1. Per block (op_design.md,
// Block schedule), every operation is one kernel-lib helper call over the whole block:
//
//   row_mean_block          mean  = sum(s) / W                 cb_input_tiles (kept)  -> cb_row_stat (16-bit DEST)
//                                                                                        | cb_row_mean (fp32 DEST)
//   split_block             fp32 DEST only, see below          cb_row_mean            -> cb_row_stat, cb_row_mean_lo
//   center_block            c     = s - mean (padding zeroed)  cb_input_tiles (drain) -> cb_centered
//   square_accumulate_block sq    = sum over tiles of c*c      cb_centered (kept)     -> cb_row_scratch
//   row_variance_block      rstd  = rsqrt(sum(sq)/W + eps)     cb_row_scratch         -> cb_row_stat
//   expand_rstd_block       rstd as full tiles                 cb_row_stat            -> cb_row_scratch
//   normalize_block         y = ((c * w) * rstd) + b           cb_centered (drain)    -> cb_output_tiles
//
// Fixed evaluation order: c = s - mean; var = sum(c*c) / W; rstd = rsqrt(var + eps); y = ((c*w)*rstd) + b.
// With affine_round_trip (the plan's choice when a bias is present) normalize_block runs that order as plain FPU
// passes in place in cb_centered and reads rstd from the statistic itself; expand_rstd_block does not run then.
// With affine_fused (the plan's choice when the expanded bias fits L1) the same FPU operations run as ONE pass
// whose intermediates stay in DEST (DEST-reuse multiply and add), so the output streams from the first tile:
//
//   expand_bias_block       b as full tiles, once per kernel   cb_bias (drain)        -> cb_bias_expanded
//
// (a DEST-reuse operand takes no broadcast). With bias_expand_early it runs before the first block, in the
// shadow of the input read (the writer RISC loaded the operands at kernel start); otherwise in front of the
// first normalize_block.
//
// width_split_combine (sharded input): the core holds a width slice of its tile-rows -- its own shard, which
// backs cb_input_tiles, as the output shard backs cb_output_tiles (row pitch input_row_stride; a ragged last
// shard has fewer valid tiles per row than the pitch). The same block operations run on the slice; the two
// statistics become shares (divided by the FULL width W) that the group's root adds:
//
//   row_mean_block          share of the mean                  cb_input_tiles (kept)  -> cb_partial (16-bit DEST)
//                                                                                        | cb_partial_exact
//   split_block             fp32 DEST: share -> hi + lo        cb_partial_exact       -> cb_partial
//   combine_block  (root)   mean = sum of the shares           cb_gather              -> cb_combined
//       ... the combine kernel multicasts it into cb_row_mean (fp32 DEST) / cb_row_stat on every member ...
//   center_block, square_accumulate_block as above
//   row_variance_block      share of the variance              cb_row_scratch         -> cb_partial
//   weight_block            c = c * w, in place, in the shadow of the variance rendezvous
//   combine_block  (root)   rstd = rsqrt(sum + eps)            cb_gather              -> cb_combined
//       ... multicast into cb_rstd_in ...
//   expand_rstd_block, normalize_block (y = (c*w) * rstd + b) as above
//
// width_split_combine on an interleaved input (a logical width split; resident_shard = false): the same
// schedule on ordinary CBs -- the reader fills the resident slice, normalize_block streams into
// cb_output_tiles and the combine kernel writes it out.
//
// Residual (has_residual): one more block operation in front of the schedule,
//
//   residual_add_block      s = x + r                          cb_input_stream,
//                                                              cb_residual_stream     -> cb_input_tiles
//
// x and r stream (or are the resident input / residual shards) and the sum is the resident block: compute owns
// cb_input_tiles then, and no second block-sized buffer exists. On resident shards cb_input_tiles is backed on
// the OUTPUT shard (pack into the destination): center_block has drained it before normalize_block packs the
// result over it. A float32 sum is an SFPU add of two unpack-to-DEST operands (an FPU intake would cut x and r
// to 11 significant bits before a sum that may cancel them); 16-bit inputs are exact FPU operands.
//
// The shares of the mean are fp32 and the root adds them on the FPU, whose operands keep ~11 significant
// bits; a share therefore travels as hi (exactly what an FPU operand keeps of it) + lo (the rest), so the sum
// keeps the precision of the spread (same split as the mean itself, split_block).
//
// ROW_MAJOR input and output (row_major; row_resident, and the logical width split of width_split_combine,
// where every core holds its width slice of the sticks): the reader delivers sticks, the writer (the combine
// kernel in a width split) takes sticks, the math is unchanged and never sees them. With a residual (a TILE
// tensor) residual_add_block adds the streamed r to the tilized block in place:
//
//   tilize_block            sticks -> the resident block       cb_input_sticks        -> cb_input_tiles
//   ... the schedule above ...
//   normalize_block         packs into cb_input_tiles          cb_centered (drain)    -> cb_input_tiles
//   untilize_block          the block's rows -> sticks         cb_input_tiles (drain) -> cb_output_sticks
//
// cb_input_tiles is compute's own CB then (the reader produces cb_input_sticks instead): center_block has
// drained it by the time normalize_block runs, so the normalized block reuses the allocation -- same page
// count and format as the output, and (float32) the unpack-to-DEST tag an exact untilize needs. A full block
// passes through the ring twice, so every block still starts at the ring base; the rows of a short last block
// stay contiguous per tile-row (the ring is a whole number of tile-rows), which is all untilize reads.
// A float32 input is tilized losslessly (its statistics are SFPU-only, cb_input_sticks is unpack-to-DEST).
//
// Refinement 12 (changelog.md): center_block, weight_block and the whole-block normalize passes run in DEST
// windows of several tiles (the chain's block_size); the exact statistics are read through a second CB index on
// their own memory (stat_views), so split_block has no copy pass; a float32 input is centred in two passes.
//
// Refinement 13 (changelog.md): the float32 tiles the SFPU reads reach DEST several per unpack-to-DEST hand-over
// (block_unpack): the operand tiles of a pass of the streamed row sum, and the centre's first pass in DEST windows
// that also load the row's mean once (center_hi_windows).
//
// Raw LLK, each with its helper gap stated where it is defined: the streamed reduces and the multi-tile SFPU
// passes / block unpack of gen_layer_norm_streamed_mean.hpp, and center_hi_windows below (an eltwise_chain element
// re-loads a row operand and hands over per tile). The other direct SFPU calls are the post-ops of
// row_variance_block and combine_block (scale, +eps, rsqrt), the reduce helper's documented post_reduce_op
// contract (reduce_helpers_compute.hpp).

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/binary/sfpu/basic.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/broadcast/bcast.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"
#include "adopt_compat_compute.hpp"  // adopt-eval shim

#include "gen_layer_norm_streamed_mean.hpp"
#include "gen_layer_norm_exact.hpp"
#include "aten_layer_norm_args.hpp"

// Per-stage device-profiler zones around the block operations (MaybeDeviceZoneScope: PERMANENT, free when the
// profiler is off; see perf_instrumentation.hpp). Zones per tile-row stay bounded by the core's tile-rows.
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

namespace ckl = compute_kernel_lib;

namespace {

namespace ct = aten_layer_norm::compute_ct;

constexpr uint32_t cb_input_tiles = aten_layer_norm::cb::INPUT_TILES;
constexpr uint32_t cb_reduce_mask = aten_layer_norm::cb::REDUCE_MASK;
constexpr uint32_t cb_weight = aten_layer_norm::cb::WEIGHT;
constexpr uint32_t cb_bias = aten_layer_norm::cb::BIAS;
constexpr uint32_t cb_row_stat = aten_layer_norm::cb::ROW_STAT;
constexpr uint32_t cb_row_scratch = aten_layer_norm::cb::ROW_SCRATCH;
constexpr uint32_t cb_centered = aten_layer_norm::cb::CENTERED;
constexpr uint32_t cb_row_mean = aten_layer_norm::cb::ROW_MEAN;  // exact row mean, unpack-to-DEST (fp32 DEST only)
// mean - mean_hi, expanded to full tiles (fp32 DEST only)
constexpr uint32_t cb_row_mean_lo = aten_layer_norm::cb::ROW_MEAN_LO;
// masked last width tile per tile-row (float32 input, partial width)
constexpr uint32_t cb_row_tail = aten_layer_norm::cb::ROW_TAIL;
// row sum of the full width tiles (float32 input, partial width)
constexpr uint32_t cb_row_sum = aten_layer_norm::cb::ROW_SUM;
// width_split_combine: group rstd from the root's multicast
constexpr uint32_t cb_rstd_in = aten_layer_norm::cb::RSTD_IN;
constexpr uint32_t cb_partial = aten_layer_norm::cb::PARTIAL;  // width_split_combine: this core's share of a statistic
// width_split_combine, fp32 DEST: exact mean share, unpack-to-DEST
constexpr uint32_t cb_partial_exact = aten_layer_norm::cb::PARTIAL_EXACT;
// width_split_combine: the group's shares (read by the root only)
constexpr uint32_t cb_gather = aten_layer_norm::cb::GATHER;
// width_split_combine: the group statistic the root broadcasts
constexpr uint32_t cb_combined = aten_layer_norm::cb::COMBINED;
constexpr uint32_t cb_output_tiles = aten_layer_norm::cb::OUTPUT_TILES;
// ROW_MAJOR input: sticks from the reader (tile-sized pages)
constexpr uint32_t cb_input_sticks = aten_layer_norm::cb::INPUT_STICKS;
// ROW_MAJOR output: sticks for the writer (tile-sized pages)
constexpr uint32_t cb_output_sticks = aten_layer_norm::cb::OUTPUT_STICKS;
// residual pre-add: x (stream window, or the input shard)
constexpr uint32_t cb_input_stream = aten_layer_norm::cb::INPUT_STREAM;
// residual pre-add: r (stream window, or the residual shard)
constexpr uint32_t cb_residual_stream = aten_layer_norm::cb::RESIDUAL_STREAM;
// affine_fused: the bias as full tiles (held for the whole kernel)
constexpr uint32_t cb_bias_expanded = aten_layer_norm::cb::BIAS_EXPANDED;
// normalize sub-blocks: one sub-block on its round trips
constexpr uint32_t cb_normalize_window = aten_layer_norm::cb::NORMALIZE_WINDOW;
// stat_views: cb_row_mean's memory as an FPU operand
constexpr uint32_t cb_row_mean_fpu = aten_layer_norm::cb::ROW_MEAN_FPU;
// stat_views: cb_partial_exact's memory as an FPU operand
constexpr uint32_t cb_partial_exact_fpu = aten_layer_norm::cb::PARTIAL_EXACT_FPU;
// exact_statistics: w / b of two column tiles per tile (pack_affine)
constexpr uint32_t cb_affine_packed = aten_layer_norm::cb::AFFINE_PACKED;
// exact_statistics, emit_statistics: mean / rstd tiles -> writer
constexpr uint32_t cb_statistics_out = aten_layer_norm::cb::STATISTICS_OUT;

constexpr uint32_t block_height = get_compile_time_arg_val(ct::BLOCK_HEIGHT);
constexpr uint32_t block_width_tiles = get_compile_time_arg_val(ct::BLOCK_WIDTH_TILES);
constexpr bool has_weight = get_compile_time_arg_val(ct::HAS_WEIGHT) != 0;
constexpr bool has_bias = get_compile_time_arg_val(ct::HAS_BIAS) != 0;
constexpr uint32_t partial_width = get_compile_time_arg_val(ct::PARTIAL_WIDTH);
constexpr uint32_t logical_width = get_compile_time_arg_val(ct::LOGICAL_WIDTH);  // W: the divisor of mean and variance
// cb_input_tiles is unpack-to-DEST (float32)
constexpr bool exact_input = get_compile_time_arg_val(ct::EXACT_INPUT) != 0;
constexpr bool has_mask_tile = get_compile_time_arg_val(ct::HAS_MASK_TILE) != 0;
constexpr bool width_split = get_compile_time_arg_val(ct::WIDTH_SPLIT) != 0;  // regime `width_split_combine`
// tile pitch of a tile-row in the input CB
constexpr uint32_t input_row_stride = get_compile_time_arg_val(ct::INPUT_ROW_STRIDE);
constexpr uint32_t group_size = get_compile_time_arg_val(ct::GROUP_SIZE);       // cores sharing this core's tile-rows
constexpr bool row_major = get_compile_time_arg_val(ct::ROW_MAJOR) != 0;        // ROW_MAJOR input and output
constexpr bool has_residual = get_compile_time_arg_val(ct::HAS_RESIDUAL) != 0;  // s = x + r is the resident block
// input / output are this core's shards
constexpr bool resident_shard = get_compile_time_arg_val(ct::RESIDENT_SHARD) != 0;
// normalize_block as FPU passes through L1 (Plan.affine_round_trip): every affine step is one plain FPU binary
// whose result is packed back into cb_centered, instead of one chain fused through DEST.
constexpr bool affine_round_trip = get_compile_time_arg_val(ct::AFFINE_ROUND_TRIP) != 0;
// SFPU scope of the variance post-op (Plan.stat_column_scope): the statistic is column 0 of its tile and every
// consumer reads it by a column broadcast, so the post-op only has to run on the two faces that hold column 0.
constexpr VectorMode stat_vector_mode =
    get_compile_time_arg_val(ct::STAT_COLUMN_SCOPE) != 0 ? VectorMode::C : VectorMode::RC;
// cb_weight / cb_bias hold the whole row of pages (a group core under affine_broadcast: it received the
// injector's copy) instead of this core's width slice: the pages in front of / behind the slice are skipped.
constexpr bool affine_full_row = get_compile_time_arg_val(ct::AFFINE_FULL_ROW) != 0;
// normalize_block as one pass fused through DEST with an FPU bias add (Plan.affine_fused): the operations of the
// round trip, bit for bit -- a DEST-reuse operand enters srcA exactly as the same value read back from L1 does.
constexpr bool affine_fused = get_compile_time_arg_val(ct::AFFINE_FUSED) != 0;
// expand_bias_block runs before the first block (the operands are resident by then: Plan.affine_early).
constexpr bool bias_expand_early = get_compile_time_arg_val(ct::BIAS_EXPAND_EARLY) != 0;
// The block passes of the round trip actually run (affine_fused replaces them).
constexpr bool round_trip_passes = affine_round_trip && !affine_fused;
// Round trip in sub-blocks (Plan.normalize_subblock_tiles): the three passes run over this many width tiles of a
// tile-row at a time (through cb_normalize_window), so finished tiles reach the writer while the rest of the
// block is still being scaled. 0 = each pass covers the whole block, in place in cb_centered.
constexpr uint32_t normalize_subblock_tiles = get_compile_time_arg_val(ct::NORMALIZE_SUBBLOCK_TILES);
// Tiles per DEST window of the streamed passes of normalize_subblocks (Plan.chain_block_tiles): CB waits, pops,
// reserves and pushes and the DEST hand-over are paid once per this many tiles instead of per tile. The chain
// clamps it to what DEST holds; 1 = per tile.
constexpr uint32_t chain_block_tiles = get_compile_time_arg_val(ct::CHAIN_BLOCK_TILES);
constexpr bool chain_blocked = chain_block_tiles > 1;
// The last pass (into the output CB) uses the DEST window too. A window of several tiles is reserved, packed and
// read as one linear run, so it must never straddle the end of a ring: the host sets this only when every
// window of the output is whole and aligned (row width and output ring both multiples of chain_block_tiles).
// The window CB and cb_centered are aligned by construction (see normalize_subblocks).
constexpr bool output_blocked = get_compile_time_arg_val(ct::OUTPUT_BLOCKED) != 0;
// row_mean_block runs under the reader's stream (Plan.input_push_tiles): the reader pushes a tile-row in batches
// as its reads land and the reduce waits for each tile when it reaches it, instead of for the whole block.
constexpr bool mean_streamed = get_compile_time_arg_val(ct::MEAN_STREAMED) != 0;
// Operand tiles the streamed SFPU sum of a float32 input adds per pass (Plan.mean_accumulate_tiles); 1 = one
// add_binary_tile per tile.
constexpr uint32_t mean_accumulate_tiles = get_compile_time_arg_val(ct::MEAN_ACCUMULATE_TILES);
// width_split_combine, compact gather of a block of several tile-rows (Plan: gather_mode == GATHER_PACKED): the
// shares of ALL tile-rows of the block sit in one tile per member and operand (tile-row r in lanes
// [32 r, 32 r + 32)), so combine_block sums one row of tiles and finishes the statistic once per block.
constexpr bool packed_gather = get_compile_time_arg_val(ct::PACKED_GATHER) != 0;
// split_block of a mean share: lo = share - hi is packed straight into cb_partial (Plan knob SHARE_LO_DIRECT)
// instead of through cb_row_scratch and an expanding pass.
constexpr bool share_lo_direct = get_compile_time_arg_val(ct::SHARE_LO_DIRECT) != 0;
// (the streamed reduces are the op's own: gen_layer_norm_streamed_mean.hpp; otherwise the library helper waits
// for the whole block and leaves it resident.)
// Block operations compiled as functions of their own instead of inlined into kernel_main (Plan knob
// BLOCK_OPS_OUTLINED, bit BlockOp per operation). Same statements, same order: the compiler's code for a chain
// that re-issues its inits per tile is much shorter in a small function than inside the whole schedule
// (center_block on 4-tile rows: 245 -> 145 ns per tile; changelog.md, Refinement 12).
constexpr uint32_t outlined_block_ops = get_compile_time_arg_val(ct::OUTLINED_BLOCK_OPS);
// center_block as two passes (Plan knob CENTER_ROUND_TRIP; fp32 DEST only): c = s - mean_hi packed into
// cb_centered, then a plain FPU subtract of mean_lo in place, instead of one chain with a DEST-reuse subtract.
// Bit-identical only when s - mean_hi is an SFPU result (float32 input): an FPU result handed to srcA inside
// DEST is not the value read back from L1, so the host enables this for float32 inputs only. mean_lo is then a
// column-broadcast operand (mode 2): split_block packs it as subtracted, without its expanding pass.
// Mode 2 (float32 input, the default there): no second pass at all -- c = s - (mean_hi + cut(mean_lo)), every
// operation an SFPU one at full fp32 (CenterPass::Exact). The FPU intake of the second pass cut the partly
// centred value to its own precision, which is the row's spread only while mean_lo is small against it: a row
// near 2e6 with a spread of 100 came out 0.015 sigma off (Refinement 19). mean_lo is read by a column
// broadcast, as in mode 1's variant: split_block packs it as subtracted.
constexpr uint32_t center_mode = get_compile_time_arg_val(ct::CENTER_MODE);
constexpr bool center_round_trip = center_mode == 1;
constexpr bool center_exact = center_mode == 2;
constexpr bool mean_lo_broadcast = center_exact;
// Tiles per DEST window of center_block (Plan knob CENTER_WINDOW_TILES): the chain's steps run over this many
// tiles of a tile-row at a time, so the inits of a chain of different steps (and the CB and DEST hand-overs) are
// paid once per window instead of once per tile. The chain clamps it to what DEST holds; 1 = per tile. A window
// is one linear run of tiles: the input block and cb_centered both start a block at their ring base and a window
// never crosses a tile-row.
constexpr uint32_t center_window_tiles = get_compile_time_arg_val(ct::CENTER_WINDOW_TILES);
constexpr bool center_windowed = center_window_tiles > 1;
static_assert(center_window_tiles >= 1);
// Tiles per DEST window of the chains of split_block (Plan knob STAT_WINDOW_TILES), one tile per tile-row each:
// as above. A statistic's tiles of a block are one linear run in every CB they pass through (their readers index
// them), so a window of them is too.
constexpr uint32_t stat_window_tiles = get_compile_time_arg_val(ct::STAT_WINDOW_TILES);
constexpr bool stat_windowed = stat_window_tiles > 1;
static_assert(stat_window_tiles >= 1);
// Tiles per DEST window of the whole-block passes of normalize_block and of weight_block (Plan knob
// PASS_WINDOW_TILES): as above. In place in cb_centered a block always sits on whole tile-rows of the ring, so a
// window (inside a tile-row) is one linear run. The pass that packs the output uses output_window_tiles instead
// when the output streams through a ring: the host sets it above 1 only when every window of that ring is whole
// and aligned; a resident output shard is reserved as a whole (pass_window_tiles applies).
constexpr uint32_t pass_window_tiles = get_compile_time_arg_val(ct::PASS_WINDOW_TILES);
constexpr uint32_t output_window_tiles = get_compile_time_arg_val(ct::OUTPUT_WINDOW_TILES);
constexpr bool pass_windowed = pass_window_tiles > 1;
static_assert(pass_window_tiles >= 1 && output_window_tiles >= 1);
constexpr uint32_t final_window_tiles = resident_shard ? pass_window_tiles : output_window_tiles;
constexpr bool final_windowed = final_window_tiles > 1;
// An exact statistic read through two CB indices on one allocation (Plan knob STAT_VIEWS; fp32 DEST only): its
// own, unpack-to-DEST (the SFPU reads every bit), and a second one without the tag, whose srcB intake keeps hi.
// split_block then needs no copy of the statistic in cb_row_stat (one pass less per split), and center_block
// reads mean_hi through the mean's view. The producer of the statistic hands the same pages to both indices
// (the pack of a tile is complete before its page is pushed to the view); the two rings stay in step.
constexpr bool stat_views = get_compile_time_arg_val(ct::STAT_VIEWS) != 0;
// float32 tiles the SFPU reads reach DEST several per unpack-to-DEST hand-over (Plan knob BLOCK_UNPACK;
// gen_layer_norm::copy_tiles_to_dest) instead of one hand-over per tile.
constexpr bool block_unpack = get_compile_time_arg_val(ct::BLOCK_UNPACK) != 0;
// A streamed operand of a windowed pass: synchronized once per window (per tile when not windowed).
constexpr auto windowed_input(uint32_t cb, bool windowed) {
    return windowed ? ckl::input(
                          cb, ckl::WaitPolicy::PerBlockSize, ckl::PopPolicy::PerBlockSize, ckl::InputTileMapping::Block)
                    : ckl::input(cb, ckl::WaitPolicy::PerTile, ckl::PopPolicy::PerTile);
}
enum BlockOp : uint32_t {
    op_residual_add,
    op_row_mean,
    op_share_split,
    op_combine,
    op_mean_split,
    op_center,
    op_square_accumulate,
    op_row_variance,
    op_weight,
    op_normalize,
    op_layout,  // tilize_block, untilize_block
};
template <typename Body>
__attribute__((noinline)) void run_outlined(Body&& body) {
    body();
}
template <BlockOp op, typename Body>
FORCE_INLINE void block_op(Body&& body) {
    if constexpr (((outlined_block_ops >> op) & 1) != 0) {
        run_outlined(body);
    } else {
        body();
    }
}
static_assert(!output_blocked || chain_blocked);
static_assert(chain_block_tiles >= 1);
static_assert(
    normalize_subblock_tiles == 0 || normalize_subblock_tiles % chain_block_tiles == 0,
    "a DEST window must tile the sub-block window CB");
// A streamed pack of the sub-blocked round trip into `cb`, `blocked`: chain_block_tiles tiles per window.
constexpr auto streamed_output(uint32_t cb, bool blocked) {
    return blocked ? ckl::output(cb, ckl::ReservePolicy::PerBlockSize, ckl::PushPolicy::PerBlockSize) : ckl::output(cb);
}
static_assert(!(row_major && resident_shard), "a ROW_MAJOR input is interleaved");
static_assert(!row_major || input_row_stride == block_width_tiles, "a ROW_MAJOR block is exactly its slice wide");
static_assert(!resident_shard || width_split, "a sharded input runs in width_split_combine");
// Where normalize_block leaves the block: the output CB, or (row_major) compute's own drained input block.
constexpr uint32_t cb_normalized = row_major ? cb_input_tiles : cb_output_tiles;

constexpr bool has_partial_width = partial_width != 0;
constexpr bool split_mean = DST_ACCUM_MODE;  // the mean has more bits than an FPU operand carries
static_assert(!exact_input || split_mean, "a float32 input needs fp32 DEST");
static_assert(!center_round_trip || split_mean, "the centre round trip subtracts mean_hi and mean_lo");
static_assert(!center_exact || exact_input, "the exact centre is the SFPU path of a float32 input");
static_assert(!stat_views || split_mean, "the views are of the exact statistics of fp32 DEST");
// center_block's mean operand: what its srcB intake keeps is mean_hi (16-bit DEST: the mean itself).
constexpr uint32_t cb_center_mean = stat_views ? cb_row_mean_fpu : cb_row_stat;
// Where row_mean_block leaves its result: the mean itself, or (width_split) this core's share of it.
constexpr uint32_t cb_mean_out =
    width_split ? (split_mean ? cb_partial_exact : cb_partial) : (split_mean ? cb_row_mean : cb_row_stat);
constexpr uint32_t cb_rstd_source = width_split ? cb_rstd_in : cb_row_stat;
// center_exact: the expanded fp32 mean of the block's tile-rows -- a second lifetime of an unpack-to-DEST
// statistic CB compute alone fills (width_split: the combine kernel fills cb_row_mean).
constexpr uint32_t cb_mean_expanded = width_split ? cb_partial_exact : cb_row_mean;
constexpr uint32_t row_pad_tiles = input_row_stride - block_width_tiles;   // tiles of a row past this core's slice
constexpr uint32_t stat_tiles = split_mean ? 2 : 1;                        // operands of a mean share
constexpr uint32_t gather_pages = stat_tiles * group_size * block_height;  // the whole cb_gather
constexpr bool weight_prescaled = width_split && has_weight;               // weight_block ran before normalize
// Round trip: the bias joins by an FPU add (its srcA intake keeps what a 16-bit output can hold). A float32
// output keeps the SFPU add, which takes the scaled value in at full fp32.
constexpr bool bias_fpu_add = affine_round_trip && !exact_input;
static_assert(!affine_fused || (has_bias && bias_fpu_add && !width_split), "affine_fused: FPU bias add, whole rows");
static_assert(!bias_expand_early || affine_fused);
static_assert(
    normalize_subblock_tiles == 0 || (round_trip_passes && has_bias && bias_fpu_add && !width_split),
    "normalize sub-blocks: the round trip with an FPU bias add, whole rows");
static_assert(input_row_stride >= block_width_tiles);
constexpr float inv_logical_width = 1.0f / static_cast<float>(logical_width);
// width_split under fp32 DEST: the root adds every (hi, lo) operand of the mean to ITSELF (combine_mean_block),
// so a member ships half its share: the divisor of the mean is 2 W (a power-of-two factor: the same bits).
constexpr bool mean_self_add = width_split && split_mean;
constexpr uint32_t mean_divisor = mean_self_add ? 2 * logical_width : logical_width;
constexpr uint32_t inv_mean_divisor_bits = __builtin_bit_cast(uint32_t, 1.0f / static_cast<float>(mean_divisor));
// An FPU intake keeps 11 significant bits and truncates: a value loses 2^-11 ln 2 of itself on average.
constexpr float intake_loss = 0.693147f / 2048.0f;
constexpr uint32_t intake_rounding_bits = __builtin_bit_cast(uint32_t, 1.0f + intake_loss);
// A float32 block is normalized by FPU multiplies (c * rstd, then * weight) whose operands are truncated by
// their intakes, every one towards zero: the product comes out short by the mean loss per truncated operand
// (measured, Refinement 19: scale - 1 = -0.7e-3 without a weight, -1.4e-3 with a float32 one; an output of 9
// was 0.018 off). rstd carries the opposite factor, through the divisor of the variance (rstd = (var + eps)^-1/2,
// so the divisor takes the factor squared): no operation is added. Operands with 11 bits or fewer (a 16-bit
// weight, a 16-bit block) lose nothing and are not counted.
// the host counts them (weight format)
constexpr uint32_t truncated_intakes = get_compile_time_arg_val(ct::TRUNCATED_INTAKES);
constexpr float intake_gain = 1.0f + static_cast<float>(truncated_intakes) * intake_loss;
// The exact-statistics path (gen_layer_norm_exact.hpp; aten_layer_norm Refinement 1): every operation on a float32
// value runs on the SFPU at fp32 in DEST, per tile-row: statistics, then the output. It replaces the whole block
// schedule below (row_mean_block .. normalize_block); the plan sets it for a bfloat16 or float32 TILE input under
// fp32 DEST in `row_resident` without a residual (gen_layer_norm_program_descriptor.exact_statistics). A float32
// input (exact_input; aten_layer_norm Refinement 4) reaches DEST through unpack-to-DEST: x and the packed affine
// tiles by a copy, weight / bias by the unpack-to-DEST row broadcast -- the same schedule, every value 32 bits.
constexpr bool exact_statistics = get_compile_time_arg_val(ct::EXACT_STATISTICS) != 0;
static_assert(!exact_statistics || (DST_ACCUM_MODE && !width_split && !row_major && !has_residual));
constexpr uint32_t inv_width_bits = __builtin_bit_cast(uint32_t, inv_logical_width);
// Output tiles per DEST window of the exact normalize (Plan knob EXACT_NORMALIZE_WINDOW, clamped by the host to the
// DEST slots left by the stats tile and the packed affine tile): the stats tile and the packed affine tile are
// loaded once per window instead of once per tile.
constexpr uint32_t exact_normalize_window = get_compile_time_arg_val(ct::EXACT_NORMALIZE_WINDOW);
// The mean / rstd outputs (aten_layer_norm Refinement 2): the exact statistics also pack, per tile-row, a float32
// mean tile and rstd tile (column 0; zeros in the padding columns) into cb_statistics_out for the writer. Compile-time:
// without it (stats=False) the program has no such CB and no extra pack.
constexpr bool emit_statistics = get_compile_time_arg_val(ct::EMIT_STATISTICS) != 0;
static_assert(!emit_statistics || exact_statistics, "the mean / rstd outputs are the exact path's statistics");
// Tile padding of the exact path (aten_layer_norm Refinement 3): H, rows per image, sets the images' last tile-rows
// (the tensor's tile-rows are image after image, each image padded to whole tiles); their rows from
// exact_last_tile_rows on are padding, as are the columns from partial_width of the last width tile. Zeros in the
// padding of every output (gen_layer_norm_exact.hpp, zero_tile_padding); 0 = aligned, compiled out.
constexpr uint32_t image_height = get_compile_time_arg_val(ct::IMAGE_HEIGHT);
constexpr uint32_t image_tile_rows =
    (image_height + gen_layer_norm::exact::tile_height - 1) / gen_layer_norm::exact::tile_height;
constexpr uint32_t exact_last_tile_rows = image_height % gen_layer_norm::exact::tile_height;
// normalized_shape over k >= 2 dims (aten_layer_norm Refinement 5; exact path only): a "tile-row" of this kernel is
// one group -- block_width_tiles consecutive tiles of the tensor, whole (H, W) matrices of group_width_tiles x
// image_tile_rows tiles, image after image -- and logical_width is the group's element count N. Padding rows and
// columns of every matrix are selected out of the group's sums and zeroed in the outputs (gen_layer_norm_exact.hpp,
// GroupTiles), the statistics are one value per group, and weight / bias are a tile per output tile (the group's
// shape). 0 = k = 1: a group is one row of the last dim.
constexpr uint32_t group_width_tiles = get_compile_time_arg_val(ct::GROUP_WIDTH_TILES);
constexpr bool group_matrices = group_width_tiles != 0;
static_assert(!group_matrices || exact_statistics, "a group of k >= 2 dims is built on the exact path only");
// The exact width split (aten_layer_norm Refinement 6; exact path, k = 1, `row_resident`): a tile-row's width is cut
// across a group of exact_split cores, this one holding block_width_tiles of it -- logical_width is then this
// slice's valid elements (its partial's divisor). row_statistics packs the slice's partial (mean | M2) into
// cb_partial, the writer exchanges it with the group into cb_gather, and combine_statistics merges the group's
// partials into the row's stats tile (gen_layer_norm_exact.hpp). split_count: the row's W (rstd's divisor);
// split_body_count / split_last_count: the valid elements of every member's slice but the last / of the last one
// (the merge weights). 0 or 1 = whole rows on one core.
constexpr uint32_t exact_split = get_compile_time_arg_val(ct::EXACT_SPLIT);
constexpr bool exact_split_rows = exact_split > 1;
constexpr uint32_t split_count = get_compile_time_arg_val(ct::SPLIT_COUNT);
constexpr uint32_t split_body_count = get_compile_time_arg_val(ct::SPLIT_BODY_COUNT);
constexpr uint32_t split_last_count = get_compile_time_arg_val(ct::SPLIT_LAST_COUNT);
static_assert(!exact_split_rows || (exact_statistics && !group_matrices));
constexpr uint32_t inv_split_count_bits =
    __builtin_bit_cast(uint32_t, 1.0f / static_cast<float>(exact_split_rows ? split_count : 1));
constexpr gen_layer_norm::exact::MergeWeights<exact_split> split_merge_weights =
    gen_layer_norm::exact::merge_weights<exact_split>(split_body_count, split_last_count);
// One-pass shifted statistics (aten_layer_norm Refinement 6, Plan knob ONE_PASS_STATISTICS; exact path, k = 1, whole
// width tiles): the row's sum and squared deviations accumulate lane-wise in one pass under the reader's stream, each
// lane shifted by its first element (gen_layer_norm_exact.hpp, shifted_accumulate), so the variance needs no second
// pass over the row once it has landed. The lanes' counts: block_width_tiles elements each.
constexpr bool one_pass_statistics =
    get_compile_time_arg_val(ct::ONE_PASS_STATISTICS) != 0 && exact_statistics && partial_width == 0 && !group_matrices;
// The packed affine broadcast (aten_layer_norm Perf 1; host: packed_affine_broadcast()): only the broadcast's injector
// (runtime argument 5) packs the affine, ahead of its first statistics; its writer multicasts the packed tiles into
// every core's cb_affine_packed, so the other cores never run pack_affine and never see cb_weight / cb_bias.
constexpr bool packed_affine_broadcast = get_compile_time_arg_val(ct::PACKED_AFFINE_BROADCAST) != 0;
static_assert(
    !packed_affine_broadcast || (exact_statistics && !group_matrices), "the exact path's packed affine (k = 1)");
constexpr uint32_t lane_count_bits = __builtin_bit_cast(uint32_t, static_cast<float>(block_width_tiles));
constexpr uint32_t inv_lane_count_bits = __builtin_bit_cast(uint32_t, 1.0f / static_cast<float>(block_width_tiles));
constexpr uint32_t inv_variance_divisor_bits =
    __builtin_bit_cast(uint32_t, inv_logical_width / (intake_gain * intake_gain));
constexpr DataFormat dest_format = DST_ACCUM_MODE ? DataFormat::Float32 : DataFormat::Float16_b;

// mean = sum(s) / W per tile-row -> cb_mean_out. The input block stays resident (no pop). Partial width: the
// padding columns of the last width tile never reach the sum.
constexpr auto input_rows_layout() {
    return row_pad_tiles != 0 ? ckl::ReduceInputMemoryLayout::with_row_stride(input_row_stride)
                              : ckl::ReduceInputMemoryLayout::contiguous();
}

template <typename InputBuffer, typename MaskBuffer, typename MeanBuffer, typename TailBuffer, typename SumBuffer>
FORCE_INLINE void row_mean_block(
    uint32_t this_block_height,
    [[maybe_unused]] InputBuffer& input,
    [[maybe_unused]] MaskBuffer& mask,
    [[maybe_unused]] MeanBuffer& row_mean,
    [[maybe_unused]] TailBuffer& row_tail,
    [[maybe_unused]] SumBuffer& row_sum) {
    if constexpr (!exact_input && mean_streamed) {
        // The FPU sum below, each tile waited for when it is reached.
        gen_layer_norm::streamed_row_mean<cb_input_tiles, cb_reduce_mask, cb_mean_out>(
            input,
            mask,
            row_mean,
            this_block_height,
            block_width_tiles,
            input_row_stride,
            mean_divisor,
            has_partial_width);
    } else if constexpr (!exact_input) {
        // FPU sum: a bfloat16 input is exact in srcA / srcB; the last width tile is folded in through the mask.
        ckl::reduce_mean<
            ckernel::ReduceDim::REDUCE_ROW,
            cb_input_tiles,
            cb_reduce_mask,
            cb_mean_out,
            ckl::ReduceInputPolicy::WaitUpfrontNoPop,
            ckl::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
            ReduceFp32Mode::Fast,
            ckl::ReduceAlgorithm::AccumulateViaAdd>(
            ckl::ReduceInputBlockShape::of(this_block_height, block_width_tiles),
            mean_divisor,
            input_rows_layout(),
            ckl::NoAccumulation{},
            has_partial_width ? ckl::ReducePartialScaler::only_partial() : ckl::ReducePartialScaler::none());
    } else {
        // SFPU sum at full fp32 (the input never enters srcA / srcB).
        const auto scale_to_mean = [](uint32_t dst) {
            binop_with_scalar_tile_init();
            mul_unary_tile(dst, inv_mean_divisor_bits);
        };
        if constexpr (!has_partial_width && mean_streamed) {
            // The SFPU sum below, each tile waited for when it is reached.
            gen_layer_norm::streamed_row_sum_exact<
                cb_input_tiles,
                cb_reduce_mask,
                cb_mean_out,
                mean_accumulate_tiles,
                block_unpack>(
                input, mask, row_mean, this_block_height, block_width_tiles, input_row_stride, scale_to_mean);
        } else if constexpr (!has_partial_width) {
            ckl::reduce<
                ckernel::PoolType::SUM,
                ckernel::ReduceDim::REDUCE_ROW,
                cb_input_tiles,
                cb_reduce_mask,
                cb_mean_out,
                ckl::ReduceInputPolicy::WaitUpfrontNoPop,
                ckl::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
                ReduceFp32Mode::Accurate>(
                input,
                mask,
                row_mean,
                ckl::ReduceInputBlockShape::of(this_block_height, block_width_tiles),
                input_rows_layout(),
                ckl::NoAccumulation{},
                scale_to_mean);
        } else {
            // Helper gap: the SFPU reduce path applies no partial-width mask (reduce_helpers_compute.inl,
            // REDUCE_ROW is_sfpu branch ignores the scaler). The mask is therefore applied before the reduce:
            // tail = last width tile * mask, one tile per tile-row, then summed by the same helper.
            input.wait_front(this_block_height * input_row_stride);
            mask.wait_front(1);
            ckl::eltwise_chain(
                ckl::IterationShape::grid(this_block_height, 1),
                ckl::CopyTile<ckl::input(
                    cb_input_tiles,
                    ckl::WaitPolicy::None,
                    ckl::PopPolicy::None,
                    ckl::InputTileMapping::Col,
                    ckl::DataFormatReconfig::Enabled,
                    ckl::TileAddressing::Strided)>{
                    input, ckl::StridedTileRange{block_width_tiles - 1, input_row_stride}},
                ckl::UnaryBcast<
                    ckl::BroadcastDim::Row,
                    ckl::input(cb_reduce_mask, ckl::WaitPolicy::None, ckl::PopPolicy::None),
                    ckl::Dst::D1>{mask},
                ckl::MulBinary<ckl::Dst::D0, ckl::Dst::D1, ckl::Dst::D0>{},
                ckl::PackTile<ckl::output(cb_row_tail)>{row_tail});
            if constexpr (block_width_tiles > 1) {
                // Full width tiles of every tile-row (row pitch block_width_tiles) -> cb_row_sum, then the
                // tail tile joins the running sum (reloaded exactly: cb_row_sum is unpack-to-DEST).
                ckl::reduce<
                    ckernel::PoolType::SUM,
                    ckernel::ReduceDim::REDUCE_ROW,
                    cb_input_tiles,
                    cb_reduce_mask,
                    cb_row_sum,
                    ckl::ReduceInputPolicy::WaitUpfrontNoPop,
                    ckl::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
                    ReduceFp32Mode::Accurate>(
                    input,
                    mask,
                    row_sum,
                    ckl::ReduceInputBlockShape::of(this_block_height, block_width_tiles - 1),
                    ckl::ReduceInputMemoryLayout::with_row_stride(input_row_stride));
                ckl::reduce<
                    ckernel::PoolType::SUM,
                    ckernel::ReduceDim::REDUCE_ROW,
                    cb_row_tail,
                    cb_reduce_mask,
                    cb_mean_out,
                    ckl::ReduceInputPolicy::BulkWaitBulkPop,
                    ckl::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
                    ReduceFp32Mode::Accurate>(
                    row_tail,
                    mask,
                    row_mean,
                    ckl::ReduceInputBlockShape::of(this_block_height, 1),
                    ckl::ReduceInputMemoryLayout::contiguous(),
                    // adopt shim: the base 933469be's Accumulate takes the CB id, not a DataflowBuffer
                    ckl::Accumulate(cb_row_sum, 1),
                    scale_to_mean);
            } else {
                ckl::reduce<
                    ckernel::PoolType::SUM,
                    ckernel::ReduceDim::REDUCE_ROW,
                    cb_row_tail,
                    cb_reduce_mask,
                    cb_mean_out,
                    ckl::ReduceInputPolicy::BulkWaitBulkPop,
                    ckl::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
                    ReduceFp32Mode::Accurate>(
                    row_tail,
                    mask,
                    row_mean,
                    ckl::ReduceInputBlockShape::of(this_block_height, 1),
                    ckl::ReduceInputMemoryLayout::contiguous(),
                    ckl::NoAccumulation{},
                    scale_to_mean);
            }
        }
    }
}

// s = x + r over `shape`, packed into the resident block. `cb_x`: where x comes from -- its stream, or
// (ROW_MAJOR input) the resident block itself, in place: per tile the unpack of x completes and its page is
// popped before the pack reserves it again, and compute is the block's only producer and consumer then.
template <uint32_t cb_x, typename XBuffer, typename ResidualBuffer, typename InputBuffer>
FORCE_INLINE void residual_add_tiles(
    ckl::IterationShape shape, XBuffer& x, ResidualBuffer& residual, InputBuffer& input) {
    constexpr auto x_operand = ckl::input(cb_x, ckl::WaitPolicy::PerTile, ckl::PopPolicy::PerTile);
    constexpr auto residual_operand = ckl::input(cb_residual_stream, ckl::WaitPolicy::PerTile, ckl::PopPolicy::PerTile);
    using PackSum = ckl::PackTile<ckl::output(cb_input_tiles)>;
    if constexpr (!exact_input) {
        ckl::eltwise_chain(
            shape, ckl::BinaryFpu<ckl::BinaryFpuOp::Add, x_operand, residual_operand>{x, residual}, PackSum{input});
    } else {
        ckl::eltwise_chain(
            shape,
            ckl::CopyTile<x_operand>{x},
            ckl::CopyTile<residual_operand, ckl::Dst::D1>{residual},
            ckl::AddBinary<ckl::Dst::D0, ckl::Dst::D1, ckl::Dst::D0>{},
            PackSum{input});
    }
}

// s = x + r -> the resident block (cb_input_tiles, row pitch input_row_stride). Drains the two streams.
// A slice narrower than the row pitch (row_pad_tiles): the tail of each row of the block is skipped; resident
// shards carry that tail in x and r too.
template <typename XBuffer, typename ResidualBuffer, typename InputBuffer>
FORCE_INLINE void residual_add_block(
    uint32_t this_block_height, XBuffer& x, ResidualBuffer& residual, InputBuffer& input) {
    if constexpr (row_pad_tiles == 0) {
        residual_add_tiles<cb_input_stream>(
            ckl::IterationShape::grid(this_block_height, block_width_tiles), x, residual, input);
    } else {
        for (uint32_t row = 0; row < this_block_height; ++row) {
            residual_add_tiles<cb_input_stream>(ckl::IterationShape::tiles(block_width_tiles), x, residual, input);
            if constexpr (resident_shard) {
                x.wait_front(row_pad_tiles);
                x.pop_front(row_pad_tiles);
                residual.wait_front(row_pad_tiles);
                residual.pop_front(row_pad_tiles);
            }
            input.reserve_back(row_pad_tiles);
            input.push_back(row_pad_tiles);
        }
    }
}

// ROW_MAJOR input: s = x + r in place in the resident block (tilize_block left x there). Drains the stream of r.
// The pass moves the block one block length along the ring: a full block is back at the ring base, and a short
// one was tilized that far short of the ring's end (start_short_block), so it ends up there too -- where the
// indexed readers behind it expect every block.
template <typename ResidualBuffer, typename InputBuffer>
FORCE_INLINE void residual_add_in_place(uint32_t this_block_height, ResidualBuffer& residual, InputBuffer& input) {
    residual_add_tiles<cb_input_tiles>(
        ckl::IterationShape::grid(this_block_height, block_width_tiles), input, residual, input);
}

// The resident block of a ROW_MAJOR input with a residual, before a short (last) block is tilized: the pages a
// full block would use beyond it are pushed and popped empty (by their only producer and consumer).
template <typename InputBuffer>
FORCE_INLINE void start_short_block(uint32_t this_block_height, InputBuffer& input) {
    const uint32_t unused_pages = (block_height - this_block_height) * block_width_tiles;
    if (unused_pages != 0) {
        input.reserve_back(unused_pages);
        input.push_back(unused_pages);
        input.wait_front(unused_pages);
        input.pop_front(unused_pages);
    }
}

// A short block uses fewer pages of a block_height-page ring than a full one. A CB that carries several
// lifetimes per block would start a later lifetime mid-ring and wrap, which an indexed (Upfront) reader cannot
// follow. Compute is both producer and consumer of these CBs, so it closes the ring cycle itself: the unused
// pages are pushed and popped empty (no data moves), and the next lifetime starts at the ring base again.
template <typename Buffer>
FORCE_INLINE void close_ring_cycle(Buffer& buffer, uint32_t this_block_height) {
    const uint32_t unused_pages = block_height - this_block_height;
    if (unused_pages != 0) {
        buffer.reserve_back(unused_pages);
        buffer.push_back(unused_pages);
        buffer.wait_front(unused_pages);
        buffer.pop_front(unused_pages);
    }
}

// exact statistic -> (hi, lo), one tile per tile-row each (fp32 DEST only). cb_exact is unpack-to-DEST.
//   cb_row_stat    <- the exact value again, in a CB the FPU may read; its srcB intake keeps hi
//   lo             <- value - hi, expanded to full tiles (center_exact: as subtracted, and split once more)
// hi is produced by the same intake (unpacker B, column broadcast) center_block subtracts with, so hi + lo is
// the value whatever the intake keeps.
//   ship_share = false (the mean):   hi stays in cb_row_stat (center_block's srcB), lo -> cb_row_mean_lo.
//   ship_share = true  (a share of the mean, width_split): hi is materialised (expanded) and both go to
//                cb_partial, this_block_height hi tiles then this_block_height lo tiles: the root's FPU add takes
//                hi in unchanged and loses only bits of lo.
template <
    uint32_t cb_exact,
    bool ship_share,
    typename ExactBuffer,
    typename StatBuffer,
    typename ScratchBuffer,
    typename LoBuffer>
FORCE_INLINE void split_block(
    uint32_t this_block_height,
    ExactBuffer& exact,
    StatBuffer& exact_view,
    StatBuffer& row_stat,
    ScratchBuffer& row_scratch,
    LoBuffer& lo_out) {
    constexpr uint32_t cb_lo_out = ship_share ? cb_partial : cb_row_mean_lo;
    constexpr bool lo_direct = !ship_share && mean_lo_broadcast;
    // Where hi is read from: the statistic's own memory through its FPU view, or its copy in cb_row_stat.
    constexpr uint32_t cb_exact_view = cb_exact == cb_row_mean ? cb_row_mean_fpu : cb_partial_exact_fpu;
    constexpr uint32_t cb_hi = stat_views ? cb_exact_view : cb_row_stat;
    StatBuffer& hi = stat_views ? exact_view : row_stat;
    constexpr auto hi_operand =
        ckl::input(cb_hi, ckl::WaitPolicy::Upfront, ckl::PopPolicy::None, ckl::InputTileMapping::Block);
    const auto shape = ckl::IterationShape::tiles(this_block_height).block_size(stat_window_tiles);
    if constexpr (!stat_views) {
        ckl::eltwise_chain(
            shape,
            ckl::CopyTile<ckl::input(
                cb_exact, ckl::WaitPolicy::Upfront, ckl::PopPolicy::None, ckl::InputTileMapping::Block)>{exact},
            ckl::PackTile<streamed_output(cb_row_stat, stat_windowed)>{row_stat});
    }
    using SubtractHi = ckl::SubBinary<ckl::Dst::D0, ckl::Dst::D1, ckl::Dst::D0>;
    using LoadExact = ckl::CopyTile<ckl::input(
        cb_exact, ckl::WaitPolicy::Upfront, ckl::PopPolicy::AtEnd, ckl::InputTileMapping::Block)>;
    using LoadHi = ckl::UnaryBcast<ckl::BroadcastDim::Col, hi_operand, ckl::Dst::D1>;
    if constexpr (ship_share && share_lo_direct) {
        // The root reads column 0 of a share tile and its FPU intake keeps of lo what the expanding pass's
        // intake kept: lo travels as the subtract leaves it. hi first (the order the root adds them in), read
        // without popping; the subtract then releases the share.
        ckl::eltwise_chain(
            shape,
            ckl::UnaryBcast<ckl::BroadcastDim::Col, hi_operand>{hi},
            ckl::PackTile<streamed_output(cb_partial, stat_windowed)>{lo_out});
        ckl::eltwise_chain(
            shape,
            LoadExact{exact},
            LoadHi{hi},
            SubtractHi{},
            ckl::PackTile<streamed_output(cb_partial, stat_windowed)>{lo_out});
        hi.pop_front(this_block_height);
        if constexpr (!stat_views) {
            close_ring_cycle(row_stat, this_block_height);  // the mean's copy follows in this block
        }
        return;
    }
    if constexpr (lo_direct) {
        // center_block reads the parts by column broadcasts, whose intake keeps of mean_lo what it kept of the
        // mean: mid = cut(lo). The rest, lo2 = lo - mid, is the third part (-> cb_row_scratch, free until
        // square_accumulate_block): hi + mid + lo2 is the fp32 mean exactly, each part whole in the intake.
        ckl::eltwise_chain(
            shape,
            ckl::CopyTile<ckl::input(
                cb_exact, ckl::WaitPolicy::Upfront, ckl::PopPolicy::None, ckl::InputTileMapping::Block)>{exact},
            LoadHi{hi},
            SubtractHi{},
            ckl::PackTile<streamed_output(cb_lo_out, stat_windowed)>{lo_out});
        ckl::eltwise_chain(
            shape,
            LoadExact{exact},
            LoadHi{hi},
            SubtractHi{},
            ckl::UnaryBcast<
                ckl::BroadcastDim::Col,
                ckl::input(cb_lo_out, ckl::WaitPolicy::Upfront, ckl::PopPolicy::None, ckl::InputTileMapping::Block),
                ckl::Dst::D1>{lo_out},
            SubtractHi{},
            ckl::PackTile<streamed_output(cb_row_scratch, stat_windowed)>{row_scratch});
        return;
    }
    ckl::eltwise_chain(
        shape,
        LoadExact{exact},
        LoadHi{hi},
        SubtractHi{},
        ckl::PackTile<streamed_output(cb_row_scratch, stat_windowed)>{row_scratch});
    if constexpr (ship_share) {
        ckl::unary_bcast<
            ckl::BroadcastDim::Col,
            windowed_input(cb_hi, stat_windowed),
            streamed_output(cb_partial, stat_windowed)>(shape, hi, lo_out);
        if constexpr (!stat_views) {
            close_ring_cycle(row_stat, this_block_height);  // the mean's copy follows in this block
        }
    }
    ckl::unary_bcast<
        ckl::BroadcastDim::Col,
        windowed_input(cb_row_scratch, stat_windowed),
        streamed_output(cb_lo_out, stat_windowed)>(shape, row_scratch, lo_out);
    close_ring_cycle(row_scratch, this_block_height);  // more lifetimes follow in this block
}

// The fp32 mean in every lane of a tile per tile-row (center_exact): hi + mid + lo2, each part read by a column
// broadcast whose intake keeps it whole (split_block), added on the SFPU -- the parts do not overlap, so the
// sums are exact. -> cb_mean_expanded, unpack-to-DEST: center_block loads it as it is. Pops the three parts.
// row_resident: cb_mean_expanded is cb_row_mean, whose first lifetime split_block ended; its pages are the ones
// mean_hi is read from through the view, tile for tile (the unpack of a tile completes before its pack).
constexpr auto mean_part(uint32_t cb) {
    return ckl::input(cb, ckl::WaitPolicy::Upfront, ckl::PopPolicy::AtEnd, ckl::InputTileMapping::Block);
}
template <typename StatBuffer, typename MeanLoBuffer, typename ScratchBuffer, typename MeanExpandedBuffer>
FORCE_INLINE void expand_mean_block(
    uint32_t this_block_height,
    StatBuffer& mean_hi,
    MeanLoBuffer& row_mean_lo,
    ScratchBuffer& row_scratch,
    MeanExpandedBuffer& mean_expanded) {
    close_ring_cycle(mean_expanded, this_block_height);  // its second lifetime starts at the ring base
    using AddPart = ckl::AddBinary<ckl::Dst::D0, ckl::Dst::D1, ckl::Dst::D0>;
    ckl::eltwise_chain(
        ckl::IterationShape::tiles(this_block_height).block_size(stat_window_tiles),
        ckl::UnaryBcast<ckl::BroadcastDim::Col, mean_part(cb_center_mean)>{mean_hi},
        ckl::UnaryBcast<ckl::BroadcastDim::Col, mean_part(cb_row_mean_lo), ckl::Dst::D1>{row_mean_lo},
        AddPart{},
        ckl::UnaryBcast<ckl::BroadcastDim::Col, mean_part(cb_row_scratch), ckl::Dst::D1>{row_scratch},
        AddPart{},
        ckl::PackTile<streamed_output(cb_mean_expanded, stat_windowed)>{mean_expanded});
    close_ring_cycle(row_scratch, this_block_height);  // mean_lo2 was its first lifetime in the block
}

// The chain of center_block: `subtract...` leaves s - mean in D0; a masked chain zeroes the padding columns.
template <bool masked, typename MaskBuffer, typename CenteredBuffer, typename... Subtract>
FORCE_INLINE void center_tiles(
    ckl::IterationShape shape, [[maybe_unused]] MaskBuffer& mask, CenteredBuffer& centered, Subtract... subtract) {
    using PackCentered = ckl::PackTile<streamed_output(cb_centered, center_windowed)>;
    if constexpr (masked) {
        ckl::eltwise_chain(
            shape,
            subtract...,
            ckl::UnaryBcast<
                ckl::BroadcastDim::Row,
                ckl::input(cb_reduce_mask, ckl::WaitPolicy::None, ckl::PopPolicy::None),
                ckl::Dst::D1>{mask},
            ckl::MulBinary<ckl::Dst::D0, ckl::Dst::D1, ckl::Dst::D0>{},
            PackCentered{centered});
    } else {
        ckl::eltwise_chain(shape, subtract..., PackCentered{centered});
    }
}

// What one call of subtract_mean subtracts (center_round_trip splits the fused chain into its two halves).
enum class CenterPass {
    Fused,   // s -> (s - mean_hi) - mean_lo, one chain (the only form under 16-bit DEST: s - mean)
    MeanHi,  // s -> s - mean_hi
    MeanLo,  // c -> c - mean_lo, in place in cb_centered
    Exact,   // s -> s - mean, the fp32 mean in every lane (expand_mean_block): one SFPU subtract
};

// s - mean over `shape`, the per-tile-row statistics read with the given lifecycle.
//   16-bit DEST            : s - mean                      (one FPU subtract, mean column-broadcast)
//   fp32 DEST, bfloat16 in : (s - mean_hi) - mean_lo       (FPU subtract, DEST-reuse FPU subtract)
//   fp32 DEST, float32 in  : (s - mean_hi) - mean_lo       (s and mean_hi meet in DEST: SFPU subtract)
// center_round_trip: the first subtract packs into cb_centered (MeanHi) and the second is a plain FPU subtract
// of the column-broadcast mean_lo, in place (MeanLo): per tile the unpack of the input completes before the pack
// reuses its slot, and nobody else reads cb_centered.
template <
    CenterPass pass,
    bool masked,
    ckl::WaitPolicy stat_wait,
    ckl::PopPolicy stat_pop,
    ckl::InputTileMapping stat_mapping,
    typename InputBuffer,
    typename StatBuffer,
    typename MeanLoBuffer,
    typename MeanExpandedBuffer,
    typename MaskBuffer,
    typename CenteredBuffer>
FORCE_INLINE void subtract_mean(
    ckl::IterationShape shape,
    [[maybe_unused]] InputBuffer& input,
    [[maybe_unused]] StatBuffer& row_stat,
    [[maybe_unused]] MeanLoBuffer& row_mean_lo,
    [[maybe_unused]] MeanExpandedBuffer& mean_expanded,
    MaskBuffer& mask,
    CenteredBuffer& centered) {
    constexpr auto data = windowed_input(cb_input_tiles, center_windowed);
    constexpr auto mean = ckl::input(cb_center_mean, stat_wait, stat_pop, stat_mapping);
    constexpr auto mean_lo = ckl::input(cb_row_mean_lo, stat_wait, stat_pop, stat_mapping);
    constexpr auto expanded = ckl::input(cb_mean_expanded, stat_wait, stat_pop, stat_mapping);
    using SubtractMeanFpu = ckl::BinaryFpu<ckl::BinaryFpuOp::Sub, data, ckl::input(mean, ckl::BroadcastDim::Col)>;
    using SubtractMeanLo = ckl::DestReuseBinary<ckl::BinaryFpuOp::Sub, mean_lo, ckl::DestReuseType::DEST_TO_SRCA>;
    constexpr auto partly_centered = windowed_input(cb_centered, center_windowed);
    if constexpr (pass == CenterPass::Exact) {
        center_tiles<masked>(
            shape,
            mask,
            centered,
            ckl::CopyTile<data>{input},
            ckl::CopyTile<expanded, ckl::Dst::D1>{mean_expanded},
            ckl::SubBinary<ckl::Dst::D0, ckl::Dst::D1, ckl::Dst::D0>{});
    } else if constexpr (pass == CenterPass::MeanLo) {
        center_tiles<masked>(
            shape,
            mask,
            centered,
            ckl::BinaryFpu<ckl::BinaryFpuOp::Sub, partly_centered, mean_lo>{centered, row_mean_lo});
    } else if constexpr (!exact_input) {
        if constexpr (pass == CenterPass::Fused && split_mean) {
            center_tiles<masked>(shape, mask, centered, SubtractMeanFpu{input, row_stat}, SubtractMeanLo{row_mean_lo});
        } else {
            center_tiles<masked>(shape, mask, centered, SubtractMeanFpu{input, row_stat});
        }
    } else if constexpr (pass == CenterPass::Fused) {
        center_tiles<masked>(
            shape,
            mask,
            centered,
            ckl::CopyTile<data>{input},
            ckl::UnaryBcast<ckl::BroadcastDim::Col, mean, ckl::Dst::D1>{row_stat},
            ckl::SubBinary<ckl::Dst::D0, ckl::Dst::D1, ckl::Dst::D0>{},
            SubtractMeanLo{row_mean_lo});
    } else {
        center_tiles<masked>(
            shape,
            mask,
            centered,
            ckl::CopyTile<data>{input},
            ckl::UnaryBcast<ckl::BroadcastDim::Col, mean, ckl::Dst::D1>{row_stat},
            ckl::SubBinary<ckl::Dst::D0, ckl::Dst::D1, ckl::Dst::D0>{});
    }
}

// c = s - mean_hi of a float32 block (CenterPass::MeanHi), in DEST windows that pay the mean's broadcast and
// the unpack-to-DEST hand-over once per window instead of once per tile: mean_hi is loaded into DEST's last
// slot, the window's input tiles reach DEST in one hand-over (copy_tiles_to_dest) and one SFPU pass subtracts
// mean_hi from all of them (subtract_dest_tile). Per tile the same unary_bcast, unpack and SFPU subtract as
// the chain's CopyTile / UnaryBcast / SubBinary: bit-identical.
// exact (CenterPass::Exact): the subtrahend is the row's expanded fp32 mean (expand_mean_block), loaded into
// the last slot as it is (unpack-to-DEST) instead of mean_hi by a broadcast; it stays in its CB (the caller
// pops it). Same subtract as the chain's CopyTile / CopyTile / SubBinary: bit-identical.
// Helper gap: an eltwise_chain element owns one DEST slot pair per tile, so it re-loads the row's mean and
// hands every tile over on its own; a "row operand loaded once per window" lifecycle would close it.
// CB contract of the chain it replaces: the input block is drained window by window, the row's mean stays
// (the caller pops it), cb_centered gets the block. Whole width tiles and no row padding (the caller's gate);
// a window is one linear run of tiles in both CBs.
template <bool exact, typename InputBuffer, typename StatBuffer, typename MeanExpandedBuffer, typename CenteredBuffer>
FORCE_INLINE void center_hi_windows(
    uint32_t this_block_height,
    InputBuffer& input,
    [[maybe_unused]] StatBuffer& row_stat,
    [[maybe_unused]] MeanExpandedBuffer& mean_expanded,
    CenteredBuffer& centered) {
    constexpr uint32_t window_tiles = ckl::DEST_AUTO_LIMIT - 1 < gen_layer_norm::max_sfpu_window_tiles
                                          ? ckl::DEST_AUTO_LIMIT - 1
                                          : gen_layer_norm::max_sfpu_window_tiles;
    constexpr uint32_t mean_slot = ckl::DEST_AUTO_LIMIT - 1;
    constexpr auto mean_bcast = ckernel::BroadcastType::COL;
    reconfig_data_format(cb_input_tiles, cb_center_mean);
    pack_reconfig_data_format(cb_centered);
    sub_binary_tile_init();
    if constexpr (exact) {
        mean_expanded.wait_front(this_block_height);
        copy_init(cb_input_tiles);  // both operands are unpack-to-DEST float32 tiles: one init for the pass
    } else {
        row_stat.wait_front(this_block_height);
    }
    for (uint32_t row = 0; row < this_block_height; ++row) {
        for (uint32_t column = 0; column < block_width_tiles;) {
            const uint32_t tiles_left = block_width_tiles - column;
            const uint32_t tiles = tiles_left < window_tiles ? tiles_left : window_tiles;
            input.wait_front(tiles);
            centered.reserve_back(tiles);
            tile_regs_acquire();
            if constexpr (exact) {
                copy_tile(cb_mean_expanded, row, mean_slot);
            } else {
                reconfig_data_format_srca(cb_input_tiles, cb_center_mean);
                unary_bcast_init<mean_bcast>(cb_center_mean);
                unary_bcast<mean_bcast>(cb_center_mean, row, mean_slot);
                reconfig_data_format_srca(cb_center_mean, cb_input_tiles);
                copy_init(cb_input_tiles);
            }
            gen_layer_norm::copy_window_to_dest(cb_input_tiles, 0, 0, tiles);
            if (tiles == 3) {
                MATH((_llk_math_eltwise_binary_sfpu_params_(
                    gen_layer_norm::subtract_dest_tile<8, 3>, 0, mean_slot, 0, VectorMode::RC)));
            } else if (tiles == 2) {
                MATH((_llk_math_eltwise_binary_sfpu_params_(
                    gen_layer_norm::subtract_dest_tile<8, 2>, 0, mean_slot, 0, VectorMode::RC)));
            } else {
                MATH((_llk_math_eltwise_binary_sfpu_params_(
                    gen_layer_norm::subtract_dest_tile<8, 1>, 0, mean_slot, 0, VectorMode::RC)));
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t tile = 0; tile < tiles; ++tile) {
                pack_tile(tile, cb_centered);
            }
            tile_regs_release();
            centered.push_back(tiles);
            input.pop_front(tiles);
            column += tiles;
        }
    }
}

// One pass of center_block over the block. The per-tile-row traversal is owned by this operation.
// Partial width: the padding columns of the last width tile are zeroed by the pass that leaves the final value
// (Fused, MeanLo), once; every later phase relies on it.
template <
    CenterPass pass,
    typename InputBuffer,
    typename StatBuffer,
    typename MeanLoBuffer,
    typename MeanExpandedBuffer,
    typename MaskBuffer,
    typename CenteredBuffer>
FORCE_INLINE void center_pass(
    uint32_t this_block_height,
    InputBuffer& input,
    StatBuffer& row_stat,
    MeanLoBuffer& row_mean_lo,
    MeanExpandedBuffer& mean_expanded,
    MaskBuffer& mask,
    CenteredBuffer& centered) {
    constexpr bool pops_expanded = pass == CenterPass::Exact;
    constexpr bool reads_input = pass != CenterPass::MeanLo;
    constexpr bool pops_mean = pass != CenterPass::MeanLo && pass != CenterPass::Exact;
    constexpr bool pops_mean_lo = split_mean && pass != CenterPass::MeanHi && pass != CenterPass::Exact;
    constexpr bool masks_tail = has_partial_width && pass != CenterPass::MeanHi;
    if constexpr (
        (pass == CenterPass::MeanHi || pass == CenterPass::Exact) && exact_input && block_unpack &&
        !has_partial_width && row_pad_tiles == 0) {
        center_hi_windows<pass == CenterPass::Exact>(this_block_height, input, row_stat, mean_expanded, centered);
        if constexpr (pops_mean) {
            row_stat.pop_front(this_block_height);
        }
        if constexpr (pops_expanded) {
            mean_expanded.pop_front(this_block_height);
        }
    } else if constexpr (!has_partial_width && row_pad_tiles == 0) {
        subtract_mean<pass, false, ckl::WaitPolicy::Upfront, ckl::PopPolicy::None, ckl::InputTileMapping::Col>(
            ckl::IterationShape::grid(this_block_height, block_width_tiles).block_size(center_window_tiles),
            input,
            row_stat,
            row_mean_lo,
            mean_expanded,
            mask,
            centered);
        if constexpr (pops_mean) {
            row_stat.pop_front(this_block_height);
        }
        if constexpr (pops_mean_lo) {
            row_mean_lo.pop_front(this_block_height);
        }
        if constexpr (pops_expanded) {
            mean_expanded.pop_front(this_block_height);
        }
    } else {
        constexpr uint32_t full_tiles = has_partial_width ? block_width_tiles - 1 : block_width_tiles;
        for (uint32_t row = 0; row < this_block_height; ++row) {
            // Full tiles of the row: the row's statistics stay pinned at the front of their CBs.
            subtract_mean<pass, false, ckl::WaitPolicy::Upfront, ckl::PopPolicy::None, ckl::InputTileMapping::Scalar>(
                ckl::IterationShape::tiles(full_tiles).block_size(center_window_tiles),
                input,
                row_stat,
                row_mean_lo,
                mean_expanded,
                mask,
                centered);
            if constexpr (has_partial_width) {
                // Last width tile: (s - mean) * mask; pops the row's statistics with it.
                subtract_mean<
                    pass,
                    masks_tail,
                    ckl::WaitPolicy::PerTile,
                    ckl::PopPolicy::PerTile,
                    ckl::InputTileMapping::Scalar>(
                    ckl::IterationShape::one_tile(), input, row_stat, row_mean_lo, mean_expanded, mask, centered);
            } else {
                if constexpr (pops_mean) {
                    row_stat.pop_front(1);
                }
                if constexpr (pops_mean_lo) {
                    row_mean_lo.pop_front(1);
                }
                if constexpr (pops_expanded) {
                    mean_expanded.pop_front(1);
                }
            }
            if constexpr (row_pad_tiles != 0 && reads_input) {
                // Narrower last slice: the tiles of the row past the tensor's width are not part of it.
                input.wait_front(row_pad_tiles);
                input.pop_front(row_pad_tiles);
            }
        }
    }
}

// c = s - mean. Drains cb_input_tiles (the reader may refill it), pops the block's mean tiles.
template <
    typename InputBuffer,
    typename StatBuffer,
    typename MeanLoBuffer,
    typename MeanExpandedBuffer,
    typename MaskBuffer,
    typename CenteredBuffer>
FORCE_INLINE void center_block(
    uint32_t this_block_height,
    InputBuffer& input,
    StatBuffer& row_stat,
    MeanLoBuffer& row_mean_lo,
    MeanExpandedBuffer& mean_expanded,
    MaskBuffer& mask,
    CenteredBuffer& centered) {
    if constexpr (center_round_trip) {
        // The in-place pass moves the block one block length along the ring. A short block is started that far
        // short of the ring's end (empty pages, pushed and popped by their only producer and consumer), so the
        // second pass leaves it at the ring base, where the indexed readers behind it expect every block.
        const uint32_t unused_pages = (block_height - this_block_height) * block_width_tiles;
        if (unused_pages != 0) {
            centered.reserve_back(unused_pages);
            centered.push_back(unused_pages);
            centered.wait_front(unused_pages);
            centered.pop_front(unused_pages);
        }
        center_pass<CenterPass::MeanHi>(this_block_height, input, row_stat, row_mean_lo, mean_expanded, mask, centered);
        center_pass<CenterPass::MeanLo>(this_block_height, input, row_stat, row_mean_lo, mean_expanded, mask, centered);
    } else if constexpr (center_exact) {
        center_pass<CenterPass::Exact>(this_block_height, input, row_stat, row_mean_lo, mean_expanded, mask, centered);
    } else {
        center_pass<CenterPass::Fused>(this_block_height, input, row_stat, row_mean_lo, mean_expanded, mask, centered);
    }
}

// Row sum of squares, still one value per column lane: the running sum of a tile-row lives in DEST, one pack
// per tile-row. cb_centered stays resident.
template <typename CenteredBuffer, typename ScratchBuffer>
FORCE_INLINE void square_accumulate_block(
    uint32_t this_block_height, CenteredBuffer& centered, ScratchBuffer& row_scratch) {
    constexpr auto centered_operand =
        ckl::input(cb_centered, ckl::WaitPolicy::Upfront, ckl::PopPolicy::None, ckl::InputTileMapping::Block);
    ckl::eltwise_chain(
        ckl::IterationShape::grid(this_block_height, block_width_tiles),
        ckl::BinaryFpu<
            ckl::BinaryFpuOp::Mul,
            centered_operand,
            centered_operand,
            ckl::Dst::D0,
            ckl::DestAccumulation::PerRow>{centered, centered},
        ckl::PackTile<ckl::output(
            cb_row_scratch,
            ckl::ReservePolicy::PerOuter,
            ckl::PushPolicy::PerOuter,
            ckl::DataFormatReconfig::Enabled,
            ckl::TileAddressing::Direct,
            ckl::DestAccumulation::PerRow)>{row_scratch});
}

// Row variance from the per-lane sums of squares, column 0 of one tile per tile-row -> cb_out.
//   finish = true : rstd = rsqrt(sum(sq) / W + epsilon)                      (the core holds whole rows)
//   finish = false: sum(sq) / W, this core's share of the variance           (width_split: the root finishes)
template <uint32_t cb_out, bool finish, typename ScratchBuffer, typename MaskBuffer, typename OutBuffer>
FORCE_INLINE void row_variance_block(
    uint32_t this_block_height,
    [[maybe_unused]] uint32_t epsilon_bits,
    ScratchBuffer& row_scratch,
    MaskBuffer& mask,
    OutBuffer& out) {
    ckl::reduce<
        ckernel::PoolType::SUM,
        ckernel::ReduceDim::REDUCE_ROW,
        cb_row_scratch,
        cb_reduce_mask,
        cb_out,
        ckl::ReduceInputPolicy::BulkWaitBulkPop,
        ckl::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
        ReduceFp32Mode::Fast,
        ckl::ReduceAlgorithm::AccumulateViaAdd,
        ckl::ReduceWithinTile::Collapse>(
        row_scratch,
        mask,
        out,
        ckl::ReduceInputBlockShape::of(this_block_height, 1),
        ckl::ReduceInputMemoryLayout::contiguous(),
        ckl::NoAccumulation{},
        [epsilon_bits](uint32_t dst) {
            binop_with_scalar_tile_init();
            mul_unary_tile(dst, inv_variance_divisor_bits, stat_vector_mode);
            if constexpr (finish) {
                add_unary_tile(dst, epsilon_bits, stat_vector_mode);
                rsqrt_tile_init();
                rsqrt_tile(dst, stat_vector_mode);
            }
            // The reduce helper arms its within-tile collapse once per call; re-arm it for the next tile-row.
            sfpu_reduce_init<ckernel::PoolType::SUM, dest_format>();
        });
}

// SFPU scope of a combined statistic: column 0 of its tile, or (packed_gather) the first rows of its faces --
// face 0 alone up to 8 tile-rows (the column scope covers it), every face beyond.
constexpr VectorMode combine_vector_mode = (packed_gather && block_height > 8) ? VectorMode::RC : stat_vector_mode;

// Root of a group (width_split): the group statistic = sum of the members' shares. cb_gather holds, per
// tile-row, `row_tiles` column-0-valid tiles (one per member and operand); their sum is column-0-valid, so the
// within-tile collapse is skipped. finish = true turns the summed variance into rstd.
// The combine kernel always pushes the whole CB (so its base address is fixed for the members); the rows of a
// short block are a prefix of it.
template <uint32_t row_tiles, bool finish, typename GatherBuffer, typename MaskBuffer, typename CombinedBuffer>
FORCE_INLINE void combine_block(
    uint32_t this_block_height,
    [[maybe_unused]] uint32_t epsilon_bits,
    GatherBuffer& gather,
    MaskBuffer& mask,
    CombinedBuffer& combined) {
    // WaitUpfrontNoPop (not NoWaitNoPop: that path's capacity assert does not link on the math thread under
    // --dev): the helper waits for the rows it sums; the whole CB is popped below.
    // packed_gather: one row of tiles carries every tile-row of the block (the sum is lane-wise), and the
    // statistic's lanes fill the first rows of the tile's faces instead of its column 0 -- face 0 alone up to
    // 8 tile-rows (the column scope covers it), every face beyond.
    const uint32_t gather_rows = packed_gather ? 1 : this_block_height;
    ckl::reduce<
        ckernel::PoolType::SUM,
        ckernel::ReduceDim::REDUCE_ROW,
        cb_gather,
        cb_reduce_mask,
        cb_combined,
        ckl::ReduceInputPolicy::WaitUpfrontNoPop,
        ckl::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
        ReduceFp32Mode::Fast,
        ckl::ReduceAlgorithm::AccumulateViaAdd,
        ckl::ReduceWithinTile::Skip>(
        gather,
        mask,
        combined,
        ckl::ReduceInputBlockShape::of(gather_rows, row_tiles),
        ckl::ReduceInputMemoryLayout::contiguous(),
        ckl::NoAccumulation{},
        [epsilon_bits](uint32_t dst) {
            if constexpr (finish) {
                binop_with_scalar_tile_init();
                add_unary_tile(dst, epsilon_bits, combine_vector_mode);
                rsqrt_tile_init();
                rsqrt_tile(dst, combine_vector_mode);
            }
        });
    if constexpr (packed_gather) {
        // The combine kernel unfolds the one tile into the block's tile-rows in place in cb_combined: hand it
        // the pages of the other rows too (nothing is packed into them here; compute is the CB's producer).
        if (this_block_height > 1) {
            combined.reserve_back(this_block_height - 1);
            combined.push_back(this_block_height - 1);
        }
    }
    gather.wait_front(gather_pages);
    gather.pop_front(gather_pages);
}

// Root of a group (width_split, fp32 DEST): the group mean = sum of the members' (hi, lo) operands, each added
// to ITSELF (the members ship half shares: mean_self_add), the hi operands into one DEST tile and the lo
// operands into another, and the two sums added once on the SFPU.
//   x + x: the FPU adder aligns its two operands on the larger one's exponent and drops what the smaller one
//     has below that operand's precision, so a pairwise sum loses lo when it is paired with a hi, and bits of a
//     hi paired with one of another exponent (Refinement 19: 9 shares near 1e5 summed 18.9 short, 0.5 sigma of
//     the row). x + x has no alignment: exact.
//   two sums: every hi is whole in the fp32 DEST and so is their sum; the lo operands are small against it, so
//     adding them one by one to it would round once per operand. Their own sum is exact, and joins it once.
//   the lo sum is scaled by the mean loss of an intake first: the intake truncates every lo to its own
//     precision, all the same way (7 shares of a row near 2e6 left the group mean 0.5 short). lo is at most
//     2^-10 of a share, so the factor moves the mean by 2^-21 of it at most.
// Helper gap (raw compute API below): reduce<SUM, AccumulateViaAdd, ReduceWithinTile::Skip> pairs different
// tiles into one DEST tile; an "operand with itself" pairing and a second accumulator would close it. An
// eltwise_chain accumulates into one DEST tile per row as well.
// CB contract of combine_block: per gather row the hi tiles of the members, then their lo tiles.
template <typename GatherBuffer, typename CombinedBuffer>
FORCE_INLINE void combine_mean_block(uint32_t this_block_height, GatherBuffer& gather, CombinedBuffer& combined) {
    constexpr uint32_t row_tiles = stat_tiles * group_size;
    constexpr uint32_t dst_hi = 0;
    constexpr uint32_t dst_lo = 1;
    const uint32_t gather_rows = packed_gather ? 1 : this_block_height;
    gather.wait_front(gather_rows * row_tiles);
    reconfig_data_format(cb_gather, cb_gather);
    pack_reconfig_data_format(cb_combined);
    for (uint32_t row = 0; row < gather_rows; ++row) {
        const uint32_t first_hi = row * row_tiles;
        const uint32_t first_lo = first_hi + group_size;
        tile_regs_acquire();
        add_init(cb_gather, cb_gather, true);  // accumulating: a freshly acquired DEST tile reads 0
        for (uint32_t member = 0; member < group_size; ++member) {
            add_tiles(cb_gather, cb_gather, first_hi + member, first_hi + member, dst_hi);
        }
        for (uint32_t member = 0; member < group_size; ++member) {
            add_tiles(cb_gather, cb_gather, first_lo + member, first_lo + member, dst_lo);
        }
        MATH((_llk_math_eltwise_binary_sfpu_params_(
            gen_layer_norm::add_scaled_dest_tile<8>,
            dst_hi,
            dst_lo,
            dst_hi,
            combine_vector_mode,
            intake_rounding_bits)));
        tile_regs_commit();
        tile_regs_wait();
        combined.reserve_back(1);
        pack_tile(dst_hi, cb_combined);
        combined.push_back(1);
        tile_regs_release();
    }
    if constexpr (packed_gather) {
        if (this_block_height > 1) {  // the combine kernel unfolds the one tile in place (see combine_block)
            combined.reserve_back(this_block_height - 1);
            combined.push_back(this_block_height - 1);
        }
    }
    gather.wait_front(gather_pages);
    gather.pop_front(gather_pages);
}

// c = c * w, in place (width_split): independent of rstd, so it runs while the group's variance is combined.
// Per tile the unpack of the input completes before the pack reuses its slot; nobody else reads cb_centered.
template <typename CenteredBuffer, typename WeightBuffer>
FORCE_INLINE void weight_block(uint32_t this_block_height, CenteredBuffer& centered, WeightBuffer& weight) {
    ckl::eltwise_chain(
        ckl::IterationShape::grid(this_block_height, block_width_tiles).block_size(pass_window_tiles),
        ckl::BinaryFpu<
            ckl::BinaryFpuOp::Mul,
            windowed_input(cb_centered, pass_windowed),
            ckl::input(
                cb_weight,
                ckl::BroadcastDim::Row,
                ckl::WaitPolicy::Upfront,
                ckl::PopPolicy::None,
                ckl::InputTileMapping::Row)>{centered, weight},
        ckl::PackTile<streamed_output(cb_centered, pass_windowed)>{centered});
}

// rstd (column 0) -> full tiles, so normalize_block can take it as a plain FPU operand.
template <typename RstdBuffer, typename ScratchBuffer>
FORCE_INLINE void expand_rstd_block(uint32_t this_block_height, RstdBuffer& rstd, ScratchBuffer& row_scratch) {
    ckl::unary_bcast<ckl::BroadcastDim::Col, ckl::input(cb_rstd_source), ckl::output(cb_row_scratch)>(
        ckl::IterationShape::tiles(this_block_height), rstd, row_scratch);
}

// y = ((c * w) * rstd) + b, packed straight into cb_output_tiles. Drains cb_centered.
// width_split: cb_centered already holds c * w (weight_block). resident_shard: the output CB is the output
// shard -- the block's rows are reserved once and packed at the shard's row pitch (a ragged last shard leaves
// its padding tiles untouched). Otherwise the output streams tile by tile to the dataflow kernel that writes it.
//
// Refinement 8 adds two more (changelog.md): the round trip in sub-blocks (normalize_subblocks, the plan's choice
// where it measured faster) and one pass with a DEST-reuse bias add (affine_fused, parked off).
// Two realizations (Plan.affine_round_trip, measured in changelog.md, Refinement 6):
//   fused      : one chain through DEST -- (c * w), DEST-reuse * rstd, SFPU + b. `rstd` is the expanded copy
//                (cb_row_scratch): a DEST-reuse operand takes no broadcast.
//   round trip : one plain FPU binary per step, each a pass over the block -- c *= w and c *= rstd in place in
//                cb_centered (the unpack of a tile completes before the pack reuses its slot; nobody else reads
//                the CB), the last step packs the output. `rstd` is the statistic itself (column broadcast):
//                expand_rstd_block does not run. No buffer is added.
// The round trip in sub-blocks of normalize_subblock_tiles width tiles: per sub-block the same three FPU binaries
// as the whole-block passes, in the same order on every tile (c * w, * rstd, + b), so the result is theirs bit
// for bit -- but the output starts streaming after the first sub-block instead of after two passes over the
// whole block, and the writes are spread over the whole of normalize_block instead of landing on DRAM from
// every core at once behind it.
// A sub-block makes its round trips through cb_normalize_window (normalize_subblock_tiles pages) instead of
// in place in cb_centered: cb_centered is a FIFO, and a second pass over the first tiles of the block would
// find them behind the rest of it. Every pass is an ordinary stream (wait / pop, reserve / push per tile), so
// the packer -> unpacker handshake between two passes over the same tiles is the CB's own; the middle pass is
// in place in the window (the unpack of a tile completes before the pack reuses its slot). Sub-block init
// is the price of the early output (Plan knob, measured in changelog.md, Refinement 8).
// Weight and bias are indexed by the sub-block's first column, rstd is the front tile of its CB for the row.
template <
    typename CenteredBuffer,
    typename RstdBuffer,
    typename WeightBuffer,
    typename BiasBuffer,
    typename WindowBuffer,
    typename Pack>
FORCE_INLINE void normalize_subblocks(
    uint32_t this_block_height,
    CenteredBuffer& centered,
    RstdBuffer& rstd,
    [[maybe_unused]] WeightBuffer& weight,
    BiasBuffer& bias,
    WindowBuffer& window,
    Pack pack) {
    constexpr auto row_indexed = [](uint32_t cb) constexpr {
        return ckl::input(
            cb,
            ckl::BroadcastDim::Row,
            ckl::WaitPolicy::None,
            ckl::PopPolicy::None,
            ckl::InputTileMapping::Block,
            ckl::DataFormatReconfig::Enabled,
            ckl::TileAddressing::Offset);
    };
    // Streamed operands and packs: synchronized once per chain_block_tiles tiles (per tile when it is 1).
    // Alignment of the windows (a window is one linear run of tiles): cb_centered starts every block at its ring
    // base and a window never crosses a tile-row; cb_normalize_window is a whole number of windows and is
    // brought back to its ring base behind a short sub-block (below); the output only when output_blocked.
    constexpr auto streamed_input = [](uint32_t cb, bool blocked) constexpr {
        return blocked
                   ? ckl::input(
                         cb, ckl::WaitPolicy::PerBlockSize, ckl::PopPolicy::PerBlockSize, ckl::InputTileMapping::Block)
                   : ckl::input(cb, ckl::WaitPolicy::PerTile, ckl::PopPolicy::PerTile);
    };
    constexpr auto centered_tile = streamed_input(cb_centered, chain_blocked);
    constexpr auto window_tile = streamed_input(cb_normalize_window, chain_blocked);
    // The last pass is per tile on both sides unless its output windows are aligned.
    constexpr auto window_to_output_tile = streamed_input(cb_normalize_window, output_blocked);
    constexpr auto weight_tile = row_indexed(cb_weight);
    constexpr auto bias_tile = row_indexed(cb_bias);
    constexpr auto rstd_tile = ckl::input(
        cb_rstd_source,
        ckl::BroadcastDim::Col,
        ckl::WaitPolicy::None,
        ckl::PopPolicy::None,
        ckl::InputTileMapping::Scalar);
    using PackWindow = ckl::PackTile<streamed_output(cb_normalize_window, chain_blocked)>;
    constexpr uint32_t streamed = 0;  // tile base of a streamed operand (unused: it reads its CB's front)
    // Pages of cb_normalize_window (1 stands in where this operation is not instantiated: no sub-blocks).
    constexpr uint32_t window_pages = normalize_subblock_tiles != 0 ? normalize_subblock_tiles : 1;

    if constexpr (has_weight) {
        weight.wait_front(block_width_tiles);
    }
    bias.wait_front(block_width_tiles);
    for (uint32_t row = 0; row < this_block_height; ++row) {
        rstd.wait_front(1);
        for (uint32_t column = 0; column < block_width_tiles; column += normalize_subblock_tiles) {
            const uint32_t tiles_left = block_width_tiles - column;
            const uint32_t tiles = tiles_left < normalize_subblock_tiles ? tiles_left : normalize_subblock_tiles;
            const auto shape = ckl::IterationShape::tiles(tiles).block_size(chain_block_tiles);
            if constexpr (has_weight) {
                ckl::eltwise_chain(
                    shape,
                    ckl::BinaryFpu<ckl::BinaryFpuOp::Mul, centered_tile, weight_tile>{
                        centered, weight, streamed, column},
                    PackWindow{window});
                ckl::eltwise_chain(
                    shape,
                    ckl::BinaryFpu<ckl::BinaryFpuOp::Mul, window_tile, rstd_tile>{window, rstd},
                    PackWindow{window});
            } else {
                ckl::eltwise_chain(
                    shape,
                    ckl::BinaryFpu<ckl::BinaryFpuOp::Mul, centered_tile, rstd_tile>{centered, rstd},
                    PackWindow{window});
            }
            ckl::eltwise_chain(
                output_blocked ? shape : ckl::IterationShape::tiles(tiles),
                ckl::BinaryFpu<ckl::BinaryFpuOp::Add, window_to_output_tile, bias_tile>{window, bias, streamed, column},
                pack);
            if constexpr (chain_blocked) {
                if (tiles != normalize_subblock_tiles) {
                    // A short sub-block (the last of a row) leaves the window ring off its base: every pass that
                    // packs into it advanced it by `tiles`. Close the ring cycle with empty pages (compute is
                    // its only producer and consumer) so the next sub-block's windows are aligned again.
                    constexpr uint32_t packing_passes = has_weight ? 2 : 1;
                    const uint32_t off_base = (packing_passes * tiles) % window_pages;
                    if (off_base != 0) {
                        const uint32_t unused_pages = window_pages - off_base;
                        window.reserve_back(unused_pages);
                        window.push_back(unused_pages);
                        window.wait_front(unused_pages);
                        window.pop_front(unused_pages);
                    }
                }
            }
        }
        rstd.pop_front(1);  // the row's rstd
    }
}

template <
    typename CenteredBuffer,
    typename RstdBuffer,
    typename WeightBuffer,
    typename BiasBuffer,
    typename ScratchBuffer,
    typename Pack>
FORCE_INLINE void normalize_chain(
    uint32_t this_block_height,
    CenteredBuffer& centered,
    RstdBuffer& rstd,
    [[maybe_unused]] WeightBuffer& weight,
    [[maybe_unused]] BiasBuffer& bias,
    [[maybe_unused]] ScratchBuffer& window,
    Pack pack) {
    const auto shape = ckl::IterationShape::grid(this_block_height, block_width_tiles);
    constexpr auto centered_operand = ckl::input(cb_centered, ckl::WaitPolicy::PerTile, ckl::PopPolicy::PerTile);
    constexpr auto bias_operand =
        ckl::input(cb_bias, ckl::WaitPolicy::Upfront, ckl::PopPolicy::None, ckl::InputTileMapping::Row);
    using LoadBias = ckl::UnaryBcast<ckl::BroadcastDim::Row, bias_operand, ckl::Dst::D1>;
    using AddBias = ckl::AddBinary<ckl::Dst::D0, ckl::Dst::D1, ckl::Dst::D0>;

    // affine_fused: `bias` is the expanded copy (cb_bias_expanded), one tile per width tile.
    using AddBiasFused = ckl::DestReuseBinary<
        ckl::BinaryFpuOp::Add,
        ckl::input(cb_bias_expanded, ckl::WaitPolicy::Upfront, ckl::PopPolicy::None, ckl::InputTileMapping::Row),
        ckl::DestReuseType::DEST_TO_SRCA>;

    if constexpr (normalize_subblock_tiles != 0) {
        normalize_subblocks(this_block_height, centered, rstd, weight, bias, window, pack);
    } else if constexpr (round_trip_passes) {
        // The pass that stays in cb_centered and the pass that packs the output: each in its own DEST windows.
        constexpr auto centered_in_place = windowed_input(cb_centered, pass_windowed);
        constexpr auto centered_to_output = windowed_input(cb_centered, final_windowed);
        const auto in_place_shape =
            ckl::IterationShape::grid(this_block_height, block_width_tiles).block_size(pass_window_tiles);
        const auto output_shape =
            ckl::IterationShape::grid(this_block_height, block_width_tiles).block_size(final_window_tiles);
        using PackCentered = ckl::PackTile<streamed_output(cb_centered, pass_windowed)>;
        constexpr auto rstd_column = ckl::input(
            cb_rstd_source,
            ckl::BroadcastDim::Col,
            ckl::WaitPolicy::Upfront,
            ckl::PopPolicy::None,
            ckl::InputTileMapping::Col);
        using ScaleByRstd = ckl::BinaryFpu<ckl::BinaryFpuOp::Mul, centered_to_output, rstd_column>;
        if constexpr (has_weight && !weight_prescaled) {
            MaybeDeviceZoneScope("C-weight");
            weight_block(this_block_height, centered, weight);
        }
        if constexpr (has_bias && bias_fpu_add) {
            {
                MaybeDeviceZoneScope("C-rstd");
                ckl::eltwise_chain(
                    in_place_shape,
                    ckl::BinaryFpu<ckl::BinaryFpuOp::Mul, centered_in_place, rstd_column>{centered, rstd},
                    PackCentered{centered});
            }
            MaybeDeviceZoneScope("C-bias");
            ckl::eltwise_chain(
                output_shape,
                ckl::BinaryFpu<
                    ckl::BinaryFpuOp::Add,
                    centered_to_output,
                    ckl::input(bias_operand, ckl::BroadcastDim::Row)>{centered, bias},
                pack);
        } else if constexpr (has_bias) {
            ckl::eltwise_chain(output_shape, ScaleByRstd{centered, rstd}, LoadBias{bias}, AddBias{}, pack);
        } else {
            ckl::eltwise_chain(output_shape, ScaleByRstd{centered, rstd}, pack);
        }
    } else {
        constexpr auto rstd_operand =
            ckl::input(cb_row_scratch, ckl::WaitPolicy::Upfront, ckl::PopPolicy::None, ckl::InputTileMapping::Col);
        if constexpr (has_weight && !weight_prescaled) {
            using ScaleByWeight = ckl::BinaryFpu<
                ckl::BinaryFpuOp::Mul,
                centered_operand,
                ckl::input(
                    cb_weight,
                    ckl::BroadcastDim::Row,
                    ckl::WaitPolicy::Upfront,
                    ckl::PopPolicy::None,
                    ckl::InputTileMapping::Row)>;
            using ScaleByRstd =
                ckl::DestReuseBinary<ckl::BinaryFpuOp::Mul, rstd_operand, ckl::DestReuseType::DEST_TO_SRCA>;
            if constexpr (affine_fused) {
                ckl::eltwise_chain(shape, ScaleByWeight{centered, weight}, ScaleByRstd{rstd}, AddBiasFused{bias}, pack);
            } else if constexpr (has_bias) {
                ckl::eltwise_chain(
                    shape, ScaleByWeight{centered, weight}, ScaleByRstd{rstd}, LoadBias{bias}, AddBias{}, pack);
            } else {
                ckl::eltwise_chain(shape, ScaleByWeight{centered, weight}, ScaleByRstd{rstd}, pack);
            }
        } else {
            using ScaleByRstd = ckl::BinaryFpu<ckl::BinaryFpuOp::Mul, centered_operand, rstd_operand>;
            if constexpr (affine_fused) {
                ckl::eltwise_chain(shape, ScaleByRstd{centered, rstd}, AddBiasFused{bias}, pack);
            } else if constexpr (has_bias) {
                ckl::eltwise_chain(shape, ScaleByRstd{centered, rstd}, LoadBias{bias}, AddBias{}, pack);
            } else {
                ckl::eltwise_chain(shape, ScaleByRstd{centered, rstd}, pack);
            }
        }
    }
    if constexpr (normalize_subblock_tiles == 0) {
        rstd.pop_front(this_block_height);  // normalize_subblocks pops it row by row
    }
}

template <
    typename CenteredBuffer,
    typename RstdBuffer,
    typename WeightBuffer,
    typename BiasBuffer,
    typename ScratchBuffer,
    typename OutputBuffer>
FORCE_INLINE void normalize_block(
    uint32_t this_block_height,
    CenteredBuffer& centered,
    RstdBuffer& rstd,
    WeightBuffer& weight,
    BiasBuffer& bias,
    ScratchBuffer& window,
    OutputBuffer& output) {
    if constexpr (resident_shard) {
        const uint32_t block_pages = this_block_height * input_row_stride;
        output.reserve_back(block_pages);
        normalize_chain(
            this_block_height,
            centered,
            rstd,
            weight,
            bias,
            window,
            ckl::PackTile<ckl::output(
                cb_output_tiles,
                ckl::ReservePolicy::None,
                ckl::PushPolicy::None,
                ckl::DataFormatReconfig::Enabled,
                ckl::TileAddressing::Strided)>{output, ckl::StridedTileRange{0, input_row_stride}});
        output.push_back(block_pages);
    } else {
        normalize_chain(
            this_block_height,
            centered,
            rstd,
            weight,
            bias,
            window,
            ckl::PackTile<streamed_output(
                cb_normalized, normalize_subblock_tiles != 0 ? output_blocked : final_windowed)>{output});
    }
}

// b (row 0 of each page) -> full tiles, so normalize_block can add it by DEST reuse. Drains cb_bias.
template <typename BiasBuffer, typename ExpandedBuffer>
FORCE_INLINE void expand_bias_block(BiasBuffer& bias, ExpandedBuffer& bias_expanded) {
    ckl::unary_bcast<ckl::BroadcastDim::Row, ckl::input(cb_bias), ckl::output(cb_bias_expanded)>(
        ckl::IterationShape::tiles(block_width_tiles), bias, bias_expanded);
}

// ROW_MAJOR: the block's sticks -> tiles of the resident block, one tile-row per helper block.
template <typename SticksBuffer, typename InputBuffer>
FORCE_INLINE void tilize_block(uint32_t this_block_height, SticksBuffer& sticks, InputBuffer& input) {
    ckl::tilize<
        block_width_tiles,
        cb_input_sticks,
        cb_input_tiles,
        ckl::tilize_config::InitUninitMode::InitAndUninit,
        ckl::tilize_config::WaitMode::WaitBlock,
        ckl::tilize_config::ReconfigureRegisterDatatypeMode::UnpackAndPackReconfigure,
        exact_input ? ckl::tilize_config::Fp32Mode::Lossless : ckl::tilize_config::Fp32Mode::Fast>(
        sticks, input, this_block_height);
}

// ROW_MAJOR: the normalized block -> sticks, one tile-row per helper block. Drains cb_input_tiles.
template <typename InputBuffer, typename SticksBuffer>
FORCE_INLINE void untilize_block(uint32_t this_block_height, InputBuffer& normalized, SticksBuffer& sticks) {
    ckl::untilize<block_width_tiles, cb_input_tiles, cb_output_sticks>(normalized, sticks, this_block_height);
}

}  // namespace

void kernel_main() {
    // (the exact path allocates no cb_row_stat: its startup output is the output CB)
    compute_kernel_hw_startup(cb_input_tiles, cb_reduce_mask, exact_statistics ? cb_output_tiles : cb_row_stat);

    using namespace aten_layer_norm;
    const uint32_t core_tile_rows = get_arg_val<uint32_t>(compute_rt::TILE_ROWS);
    [[maybe_unused]] const bool is_group_root = get_arg_val<uint32_t>(compute_rt::ROOT) != 0;
    // of the slice, in the row
    [[maybe_unused]] const uint32_t affine_tiles_before = get_arg_val<uint32_t>(compute_rt::FIRST_WIDTH_TILE);
    [[maybe_unused]] const uint32_t affine_tiles_after = get_arg_val<uint32_t>(compute_rt::TILES_AFTER);
    const uint32_t epsilon_bits = get_common_arg_val<uint32_t>(compute_common::EPSILON_BITS);

    DataflowBuffer input(cb_input_tiles);
    DataflowBuffer mask(cb_reduce_mask);
    DataflowBuffer weight(cb_weight);
    DataflowBuffer bias(cb_bias);
    DataflowBuffer row_stat(cb_row_stat);
    DataflowBuffer row_scratch(cb_row_scratch);
    DataflowBuffer centered(cb_centered);
    DataflowBuffer row_mean(cb_row_mean);
    DataflowBuffer row_mean_lo(cb_row_mean_lo);
    DataflowBuffer row_tail(cb_row_tail);
    DataflowBuffer row_sum(cb_row_sum);
    DataflowBuffer rstd_in(cb_rstd_in);
    DataflowBuffer partial(cb_partial);
    DataflowBuffer partial_exact(cb_partial_exact);
    DataflowBuffer gather(cb_gather);
    DataflowBuffer combined(cb_combined);
    DataflowBuffer output(cb_output_tiles);
    DataflowBuffer input_sticks(cb_input_sticks);
    DataflowBuffer output_sticks(cb_output_sticks);
    DataflowBuffer input_stream(cb_input_stream);
    DataflowBuffer residual_stream(cb_residual_stream);
    DataflowBuffer bias_expanded(cb_bias_expanded);
    DataflowBuffer normalize_window(cb_normalize_window);
    DataflowBuffer row_mean_fpu(cb_row_mean_fpu);
    DataflowBuffer partial_exact_fpu(cb_partial_exact_fpu);
    [[maybe_unused]] DataflowBuffer affine_packed(cb_affine_packed);
    [[maybe_unused]] DataflowBuffer statistics_out(cb_statistics_out);

    // One buffer object per CB: the regime only selects which of them a phase writes to / reads from.
    DataflowBuffer& mean_out =
        width_split ? (split_mean ? partial_exact : partial) : (split_mean ? row_mean : row_stat);
    DataflowBuffer& rstd_source = width_split ? rstd_in : row_stat;
    DataflowBuffer& normalized = row_major ? input : output;
    DataflowBuffer& bias_source = affine_fused ? bias_expanded : bias;  // what normalize_block adds
    [[maybe_unused]] DataflowBuffer& mean_out_view = width_split ? partial_exact_fpu : row_mean_fpu;  // stat_views
    DataflowBuffer& center_mean = stat_views ? row_mean_fpu : row_stat;
    DataflowBuffer& mean_expanded = width_split ? partial_exact : row_mean;

    // affine_full_row: step to this core's slice once, in block 0 -- the slice is then the front of the CB, as
    // when the reader loads it. Each operand right before its first use: the combine kernel takes the weight
    // behind the mean's rendezvous and the bias behind the variance's.
    const auto skip_to_slice = [&]([[maybe_unused]] DataflowBuffer& operand, [[maybe_unused]] uint32_t block_idx) {
        if constexpr (affine_full_row) {
            if (block_idx == 0 && affine_tiles_before != 0) {
                operand.wait_front(affine_tiles_before);
                operand.pop_front(affine_tiles_before);
            }
        }
    };

    if constexpr (bias_expand_early) {
        MaybeDeviceZoneScope("C-expand-bias");
        expand_bias_block(bias, bias_expanded);
    }

    // The packed affine broadcast: the injector packs before its first statistics (its writer is waiting to send).
    [[maybe_unused]] bool packs_affine = true;
    if constexpr (packed_affine_broadcast && (has_weight || has_bias)) {
        packs_affine = get_arg_val<uint32_t>(compute_rt::IS_INJECTOR) != 0;
        if (packs_affine) {
            MaybeDeviceZoneScope("C-exact-pack-affine");
            if constexpr (has_weight) {
                weight.wait_front(block_width_tiles);
            }
            if constexpr (has_bias) {
                bias.wait_front(block_width_tiles);
            }
            gen_layer_norm::exact::pack_affine<cb_weight, cb_bias, cb_affine_packed, has_weight, has_bias, exact_input>(
                affine_packed, block_width_tiles);
        }
    }

    const uint32_t num_blocks_this_core = (core_tile_rows + block_height - 1) / block_height;
    uint32_t rows_left = core_tile_rows;
    // exact_statistics: this core's first tile-row within its image (row_resident's fifth runtime argument: the
    // core's first tile-row of the tensor), for the images' last tile-rows (tile padding of H).
    [[maybe_unused]] uint32_t row_in_image = 0;
    if constexpr (exact_statistics && exact_last_tile_rows != 0 && !group_matrices) {
        row_in_image = get_arg_val<uint32_t>(compute_rt::FIRST_TILE_ROW) % image_tile_rows;
    }
    for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {
        // Only the last block of a core may be short (it is the last thing every ring sees).
        const uint32_t this_block_height = rows_left < block_height ? rows_left : block_height;
        rows_left -= this_block_height;

        if constexpr (exact_statistics) {
            // layer_norm_rows_exact: per tile-row its statistics (one float32 stats tile in cb_row_mean), then its
            // output; the row's input pages are released behind it. weight / bias are waited for only where they
            // are first read (pack_affine, behind the first row's statistics): the statistics run under their
            // load (the affine multicast takes ~14 us on 64 cores, about the input read).
            for (uint32_t row = 0; row < this_block_height; ++row) {
                bool pad_rows = false;  // an image's last tile-row with H padding (k = 1; k >= 2: GroupTiles)
                if constexpr (exact_last_tile_rows != 0 && !group_matrices) {
                    pad_rows = row_in_image == image_tile_rows - 1;
                    row_in_image = pad_rows ? 0 : row_in_image + 1;
                }
                {
                    MaybeDeviceZoneScope("C-exact-stats");
                    // (a split row: this slice's partial into cb_partial; the group's statistics come from the
                    // combine below)
                    gen_layer_norm::exact::row_statistics<
                        cb_input_tiles,
                        cb_row_mean,
                        emit_statistics && !exact_split_rows,
                        cb_statistics_out,
                        partial_width,
                        exact_last_tile_rows,
                        group_width_tiles,
                        image_tile_rows,
                        exact_split_rows,
                        cb_partial,
                        one_pass_statistics>(
                        input,
                        row_mean,
                        statistics_out,
                        partial,
                        block_width_tiles,
                        inv_width_bits,
                        epsilon_bits,
                        pad_rows,
                        lane_count_bits,
                        inv_lane_count_bits);
                }
                if constexpr (packed_affine_broadcast && (has_weight || has_bias)) {
                    if (block_idx == 0 && row == 0) {  // packed already (here, or on the injector and multicast)
                        MaybeDeviceZoneScope("C-exact-packed-wait");
                        affine_packed.wait_front(gen_layer_norm::exact::packed_affine_tiles(block_width_tiles));
                    }
                } else if constexpr (has_weight || has_bias) {
                    if (block_idx == 0 && row == 0) {  // once per kernel, behind the first row's statistics
                        MaybeDeviceZoneScope("C-exact-pack-affine");
                        if constexpr (has_weight) {
                            weight.wait_front(block_width_tiles);
                        }
                        if constexpr (has_bias) {
                            bias.wait_front(block_width_tiles);
                        }
                        if constexpr (!group_matrices) {  // k >= 2: the normalize reads w / b tiles as they are
                            gen_layer_norm::exact::
                                pack_affine<cb_weight, cb_bias, cb_affine_packed, has_weight, has_bias, exact_input>(
                                    affine_packed, block_width_tiles);
                            affine_packed.wait_front(gen_layer_norm::exact::packed_affine_tiles(block_width_tiles));
                        }
                    }
                }
                if constexpr (exact_split_rows) {
                    // (behind pack_affine: the group's exchange of this row's partials runs under it)
                    MaybeDeviceZoneScope("C-exact-combine");
                    gen_layer_norm::exact::combine_statistics<
                        cb_gather,
                        cb_row_mean,
                        emit_statistics,
                        cb_statistics_out,
                        exact_last_tile_rows,
                        exact_split>(
                        gather,
                        row_mean,
                        statistics_out,
                        split_merge_weights,
                        inv_split_count_bits,
                        epsilon_bits,
                        pad_rows);
                }
                MaybeDeviceZoneScope("C-exact-normalize");
                gen_layer_norm::exact::row_normalize<
                    cb_input_tiles,
                    cb_row_mean,
                    cb_affine_packed,
                    cb_output_tiles,
                    exact_normalize_window,
                    has_weight,
                    has_bias,
                    partial_width,
                    exact_last_tile_rows,
                    group_width_tiles,
                    image_tile_rows,
                    cb_weight,
                    cb_bias>(input, row_mean, output, block_width_tiles, pad_rows);
            }
            continue;
        }
        if constexpr (row_major) {
            if constexpr (has_residual) {
                start_short_block(this_block_height, input);
            }
            block_op<op_layout>([&] { tilize_block(this_block_height, input_sticks, input); });
        }
        if constexpr (has_residual && row_major) {
            block_op<op_residual_add>([&] { residual_add_in_place(this_block_height, residual_stream, input); });
        } else if constexpr (has_residual) {
            block_op<op_residual_add>(
                [&] { residual_add_block(this_block_height, input_stream, residual_stream, input); });
        }
        {
            MaybeDeviceZoneScope("C-mean");
            block_op<op_row_mean>([&] { row_mean_block(this_block_height, input, mask, mean_out, row_tail, row_sum); });
            if constexpr (stat_views) {
                // The statistic's pages, to its second index (nothing moves).
                mean_out_view.reserve_back(this_block_height);
                mean_out_view.push_back(this_block_height);
            }
        }
        if constexpr (width_split) {
            // ---- rendezvous 1: the group's mean ----
            if constexpr (split_mean) {
                MaybeDeviceZoneScope("C-ship-split");
                block_op<op_share_split>([&] {
                    split_block<cb_partial_exact, true>(
                        this_block_height, partial_exact, partial_exact_fpu, row_stat, row_scratch, partial);
                });
            }
            if (is_group_root) {
                MaybeDeviceZoneScope("C-combine-mean");
                block_op<op_combine>([&] {
                    if constexpr (mean_self_add) {
                        combine_mean_block(this_block_height, gather, combined);
                    } else {
                        combine_block<stat_tiles * group_size, false>(
                            this_block_height, epsilon_bits, gather, mask, combined);
                    }
                });
            }
        }
        if constexpr (split_mean) {
            MaybeDeviceZoneScope("C-split");
            block_op<op_mean_split>([&] {
                split_block<cb_row_mean, false>(
                    this_block_height, row_mean, row_mean_fpu, row_stat, row_scratch, row_mean_lo);
                if constexpr (center_exact) {
                    expand_mean_block(this_block_height, center_mean, row_mean_lo, row_scratch, mean_expanded);
                }
            });
        }
        {
            MaybeDeviceZoneScope("C-center");
            block_op<op_center>([&] {
                center_block(this_block_height, input, center_mean, row_mean_lo, mean_expanded, mask, centered);
            });
        }
        {
            MaybeDeviceZoneScope("C-square");
            block_op<op_square_accumulate>([&] { square_accumulate_block(this_block_height, centered, row_scratch); });
        }
        if constexpr (width_split) {
            // ---- rendezvous 2: the group's variance; c * w fills the wait ----
            {
                MaybeDeviceZoneScope("C-var-share");
                block_op<op_row_variance>([&] {
                    row_variance_block<cb_partial, false>(this_block_height, epsilon_bits, row_scratch, mask, partial);
                });
            }
            if (is_group_root) {
                MaybeDeviceZoneScope("C-combine-var");
                block_op<op_combine>(
                    [&] { combine_block<group_size, true>(this_block_height, epsilon_bits, gather, mask, combined); });
            }
            if constexpr (has_weight) {
                skip_to_slice(weight, block_idx);
            }
            if constexpr (weight_prescaled) {
                MaybeDeviceZoneScope("C-weight");
                block_op<op_weight>([&] { weight_block(this_block_height, centered, weight); });
            }
        } else {
            if constexpr (round_trip_passes && !stat_views) {
                // rstd is indexed by row in normalize_block and is cb_row_stat's second lifetime in the block
                // (its only one under stat_views: the mean's copy never enters it).
                close_ring_cycle(row_stat, this_block_height);
            }
            MaybeDeviceZoneScope("C-variance");
            block_op<op_row_variance>([&] {
                row_variance_block<cb_row_stat, true>(this_block_height, epsilon_bits, row_scratch, mask, row_stat);
            });
        }
        if constexpr (has_bias) {
            skip_to_slice(bias, block_idx);
        }
        if constexpr (affine_fused && !bias_expand_early) {
            if (block_idx == 0) {
                MaybeDeviceZoneScope("C-expand-bias");
                expand_bias_block(bias, bias_expanded);
            }
        }
        if constexpr (round_trip_passes) {
            MaybeDeviceZoneScope("C-normalize");
            block_op<op_normalize>([&] {
                normalize_block(this_block_height, centered, rstd_source, weight, bias, normalize_window, normalized);
            });
        } else {
            MaybeDeviceZoneScope("C-normalize");
            close_ring_cycle(row_scratch, this_block_height);  // expanded rstd is indexed by row
            block_op<op_normalize>([&] {
                expand_rstd_block(this_block_height, rstd_source, row_scratch);
                normalize_block(
                    this_block_height, centered, row_scratch, weight, bias_source, normalize_window, normalized);
            });
        }
        if constexpr (row_major) {
            block_op<op_layout>([&] { untilize_block(this_block_height, normalized, output_sticks); });
        }
    }

    // Release the operands held for the whole kernel so every CB ends balanced.
    [[maybe_unused]] const uint32_t affine_tiles_held = block_width_tiles + (affine_full_row ? affine_tiles_after : 0);
    // (the packed affine broadcast: only the injector was handed weight / bias)
    if constexpr (has_weight) {
        if (packs_affine) {
            weight.pop_front(affine_tiles_held);
        }
    }
    if constexpr (affine_fused) {
        bias_expanded.pop_front(block_width_tiles);  // expand_bias_block drained cb_bias itself
    } else if constexpr (has_bias) {
        if (packs_affine) {
            bias.pop_front(affine_tiles_held);
        }
    }
    if constexpr (has_mask_tile) {
        mask.wait_front(1);
        mask.pop_front(1);
    }
    if constexpr (exact_statistics && (has_weight || has_bias) && !group_matrices) {
        affine_packed.pop_front(gen_layer_norm::exact::packed_affine_tiles(block_width_tiles));
    }
}

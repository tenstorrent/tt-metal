// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_group_norm compute kernel (the adopted gen_group_norm engine's) (root and worker variants of one source,
// compile-time `is_root`).
//
// Block schedule (op_design.md, Blocking Model), one block = (1 sample, block_rows tile rows, block_width tiles):
//
//   publish_pivot_block      root: column sums of the sample's first tile rows -> group means -> hand-off
//   centre_block             d = x - pivot, in place (cb_centred_tiles aliases cb_input_tiles); on the core that
//                            owns a sample's padded last tile row, d of the padding rows is then set to 0
//   moments_block            per channel column sum(d) and sum(d*d) -> hand-off (writer scatters them to the root).
//                            The hand-off is chunk by chunk, [sum(d) x chunk columns][sum(d*d) x chunk columns]
//                            per chunk of the block (one chunk: [stat 0 x block_width][stat 1 x block_width]), so
//                            that the writer scatters a chunk's rows while the next chunk is computed and only the
//                            last chunk's rows are left for the moment every late core of the group is done
//   solve_group_stats_block  root: gathered sums -> e, s per group -> scale, shift rows -> hand-off (multicast).
//                            Only row 0 of a per-column stat tile carries data, and the solve is SFPU work on
//                            whole tiles, so (`solve_packed`) the rows of up to 32 channel columns are first
//                            packed onto the rows of ONE tile (pack_stat_rows: matmul against the row
//                            selectors), solved there, and put back on row 0 of their row tiles
//                            (unpack_stat_rows): the SFPU chain runs on block_width / 32 tiles, not block_width.
//                            The host packs only where that is bit-neutral (bfloat16 statistics: the matmul
//                            takes the rows as SrcA, which holds a bfloat16 mantissa exactly, not a float32 one)
//   normalize_block          y = d * scale + shift -> cb_output_tiles
//
// The block is resident and column-major from the core's stagger column: slot s (cb index = s * block_rows +
// row) holds tensor column (stagger_col + s) % block_width, the order the reader loads and the writer stores
// in. Every per-column walk is a contiguous run; a walk against per-column operands (pivot, scale, shift: in
// tensor column order) is two runs, split at the slot of tensor column 0.
//
// Streamed block (compile-time `stream_cols` < block_width, host knob): the reader hands the block over
// `stream_cols` columns at a time, and centre_block / moments_block run per chunk while the next ones load
// (per-column results, so the chunking changes no value). Each chunk is one helper invocation per operation.
// The chunk's centred tiles are popped from cb_centred_tiles once its moments are taken (so the next chunk is
// at the front for the reduce) and normalize_block reads the block through cb_input_tiles, the id the pages
// are still held under. Unstreamed (one chunk: a resident shard, a float32 input whose cb_input_tiles is
// unpacked straight to DEST): cb_centred_tiles is popped once, after normalize_block, as before.
//
// Banked split (compile-time `row_slots`, host plan): the block is ONE tile column and its slots are row ranges
// of it, `num_slots` on this core, each the range one gather row sums (the ranges of the one-chunk row split, so
// every moment is the sum of the same tiles in the same order). The walks are the same walks over slots; what
// changes is the per-column operand of a slot (pivot, scale, shift): the block's one column for every slot, not
// the slot's own. The hand-over is then one pair of moment rows per slot, more than a payload of the root
// (`handoff_tiles`, the nominal count of the rendezvous CBs, covers both; `payload_tiles` is the root's).
//
// Streamed two pass (compile-time `two_pass`, host plan: an interleaved block that cannot stay resident; with
// `row_slots`). The slots of the block are its SUB-BLOCKS, and the schedule runs over them twice:
//   pass 1   per sub-block: centre_block + moments_block as above (the chunk is one slot), then the sub-block is
//            let go: cb_centred_tiles and cb_input_tiles are both popped
//   combine  unchanged (a gather row per sub-block, as the banked split has per slot)
//   pass 2   per sub-block, read again by the reader: centre_block (the same operation on the same operands, so
//            the same d the moments were taken of), normalize_block of that sub-block, both popped
// cb_input_tiles / cb_centred_tiles are a ring of a few sub-blocks, pushed and popped `sub_block_tiles` pages at
// a time whatever the sub-block's rows (the last slot of a core may be short: `last_slot_rows`), so both ids stay
// in lockstep and a sub-block is one linear run from the front. The pivot payload stays in cb_bcast_in for pass
// 2 (it is not popped after pass 1) and the scale / shift payload lands behind it: `scale_base`.
//
// Regime shard_resident (compile-time `shard_resident`): the block is the core's own input shard, consumed
// where it lies, so it is ROW-MAJOR (cb index = row * block_width + col). cb_input_tiles (and the root's
// cb_pivot_src_tiles) are ids on the input shard, cb_centred_tiles and cb_output_tiles are ids on the output
// shard: centre_block packs input shard -> output shard, normalize_block transforms the output shard in place.
// Only the tile order of the walks changes (`block_row_major`); the schedule and every CB count are the same.
//
// ROW_MAJOR legs of that regime (the math stays on tiles):
//   tilize_block    `input_row_major`: the shard's rows (cb_input_sticks) -> the tile block (cb_input_tiles), one
//                   helper call over the block. The root tilizes the pivot rows first, publishes the pivot (the
//                   group waits on it) and then tilizes the rest. centre_block is then in place in the tile
//                   block (cb_centred_tiles is an id on the same pages), as in the interleaved regime.
//   untilize_block  `output_row_major`: normalize_block transforms the tile block in place
//                   (cb_normalized_tiles) and one helper call untilizes it into cb_output_sticks.
// Where the tile block and the stick CBs live (the output shard, a block of their own, the input shard for an
// in-place call) is the host's CB inventory; this file only sees the ids.
//
// Compact statistics (compile-time `compact_stats`, host plan: a resident shard of whole group periods whose
// per-column statistic row tiles do not fit L1 otherwise). The schedule is the same; what a phase hands over is
// smaller, and the work rings and rendezvous CBs hold ONE statistic's rows (`handoff_tiles` = the block width):
//   publish_pivot_block      unchanged; the writer packs the pivot rows 32 columns to a tile for the multicast
//                            and every core's writer unpacks them into cb_bcast_in
//   moments_block            each statistic's rows go to cb_work_b and are contracted to group space right away
//                            (contract_groups, the first half of spread_groups, against this core's own
//                            membership tiles): the hand-over is `group_cols` tiles per statistic
//   solve_group_stats_block  root: the gather is one group-space row per core; its sums are scaled
//                            (scale_groups) and expanded one statistic at a time (expand_groups) into
//                            cb_handoff_out, the writer packs each into cb_packed_in, and the solve chain runs
//                            on the packed tiles against the packed weight / bias rows, in place
//                            (cb_packed_out is an id on the pages of cb_packed_in)
//   normalize_block          the scale rows arrive in cb_bcast_in and the shift rows in cb_shift_rows, an id on
//                            the pages of cb_work_b: they are expanded to full tiles in place
//
// Exact pivot (compile-time `exact_pivot`, host plan: a float32 input with float32 statistics). The FPU reads its
// operands at a 10-bit mantissa, so a pivot that is a mean taken by it, and broadcast by it, is up to 2^-9 of its
// own size away from the group's values: d = x - pivot is then far from centred when the mean is large against
// the spread, and a constant group never cancels. The pivot is p = r + m instead:
//   r   one element of each group on every row of the group's lanes, bit for bit (cb_pivot_rep, built by the
//       root's reader on the pages of cb_handoff_out)
//   m   the mean of x - r over the pivot rows: the difference is taken in DEST (both operands unpacked straight
//       to it), the reduce and the spread are the ones of the plain pivot
//   p   r + m in DEST, m broadcast over the rows (its 10 bits are what the FPU gave it anyway), packed over r
//       (tile i is unpacked before it is packed): the pivot hand-over as before, but the tiles carry the pivot
//       on every row
// centre_block reads the pivot tiles through cb_pivot_full (an id on the pages of cb_bcast_in that is unpacked
// straight to DEST) instead of a row broadcast, which goes through the FPU's operand register. (Compact
// statistics send the pivot as packed rows: there the writers copy row 0 back onto the rows of each tile.)
// `pivot_regime_dynamic` (host knob): the exact pivot is taken per block, where the root's reader found a tight
// group; its verdict is one word on the page behind the per-group values, read here (read_tile_value: the same
// value on the three threads) and, by every core of the group, behind the pivot tiles of cb_bcast_in. A block
// that is not tight runs the plain pivot and the broadcast centring, operation for operation what they were.
// cb_pivot_rep is popped at the end of the block: that is what tells the reader the pages are free for the next block's
// values.
//
// Grid pivot (compile-time `pivot_grid`, host plan: a bfloat16 input under an fp32 DEST). d = x - pivot is stored
// back as bfloat16, so a pivot that is not a multiple of the step of x costs the stored d up to half that step
// (the extremes of a large sample: a step of 2^-5 against a pivot of thousandths). The root rounds the pivot
// rows to the step the reader chose per group (cb_pivot_rep: c = 1.5 * 2^23 * step on row 0 of a tile per channel
// column): p <- (p + c) - c in DEST, whose 24-bit sum ends at the step. Two row-scoped SFPU operations per
// channel column, between the spread and the hand-over; nothing else of the schedule changes (the centring is
// the FPU's broadcast subtraction as before: a pivot on that grid has few bits).
// Groups of whole tile columns (`pivot_grid_scalar`): one constant per pivot row tile, so the two operations are
// scalar ones on the spread matmul's DEST tile, in its post-compute hook: no chain, no pass of its own.
//
// Exact statistics (compile-time `exact_stats`, host plan: a bfloat16 input under an fp32 DEST; aten_group_norm's
// torch-grade numerics). SrcA / SrcB hold a 10-bit mantissa, so a float32 statistic read by the FPU is cut to
// ~2^-11 of itself; here none is:
//   moments_block            sum(d) as before (d is bfloat16: exact operands); the per-lane sums of d*d are packed
//                            to cb_sq_rows, an id unpacked straight to DEST, and summed over the rows on the SFPU
//                            (reduce, ReduceFp32Mode::Accurate)
//   solve_group_stats_block  the sum over the cores on the SFPU (cb_gather is unpacked straight to DEST); the group
//                            spread (exact_spread_stats) keeps spread_groups' FPU matmuls but hands them each row
//                            as three tf32-exact parts on rows 0 / 4 / 8 (SplitStatRows, a matmul keeps rows
//                            apart), sums the parts' images back on the SFPU and applies k in fp32 there (the
//                            stats matrix is 0 / 1); the solve reads e, s through an id unpacked straight to DEST
//   normalize_block          y = shift + d * scale in one fp32 SFPU multiply-add (Addcmul), scale and shift rows
//                            broadcast over the rows straight into DEST (unary_bcast of cb_scale_shift_fp32: the
//                            unpacker's lossless 32-bit row broadcast); the packer rounds y once
// The host keeps d = x - pivot exact in bfloat16 (pivot 0 unless a group is tight; see the engine's EXACT_STATS).
// The spread exchange keeps spread_groups (its partial sums cross cores as float32 rows): tf32-grade there.
//
// mean / rstd (compile-time `write_stats`, root; aten_group_norm Refinement 2): ahead of the solve chain a short
// chain takes mean = pivot + e (the pivot rows, kept in cb_bcast_in on the root until here and read losslessly
// through cb_pivot_stats_fp32), and the solve chain itself packs rstd (the very value the scale is made of: it keeps
// it in D1 and makes the scale in D2). Both go into cb_stats_rows, an id on the work ring the solve does not read
// (empty until the block ends), for the root's reader, which writes them out; the ring is reclaimed (reserve_back on
// that id) before its next use. Only the mean chain is added to the root's path to the scale / shift multicast.
//
// Every step is a kernel_lib helper. Caller-managed CB operations are the ones the helpers' headers hand over:
// WaitUpfrontNoPop / NoWaitNoPop inputs (popped here), (None, None) chain operands with a tile base, and the
// nominal-size padding of the rendezvous payloads.
//
// RAW LLK, one place: the row-scoped SFPU elements of the solve chain (Row* below, used while the rows of a
// solve tile that carry data lie in its first 16: row 0 of a row tile per channel column, or the first
// `solve_rows_per_tile` rows of a packed solve tile). Helper limitation: the chain's SFPU elements (MulBinary,
// SubBinary, AddBinary, Relu, AddUnary, Rsqrt, Negative) and the `*_tile` calls under them run VectorMode::RC
// with the LLK's 8 iterations per face, i.e. 32 SFPU iterations per tile, and take neither a vector mode nor an
// iteration count; only the rows that carry a channel column are read after the solve (row broadcasts, the
// unpack selectors). The Row* elements are still chain elements (the chain owns their init, the DEST window,
// every CB operation and reconfig); each calls the SAME SFPU routine its helper twin calls, with VectorMode::R
// and ROW_SFPU_ITERATIONS per face (2 per 4 rows: 4 SFPU iterations per tile for a row tile, 8 for a packed
// tile of 8 columns), the same instructions on the lanes of those rows (results bit-identical, measured). What
// would close the gap: a vector-mode / iteration parameter on the chain's SFPU elements.
// The same call, once more: RoundPivotToGrid, the grid pivot's two scalar operations in the post-compute hook of
// the spread matmul (matmul_block hands the hook its DEST tile; a chain element cannot run there).
// RAW SFPI, one routine: calculate_split_stat_rows (SplitStatRows, exact statistics), which moves the parts of
// row 0 onto rows 4 and 8 of the tile in DEST. Helper limitation: kernel_lib has no element that writes one tile
// row from another (Typecast / BitwiseAnd act on every row in place, and a row tile's other rows are zero); a
// split onto separate tiles would need a work ring of twice the statistic payload, which the L1 of the widest
// plans does not hold (e.g. 92 KB free at (2, 4096, 960)). The chain element around it is a chain element as above.

#include <cstdint>
#include <type_traits>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/reduce.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/binary/sfpu/basic.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/broadcast/bcast.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/core/optional.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/activations.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/math.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/misc.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/scalar.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/ternary/ternary.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp"
#include "adopt_compat_compute.hpp"  // adopt-eval shim
#include "ttnn/cpp/ttnn/operations/aten_group_norm/device/kernels/aten_group_norm_args.hpp"

namespace ckl = compute_kernel_lib;

namespace {

constexpr uint32_t cb_input_tiles = get_named_compile_time_arg_val("cb_input_tiles");
constexpr uint32_t cb_centred_tiles = get_named_compile_time_arg_val("cb_centred_tiles");
constexpr uint32_t cb_output_tiles = get_named_compile_time_arg_val("cb_output_tiles");
constexpr uint32_t cb_pivot_src_tiles = get_named_compile_time_arg_val("cb_pivot_src_tiles");
constexpr uint32_t cb_affine_rows = get_named_compile_time_arg_val("cb_affine_rows");
constexpr uint32_t cb_scaler = get_named_compile_time_arg_val("cb_scaler");
constexpr uint32_t cb_group_spread = get_named_compile_time_arg_val("cb_group_spread");
constexpr uint32_t cb_handoff_out = get_named_compile_time_arg_val("cb_handoff_out");
constexpr uint32_t cb_bcast_in = get_named_compile_time_arg_val("cb_bcast_in");
constexpr uint32_t cb_gather = get_named_compile_time_arg_val("cb_gather");
constexpr uint32_t cb_work_a = get_named_compile_time_arg_val("cb_work_a");
constexpr uint32_t cb_work_b = get_named_compile_time_arg_val("cb_work_b");
constexpr uint32_t cb_tail_mask = get_named_compile_time_arg_val("cb_tail_mask");
constexpr uint32_t cb_input_sticks = get_named_compile_time_arg_val("cb_input_sticks");
constexpr uint32_t cb_normalized_tiles = get_named_compile_time_arg_val("cb_normalized_tiles");
constexpr uint32_t cb_output_sticks = get_named_compile_time_arg_val("cb_output_sticks");
constexpr uint32_t cb_row_pack = get_named_compile_time_arg_val("cb_row_pack");
constexpr uint32_t cb_row_unpack = get_named_compile_time_arg_val("cb_row_unpack");
constexpr uint32_t cb_load_credit = get_named_compile_time_arg_val("cb_load_credit");
constexpr uint32_t cb_spread_out = get_named_compile_time_arg_val("cb_spread_out");
constexpr uint32_t cb_spread_in = get_named_compile_time_arg_val("cb_spread_in");
constexpr uint32_t cb_packed_in = get_named_compile_time_arg_val("cb_packed_in");
constexpr uint32_t cb_packed_out = get_named_compile_time_arg_val("cb_packed_out");
constexpr uint32_t cb_shift_rows = get_named_compile_time_arg_val("cb_shift_rows");
constexpr uint32_t cb_pivot_rep = get_named_compile_time_arg_val("cb_pivot_rep");
constexpr uint32_t cb_pivot_full = get_named_compile_time_arg_val("cb_pivot_full");
// Exact statistics: ids unpacked straight to an fp32 DEST, on the pages of cb_work_a / cb_work_b / cb_bcast_in.
constexpr uint32_t cb_work_a_fp32 = get_named_compile_time_arg_val("cb_work_a_fp32");
constexpr uint32_t cb_work_b_fp32 = get_named_compile_time_arg_val("cb_work_b_fp32");
constexpr uint32_t cb_scale_shift_fp32 = get_named_compile_time_arg_val("cb_scale_shift_fp32");
// mean / rstd (see the file header): the root packs them into cb_stats_rows (an id on a work ring) and reads the
// pivot rows through cb_pivot_stats_fp32 (an id on cb_bcast_in unpacked straight to DEST).
constexpr bool write_stats = get_named_compile_time_arg_val("write_stats") != 0;
constexpr uint32_t cb_stats_rows = get_named_compile_time_arg_val("cb_stats_rows");
constexpr uint32_t cb_pivot_stats_fp32 = get_named_compile_time_arg_val("cb_pivot_stats_fp32");
constexpr bool stats_on_work_b = get_named_compile_time_arg_val("stats_on_work_b") != 0;

// Block knobs (single source: the host plan).
constexpr uint32_t block_width_tiles = get_named_compile_time_arg_val("block_width_tiles");
constexpr uint32_t pivot_rows_tiles = get_named_compile_time_arg_val("pivot_rows_tiles");
// Columns of the block per reader hand-over; block_width_tiles = the whole block at once (unstreamed).
constexpr uint32_t stream_cols = get_named_compile_time_arg_val("stream_cols");
// Banked split: the slots of the block are row ranges of its one tile column (see the file header).
constexpr bool row_slots = get_named_compile_time_arg_val("row_slots") != 0;
// Most slots of a core's block (the block width, or the most row ranges of a core in the banked split).
constexpr uint32_t slots_nominal = get_named_compile_time_arg_val("slots_nominal");
// Streamed two pass (see the file header); `sub_block_tiles` is the push / pop quantum of the input ring.
constexpr bool two_pass = get_named_compile_time_arg_val("two_pass") != 0;
constexpr uint32_t sub_block_tiles = get_named_compile_time_arg_val("sub_block_tiles");
static_assert(!two_pass || (get_named_compile_time_arg_val("row_slots") != 0 && stream_cols == 1));
constexpr bool block_streamed = !two_pass && stream_cols < slots_nominal;
constexpr uint32_t gather_tiles_per_col = get_named_compile_time_arg_val("gather_tiles_per_col");
constexpr uint32_t group_tiles = get_named_compile_time_arg_val("group_tiles");
constexpr bool is_root = get_named_compile_time_arg_val("is_root") != 0;
// A combine group of ONE core (its own root; host knob `solo_group`, the plan's): nothing of the combine
// crosses the NoC, so the writer takes no part in it. The pivot and the scale / shift rows are packed straight
// into cb_bcast_in (this kernel is then its producer and its consumer; the writer never touches it), and the
// core's own moment rows are the group's sums: they are copied from cb_handoff_out into tensor column order in
// place of the gather and its reduce over the cores (a sum of one row). The host sets it only where that copy
// is bit-neutral (bfloat16 statistics: the reduce it replaces rounds a float32 row, the copy does not).
constexpr bool solo_group = get_named_compile_time_arg_val("solo_group") != 0;
static_assert(!solo_group || is_root);
static_assert(!row_slots || (block_width_tiles == 1 && !solo_group));
// Compact statistics (see the file header); `group_cols` is the group periods of the block.
constexpr bool compact_stats = get_named_compile_time_arg_val("compact_stats") != 0;
constexpr uint32_t group_cols = get_named_compile_time_arg_val("group_cols");
// Group-space tiles of a block's two statistics: what a core hands over and the root gathers per tile row.
constexpr uint32_t group_stat_tiles = get_named_compile_time_arg_val("num_stats") * group_cols;
static_assert(
    !compact_stats ||
    (get_named_compile_time_arg_val("shard_resident") != 0 && !row_slots && !solo_group &&
     get_named_compile_time_arg_val("group_straddling") != 0 && get_named_compile_time_arg_val("spread_peers") == 0));
// Where the root packs what the group's cores read from cb_bcast_in.
constexpr uint32_t cb_group_out = solo_group ? cb_bcast_in : cb_handoff_out;
// The resident block is a shard: row-major tile order (see the file header).
constexpr bool block_row_major = get_named_compile_time_arg_val("shard_resident") != 0;
// ROW_MAJOR legs: the input shard is tilized into the tile block / the tile block is untilized into the output.
constexpr bool input_row_major = get_named_compile_time_arg_val("input_row_major") != 0;
constexpr bool output_row_major = get_named_compile_time_arg_val("output_row_major") != 0;
// A resident shard of several whole samples (host plan): one block each; an id on the shard walks it block by
// block, so the root's pivot id is moved a whole block per block.
constexpr bool multi_block_shard = block_row_major && get_named_compile_time_arg_val("shard_blocks") > 1;
// What normalize_block packs into: the output itself, or the tile block on its way to the untilize.
constexpr uint32_t cb_normalize_dst = output_row_major ? cb_normalized_tiles : cb_output_tiles;
// The id normalize_block reads the centred block through (see the file header).
constexpr uint32_t cb_normalize_src = block_streamed ? cb_input_tiles : cb_centred_tiles;
constexpr bool has_weight = get_named_compile_time_arg_val("has_weight") != 0;
constexpr bool has_bias = get_named_compile_time_arg_val("has_bias") != 0;
// The centring difference is taken in DEST (SFPU) instead of on the FPU: set for a float32 input.
constexpr bool centre_in_dest = get_named_compile_time_arg_val("centre_in_dest") != 0;
// Exact statistics (see the file header): no float32 statistic on SrcA / SrcB, normalize in one fp32 MAD.
// `exact_spread`: the group spread too (every plan but the spread exchange).
constexpr bool exact_stats = get_named_compile_time_arg_val("exact_stats") != 0;
constexpr bool exact_spread = get_named_compile_time_arg_val("exact_spread") != 0;
static_assert(!exact_stats || (!block_row_major && !solo_group && !compact_stats && !centre_in_dest));
static_assert(!exact_spread || exact_stats);
// normalize_block as one fp32 SFPU multiply-add (host knob, same eligibility as exact_stats).
constexpr bool exact_normalize = get_named_compile_time_arg_val("exact_normalize") != 0;
static_assert(!exact_normalize || (!block_row_major && !compact_stats));
// Where the second-moment rows are packed for their column sum: the work ring, or (exact statistics) its id that
// the SFPU column sum reads straight into DEST.
constexpr uint32_t cb_sq_rows = exact_stats ? cb_work_a_fp32 : cb_work_a;
constexpr ReduceFp32Mode stat_reduce_mode = exact_stats ? ReduceFp32Mode::Accurate : ReduceFp32Mode::Fast;
constexpr uint32_t FLOAT32_ONE_BITS = 0x3F800000;
constexpr uint32_t epsilon_bits = get_named_compile_time_arg_val("epsilon_bits");
// Exact pivot (see the file header).
constexpr bool exact_pivot = get_named_compile_time_arg_val("exact_pivot") != 0;
static_assert(!exact_pivot || (centre_in_dest && get_named_compile_time_arg_val("spread_peers") == 0));
// The id the pivot rows are read through into DEST: the tile block itself after a tilize (already unpacked
// straight to DEST), else the reader's pivot rows.
constexpr uint32_t cb_pivot_exact = get_named_compile_time_arg_val("input_row_major") != 0
                                        ? cb_input_tiles
                                        : get_named_compile_time_arg_val("cb_pivot_src_exact");
constexpr bool pivot_regime_dynamic = get_named_compile_time_arg_val("pivot_regime_dynamic") != 0;
static_assert(!pivot_regime_dynamic || (exact_pivot && get_named_compile_time_arg_val("compact_stats") == 0));
// A float32 shard is tilized bit-exactly (its CB is unpacked straight to an fp32 DEST, like cb_input_tiles).
constexpr ckl::tilize_config::Fp32Mode tilize_fp32 =
    centre_in_dest ? ckl::tilize_config::Fp32Mode::Lossless : ckl::tilize_config::Fp32Mode::Fast;
// A streamed block is column-major, and its cb_input_tiles is read by the FPU in normalize_block.
static_assert(!block_streamed || (!block_row_major && !centre_in_dest));
constexpr ckl::Approx rsqrt_approx =
    get_named_compile_time_arg_val("rsqrt_approx") != 0 ? ckl::Approx::Fast : ckl::Approx::Exact;

// One rendezvous payload: [stat 0 x block_width_tiles][stat 1 x block_width_tiles]. Every push and pop of
// cb_handoff_out / cb_bcast_in is this nominal count, so their rings never move off their base.
// Both are derived on the host (cb_inventory: the CB capacities) and only read here.
constexpr uint32_t num_stats = get_named_compile_time_arg_val("num_stats");
constexpr uint32_t handoff_tiles = get_named_compile_time_arg_val("handoff_tiles");
constexpr uint32_t gather_tiles = get_named_compile_time_arg_val("gather_tiles");
// A payload of the root (pivot rows in its first half; scale rows, shift rows): the front of the nominal count.
constexpr uint32_t payload_tiles = num_stats * block_width_tiles;
static_assert(compact_stats ? block_width_tiles <= handoff_tiles : payload_tiles <= handoff_tiles);
// Where a block's moment rows are packed: the hand-off itself, or the ring they are contracted from.
constexpr uint32_t cb_moment_rows = compact_stats ? cb_work_b : cb_handoff_out;
// Where normalize_block finds the shift rows of the block's columns.
constexpr uint32_t cb_shift_src = compact_stats ? cb_shift_rows : cb_bcast_in;
// Where the scale / shift payload starts in cb_bcast_in: at its front, or (streamed two pass) behind the pivot
// payload, which is kept for pass 2.
constexpr uint32_t scale_base = two_pass ? handoff_tiles : 0;
constexpr uint32_t bcast_held_tiles = scale_base + handoff_tiles;  // popped when the block is done
constexpr uint32_t shift_src_offset = compact_stats ? 0 : scale_base + block_width_tiles;

// The solve (root): `solve_tiles` tiles per statistic, `solve_rows_per_tile` channel columns on the rows of
// each; `row_select_tiles` selector tiles when the rows are packed (0: one row tile per column, as gathered).
// Host knobs (the plan), only read here.
constexpr uint32_t solve_tiles = get_named_compile_time_arg_val("solve_tiles");
constexpr uint32_t solve_rows_per_tile = get_named_compile_time_arg_val("solve_rows_per_tile");
constexpr uint32_t row_select_tiles = get_named_compile_time_arg_val("row_select_tiles");
constexpr bool solve_packed = row_select_tiles > 0;
constexpr uint32_t solve_payload_tiles = num_stats * solve_tiles;  // [e tiles][s tiles] -> [scale][shift]
// The group spread is applied after the rows are packed (groups that stay inside one tile column), not before.
constexpr bool spread_packed_rows = solve_packed && get_named_compile_time_arg_val("group_tiles") == 1 &&
                                    get_named_compile_time_arg_val("group_straddling") == 0;
// Exact spread (exact_spread_stats): its e, s rows end in cb_work_a, read by the solve through the id unpacked
// straight to DEST. Where the spread's last step is an FPU matmul (groups of one tile column, straddling groups),
// they are still the parts' images on rows 0 / 4 / 8, and the solve chain's first step sums them (times k for
// groups inside one tile column: the stats matrix is 0 / 1; straddling groups had k applied in group space).
constexpr uint32_t cb_exact_stats = cb_work_a;
constexpr uint32_t cb_exact_stats_fp32 = cb_work_a_fp32;
constexpr bool solve_sums_parts = exact_spread && (get_named_compile_time_arg_val("group_straddling") != 0 ||
                                                   get_named_compile_time_arg_val("group_tiles") == 1);
constexpr uint32_t solve_sum_bits = get_named_compile_time_arg_val("group_straddling") != 0
                                        ? FLOAT32_ONE_BITS
                                        : get_named_compile_time_arg_val("stats_scale_bits");
// Where the solve chain reads the statistics and packs scale / shift. Packed: the two work rings (the row
// tiles are packed work_b -> work_a, solved work_a -> work_b, unpacked work_b -> hand-off). Compact statistics:
// the tiles the writer packed, in place. Exact spread: its ring, read through the id unpacked straight to DEST.
constexpr uint32_t cb_solve_src =
    compact_stats ? cb_packed_in : (solve_packed ? cb_work_a : (exact_spread ? cb_exact_stats : cb_work_b));
constexpr uint32_t cb_solve_read = exact_spread ? cb_exact_stats_fp32 : cb_solve_src;
constexpr uint32_t cb_solve_dst = compact_stats ? cb_packed_out : (solve_packed ? cb_work_b : cb_group_out);
// mean / rstd go to the work ring the solve does not read (the host places cb_stats_rows on it).
static_assert(
    !write_stats || (!solve_packed && !compact_stats && !solo_group && !block_row_major &&
                     stats_on_work_b == (cb_solve_src == cb_work_a)));
// The root keeps the pivot payload in cb_bcast_in until the mean is taken (the streamed two pass keeps it anyway).
constexpr bool root_keeps_pivot = write_stats && is_root && !two_pass;
// The solve chain's DEST slots: rstd stays in D1 when it is written out, so the scale then goes to D2 (weight given;
// without weight the scale is rstd itself) and the bias rows to D3 (DEST_AUTO_LIMIT is 4 at an fp32 half-sync).
constexpr ckl::Dst solve_scale_slot = (write_stats && has_weight) ? ckl::Dst::D2 : ckl::Dst::D1;
constexpr ckl::Dst solve_bias_slot = write_stats ? ckl::Dst::D3 : ckl::Dst::D2;

// Spread-matrix slots in cb_group_spread.
constexpr uint32_t PIVOT_MATRIX = 0;
constexpr uint32_t STATS_MATRIX = 1;
constexpr uint32_t spread_matrices = get_named_compile_time_arg_val("spread_matrices");
// Groups that straddle tile columns: group and tile boundaries coincide every group period, cb_group_spread
// holds the lane-membership tiles of the block's columns of one period (`spread_matrices`: the period, or the
// block when the period is cut into chunks), and the spread constant k is applied as a scalar (fp32 bits),
// indexed by PIVOT_MATRIX / STATS_MATRIX.
constexpr bool group_straddling = get_named_compile_time_arg_val("group_straddling") != 0;
// Spread exchange (host plan: a group period cut into channel chunks, `spread_peers` roots): the block's columns
// hold only part of each group, so the root's contraction is a partial sum. It goes to the writer
// (cb_spread_out), which trades it with the period's other roots, and the rows of all of them come back in
// cb_spread_in, `spread_in_tiles_per_run` tiles per run with one root per row: their column sum is the group sum.
constexpr bool spread_exchange = get_named_compile_time_arg_val("spread_peers") > 0;
constexpr uint32_t spread_in_tiles_per_run = get_named_compile_time_arg_val("spread_in_tiles_per_run");
static_assert(!spread_exchange || group_straddling);
constexpr uint32_t spread_scale_bits[] = {
    get_named_compile_time_arg_val("pivot_scale_bits"), get_named_compile_time_arg_val("stats_scale_bits")};
// Real rows of the sample's last tile row (0: H*W is a multiple of 32, no padding to mask).
constexpr uint32_t tail_valid_rows = get_named_compile_time_arg_val("tail_valid_rows");

using ckernel::PoolType;
using ckernel::ReduceDim;
using ckl::BinaryFpuOp;
using ckl::BroadcastDim;
using ckl::DataFormatReconfig;
using ckl::DestAccumulation;
using ckl::Dst;
using ckl::InputTileMapping;
using ckl::IterationShape;
using ckl::PopPolicy;
using ckl::PushPolicy;
using ckl::ReduceInputBlockShape;
using ckl::ReduceInputPolicy;
using ckl::ReservePolicy;
using ckl::TileAddressing;
using ckl::WaitPolicy;

// How a per-channel-column operand (one stat row tile per column of the block) is indexed by a walk over the
// block: by the outer index of the column-major walk, by the inner index of the row-major one.
// Banked split: every slot is a row range of the block's one column, so the operand is one tile for all of them.
constexpr InputTileMapping stat_mapping =
    row_slots ? InputTileMapping::Scalar : (block_row_major ? InputTileMapping::Row : InputTileMapping::Col);
static_assert(!row_slots || (!block_row_major && get_named_compile_time_arg_val("tail_valid_rows") == 0));

// The work CBs are rings read with linear tile indices (bulk reduces, chain operands with a tile base, the
// column-indexed shift tiles). A linear run must not straddle the ring end, so every stage leaves its work
// ring at its base: `advance_ring` moves both pointers by `tiles` empty pages.
ALWI void advance_ring(DataflowBuffer& ring, uint32_t tiles) {
    if (tiles > 0) {
        ring.reserve_back(tiles);
        ring.push_back(tiles);
        ring.wait_front(tiles);
        ring.pop_front(tiles);
    }
}

// Pages that bring a work ring (capacity handoff_tiles) back to its base after `advanced` pages went through.
constexpr uint32_t ring_remainder(uint32_t advanced) {
    return (handoff_tiles - advanced % handoff_tiles) % handoff_tiles;
}

// Grid pivot (see the file header). Only row 0 of a pivot row tile carries data: one pair of SFPU iterations.
constexpr bool pivot_grid = get_named_compile_time_arg_val("pivot_grid") != 0;
static_assert(
    !pivot_grid ||
    (get_named_compile_time_arg_val("exact_pivot") == 0 && get_named_compile_time_arg_val("spread_peers") == 0 &&
     get_named_compile_time_arg_val("centre_in_dest") == 0));
constexpr int PIVOT_ROW_SFPU_ITERATIONS = 2;
// Groups of whole tile columns: every lane of a pivot row tile has one constant, so the rounding is two scalar
// SFPU operations on the spread matmul's own DEST tile (RoundPivotToGrid below), not a chain of its own.
constexpr bool pivot_grid_scalar = pivot_grid && get_named_compile_time_arg_val("group_straddling") == 0 &&
                                   get_named_compile_time_arg_val("channels_per_group") % 32 == 0;
// The reader's constants are in the statistic format; the SFPU takes a float32 pattern (bfloat16 is its top half).
constexpr uint32_t pivot_grid_bits_shift = get_named_compile_time_arg_val("stat_elem_bytes") == 4 ? 0 : 16;

// ---- Row-scoped SFPU chain elements (raw LLK: see the file header) ----
// Rows of a solve tile that carry a channel column: one (a row tile per column), or the packed columns.
constexpr uint32_t solve_valid_rows = (solve_packed || compact_stats) ? solve_rows_per_tile : 1;
// VectorMode::R visits faces 0 and 1 (tile rows 0..15, every lane); a face's eight SFPU iterations walk its
// rows in order, two iterations per four rows. The chain is row-scoped while the valid rows lie in those faces.
constexpr uint32_t SFPU_FACE_ROWS = 16;
constexpr uint32_t SFPU_ROWS_PER_ITERATION_PAIR = 4;
constexpr bool solve_row_scoped = solve_valid_rows <= SFPU_FACE_ROWS;
constexpr int ROW_SFPU_ITERATIONS =
    2 * ((solve_valid_rows + SFPU_ROWS_PER_ITERATION_PAIR - 1) / SFPU_ROWS_PER_ITERATION_PAIR);
static_assert(!solve_row_scoped || ROW_SFPU_ITERATIONS <= 8);

template <Dst In0, Dst In1, Dst Out>
struct RowMulBinary : ckl::BinaryOp<RowMulBinary<In0, In1, Out>, In0, In1, Out> {
    static ALWI void init() { mul_binary_tile_init(); }
    static ALWI void exec_impl(uint32_t slot_offset) {
        MATH((SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_sfpu_binary_mul,
            (APPROX, ckernel::BinaryOp::MUL, ROW_SFPU_ITERATIONS, DST_ACCUM_MODE),
            ckl::to_u32(In0) + slot_offset,
            ckl::to_u32(In1) + slot_offset,
            ckl::to_u32(Out) + slot_offset,
            VectorMode::R)));
    }
};

template <Dst In0, Dst In1, Dst Out, int ITERATIONS = ROW_SFPU_ITERATIONS>
struct RowSubBinary : ckl::BinaryOp<RowSubBinary<In0, In1, Out, ITERATIONS>, In0, In1, Out> {
    static ALWI void init() { sub_binary_tile_init(); }
    static ALWI void exec_impl(uint32_t slot_offset) {
        MATH((SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_sfpu_binary,
            (APPROX, ckernel::BinaryOp::SUB, ITERATIONS, DST_ACCUM_MODE, ckernel::DstRoundingMode::Default),
            ckl::to_u32(In0) + slot_offset,
            ckl::to_u32(In1) + slot_offset,
            ckl::to_u32(Out) + slot_offset,
            VectorMode::R)));
    }
};

template <Dst In0, Dst In1, Dst Out, int ITERATIONS = ROW_SFPU_ITERATIONS>
struct RowAddBinary : ckl::BinaryOp<RowAddBinary<In0, In1, Out, ITERATIONS>, In0, In1, Out> {
    static ALWI void init() { add_binary_tile_init(); }
    static ALWI void exec_impl(uint32_t slot_offset) {
        MATH((SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_sfpu_binary,
            (APPROX, ckernel::BinaryOp::ADD, ITERATIONS, DST_ACCUM_MODE, ckernel::DstRoundingMode::Default),
            ckl::to_u32(In0) + slot_offset,
            ckl::to_u32(In1) + slot_offset,
            ckl::to_u32(Out) + slot_offset,
            VectorMode::R)));
    }
};

template <Dst Slot>
struct RowRelu : ckl::UnaryOp<RowRelu<Slot>, Slot> {
    static ALWI void init() { relu_tile_init(); }
    static ALWI void exec_impl(uint32_t slot_offset) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            _relu_min_,
            (sfpi::vFloat, APPROX, ROW_SFPU_ITERATIONS, uint32_t),
            ckl::to_u32(Slot) + slot_offset,
            VectorMode::R,
            0 /*threshold*/));
    }
};

template <Dst Slot>
struct RowAddUnary : ckl::UnaryOp<RowAddUnary<Slot>, Slot> {
    uint32_t param0;
    constexpr explicit RowAddUnary(uint32_t p) noexcept : param0(p) {}
    static ALWI void init() { binop_with_scalar_tile_init(); }
    ALWI void exec(uint32_t /*i*/, uint32_t slot_offset) const {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_binop_with_scalar,
            (APPROX, ADD_UNARY, ROW_SFPU_ITERATIONS, DST_ACCUM_MODE),
            ckl::to_u32(Slot) + slot_offset,
            VectorMode::R,
            param0));
    }
};

template <ckl::Approx fast, Dst Slot>
struct RowRsqrt : ckl::UnaryOp<RowRsqrt<fast, Slot>, Slot> {
    static ALWI void init() { rsqrt_tile_init(); }
    static ALWI void exec_impl(uint32_t slot_offset) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_rsqrt,
            (APPROX, ROW_SFPU_ITERATIONS, DST_ACCUM_MODE, fast == ckl::Approx::Fast),
            ckl::to_u32(Slot) + slot_offset,
            VectorMode::R));
    }
};

template <Dst Slot>
struct RowNegative : ckl::UnaryOp<RowNegative<Slot>, Slot> {
    static ALWI void init() { negative_tile_init(); }
    static ALWI void exec_impl(uint32_t slot_offset) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            _calculate_negative_,
            (APPROX, ROW_SFPU_ITERATIONS),
            ckl::to_u32(Slot) + slot_offset,
            VectorMode::R));
    }
};

}  // namespace

#ifdef TRISC_MATH
#include "sfpu/ckernel_sfpu_converter.h"

namespace ckernel::sfpu {
// Exact statistics (RAW SFPI, see the file header): row 0 of a statistic row tile in DEST -> x = hi + mid + lo as
// three tf32-exact parts on tile rows 0, 4 and 8 (each keeps at most the 10 mantissa bits SrcA / SrcB hold, so an
// FPU matmul takes it whole). One call for the whole tile (VectorMode::RC_custom: face f at dst_reg[8f..8f+7]). An
// SFPU row of a face is 4 tile rows x 8 columns: rows 0..3 at [8f] (even columns) and [8f+1] (odd), rows 4..7 at
// [8f+2] / [8f+3], rows 8..11 at [8f+4] / [8f+5]. The parts of rows 1..3 land on rows 1..3 / 5..7 / 9..11 and the
// other rows keep what they held; every consumer is row-local (FPU matmuls, SFPU lanes), and the inverse below reads
// rows 0 / 4 / 8 only, so nothing but row 0 of the source reaches row 0 of a result. CLEAN: every row but the
// parts' is zeroed (for a consumer that sums all 32 rows: the SFPU column reduce; the source's rows 1..3 must then
// be zero, as an SFPU reduce's packed output is). Both differences are exact: each operand pair shares sign and
// exponent.
template <bool APPROXIMATION_MODE, bool CLEAN>
inline void calculate_split_stat_rows() {
    constexpr uint32_t TF32_MASK = 0xFFFFE000u;  // sign, exponent, the 10 leading mantissa bits
    constexpr int FACE_SFPU_ROWS = 8;
#pragma GCC unroll 2
    for (int face = 0; face < 2; ++face) {
#pragma GCC unroll 2
        for (int half = 0; half < 2; ++half) {
            const int row = face * FACE_SFPU_ROWS + half;
            const sfpi::vFloat x = sfpi::dst_reg[row];
            const sfpi::vFloat hi = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vUInt>(x) & TF32_MASK);
            const sfpi::vFloat rest = x - hi;
            const sfpi::vFloat mid = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vUInt>(rest) & TF32_MASK);
            sfpi::dst_reg[row] = hi;
            sfpi::dst_reg[row + 2] = mid;
            sfpi::dst_reg[row + 4] = rest - mid;
            if constexpr (CLEAN) {
                sfpi::dst_reg[row + 6] = 0.0f;  // rows 12..15
            }
        }
    }
    if constexpr (CLEAN) {
#pragma GCC unroll 16
        for (int row = 2 * FACE_SFPU_ROWS; row < 4 * FACE_SFPU_ROWS; ++row) {
            sfpi::dst_reg[row] = 0.0f;  // faces 2 and 3: tile rows 16..31
        }
    }
}

// Exact statistics (RAW SFPI): the inverse of the split, after an FPU matmul has mapped the parts row by row: row 0
// <- (row 0 + row 4 + row 8) * scale in fp32 (rows 1..3 likewise from rows 1..3 / 5..7 / 9..11; the other rows are
// left as they are). Same layout and one call per tile as calculate_split_stat_rows.
template <bool APPROXIMATION_MODE>
inline void calculate_sum_stat_rows(const uint32_t scale_bits) {
    constexpr int FACE_SFPU_ROWS = 8;
    const sfpi::vFloat scale = Converter::as_float(scale_bits);
#pragma GCC unroll 2
    for (int face = 0; face < 2; ++face) {
#pragma GCC unroll 2
        for (int half = 0; half < 2; ++half) {
            const int row = face * FACE_SFPU_ROWS + half;
            const sfpi::vFloat hi = sfpi::dst_reg[row];
            const sfpi::vFloat mid = sfpi::dst_reg[row + 2];
            const sfpi::vFloat lo = sfpi::dst_reg[row + 4];
            sfpi::dst_reg[row] = ((hi + mid) + lo) * scale;
        }
    }
}
}  // namespace ckernel::sfpu
#endif

namespace {

// The split above as a chain element (the chain owns its DEST window, CB operations and reconfig).
template <Dst Slot, bool CLEAN = false>
struct SplitStatRows : ckl::UnaryOp<SplitStatRows<Slot, CLEAN>, Slot> {
    static ALWI void init() { binop_with_scalar_tile_init(); }  // the plain SFPU address mode
    static ALWI void exec_impl(uint32_t slot_offset) {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_split_stat_rows,
            (APPROX, CLEAN),
            ckl::to_u32(Slot) + slot_offset,
            VectorMode::RC_custom));
    }
};

// The sum of the parts' images (times a float32 constant: k, or 1) as a chain element.
template <Dst Slot>
struct SumStatRows : ckl::UnaryOp<SumStatRows<Slot>, Slot> {
    uint32_t scale_bits;
    constexpr explicit SumStatRows(uint32_t bits) noexcept : scale_bits(bits) {}
    static ALWI void init() { binop_with_scalar_tile_init(); }  // the plain SFPU address mode
    ALWI void exec(uint32_t /*i*/, uint32_t slot_offset) const {
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_sum_stat_rows,
            (APPROX),
            ckl::to_u32(Slot) + slot_offset,
            VectorMode::RC_custom,
            scale_bits));
    }
};

// The solve chain's SFPU elements: row-scoped to the rows that carry a channel column (row 0 of a row tile,
// the first `solve_rows_per_tile` rows of a packed solve tile; the rows past them are never selected by
// unpack_stat_rows and stay as the CopyTile left them), whole tiles when those rows reach past faces 0 and 1.
template <Dst In0, Dst In1, Dst Out>
using SolveMul = std::conditional_t<solve_row_scoped, RowMulBinary<In0, In1, Out>, ckl::MulBinary<In0, In1, Out>>;
template <Dst In0, Dst In1, Dst Out>
using SolveSub = std::conditional_t<solve_row_scoped, RowSubBinary<In0, In1, Out>, ckl::SubBinary<In0, In1, Out>>;
template <Dst In0, Dst In1, Dst Out>
using SolveAdd = std::conditional_t<solve_row_scoped, RowAddBinary<In0, In1, Out>, ckl::AddBinary<In0, In1, Out>>;
template <Dst Slot>
using SolveRelu = std::conditional_t<solve_row_scoped, RowRelu<Slot>, ckl::Relu<Slot>>;
template <Dst Slot>
using SolveAddUnary = std::conditional_t<solve_row_scoped, RowAddUnary<Slot>, ckl::AddUnary<Slot>>;
template <Dst Slot>
using SolveRsqrt = std::conditional_t<solve_row_scoped, RowRsqrt<rsqrt_approx, Slot>, ckl::Rsqrt<rsqrt_approx, Slot>>;
template <Dst Slot>
using SolveNegative = std::conditional_t<solve_row_scoped, RowNegative<Slot>, ckl::Negative<Slot>>;

// Grid pivot, groups of whole tile columns: the post-compute hook of the spread matmul (MATH thread, on the
// pivot row tile in DEST before it is packed). p <- (p + c) - c with c the constant of the tile's group: the
// first word of the reader's tile for column `*column`, which then moves on by `columns_per_tile` (the columns a
// matmul output tile stands for: 1, or the group's tiles where a group is summed first).
// RAW LLK (see the file header): the same row-scoped scalar call as RowAddUnary, outside a chain because the
// tile is the matmul's (the helper hands its DEST window to this hook; no CB operation, no reconfig).
struct RoundPivotToGrid {
    uint32_t* column;
    uint32_t columns_per_tile;
    ALWI void operator()(uint32_t /*out_subblock_num_tiles*/) const {
        [[maybe_unused]] const uint32_t constant = read_tile_value(cb_pivot_rep, *column, 0) << pivot_grid_bits_shift;
        *column += columns_per_tile;
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_binop_with_scalar,
            (APPROX, ADD_UNARY, PIVOT_ROW_SFPU_ITERATIONS, DST_ACCUM_MODE),
            0,
            VectorMode::R,
            constant));
        MATH(SFPU_UNARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_binop_with_scalar,
            (APPROX, SUB_UNARY, PIVOT_ROW_SFPU_ITERATIONS, DST_ACCUM_MODE),
            0,
            VectorMode::R,
            constant));
    }
};

template <uint32_t MATRIX>
struct SpreadMatrix {
    ALWI uint32_t operator()(uint32_t /*block*/) const { return MATRIX; }
};

// The three steps of the straddling spread (see spread_groups), each one helper call.
// contract_groups: `runs` runs of spread_matrices row tiles at the front of SRC -> one group-space tile per run
// (lane = group): [1 x P] row tiles times [P x 1] membership tiles.
ALWI void contract_groups(DataflowBuffer& src, DataflowBuffer& spread, DataflowBuffer& contracted, uint32_t runs) {
    ckl::matmul_block<
        false,
        false,
        ckl::LastBlockTarget::Out,
        ckl::OutputCBLayout::SubblockMajor,
        ckl::matmul_config::InitMode::Short,
        ckl::InputPolicy::WaitAndPopPerKBlock,
        ckl::InputPolicy::NoWaitNoPop>(
        src, spread, contracted, contracted, ckl::MatmulBlockShape::of(1, 1, 1, 1, spread_matrices, 1, runs));
}

// scale_groups: `tiles` group-space tiles in FROM -> the same in TO, times the spread constant of MATRIX.
template <uint32_t FROM, uint32_t TO, uint32_t MATRIX>
ALWI void scale_groups(DataflowBuffer& from, DataflowBuffer& to, uint32_t tiles) {
    ckl::eltwise_chain(
        IterationShape::tiles(tiles),
        ckl::CopyTile<ckl::input(FROM)>{from},
        ckl::MulUnary<>{spread_scale_bits[MATRIX]},
        ckl::PackTile<ckl::output(TO)>{to});
}

// expand_groups: `runs` group-space tiles at the front of SRC -> spread_matrices row tiles each (group -> its
// lanes): the group tile times the transposed membership tile of each column.
ALWI void expand_groups(DataflowBuffer& src, DataflowBuffer& spread, DataflowBuffer& dst, uint32_t runs) {
    ckl::matmul_block<
        true,
        false,
        ckl::LastBlockTarget::Out,
        ckl::OutputCBLayout::SubblockMajor,
        ckl::matmul_config::InitMode::Short,
        ckl::InputPolicy::WaitAndPopPerKBlock,
        ckl::InputPolicy::NoWaitNoPop>(
        src, spread, dst, dst, ckl::MatmulBlockShape::of(1, spread_matrices, 1, 1, 1, 1, runs));
}

// spread_groups: `num_tiles` row tiles (row 0 valid, lane = channel) in SRC -> the same count in DST, where
// every lane holds k * (sum over its group's lanes). k and the group segments are the spread matrix MATRIX.
// Groups wider than a tile: the group's `group_tiles` tiles are summed first and the result is replicated.
// Groups that straddle tile columns: each run of spread_matrices row tiles is contracted to ONE
// group-space tile (lane = group) by a K = spread_matrices matmul against the lane-membership tiles,
// scaled by k, and expanded back by a matmul against the transposed membership tiles. Spread exchange: the
// contraction is this chunk's part of the group sums and is summed with the other chunks' in between.
// OTHER is the free work CB (it may be DST when DST is a work CB). SRC (holding the run) and OTHER must be at
// their ring base on entry and are back at it on exit.
// POST: a hook on the group means in DEST before they are packed (the non-straddling realisations only).
template <uint32_t SRC, uint32_t OTHER, uint32_t DST, uint32_t MATRIX, typename POST = ckl::NoPostCompute>
ALWI void spread_groups(
    DataflowBuffer& src,
    DataflowBuffer& other,
    DataflowBuffer& dst,
    DataflowBuffer& scaler,
    DataflowBuffer& spread,
    uint32_t num_tiles,
    POST post = {}) {
    using ckl::matmul_config::InitMode;
    if constexpr (group_straddling) {
        const uint32_t runs = num_tiles / spread_matrices;
        DataflowBuffer spread_out(cb_spread_out);
        contract_groups(src, spread, spread_exchange ? spread_out : other, runs);
        advance_ring(src, ring_remainder(num_tiles));
        if constexpr (spread_exchange) {
            // Sum over the roots of the period: [run][tile][root row] -> one group-space row tile per run.
            DataflowBuffer spread_in(cb_spread_in);
            ckl::reduce<
                PoolType::SUM,
                ReduceDim::REDUCE_COL,
                cb_spread_in,
                cb_scaler,
                OTHER,
                ReduceInputPolicy::WaitUpfrontNoPop>(
                spread_in, scaler, other, ReduceInputBlockShape::of(spread_in_tiles_per_run, 1, runs));
            spread_in.pop_front(runs * spread_in_tiles_per_run);
        }
        scale_groups<OTHER, SRC, MATRIX>(other, src, runs);
        advance_ring(other, ring_remainder(runs));
        expand_groups(src, spread, dst, runs);
        advance_ring(src, ring_remainder(runs));
    } else if constexpr (group_tiles == 1) {
        ckl::matmul_block<
            false,
            false,
            ckl::LastBlockTarget::Out,
            ckl::OutputCBLayout::SubblockMajor,
            InitMode::Short,
            ckl::InputPolicy::WaitAndPopPerKBlock,
            ckl::InputPolicy::NoWaitNoPop,
            POST,
            ckl::NoPreKBlock,
            ckl::NoPostKBlock,
            0,
            ckl::NoKBlockInnerDimFn,
            ckl::NoIn0Source,
            SpreadMatrix<MATRIX>>(
            src, spread, dst, dst, ckl::MatmulBlockShape::of(1, 1, 1, 1, 1, 1, num_tiles), post, {}, 1, 1);
        advance_ring(src, ring_remainder(num_tiles));
    } else {
        const uint32_t num_groups_in_run = num_tiles / group_tiles;
        // Sum the group's tiles (already collapsed to row 0: no within-tile step).
        ckl::reduce<
            PoolType::SUM,
            ReduceDim::REDUCE_ROW,
            SRC,
            cb_scaler,
            OTHER,
            ReduceInputPolicy::BulkWaitBulkPop,
            ckl::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
            ReduceFp32Mode::Fast,
            ckl::ReduceAlgorithm::AccumulateViaAdd,
            ckl::ReduceWithinTile::Skip>(
            src, scaler, other, ReduceInputBlockShape::of(1, group_tiles, num_groups_in_run));
        ckl::matmul_block<
            false,
            false,
            ckl::LastBlockTarget::Out,
            ckl::OutputCBLayout::SubblockMajor,
            InitMode::Short,
            ckl::InputPolicy::WaitAndPopPerKBlock,
            ckl::InputPolicy::NoWaitNoPop,
            POST,
            ckl::NoPreKBlock,
            ckl::NoPostKBlock,
            0,
            ckl::NoKBlockInnerDimFn,
            ckl::NoIn0Source,
            SpreadMatrix<MATRIX>>(
            other, spread, src, src, ckl::MatmulBlockShape::of(1, 1, 1, 1, 1, 1, num_groups_in_run), post, {}, 1, 1);
        advance_ring(other, ring_remainder(num_groups_in_run));
        // One front tile per group, re-read for each of the group's columns.
        ckl::copy<ckl::input(SRC, WaitPolicy::PerTile, PopPolicy::PerTile, InputTileMapping::Col), ckl::output(DST)>(
            IterationShape::grid(num_groups_in_run, group_tiles), src, dst);
        advance_ring(src, ring_remainder(num_tiles + num_groups_in_run));
    }
}

// ---- Exact statistics (see the file header) ----
// restate_stat_rows: `tiles` statistic tiles at the front of SRC, read through SRC_FP32 (its id unpacked straight
// to DEST) -> the same count appended to DST, one chain pass: SUM: the parts' images on rows 0 / 4 / 8 (an FPU
// matmul's output) summed onto row 0 and scaled by the float32 constant `scale_bits` (SumStatRows); SPLIT: row 0
// split into three tf32-exact parts on rows 0 / 4 / 8 (SplitStatRows; CLEAN: the other rows zeroed), ready for an
// FPU matmul. SRC is back at its base on exit.
template <uint32_t SRC_FP32, uint32_t DST, bool SUM, bool SPLIT, bool CLEAN = false>
ALWI void restate_stat_rows(
    DataflowBuffer& src, DataflowBuffer& src_fp32, DataflowBuffer& dst, uint32_t tiles, uint32_t scale_bits = 0) {
    src.wait_front(tiles);
    ckl::eltwise_chain(
        IterationShape::tiles(tiles),
        ckl::CopyTile<ckl::input(SRC_FP32, WaitPolicy::None, PopPolicy::None, InputTileMapping::Block), Dst::D0>{
            src_fp32},
        ckl::Optional<SUM, SumStatRows<Dst::D0>>{scale_bits},
        ckl::Optional<SPLIT, SplitStatRows<Dst::D0, CLEAN>>{},
        ckl::PackTile<ckl::output(DST)>{dst});
    src.pop_front(tiles);
    advance_ring(src, ring_remainder(tiles));
}

// sum_stat_rows: the SFPU column sums (ReduceFp32Mode::Accurate: float32 in DEST throughout) of `shape` = the
// `tiles` tiles at the front of SRC, read through SRC_FP32, times the float32 constant `scale_bits` -> DST, one
// row tile per column of `shape` (row 0; the other rows are packed as zero), where a sum runs over several tiles
// (groups of several tile columns). SRC is back at its base on exit.
template <uint32_t SRC_FP32, uint32_t DST>
ALWI void sum_stat_rows(
    DataflowBuffer& src,
    DataflowBuffer& src_fp32,
    DataflowBuffer& scaler,
    DataflowBuffer& dst,
    ReduceInputBlockShape shape,
    uint32_t tiles,
    uint32_t scale_bits) {
    src.wait_front(tiles);
    ckl::reduce<
        PoolType::SUM,
        ReduceDim::REDUCE_COL,
        SRC_FP32,
        cb_scaler,
        DST,
        ReduceInputPolicy::NoWaitNoPop,
        ckl::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
        ReduceFp32Mode::Accurate>(
        src_fp32,
        scaler,
        dst,
        shape,
        ckl::ReduceInputMemoryLayout::contiguous(),
        ckl::NoAccumulation{},
        [scale_bits](uint32_t dst_idx) {
            binop_with_scalar_tile_init();
            mul_unary_tile(dst_idx, scale_bits);
        });
    src.pop_front(tiles);
    advance_ring(src, ring_remainder(tiles));
}

// exact_spread_stats: the root's statistic rows -> e, s on every lane of their group, without a float32 operand
// on SrcA / SrcB. In: `payload_tiles` rows [sum(d) x block_width][sum(d*d) x block_width] at the front of cb_work_a
// (row 0, other rows zero: the SFPU reduce over the cores). Out: e, s rows (k applied) at the front of
// cb_exact_stats. Every FPU matmul of spread_groups' realisations is kept and given the rows split into parts
// (rows 0 / 4 / 8): it acts on each row of a tile alone, so its output carries the parts' images on the same rows,
// which the SFPU adds back (with k, and the next split, in the same pass; the last sum is the solve chain's first
// step, solve_sums_parts). Both work rings are at their base on entry and on exit.
ALWI void exact_spread_stats(
    DataflowBuffer& work_a,
    DataflowBuffer& work_a_fp32,
    DataflowBuffer& work_b,
    DataflowBuffer& work_b_fp32,
    DataflowBuffer& scaler,
    DataflowBuffer& spread) {
    constexpr uint32_t tiles = payload_tiles;
    constexpr uint32_t k_bits = spread_scale_bits[STATS_MATRIX];
    // Groups of several tile columns end in the SFPU column reduce over all rows of their tiles: a clean split.
    constexpr bool clean_split = !group_straddling && group_tiles > 1;
    restate_stat_rows<cb_work_a_fp32, cb_work_b, false, true, clean_split>(work_a, work_a_fp32, work_b, tiles);
    if constexpr (group_straddling) {
        // Lanes -> group space (contract), sum of the parts with k and split, group space -> lanes (expand); the
        // solve sums the expanded parts (solve_sums_parts).
        constexpr uint32_t runs = tiles / spread_matrices;
        contract_groups(work_b, spread, work_a, runs);
        advance_ring(work_b, ring_remainder(tiles));
        restate_stat_rows<cb_work_a_fp32, cb_work_b, true, true>(work_a, work_a_fp32, work_b, runs, k_bits);
        expand_groups(work_b, spread, work_a, runs);
        advance_ring(work_b, ring_remainder(runs));
    } else {
        // One matmul per tile against the 0 / 1 stats matrix (the group's lanes of the tile, summed onto them).
        ckl::matmul_block<
            false,
            false,
            ckl::LastBlockTarget::Out,
            ckl::OutputCBLayout::SubblockMajor,
            ckl::matmul_config::InitMode::Short,
            ckl::InputPolicy::WaitAndPopPerKBlock,
            ckl::InputPolicy::NoWaitNoPop,
            ckl::NoPostCompute,
            ckl::NoPreKBlock,
            ckl::NoPostKBlock,
            0,
            ckl::NoKBlockInnerDimFn,
            ckl::NoIn0Source,
            SpreadMatrix<STATS_MATRIX>>(
            work_b, spread, work_a, work_a, ckl::MatmulBlockShape::of(1, 1, 1, 1, 1, 1, tiles), {}, {}, 1, 1);
        advance_ring(work_b, ring_remainder(tiles));
        if constexpr (group_tiles > 1) {
            // A group of group_tiles tile columns: the column sum runs over its tiles too, then the group's one
            // row tile is copied (losslessly) onto each of its columns.
            constexpr uint32_t groups = tiles / group_tiles;
            sum_stat_rows<cb_work_a_fp32, cb_work_b>(
                work_a, work_a_fp32, scaler, work_b, ReduceInputBlockShape::of(group_tiles, 1, groups), tiles, k_bits);
            work_b.wait_front(groups);
            ckl::eltwise_chain(
                IterationShape::grid(groups, group_tiles),
                ckl::CopyTile<
                    ckl::input(cb_work_b_fp32, WaitPolicy::None, PopPolicy::None, InputTileMapping::Col),
                    Dst::D0>{work_b_fp32},
                ckl::PackTile<ckl::output(cb_work_a)>{work_a});
            work_b.pop_front(groups);
            advance_ring(work_b, ring_remainder(groups));
        }
    }
}

// pack_stat_rows: `num_stats * block_width_tiles` row tiles (row 0 valid) at the front of ROWS ->
// `num_stats * solve_tiles` tiles in PACKED, column j of a statistic on row j % solve_rows_per_tile of its tile
// j / solve_rows_per_tile. One K-deep matmul per packed tile: sum over its columns of selector(r, 0) x row tile.
// The selectors are held (never popped); ROWS is consumed.
ALWI void pack_stat_rows(DataflowBuffer& row_pack, DataflowBuffer& rows, DataflowBuffer& packed) {
    for (uint32_t stat = 0; stat < num_stats; ++stat) {
        for (uint32_t col = 0; col < block_width_tiles; col += solve_rows_per_tile) {
            const uint32_t cols =
                (block_width_tiles - col < solve_rows_per_tile) ? (block_width_tiles - col) : solve_rows_per_tile;
            ckl::matmul_block<
                false,
                false,
                ckl::LastBlockTarget::Out,
                ckl::OutputCBLayout::SubblockMajor,
                ckl::matmul_config::InitMode::Short,
                ckl::InputPolicy::WaitAndRetainOnLastBlock,
                ckl::InputPolicy::WaitAndPopPerKBlock>(
                row_pack, rows, packed, packed, ckl::MatmulBlockShape::of(1, 1, 1, 1, cols, 1));
        }
    }
}

// unpack_stat_rows: the inverse. Each packed tile at the front of PACKED -> one row tile per column it holds
// (row 0 = that column's row), appended to ROWS in column order: transposed selector (0, r) x packed tile.
ALWI void unpack_stat_rows(DataflowBuffer& row_unpack, DataflowBuffer& packed, DataflowBuffer& rows) {
    for (uint32_t stat = 0; stat < num_stats; ++stat) {
        for (uint32_t col = 0; col < block_width_tiles; col += solve_rows_per_tile) {
            const uint32_t cols =
                (block_width_tiles - col < solve_rows_per_tile) ? (block_width_tiles - col) : solve_rows_per_tile;
            ckl::matmul_block<
                false,
                false,
                ckl::LastBlockTarget::Out,
                ckl::OutputCBLayout::SubblockMajor,
                ckl::matmul_config::InitMode::Short,
                ckl::InputPolicy::WaitAndRetainOnLastBlock,
                ckl::InputPolicy::WaitAndPopPerKBlock>(
                row_unpack, packed, rows, rows, ckl::MatmulBlockShape::of(cols, 1, 1, 1, 1, 1));
        }
    }
}

// tilize_block: `tile_rows` tile rows of the ROW_MAJOR shard -> tiles, appended to the tile block.
ALWI void tilize_block(DataflowBuffer& sticks, DataflowBuffer& tiles, uint32_t tile_rows) {
    ckl::tilize<
        block_width_tiles,
        cb_input_sticks,
        cb_input_tiles,
        ckl::tilize_config::InitUninitMode::InitAndUninit,
        ckl::tilize_config::WaitMode::WaitBlock,
        ckl::tilize_config::ReconfigureRegisterDatatypeMode::UnpackAndPackReconfigure,
        tilize_fp32>(sticks, tiles, tile_rows);
}

}  // namespace

void kernel_main() {
    namespace rt = ::aten_group_norm::engine::compute_rt;
    const uint32_t num_blocks_this_core = get_arg_val<uint32_t>(rt::NUM_BLOCKS);
    const uint32_t block_rows_tiles = get_arg_val<uint32_t>(rt::BLOCK_ROWS_TILES);  // this core's actual rows per block
    [[maybe_unused]] const bool masks_tail =
        get_arg_val<uint32_t>(rt::MASKS_TAIL) != 0;  // owns a sample's last tile row
    // Tensor column of the block's slot 0 (0 for a resident shard): the load and store order.
    const uint32_t stagger_col = get_arg_val<uint32_t>(rt::STAGGER_COL);
    // Columns of the block per centre + moments chunk and per moment hand-over on this core (host: stream_cols,
    // or the whole block on the core that masks a padded tail; the writer walks the hand-off by the same step).
    const uint32_t moment_chunk_cols = get_arg_val<uint32_t>(rt::MOMENT_CHUNK_COLS);
    // Load throttle (host knob, per core; 0: off): the reader issues a chunk's reads only once this kernel is
    // done with the chunk `load_ahead_chunks` before it, told by one credit per finished chunk on cb_load_credit.
    const uint32_t load_ahead_chunks = get_arg_val<uint32_t>(rt::LOAD_AHEAD_CHUNKS);
    // Slots of this core's block: its tile columns, or (banked split) the row ranges it owns.
    const uint32_t num_slots = row_slots ? get_arg_val<uint32_t>(rt::NUM_SLOTS) : block_width_tiles;
    // Slot of tensor column 0 (num_slots: none; the banked split's slots are all one column).
    const uint32_t wrap_slot = row_slots ? num_slots : block_width_tiles - stagger_col;
    // Tile rows of the block's last slot (streamed two pass: what the core's rows leave for it).
    [[maybe_unused]] const uint32_t last_slot_rows =
        two_pass ? get_arg_val<uint32_t>(rt::LAST_SLOT_ROWS) : block_rows_tiles;
    [[maybe_unused]] const uint32_t block_tiles = block_rows_tiles * num_slots;

    compute_kernel_hw_startup(cb_input_tiles, cb_scaler, cb_normalize_dst);

    DataflowBuffer input_tiles(cb_input_tiles);
    DataflowBuffer centred_tiles(cb_centred_tiles);
    DataflowBuffer output_tiles(cb_normalize_dst);
    DataflowBuffer normalize_src(cb_normalize_src);
    DataflowBuffer scaler(cb_scaler);
    DataflowBuffer handoff_out(cb_handoff_out);
    DataflowBuffer bcast_in(cb_bcast_in);
    DataflowBuffer work_a(cb_work_a);
    DataflowBuffer work_b(cb_work_b);
    DataflowBuffer sq_rows(cb_sq_rows);
    // Exact statistics: the work rings and the scale / shift rows read straight into DEST (ids of their own).
    [[maybe_unused]] DataflowBuffer work_a_fp32(cb_work_a_fp32);
    [[maybe_unused]] DataflowBuffer work_b_fp32(cb_work_b_fp32);
    [[maybe_unused]] DataflowBuffer scale_shift(cb_scale_shift_fp32);
    [[maybe_unused]] DataflowBuffer pivot_src_tiles(cb_pivot_src_tiles);
    [[maybe_unused]] DataflowBuffer affine_rows(cb_affine_rows);
    [[maybe_unused]] DataflowBuffer group_spread(cb_group_spread);
    [[maybe_unused]] DataflowBuffer gather(cb_gather);
    [[maybe_unused]] DataflowBuffer row_pack(cb_row_pack);
    [[maybe_unused]] DataflowBuffer row_unpack(cb_row_unpack);
    [[maybe_unused]] DataflowBuffer solve_src(cb_solve_src);
    [[maybe_unused]] DataflowBuffer solve_read(cb_solve_read);
    [[maybe_unused]] DataflowBuffer solve_dst(cb_solve_dst);
    [[maybe_unused]] DataflowBuffer group_out(cb_group_out);
    DataflowBuffer moment_rows(cb_moment_rows);
    DataflowBuffer shift_src(cb_shift_src);
    // Pads cb_handoff_out to its nominal count behind `tiles` real ones (a hand-over is always the nominal count).
    [[maybe_unused]] auto pad_handoff = [&](uint32_t tiles) {
        if (tiles < handoff_tiles) {
            handoff_out.reserve_back(handoff_tiles - tiles);
            handoff_out.push_back(handoff_tiles - tiles);
        }
    };
    // Compact statistics: the block's rows of one statistic (all of cb_work_b's front) -> group space -> hand-off.
    [[maybe_unused]] auto contract_moment_rows = [&]() {
        group_spread.wait_front(spread_matrices);  // this core's own membership tiles, held for the whole kernel
        contract_groups(work_b, group_spread, handoff_out, group_cols);
        advance_ring(work_b, ring_remainder(block_width_tiles));
    };

    const auto block_grid = block_row_major ? IterationShape::grid(block_rows_tiles, block_width_tiles)
                                            : IterationShape::grid(block_width_tiles, block_rows_tiles);

    for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {
        // ---------------- tilize_block (ROW_MAJOR input) ----------------
        // The root tilizes the pivot rows only: the rest follows the pivot hand-off, which gates the group.
        constexpr uint32_t pivot_tiles = pivot_rows_tiles * block_width_tiles;
        if constexpr (input_row_major) {
            DataflowBuffer input_sticks(cb_input_sticks);
            tilize_block(input_sticks, input_tiles, is_root ? pivot_rows_tiles : block_rows_tiles);
        }

        // The pivot of this block: exact where the plan has it and (dynamic regime) the root's reader found a
        // tight group, else plain. One word: the root reads it behind the per-group values, the other cores of
        // the group behind the pivot tiles.
        bool pivot_is_exact = exact_pivot;

        // ---------------- publish_pivot_block (root) ----------------
        if constexpr (is_root) {
            // The plain column sums of the pivot rows: all there is without the exact pivot, and what the dynamic
            // regime computes while the reader makes up its mind (a block that turns out tight drops them).
            if constexpr (!exact_pivot || pivot_regime_dynamic) {
                if constexpr (input_row_major) {
                    // The pivot rows are the first tiles of the tile block: cb_pivot_src_tiles is a second id on
                    // those pages (cb_input_tiles itself is unpacked straight to DEST for a float32 input, which
                    // an FPU reduce must not read). They are in place once cb_input_tiles holds them; nothing is
                    // popped (the id's pointers never move).
                    input_tiles.wait_front(pivot_tiles);
                    ckl::reduce<
                        PoolType::SUM,
                        ReduceDim::REDUCE_COL,
                        cb_pivot_src_tiles,
                        cb_scaler,
                        cb_work_a,
                        ReduceInputPolicy::NoWaitNoPop>(
                        pivot_src_tiles,
                        scaler,
                        work_a,
                        ReduceInputBlockShape::of(pivot_rows_tiles, block_width_tiles));
                } else {
                    ckl::reduce<
                        PoolType::SUM,
                        ReduceDim::REDUCE_COL,
                        cb_pivot_src_tiles,
                        cb_scaler,
                        cb_work_a,
                        ReduceInputPolicy::WaitUpfrontNoPop>(
                        pivot_src_tiles,
                        scaler,
                        work_a,
                        ReduceInputBlockShape::of(pivot_rows_tiles, block_width_tiles));
                }
            }
            if constexpr (exact_pivot) {
                DataflowBuffer pivot_rep(cb_pivot_rep);
                pivot_rep.wait_front(handoff_tiles);
                if constexpr (pivot_regime_dynamic) {
                    pivot_is_exact = read_tile_value(cb_pivot_rep, block_width_tiles, 0) != 0;
                    if (pivot_is_exact) {
                        // Tight: the plain sums are not taken (cb_work_a back at its base, empty).
                        work_a.wait_front(block_width_tiles);
                        work_a.pop_front(block_width_tiles);
                        advance_ring(work_a, ring_remainder(block_width_tiles));
                    }
                }
                if (pivot_is_exact) {
                    // x - r of the pivot rows, in DEST -> cb_work_b; its column sums are what the spread takes.
                    // The pivot rows are read through an id that is unpacked straight to DEST: the tile block,
                    // or (TILE input) a second id on the reader's rows, which never moves (a shard of several
                    // blocks is addressed from its base).
                    DataflowBuffer pivot_exact(cb_pivot_exact);
                    if constexpr (input_row_major) {
                        input_tiles.wait_front(pivot_tiles);
                    } else {
                        pivot_src_tiles.wait_front(pivot_tiles);
                    }
                    const uint32_t pivot_base = (multi_block_shard && !input_row_major) ? block_idx * block_tiles : 0;
                    ckl::eltwise_chain(
                        IterationShape::grid(pivot_rows_tiles, block_width_tiles),
                        ckl::CopyTile<
                            ckl::input(
                                cb_pivot_exact,
                                WaitPolicy::None,
                                PopPolicy::None,
                                InputTileMapping::Block,
                                DataFormatReconfig::Enabled,
                                TileAddressing::Offset),
                            Dst::D0>{pivot_exact, pivot_base},
                        ckl::CopyTile<
                            ckl::input(cb_pivot_rep, WaitPolicy::None, PopPolicy::None, InputTileMapping::Row),
                            Dst::D1>{pivot_rep},
                        ckl::SubBinary<Dst::D0, Dst::D1, Dst::D0>{},
                        ckl::PackTile<ckl::output(cb_work_b)>{work_b});
                    ckl::reduce<PoolType::SUM, ReduceDim::REDUCE_COL, cb_work_b, cb_scaler, cb_work_a>(
                        work_b, scaler, work_a, ReduceInputBlockShape::of(pivot_rows_tiles, block_width_tiles));
                    advance_ring(work_b, ring_remainder(pivot_tiles));
                }
            }
            // The pivot rows are done with (an id on a shard of several blocks is moved a whole block).
            if constexpr (input_row_major) {
                if constexpr (multi_block_shard) {
                    advance_ring(pivot_src_tiles, block_tiles);
                }
            } else {
                pivot_src_tiles.pop_front(multi_block_shard ? block_tiles : pivot_tiles);
            }
            // The spread constants are held for the whole kernel (matmul reads them NoWaitNoPop).
            group_spread.wait_front(spread_matrices);
            if (pivot_is_exact) {
                if constexpr (exact_pivot) {
                    // m on the group's lanes -> cb_work_b; p = r + m on every row, packed over r (the pages of
                    // cb_handoff_out).
                    DataflowBuffer pivot_rep(cb_pivot_rep);
                    spread_groups<cb_work_a, cb_work_b, cb_work_b, PIVOT_MATRIX>(
                        work_a, work_b, work_b, scaler, group_spread, block_width_tiles);
                    work_b.wait_front(block_width_tiles);
                    ckl::eltwise_chain(
                        IterationShape::tiles(block_width_tiles),
                        ckl::CopyTile<
                            ckl::input(cb_pivot_rep, WaitPolicy::None, PopPolicy::None, InputTileMapping::Block),
                            Dst::D0>{pivot_rep},
                        ckl::UnaryBcast<
                            BroadcastDim::Row,
                            ckl::input(cb_work_b, WaitPolicy::None, PopPolicy::None, InputTileMapping::Block),
                            Dst::D1>{work_b},
                        ckl::AddBinary<Dst::D0, Dst::D1, Dst::D0>{},
                        ckl::PackTile<ckl::output(cb_group_out)>{group_out});
                    work_b.pop_front(block_width_tiles);
                    advance_ring(work_b, ring_remainder(block_width_tiles));
                }
            } else if constexpr (pivot_grid_scalar) {
                // Rounded to the step of each group inside the spread: p <- (p + c) - c on the matmul's DEST
                // tile, c read from the reader's tile of the group's first column (cb_pivot_rep is on the pages
                // of cb_handoff_out: a column's constant is read before the pivot rows reach its page).
                DataflowBuffer pivot_rep(cb_pivot_rep);
                pivot_rep.wait_front(handoff_tiles);
                binop_with_scalar_tile_init();
                uint32_t grid_column = 0;
                spread_groups<cb_work_a, cb_work_b, cb_group_out, PIVOT_MATRIX, RoundPivotToGrid>(
                    work_a,
                    work_b,
                    group_out,
                    scaler,
                    group_spread,
                    block_width_tiles,
                    RoundPivotToGrid{&grid_column, group_tiles});
            } else if constexpr (pivot_grid) {
                // The plain pivot rows -> cb_work_b; rounded to the step of each group, p <- (p + c) - c, and
                // packed over c (cb_pivot_rep is on the pages of cb_handoff_out; tile i is unpacked before it
                // is packed).
                DataflowBuffer pivot_rep(cb_pivot_rep);
                spread_groups<cb_work_a, cb_work_b, cb_work_b, PIVOT_MATRIX>(
                    work_a, work_b, work_b, scaler, group_spread, block_width_tiles);
                work_b.wait_front(block_width_tiles);
                pivot_rep.wait_front(handoff_tiles);
                ckl::eltwise_chain(
                    IterationShape::tiles(block_width_tiles),
                    ckl::CopyTile<
                        ckl::input(cb_work_b, WaitPolicy::None, PopPolicy::None, InputTileMapping::Block),
                        Dst::D0>{work_b},
                    ckl::CopyTile<
                        ckl::input(cb_pivot_rep, WaitPolicy::None, PopPolicy::None, InputTileMapping::Block),
                        Dst::D1>{pivot_rep},
                    RowAddBinary<Dst::D0, Dst::D1, Dst::D0, PIVOT_ROW_SFPU_ITERATIONS>{},
                    RowSubBinary<Dst::D0, Dst::D1, Dst::D0, PIVOT_ROW_SFPU_ITERATIONS>{},
                    ckl::PackTile<ckl::output(cb_group_out)>{group_out});
                work_b.pop_front(block_width_tiles);
                advance_ring(work_b, ring_remainder(block_width_tiles));
            } else {
                spread_groups<cb_work_a, cb_work_b, cb_group_out, PIVOT_MATRIX>(
                    work_a, work_b, group_out, scaler, group_spread, block_width_tiles);
            }
            // The pivot fills the front of the nominal payload.
            if constexpr (handoff_tiles > block_width_tiles) {
                group_out.reserve_back(handoff_tiles - block_width_tiles);
                group_out.push_back(handoff_tiles - block_width_tiles);
            }
            if constexpr (input_row_major) {
                if (block_rows_tiles > pivot_rows_tiles) {
                    DataflowBuffer input_sticks(cb_input_sticks);
                    tilize_block(input_sticks, input_tiles, block_rows_tiles - pivot_rows_tiles);
                }
            }
        }

        // ---------------- centre_block + moments_block, one chunk of columns at a time ----------------
        bcast_in.wait_front(handoff_tiles);  // the pivot rows, in tensor column order
        if constexpr (pivot_regime_dynamic && !is_root) {
            pivot_is_exact = read_tile_value(cb_bcast_in, block_width_tiles, 0) != 0;
        }
        // The core that masks a sample's padded tail takes its block as one chunk (the host's
        // moment_chunk_cols): the mask is packed in place at offsets from the write pointer of
        // cb_centred_tiles, which is back at the block's first tile only once the whole block is centred.
        const uint32_t chunk_step = moment_chunk_cols;
        // centre_block of the slots [slot, chunk_end), `rows` tile rows each: d = x - pivot, in place
        // (cb_centred_tiles is on the pages of cb_input_tiles; on a resident shard it is the output shard). Two
        // runs of whole columns where the chunk crosses the slot of tensor column 0. Streamed two pass: the
        // chunk is the sub-block at the front of the ring, in both passes.
        auto centre_chunk = [&](uint32_t slot, uint32_t chunk_end, uint32_t rows) {
            for (uint32_t run = 0; run < 2; ++run) {
                const uint32_t run_slot = run == 0 ? slot : (slot > wrap_slot ? slot : wrap_slot);
                const uint32_t run_end = run == 0 ? (chunk_end < wrap_slot ? chunk_end : wrap_slot) : chunk_end;
                if (run_end <= run_slot) {
                    continue;
                }
                const uint32_t col_start = row_slots ? 0 : (run == 0 ? stagger_col + run_slot : run_slot - wrap_slot);
                const uint32_t tile_start = (block_row_major || two_pass) ? 0 : run_slot * rows;
                const auto run_grid = block_row_major ? block_grid : IterationShape::grid(run_end - run_slot, rows);
                if (pivot_is_exact) {
                    if constexpr (exact_pivot) {
                        // Both operands straight to DEST: the pivot tiles carry the pivot on every row.
                        DataflowBuffer pivot_full(cb_pivot_full);
                        ckl::eltwise_chain(
                            run_grid,
                            ckl::CopyTile<
                                ckl::input(
                                    cb_input_tiles,
                                    WaitPolicy::None,
                                    PopPolicy::None,
                                    InputTileMapping::Block,
                                    DataFormatReconfig::Enabled,
                                    TileAddressing::Offset),
                                Dst::D0>{input_tiles, tile_start},
                            ckl::CopyTile<
                                ckl::input(
                                    cb_pivot_full,
                                    WaitPolicy::None,
                                    PopPolicy::None,
                                    stat_mapping,
                                    DataFormatReconfig::Enabled,
                                    TileAddressing::Offset),
                                Dst::D1>{pivot_full, col_start},
                            ckl::SubBinary<Dst::D0, Dst::D1, Dst::D0>{},
                            ckl::PackTile<ckl::output(cb_centred_tiles)>{centred_tiles});
                    }
                } else if constexpr (centre_in_dest) {
                    // float32 input: the FPU takes its operands at a 10-bit mantissa, which would cost the
                    // spread of a group whose mean is large against it. cb_input_tiles is unpacked straight
                    // to DEST at full fp32 (UnpackToDestFp32, its only consumer is this CopyTile) and the
                    // difference is taken in DEST.
                    ckl::eltwise_chain(
                        run_grid,
                        ckl::CopyTile<
                            ckl::input(
                                cb_input_tiles,
                                WaitPolicy::None,
                                PopPolicy::None,
                                InputTileMapping::Block,
                                DataFormatReconfig::Enabled,
                                TileAddressing::Offset),
                            Dst::D0>{input_tiles, tile_start},
                        ckl::UnaryBcast<
                            BroadcastDim::Row,
                            ckl::input(
                                cb_bcast_in,
                                WaitPolicy::None,
                                PopPolicy::None,
                                stat_mapping,
                                DataFormatReconfig::Enabled,
                                TileAddressing::Offset),
                            Dst::D1>{bcast_in, col_start},
                        ckl::SubBinary<Dst::D0, Dst::D1, Dst::D0>{},
                        ckl::PackTile<ckl::output(cb_centred_tiles)>{centred_tiles});
                } else {
                    ckl::eltwise_chain(
                        run_grid,
                        ckl::BinaryFpu<
                            BinaryFpuOp::Sub,
                            ckl::input(
                                cb_input_tiles,
                                WaitPolicy::None,
                                PopPolicy::None,
                                InputTileMapping::Block,
                                DataFormatReconfig::Enabled,
                                TileAddressing::Offset),
                            ckl::input(
                                cb_bcast_in,
                                BroadcastDim::Row,
                                WaitPolicy::None,
                                PopPolicy::None,
                                stat_mapping,
                                DataFormatReconfig::Enabled,
                                TileAddressing::Offset)>{input_tiles, bcast_in, tile_start, col_start},
                        ckl::PackTile<ckl::output(cb_centred_tiles)>{centred_tiles});
                }
            }
        };
        // Streamed two pass: the sub-block's centred tiles are packed; cb_centred_tiles is brought up to the
        // ring quantum behind them (a short last slot), so that it leaves the ring with cb_input_tiles.
        [[maybe_unused]] auto pad_centred = [&](uint32_t tiles) {
            if (tiles < sub_block_tiles) {
                centred_tiles.reserve_back(sub_block_tiles - tiles);
                centred_tiles.push_back(sub_block_tiles - tiles);
            }
            centred_tiles.wait_front(sub_block_tiles);
        };
        for (uint32_t slot = 0; slot < num_slots; slot += chunk_step) {
            const uint32_t chunk_cols = (num_slots - slot < chunk_step) ? (num_slots - slot) : chunk_step;
            const uint32_t chunk_end = slot + chunk_cols;
            // Tile rows of the chunk's slots (streamed two pass: the last sub-block of a core may be short).
            const uint32_t chunk_rows = (two_pass && chunk_end == num_slots) ? last_slot_rows : block_rows_tiles;
            const uint32_t chunk_tiles = chunk_cols * chunk_rows;
            // The reader hands the block over chunk by chunk; nothing is popped (the pages stay resident).
            // Streamed two pass: a sub-block of the ring, popped below.
            input_tiles.wait_front(two_pass ? sub_block_tiles : chunk_end * block_rows_tiles);

            centre_chunk(slot, chunk_end, chunk_rows);

            // H*W not a multiple of 32: d of the padding rows of the sample's last tile row -> 0, in place, so
            // that they add nothing to either moment whatever the padding holds. Column-major: the tail tile
            // of column c is c * block_rows_tiles + block_rows_tiles - 1; row-major block: the last
            // block_width tiles. The chunk is the whole block here, and the host gives this core a full
            // nominal block, so cb_centred_tiles' write pointer is back at the ring base.
            if constexpr (tail_valid_rows > 0) {
                if (masks_tail) {
                    DataflowBuffer tail_mask(cb_tail_mask);
                    tail_mask.wait_front(1);
                    centred_tiles.wait_front(chunk_tiles);  // every centred tile of the chunk is packed
                    const ckl::StridedTileRange tail_tiles =
                        block_row_major ? ckl::StridedTileRange{(block_rows_tiles - 1) * block_width_tiles, 1}
                                        : ckl::StridedTileRange{block_rows_tiles - 1, block_rows_tiles};
                    ckl::eltwise_chain(
                        IterationShape::grid(chunk_cols, 1),
                        ckl::BinaryFpu<
                            BinaryFpuOp::Mul,
                            ckl::input(
                                cb_centred_tiles,
                                WaitPolicy::None,
                                PopPolicy::None,
                                InputTileMapping::Block,
                                DataFormatReconfig::Enabled,
                                TileAddressing::Strided),
                            ckl::input(cb_tail_mask, WaitPolicy::None, PopPolicy::None, InputTileMapping::Scalar)>{
                            centred_tiles, tail_mask, tail_tiles},
                        ckl::PackTile<ckl::output(
                            cb_centred_tiles,
                            ReservePolicy::None,
                            PushPolicy::None,
                            DataFormatReconfig::Enabled,
                            TileAddressing::Strided)>{centred_tiles, tail_tiles});
                    // The masked tiles carry no new credit: one empty revolution of a work ring makes the next
                    // reader of cb_centred_tiles wait for this packer.
                    advance_ring(work_a, handoff_tiles);
                }
            }

            // moments_block, first moment: per channel column, sum of d over the block's rows (upfront wait
            // on the chunk).
            ckl::reduce<
                PoolType::SUM,
                ReduceDim::REDUCE_COL,
                cb_centred_tiles,
                cb_scaler,
                cb_moment_rows,
                ReduceInputPolicy::WaitUpfrontNoPop>(
                centred_tiles,
                scaler,
                moment_rows,
                block_row_major ? ReduceInputBlockShape::of(block_rows_tiles, block_width_tiles)
                                : ReduceInputBlockShape::of(chunk_rows, 1, chunk_cols));
            if constexpr (compact_stats) {
                contract_moment_rows();
            }
            // Second moment: d * d accumulated in DEST over each column's rows, one tile per column (its
            // column sum follows: per chunk, or after the last chunk on a solo core).
            if constexpr (block_row_major) {
                // A column of a row-major block is a strided run (col, col + Wb, ...): the chain's strided walk
                // steps the stride on its outer index only, so each column is one whole-shape accumulation.
                // (One chain setup per channel column of the block, not per tile.)
                for (uint32_t col = 0; col < block_width_tiles; ++col) {
                    const ckl::StridedTileRange column{col, block_width_tiles};
                    ckl::eltwise_chain(
                        IterationShape::grid(block_rows_tiles, 1),
                        ckl::BinaryFpu<
                            BinaryFpuOp::Mul,
                            ckl::input(
                                cb_centred_tiles,
                                WaitPolicy::None,
                                PopPolicy::None,
                                InputTileMapping::Block,
                                DataFormatReconfig::Enabled,
                                TileAddressing::Strided),
                            ckl::input(
                                cb_centred_tiles,
                                WaitPolicy::None,
                                PopPolicy::None,
                                InputTileMapping::Block,
                                DataFormatReconfig::Enabled,
                                TileAddressing::Strided),
                            Dst::D0,
                            DestAccumulation::WholeShape>{centred_tiles, centred_tiles, column, column},
                        ckl::PackTile<ckl::output(
                            cb_work_a,
                            ReservePolicy::OneUpfront,
                            PushPolicy::OneAtEnd,
                            DataFormatReconfig::Enabled,
                            TileAddressing::Direct,
                            DestAccumulation::WholeShape)>{work_a});
                }
            } else {
                // Exact statistics: the rows go to cb_sq_rows, an id the SFPU column sum below reads straight
                // into DEST (the products of bfloat16 d are exact, their per-lane sums float32).
                ckl::eltwise_chain(
                    IterationShape::grid(chunk_cols, chunk_rows),
                    ckl::BinaryFpu<
                        BinaryFpuOp::Mul,
                        ckl::input(cb_centred_tiles, WaitPolicy::None, PopPolicy::None, InputTileMapping::Block),
                        ckl::input(cb_centred_tiles, WaitPolicy::None, PopPolicy::None, InputTileMapping::Block),
                        Dst::D0,
                        DestAccumulation::PerRow>{centred_tiles, centred_tiles},
                    ckl::PackTile<ckl::output(
                        cb_sq_rows,
                        ReservePolicy::PerOuter,
                        PushPolicy::PerOuter,
                        DataFormatReconfig::Enabled,
                        TileAddressing::Direct,
                        DestAccumulation::PerRow)>{sq_rows});
            }
            if constexpr (!solo_group) {
                // The chunk's second-moment rows complete its hand-over: [sum(d)][sum(d*d)] of its columns.
                ckl::reduce<
                    PoolType::SUM,
                    ReduceDim::REDUCE_COL,
                    cb_sq_rows,
                    cb_scaler,
                    cb_moment_rows,
                    ReduceInputPolicy::WaitAndPopPerTile,
                    ckl::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
                    stat_reduce_mode>(sq_rows, scaler, moment_rows, ReduceInputBlockShape::of(1, chunk_cols));
            }
            if constexpr (compact_stats) {
                contract_moment_rows();
                pad_handoff(group_stat_tiles);  // [sum(d)][sum(d*d)], `group_cols` group-space tiles each
            }
            if constexpr (block_streamed) {
                // The next chunk's centred tiles must be at the front; the pages stay under cb_input_tiles.
                centred_tiles.pop_front(chunk_tiles);
            }
            if constexpr (two_pass) {
                // The sub-block's hand-over is the nominal count; then the sub-block is let go: pass 2 reads it again.
                pad_handoff(num_stats * chunk_cols);
                pad_centred(chunk_tiles);
                centred_tiles.pop_front(sub_block_tiles);
                input_tiles.pop_front(sub_block_tiles);
            }
            if (load_ahead_chunks > 0) {
                DataflowBuffer load_credit(cb_load_credit);
                load_credit.reserve_back(1);
                load_credit.push_back(1);
            }
        }
        if constexpr (!two_pass && !root_keeps_pivot) {
            bcast_in.pop_front(handoff_tiles);  // streamed two pass: the pivot is kept for pass 2
        }
        if constexpr (solo_group) {
            // A solo core reads its own rows as [stat][slot] (see the solo combine below): one reduce at the end.
            ckl::reduce<PoolType::SUM, ReduceDim::REDUCE_COL, cb_work_a, cb_scaler, cb_handoff_out>(
                work_a, scaler, handoff_out, ReduceInputBlockShape::of(1, block_width_tiles));
        }
        advance_ring(sq_rows, ring_remainder(num_slots));
        if constexpr (row_slots && !two_pass) {
            // Fewer slots than the nominal count: the hand-over is padded to it (the writer pops the nominal count).
            const uint32_t pad = handoff_tiles - num_stats * num_slots;
            if (pad > 0) {
                handoff_out.reserve_back(pad);
                handoff_out.push_back(pad);
            }
        }

        // ---------------- solve_group_stats_block (root, inside the combine) ----------------
        if constexpr (is_root) {
            if constexpr (solo_group) {
                // One core: its moment rows [stat][slot] are the group's sums. Into tensor column order
                // [stat][col], two runs per statistic (the slots of columns [0, stagger_col), then the rest).
                handoff_out.wait_front(handoff_tiles);
                for (uint32_t stat = 0; stat < num_stats; ++stat) {
                    for (uint32_t run = 0; run < 2; ++run) {
                        const uint32_t slot_start = run == 0 ? wrap_slot : 0;
                        const uint32_t cols = run == 0 ? stagger_col : wrap_slot;
                        if (cols == 0) {
                            continue;
                        }
                        ckl::eltwise_chain(
                            IterationShape::tiles(cols),
                            ckl::CopyTile<
                                ckl::input(
                                    cb_handoff_out,
                                    WaitPolicy::None,
                                    PopPolicy::None,
                                    InputTileMapping::Block,
                                    DataFormatReconfig::Enabled,
                                    TileAddressing::Offset),
                                Dst::D0>{handoff_out, stat * block_width_tiles + slot_start},
                            ckl::PackTile<ckl::output(cb_work_a)>{work_a});
                    }
                }
                handoff_out.pop_front(handoff_tiles);
            } else if constexpr (compact_stats) {
                // Sum over the cores of the group, in group space: [stat][gather tile row][period] -> [stat][period].
                ckl::reduce<
                    PoolType::SUM,
                    ReduceDim::REDUCE_COL,
                    cb_gather,
                    cb_scaler,
                    cb_work_b,
                    ReduceInputPolicy::WaitUpfrontNoPop>(
                    gather, scaler, work_b, ReduceInputBlockShape::of(gather_tiles_per_col, group_cols, num_stats));
                gather.pop_front(gather_tiles);
            } else {
                // Sum over the cores of the group: [stat][gather tile row][col] -> [stat][col]. Exact statistics:
                // on the SFPU (cb_gather is unpacked straight to DEST).
                ckl::reduce<
                    PoolType::SUM,
                    ReduceDim::REDUCE_COL,
                    cb_gather,
                    cb_scaler,
                    cb_work_a,
                    ReduceInputPolicy::WaitUpfrontNoPop,
                    ckl::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
                    stat_reduce_mode>(
                    gather,
                    scaler,
                    work_a,
                    ReduceInputBlockShape::of(gather_tiles_per_col, block_width_tiles, num_stats));
                gather.pop_front(gather_tiles);
            }
            // e = sum(d) / N_g, s = sum(d*d) / N_g per group, on every lane of the group; then (packed solve)
            // on the rows of the solve tiles in work_a.
            if constexpr (compact_stats) {
                // e, s per group; then one statistic at a time on every lane of the group: the writer packs each
                // run of rows into cb_packed_in before the next one is expanded (cb_handoff_out holds one).
                scale_groups<cb_work_b, cb_work_a, STATS_MATRIX>(work_b, work_a, group_stat_tiles);
                advance_ring(work_b, ring_remainder(group_stat_tiles));
                for (uint32_t stat = 0; stat < num_stats; ++stat) {
                    expand_groups(work_a, group_spread, handoff_out, group_cols);
                    pad_handoff(block_width_tiles);
                }
                advance_ring(work_a, ring_remainder(group_stat_tiles));
            } else if constexpr (exact_spread) {
                exact_spread_stats(work_a, work_a_fp32, work_b, work_b_fp32, scaler, group_spread);
            } else if constexpr (spread_packed_rows) {
                // Groups inside one tile column: the spread acts on lanes only, so it is applied to the packed
                // rows (one matmul per solve tile instead of one per column).
                pack_stat_rows(row_pack, work_a, work_b);  // work_a is emptied by whole revolutions
                spread_groups<cb_work_b, cb_work_a, cb_work_a, STATS_MATRIX>(
                    work_b, work_a, work_a, scaler, group_spread, solve_payload_tiles);
            } else {
                spread_groups<cb_work_a, cb_work_b, cb_work_b, STATS_MATRIX>(
                    work_a, work_b, work_b, scaler, group_spread, payload_tiles);
                if constexpr (solve_packed) {
                    pack_stat_rows(row_pack, work_b, work_a);  // work_b is emptied by whole revolutions
                }
            }

            solve_src.wait_front(solve_payload_tiles);
            [[maybe_unused]] DataflowBuffer stats_rows(cb_stats_rows);
            if constexpr (write_stats) {
                // mean = pivot + e (D0 = e, D1 = the pivot rows): the mean half of cb_stats_rows. The rstd half is
                // packed by the solve chain below. The pivot payload is let go here: the scale / shift payload is
                // about to land on its pages.
                DataflowBuffer pivot_stats(cb_pivot_stats_fp32);
                stats_rows.reserve_back(handoff_tiles);
                ckl::eltwise_chain(
                    IterationShape::tiles(solve_tiles),
                    ckl::CopyTile<
                        ckl::input(cb_solve_read, WaitPolicy::None, PopPolicy::None, InputTileMapping::Block),
                        Dst::D0>{solve_read},
                    ckl::Optional<solve_sums_parts, SumStatRows<Dst::D0>>{solve_sum_bits},
                    ckl::CopyTile<
                        ckl::input(
                            cb_pivot_stats_fp32,
                            WaitPolicy::None,
                            PopPolicy::None,
                            InputTileMapping::Block,
                            DataFormatReconfig::Enabled,
                            TileAddressing::Offset),
                        Dst::D1>{pivot_stats, 0},
                    SolveAdd<Dst::D0, Dst::D1, Dst::D0>{},
                    ckl::PackTile<
                        ckl::output(
                            cb_stats_rows,
                            ReservePolicy::None,
                            PushPolicy::None,
                            DataFormatReconfig::Enabled,
                            TileAddressing::Offset),
                        Dst::D0>{stats_rows, 0});
                if constexpr (root_keeps_pivot) {
                    bcast_in.pop_front(handoff_tiles);
                }
            }
            if (block_idx == 0) {
                affine_rows.wait_front(solve_payload_tiles);
            }
            solve_dst.reserve_back(solve_payload_tiles);
            // v = relu(s - e*e); scale = rsqrt(v + eps) [* weight]; shift = -(e * scale) [+ bias].
            // D0 = e, D1 = s -> scale, D2 = scratch (e*e, weight rows, bias rows). Writing mean / rstd: D1 keeps
            // rstd (packed into cb_stats_rows too), the scale goes to D2 (weight given) and the bias rows to D3.
            ckl::eltwise_chain(
                IterationShape::tiles(solve_tiles),
                ckl::CopyTile<
                    ckl::input(cb_solve_read, WaitPolicy::None, PopPolicy::None, InputTileMapping::Block),
                    Dst::D0>{solve_read},
                ckl::CopyTile<
                    ckl::input(
                        cb_solve_read,
                        WaitPolicy::None,
                        PopPolicy::None,
                        InputTileMapping::Block,
                        DataFormatReconfig::Enabled,
                        TileAddressing::Offset),
                    Dst::D1>{solve_read, solve_tiles},
                ckl::Optional<solve_sums_parts, SumStatRows<Dst::D0>>{solve_sum_bits},
                ckl::Optional<solve_sums_parts, SumStatRows<Dst::D1>>{solve_sum_bits},
                SolveMul<Dst::D0, Dst::D0, Dst::D2>{},
                SolveSub<Dst::D1, Dst::D2, Dst::D1>{},
                SolveRelu<Dst::D1>{},
                SolveAddUnary<Dst::D1>{epsilon_bits},
                SolveRsqrt<Dst::D1>{},
                ckl::Optional<
                    has_weight,
                    ckl::CopyTile<
                        ckl::input(cb_affine_rows, WaitPolicy::None, PopPolicy::None, InputTileMapping::Block),
                        Dst::D2>>{affine_rows},
                ckl::Optional<has_weight, SolveMul<Dst::D1, Dst::D2, solve_scale_slot>>{},
                SolveMul<Dst::D0, solve_scale_slot, Dst::D0>{},
                SolveNegative<Dst::D0>{},
                ckl::Optional<
                    has_bias,
                    ckl::CopyTile<
                        ckl::input(
                            cb_affine_rows,
                            WaitPolicy::None,
                            PopPolicy::None,
                            InputTileMapping::Block,
                            DataFormatReconfig::Enabled,
                            TileAddressing::Offset),
                        solve_bias_slot>>{affine_rows, solve_tiles},
                ckl::Optional<has_bias, SolveAdd<Dst::D0, solve_bias_slot, Dst::D0>>{},
                ckl::PackTile<
                    ckl::output(
                        cb_solve_dst,
                        ReservePolicy::None,
                        PushPolicy::None,
                        DataFormatReconfig::Enabled,
                        TileAddressing::Offset),
                    solve_scale_slot>{solve_dst, 0},
                ckl::Optional<
                    write_stats,
                    ckl::PackTile<
                        ckl::output(
                            cb_stats_rows,
                            ReservePolicy::None,
                            PushPolicy::None,
                            DataFormatReconfig::Enabled,
                            TileAddressing::Offset),
                        Dst::D1>>{stats_rows, solve_tiles},
                ckl::PackTile<
                    ckl::output(
                        cb_solve_dst,
                        ReservePolicy::None,
                        PushPolicy::None,
                        DataFormatReconfig::Enabled,
                        TileAddressing::Offset),
                    Dst::D0>{solve_dst, solve_tiles});
            solve_dst.push_back(solve_payload_tiles);
            if constexpr (write_stats) {
                stats_rows.push_back(handoff_tiles);  // [mean x columns][rstd x columns] for the reader
            }
            solve_src.pop_front(solve_payload_tiles);
            if constexpr (compact_stats) {
                // cb_packed_in / cb_packed_out are one payload long: both are back at their base.
            } else if constexpr (solve_packed) {
                advance_ring(work_a, ring_remainder(solve_payload_tiles));
                unpack_stat_rows(row_unpack, work_b, group_out);  // payload_tiles pushed in all
                advance_ring(work_b, ring_remainder(solve_payload_tiles));
            } else {
                advance_ring(solve_src, ring_remainder(solve_payload_tiles));  // the solve read it by linear index
            }
            if constexpr (!compact_stats && handoff_tiles > payload_tiles) {
                // The scale / shift rows fill the front of the nominal payload.
                group_out.reserve_back(handoff_tiles - payload_tiles);
                group_out.push_back(handoff_tiles - payload_tiles);
            }
        }

        // ---------------- normalize_block: y = d * scale + shift ----------------
        // Shift rows -> full tiles (the second half of the payload); the upfront wait covers the whole payload.
        // Compact statistics: the scale rows and the shift rows arrive on a CB each, and the shift rows are
        // expanded in place (cb_shift_rows is on the pages of cb_work_b: tile i is unpacked before it is packed).
        // Exact normalize: no shift tiles; the scale and shift rows are broadcast straight into DEST per tile.
        if constexpr (compact_stats || two_pass || exact_normalize) {
            bcast_in.wait_front(bcast_held_tiles);
        }
        if constexpr (write_stats && is_root && stats_on_work_b && !exact_normalize) {
            // The shift tiles below go to cb_work_b, which holds mean / rstd until the reader has taken them.
            DataflowBuffer(cb_stats_rows).reserve_back(handoff_tiles);
        }
        if constexpr (!exact_normalize) {
            ckl::eltwise_chain(
                IterationShape::tiles(block_width_tiles),
                ckl::UnaryBcast<
                    BroadcastDim::Row,
                    ckl::input(
                        cb_shift_src,
                        WaitPolicy::Upfront,
                        PopPolicy::None,
                        InputTileMapping::Block,
                        DataFormatReconfig::Enabled,
                        TileAddressing::Offset)>{shift_src, shift_src_offset},
                ckl::PackTile<ckl::output(cb_work_b)>{work_b});
            work_b.wait_front(block_width_tiles);
        }
        // The walk is in slot order, i.e. from this core's stagger column on (so that the cores of the grid
        // store to different DRAM banks at any moment; the writer follows the same order): two runs of whole
        // columns against the per-column operands. A row-major block (a resident shard, nothing stored) is
        // one run from column 0.
        // One run of normalize_block: `grid` tiles of the centred block from tile `src_start`, against the scale
        // and shift rows from column `col_start`.
        auto normalize_run = [&](const auto& grid, uint32_t src_start, uint32_t col_start) {
            if constexpr (exact_normalize) {
                // y = shift + d * scale in one fp32 multiply-add on the SFPU (Addcmul, value 1), rounded once by
                // the packer: d (bfloat16) is exact in DEST, scale and shift (float32 rows) are broadcast over
                // the rows straight into DEST (unary_bcast of an id unpacked to DEST: no SrcB).
                ckl::eltwise_chain(
                    grid,
                    ckl::CopyTile<
                        ckl::input(
                            cb_normalize_src,
                            WaitPolicy::None,
                            PopPolicy::None,
                            InputTileMapping::Block,
                            DataFormatReconfig::Enabled,
                            TileAddressing::Offset),
                        Dst::D0>{normalize_src, src_start},
                    ckl::UnaryBcast<
                        BroadcastDim::Row,
                        ckl::input(
                            cb_scale_shift_fp32,
                            WaitPolicy::None,
                            PopPolicy::None,
                            stat_mapping,
                            DataFormatReconfig::Enabled,
                            TileAddressing::Offset),
                        Dst::D1>{scale_shift, scale_base + col_start},
                    ckl::UnaryBcast<
                        BroadcastDim::Row,
                        ckl::input(
                            cb_scale_shift_fp32,
                            WaitPolicy::None,
                            PopPolicy::None,
                            stat_mapping,
                            DataFormatReconfig::Enabled,
                            TileAddressing::Offset),
                        Dst::D2>{scale_shift, shift_src_offset + col_start},
                    ckl::Addcmul<DataFormat::Float32, Dst::D2, Dst::D1, Dst::D0, Dst::D0>{FLOAT32_ONE_BITS},
                    ckl::PackTile<ckl::output(cb_normalize_dst)>{output_tiles});
            } else {
                ckl::eltwise_chain(
                    grid,
                    ckl::BinaryFpu<
                        BinaryFpuOp::Mul,
                        ckl::input(
                            cb_normalize_src,
                            WaitPolicy::None,
                            PopPolicy::None,
                            InputTileMapping::Block,
                            DataFormatReconfig::Enabled,
                            TileAddressing::Offset),
                        ckl::input(
                            cb_bcast_in,
                            BroadcastDim::Row,
                            WaitPolicy::None,
                            PopPolicy::None,
                            stat_mapping,
                            DataFormatReconfig::Enabled,
                            TileAddressing::Offset)>{normalize_src, bcast_in, src_start, scale_base + col_start},
                    ckl::DestReuseBinary<
                        BinaryFpuOp::Add,
                        ckl::input(
                            cb_work_b,
                            WaitPolicy::None,
                            PopPolicy::None,
                            stat_mapping,
                            DataFormatReconfig::Enabled,
                            TileAddressing::Offset),
                        ckl::DestReuseType::DEST_TO_SRCA>{work_b, col_start},
                    ckl::PackTile<ckl::output(cb_normalize_dst)>{output_tiles});
            }
        };
        if constexpr (two_pass) {
            // Pass 2: every sub-block again, as the reader hands it over. Centred as in pass 1, normalised from
            // cb_centred_tiles into the output, and let go.
            for (uint32_t slot = 0; slot < num_slots; ++slot) {
                const uint32_t rows = slot + 1 == num_slots ? last_slot_rows : block_rows_tiles;
                input_tiles.wait_front(sub_block_tiles);
                centre_chunk(slot, slot + 1, rows);
                pad_centred(rows);
                normalize_run(IterationShape::grid(1, rows), 0, 0);
                centred_tiles.pop_front(sub_block_tiles);
                input_tiles.pop_front(sub_block_tiles);
            }
        } else {
            for (uint32_t run = 0; run < 2; ++run) {
                const uint32_t col_start = row_slots ? 0 : (run == 0 ? stagger_col : 0);
                const uint32_t cols = run == 0 ? wrap_slot : stagger_col;
                const uint32_t slot_start = run == 0 ? 0 : wrap_slot;
                if (cols == 0) {
                    continue;
                }
                normalize_run(
                    block_row_major ? block_grid : IterationShape::grid(cols, block_rows_tiles),
                    block_row_major ? 0 : slot_start * block_rows_tiles,
                    col_start);
            }
        }
        // ---------------- untilize_block (ROW_MAJOR output) ----------------
        if constexpr (output_row_major) {
            DataflowBuffer output_sticks(cb_output_sticks);
            ckl::untilize<block_width_tiles, cb_normalized_tiles, cb_output_sticks>(
                output_tiles, output_sticks, block_rows_tiles);
        }
        if constexpr (!block_streamed && !two_pass) {
            centred_tiles.pop_front(block_tiles);
        }
        bcast_in.pop_front(bcast_held_tiles);
        if constexpr (compact_stats) {
            shift_src.pop_front(handoff_tiles);
        }
        if constexpr (!exact_normalize) {
            work_b.pop_front(block_width_tiles);
            advance_ring(work_b, ring_remainder(block_width_tiles));
        }
        // Frees the resident block: only now may the reader load the next block over these pages.
        if constexpr (!two_pass) {
            input_tiles.pop_front(block_tiles);
        }
        if constexpr ((exact_pivot || pivot_grid) && is_root) {
            // The pages of cb_handoff_out are free for the next block's per-group values (see the file header).
            DataflowBuffer(cb_pivot_rep).pop_front(handoff_tiles);
        }
        if constexpr (write_stats && is_root) {
            // The work ring under cb_stats_rows is the next block's again once the reader has taken mean / rstd.
            DataflowBuffer(cb_stats_rows).reserve_back(handoff_tiles);
        }
    }

    scaler.pop_front(1);
    if constexpr (compact_stats && !is_root) {
        group_spread.pop_front(spread_matrices);
    }
    if constexpr (is_root) {
        group_spread.pop_front(spread_matrices);
        if (num_blocks_this_core > 0) {
            affine_rows.pop_front(solve_payload_tiles);
            if constexpr (solve_packed) {
                row_pack.pop_front(row_select_tiles);
                row_unpack.pop_front(row_select_tiles);
            }
        }
    }
}

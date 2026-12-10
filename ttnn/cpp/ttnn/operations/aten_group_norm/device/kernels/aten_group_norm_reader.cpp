// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_group_norm reader (the adopted gen_group_norm engine's) (NCRISC; root and worker variants of one source,
// compile-time `is_root`).
//
// Per block (1 sample x block_rows tile rows x block_width tile columns):
//   root only (once, after the first block): the weight / bias sticks as rows of the solve tiles (cb_affine_rows:
//              stick j on row j % solve_rows_per_tile of tile j / solve_rows_per_tile) and, when the solve is
//              packed, the row-selector constants (cb_row_pack / cb_row_unpack)
//   root only: the sample's first `pivot_rows_tiles` tile rows -> cb_pivot_src_tiles (issued first: the pivot
//              gates centre_block on every core of the group)
//   load_block: the core's rows -> cb_input_tiles, COLUMN-MAJOR from the core's stagger column: slot s of the
//              block (cb index = s * block_rows + row) holds tensor column (stagger_col + s) % block_width.
//              The block is handed over `stream_cols` columns at a time (host knob; the compute kernel centres
//              a chunk and takes its moments while the next ones load). Inside a chunk the reads are ISSUED in
//              DRAM bank order (rows outer, columns inner), one barrier per `load_batch_tiles` reads; a chunk
//              is pushed at the first barrier after its last read (no barrier of its own).
//              Load throttle (host knob, per core `load_ahead_chunks` > 0): a chunk's reads are issued only once
//              the compute kernel is done with the chunk `load_ahead_chunks` before it (one credit per finished
//              chunk on cb_load_credit). A full-grid load is served by the DRAM a grid row at a time, far
//              faster per core than a core computes; reads a core could not use yet only take the DRAM from the
//              rows served last, whose whole block then lands in one burst they are slowest to work off
// Once per kernel: the SUM scaler (worker cores; a root's is built by its writer kernel, see below); root only:
// the group-spread constants and the weight / bias rows. Compact statistics (compile-time `compact_stats`): every
// core contracts its own moment rows to group space, so every core builds the membership tiles of its columns;
// the weight / bias sticks are packed as rows of the solve tiles and staged in the pages behind them.
// H*W not a multiple of 32: the padding rows of the pivot tiles are zeroed before they are handed over (root,
// when the pivot rows reach the sample's last tile row), and the core that owns the sample's last tile row
// builds the 0/1 row mask the compute kernel applies to the centred tail tiles.
//
// Banked split (compile-time `row_slots`): the block is ONE tile column and its slots are row ranges of it
// (slot s = tile rows [first_tile_row + s * block_rows, + block_rows), `num_slots` of them on this core), so every
// page of the block lies on one DRAM bank. Chunks, barriers, throttle and hand-over are the same walk over slots.
//
// Streamed two pass (compile-time `two_pass`, with `row_slots`): the block does not stay resident. Its slots are
// its SUB-BLOCKS, and load_block walks them twice (pass 1 for the moments, pass 2 for the result), each sub-block
// into the input ring: `sub_block_tiles` pages reserved and pushed per sub-block whatever its rows (the last slot
// of a core may be short: `last_slot_rows`), so the ring stays a whole number of sub-blocks and a sub-block is
// one linear run. The ring is the throttle: a sub-block's pages are free once the compute kernel let one go.
//
// Regime shard_resident (compile-time `shard_resident`, HEIGHT_SHARDED / BLOCK_SHARDED input): the block is this
// core's own shard, already in L1 under cb_input_tiles (row-major), and the pivot rows are its first tiles
// (cb_pivot_src_tiles is a second id on the same shard). load_block and the pivot read are then credit only:
// no accessor is used and nothing crosses the NoC for the input.
// A ROW_MAJOR shard (compile-time `input_row_major`) is tilized by the compute kernel straight from the shard:
// the credit goes to cb_input_sticks (an id on the shard, 32 rows of the block width per tile row) and the pivot
// rows are taken from the tilized block, so the reader hands over no pivot. Shard width not a multiple of 32
// (`sticks_padded`): the tilize walks rows of whole tiles, so the sticks are copied inside this core's L1 into
// the zeroed staging block under cb_input_sticks (self-aimed NoC reads, one per stick; the padding lanes stay 0).
//
// Exact pivot (compile-time `exact_pivot`, float32 input; root): per block, one element of each group (row 0 of
// the block's first tile row, the group's first channel) is copied bit for bit onto the group's lanes, row 0 of
// one tile per channel column, and row 0 is copied onto the tile's other rows (cb_pivot_rep, an id on the pages
// of cb_handoff_out; one word store per lane, the rows by doubling NoC copies). The compute kernel centres the
// pivot rows by it in DEST and adds their mean back: a pivot that never passed the FPU's 10-bit operands.
// `pivot_regime_dynamic`: the block takes that pivot only if some group is tight, i.e. a few of its elements all
// lie within 2^-pivot_tight_bits of its first one (same sign, not zero); the verdict is one word on the page
// behind the values, which the compute kernel reads and the pivot multicast carries to the group's cores. A
// block that is not tight takes the plain pivot (its values are not copied onto the rows).
//
// Grid pivot (compile-time `pivot_grid`, bfloat16 input under an fp32 DEST; root): per block and group, the step
// the pivot is rounded to, so that d = x - pivot is exact where it is stored back as bfloat16. Integer work on
// `pivot_grid_samples` elements of the group (the same ones the regime above compares): the step of the largest,
// times 2^pivot_grid_tight_margin_bits when the samples are tight (one sign, within 2^-pivot_grid_tight_bits of
// the first), times 2^pivot_grid_margin_bits otherwise. Handed over as c = 1.5 * 2^23 * step on the group's lanes,
// row 0 of one tile per channel column, in cb_pivot_rep (the same id on the same pages as the exact pivot's
// values; the two never meet: float32 against bfloat16 input). The compute kernel rounds by (p + c) - c.
// Groups of whole tile columns: one word per column, the first of its tile (all the compute kernel reads there).
// The constants of a block that is read from DRAM are built behind the block's first issued reads.
//
// ATen weight / bias (compile-time `affine_tiled`, aten_group_norm Refinement 2): weight / bias are the (C,) TILE
// tensors themselves; channel c is row 0, column c % 32 of tile c / 32, i.e. the 16-element row 0 of face 0
// (columns 0-15) and of face 1 (columns 16-31). The reader takes those two face rows of tile `affine_stick_start
// + j` where the packed form takes stick `affine_stick_start + j`, each into a staging slot at the NoC's DRAM read
// alignment (the source offsets 0 and 16 * 16 elements are on it), and places them as before.
//
// mean / rstd (compile-time `write_stats`, root; aten_group_norm Refinement 2): the compute kernel hands over the
// block's per-column mean and rstd rows (cb_stats_rows, float32, row 0, tensor column order). This kernel takes the
// value of each group it owns (the lane of the group's first channel), rounds it to the output dtype and writes it
// into the row image of its 32-group window (cb_stats_stage: 32 elements in column order, i.e. the left face row
// then the right one). Owned windows go out whole: two 16-byte-aligned face-row writes per statistic into row
// n % 32 of tile (n / 32, window), plus zero rows past the last sample. A window whose first group belongs to
// another root (only this root's first window can be one) is CONTRIBUTED instead: the row image goes to row `rank`
// of that owner's landing tile and one semaphore increment tells it; the owner ORs its contributors' rows (zeros
// off their lanes) into its own row image before writing it. See the engine's _stats_roles.
//
// Raw dataflow by design (op_design.md, API Mapping): plain interleaved page streaming through a
// TensorAccessor, a block-diagonal constant no reduce-scaler helper describes, and sticks placed as tile rows.

#include <stdint.h>

#include <type_traits>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "adopt_compat_dataflow.hpp"  // adopt-eval shim
#include "ttnn/cpp/ttnn/operations/aten_group_norm/device/kernels/aten_group_norm_args.hpp"

namespace {

constexpr uint32_t cb_input_tiles = get_named_compile_time_arg_val("cb_input_tiles");
constexpr uint32_t cb_pivot_src_tiles = get_named_compile_time_arg_val("cb_pivot_src_tiles");
constexpr uint32_t cb_affine_rows = get_named_compile_time_arg_val("cb_affine_rows");
constexpr uint32_t cb_scaler = get_named_compile_time_arg_val("cb_scaler");
constexpr uint32_t cb_group_spread = get_named_compile_time_arg_val("cb_group_spread");
constexpr uint32_t cb_tail_mask = get_named_compile_time_arg_val("cb_tail_mask");
constexpr uint32_t cb_input_sticks = get_named_compile_time_arg_val("cb_input_sticks");
constexpr uint32_t cb_input_shard = get_named_compile_time_arg_val("cb_input_shard");
constexpr uint32_t cb_row_pack = get_named_compile_time_arg_val("cb_row_pack");
constexpr uint32_t cb_row_unpack = get_named_compile_time_arg_val("cb_row_unpack");
constexpr uint32_t cb_load_credit = get_named_compile_time_arg_val("cb_load_credit");
constexpr uint32_t cb_pivot_rep = get_named_compile_time_arg_val("cb_pivot_rep");
constexpr uint32_t cb_stats_rows = get_named_compile_time_arg_val("cb_stats_rows");
constexpr uint32_t cb_stats_stage = get_named_compile_time_arg_val("cb_stats_stage");

constexpr uint32_t block_width_tiles = get_named_compile_time_arg_val("block_width_tiles");
constexpr uint32_t tensor_cols_tiles = get_named_compile_time_arg_val("tensor_cols_tiles");
constexpr uint32_t pivot_rows_tiles = get_named_compile_time_arg_val("pivot_rows_tiles");
constexpr uint32_t load_batch_tiles = get_named_compile_time_arg_val("load_batch_tiles");
// Columns of the block per hand-over to the compute kernel (block_width_tiles: the whole block at once).
constexpr uint32_t stream_cols = get_named_compile_time_arg_val("stream_cols");
constexpr uint32_t group_lanes = get_named_compile_time_arg_val("group_lanes");
constexpr bool is_root = get_named_compile_time_arg_val("is_root") != 0;
// Banked split: the slots of the block are row ranges of its one tile column (see the file header).
constexpr bool row_slots = get_named_compile_time_arg_val("row_slots") != 0;
static_assert(!row_slots || block_width_tiles == 1);
// Streamed two pass (see the file header); `sub_block_tiles` is the input ring's push / pop quantum.
constexpr bool two_pass = get_named_compile_time_arg_val("two_pass") != 0;
constexpr uint32_t sub_block_tiles = get_named_compile_time_arg_val("sub_block_tiles");
static_assert(!two_pass || (row_slots && stream_cols == 1 && get_named_compile_time_arg_val("shard_resident") == 0));
// Who builds the SUM scaler. On a root the reader is on the group's critical path (pivot rows and spread
// constants gate every core), so its idle writer kernel builds it at the same time. A worker's reader keeps it:
// its block load then starts behind the root's pivot read on the DRAM (measured: with the workers' scaler on
// their writers too, the flagged multi-core profile is 3 % slower).
constexpr bool writer_builds_scaler = is_root;
// The input block is this core's resident shard (zero-copy CBs): no NoC read of the input at all.
constexpr bool shard_resident = get_named_compile_time_arg_val("shard_resident") != 0;
// The resident shard is ROW_MAJOR: the compute kernel tilizes it (and takes the pivot rows from the result).
constexpr bool input_row_major = get_named_compile_time_arg_val("input_row_major") != 0;
// Its sticks are not whole tiles wide: staged, zero-padded, under cb_input_sticks.
constexpr bool sticks_padded = get_named_compile_time_arg_val("sticks_padded") != 0;
constexpr uint32_t shard_stick_bytes = get_named_compile_time_arg_val("shard_stick_bytes");
// Tile rows of the staging block per hand-over (host knob; the block's rows: the whole block at once).
constexpr uint32_t stage_rows_tiles = get_named_compile_time_arg_val("stage_rows_tiles");
// A resident shard of several whole samples: one block each, and every id on the shard walks it block by block.
constexpr bool multi_block_shard = shard_resident && get_named_compile_time_arg_val("shard_blocks") > 1;
// The reader hands the pivot rows over (the root of a TILE input).
constexpr bool feeds_pivot = get_named_compile_time_arg_val("is_root") != 0 && !input_row_major;
constexpr bool has_weight = get_named_compile_time_arg_val("has_weight") != 0;
constexpr bool has_bias = get_named_compile_time_arg_val("has_bias") != 0;
constexpr uint32_t stat_elem_bytes = get_named_compile_time_arg_val("stat_elem_bytes");
constexpr uint32_t affine_elem_bytes = get_named_compile_time_arg_val("affine_elem_bytes");
constexpr uint32_t pivot_spread_bits = get_named_compile_time_arg_val("pivot_spread_bits");
constexpr uint32_t stats_spread_bits = get_named_compile_time_arg_val("stats_spread_bits");
// Groups that straddle tile columns: cb_group_spread holds one lane-membership tile per tile column of a group
// period (the columns after which group and tile boundaries coincide again).
constexpr bool group_straddling = get_named_compile_time_arg_val("group_straddling") != 0;
constexpr uint32_t channels_per_group = get_named_compile_time_arg_val("channels_per_group");
constexpr uint32_t group_period_tiles = get_named_compile_time_arg_val("group_period_tiles");
// Channels the membership tiles cover: the period's lanes, or the tensor's C when it ends inside the period
// (C not a multiple of 32; the padding lanes past it belong to no group).
constexpr uint32_t spread_channels = get_named_compile_time_arg_val("spread_channels");
// Real rows of the sample's last tile row (0: H*W is a multiple of 32), and the same count when the pivot
// rows include that tile row (0 otherwise).
constexpr uint32_t tail_valid_rows = get_named_compile_time_arg_val("tail_valid_rows");
constexpr uint32_t pivot_tail_rows = get_named_compile_time_arg_val("pivot_tail_rows");
constexpr uint32_t in_elem_bytes = get_named_compile_time_arg_val("in_elem_bytes");

// Tile layout: four 16 x 16 faces, row-major inside a face; face f starts at element FACE_ELEMS * f.
constexpr uint32_t FACE_ROW_ELEMS = 16;
constexpr uint32_t FACE_ELEMS = 256;
constexpr uint32_t TILE_ELEMS = 1024;
constexpr uint32_t spread_matrices = get_named_compile_time_arg_val("spread_matrices");  // pivot, stats
constexpr uint32_t num_stats = get_named_compile_time_arg_val("num_stats");
// The root's solve works on `solve_tiles` tiles per statistic, the per-column rows packed
// `solve_rows_per_tile` to a tile (1: one row tile per channel column, nothing packed). Host knobs.
constexpr uint32_t solve_tiles = get_named_compile_time_arg_val("solve_tiles");
constexpr uint32_t solve_rows_per_tile = get_named_compile_time_arg_val("solve_rows_per_tile");
constexpr uint32_t row_select_tiles = get_named_compile_time_arg_val("row_select_tiles");
constexpr bool solve_packed = row_select_tiles > 0;
constexpr uint32_t affine_tiles = num_stats * solve_tiles;  // cb_affine_rows: weight tiles, bias tiles
// Compact statistics (host plan): the sticks are rows of the solve tiles without the row selectors, staged in
// `affine_stage_tiles` pages of cb_affine_rows behind the tiles.
constexpr bool compact_stats = get_named_compile_time_arg_val("compact_stats") != 0;
constexpr uint32_t affine_stage_tiles = get_named_compile_time_arg_val("affine_stage_tiles");
constexpr bool affine_rows_packed = solve_packed || compact_stats;
// weight / bias are the ATen (C,) TILE tensors (see the file header).
constexpr bool affine_tiled = get_named_compile_time_arg_val("affine_tiled") != 0;

// mean / rstd (see the file header). Host plan: the most windows a root's groups touch, the landing blocks of an
// owner, one row of a mean / rstd tile in bytes.
constexpr bool write_stats = get_named_compile_time_arg_val("write_stats") != 0;
constexpr uint32_t stats_windows = get_named_compile_time_arg_val("stats_windows");
constexpr uint32_t stats_landing_blocks = get_named_compile_time_arg_val("stats_landing_blocks");
constexpr uint32_t stats_row_bytes = get_named_compile_time_arg_val("stats_row_bytes");
constexpr uint32_t num_samples = get_named_compile_time_arg_val("num_samples");
constexpr uint32_t num_groups = get_named_compile_time_arg_val("num_groups");
constexpr uint32_t sem_stats = get_named_compile_time_arg_val("sem_stats");
static_assert(!write_stats || (!solve_packed && !compact_stats && stats_row_bytes % 16 == 0));

constexpr uint32_t TILE_ROWS = 32;

// Exact pivot (see the file header): the root's reader builds the per-group values of a block.
constexpr bool pivot_grid = get_named_compile_time_arg_val("pivot_grid") != 0;
constexpr bool builds_pivot_rep = (get_named_compile_time_arg_val("exact_pivot") != 0 || pivot_grid) &&
                                  get_named_compile_time_arg_val("is_root") != 0;
// Nominal page count of the rendezvous CBs (cb_pivot_rep is an id on one of them: pushed and popped whole).
constexpr uint32_t handoff_tiles = get_named_compile_time_arg_val("handoff_tiles");
constexpr bool pivot_regime_dynamic = get_named_compile_time_arg_val("pivot_regime_dynamic") != 0;
constexpr uint32_t pivot_tight_bits = get_named_compile_time_arg_val("pivot_tight_bits");
// Elements of a group that are compared with its first one, each on a row and a lane of its own where the
// group has them.
constexpr uint32_t PIVOT_SAMPLES = 4;
constexpr uint32_t FLOAT32_MANTISSA_BITS = 23;
// Grid pivot (see the file header). Host knobs.
constexpr uint32_t pivot_grid_samples = get_named_compile_time_arg_val("pivot_grid_samples");
constexpr uint32_t pivot_grid_tight_bits = get_named_compile_time_arg_val("pivot_grid_tight_bits");
constexpr uint32_t pivot_grid_margin_bits = get_named_compile_time_arg_val("pivot_grid_margin_bits");
constexpr uint32_t pivot_grid_tight_margin_bits = get_named_compile_time_arg_val("pivot_grid_tight_margin_bits");
// Groups of whole tile columns: one constant per column (the compute kernel's `pivot_grid_scalar`).
constexpr bool pivot_grid_scalar = pivot_grid && !group_straddling && channels_per_group % 32 == 0;
constexpr uint32_t BFLOAT16_MANTISSA_BITS = 7;
constexpr uint32_t BFLOAT16_MAGNITUDE_MASK = 0x7FFF;
constexpr uint32_t FLOAT_EXPONENT_MAX = 254;  // the largest biased exponent of a finite value (both formats)
static_assert(
    !pivot_grid ||
    (get_named_compile_time_arg_val("in_elem_bytes") == 2 && get_named_compile_time_arg_val("exact_pivot") == 0 &&
     pivot_grid_samples >= 1 && pivot_grid_tight_bits <= BFLOAT16_MANTISSA_BITS));
static_assert(
    get_named_compile_time_arg_val("exact_pivot") == 0 ||
    (get_named_compile_time_arg_val("in_elem_bytes") == 4 && get_named_compile_time_arg_val("stat_elem_bytes") == 4));

// Element offset of the left half (16 elements) of tile row `row`; the right half is one face further.
constexpr uint32_t row_left_elem(uint32_t row) {
    return row < FACE_ROW_ELEMS ? row * FACE_ROW_ELEMS : 2 * FACE_ELEMS + (row - FACE_ROW_ELEMS) * FACE_ROW_ELEMS;
}

// float32 bits -> bfloat16 bits, rounded to nearest even (a NaN stays a NaN): mean / rstd are rounded once.
FORCE_INLINE uint32_t float32_to_bfloat16_rne(uint32_t bits) {
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0) {
        return (bits >> 16) | 0x0040u;
    }
    return (bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16;
}

// 1.0 in an element of `elem_bytes` bytes (float32 or bfloat16).
constexpr uint32_t one_bits(uint32_t elem_bytes) { return elem_bytes == 4 ? 0x3F800000u : 0x3F80u; }

// Copy inside this core's L1 over the NoC (no RISC word loop).
FORCE_INLINE void l1_copy(uint32_t src_addr, uint32_t dst_addr, uint32_t bytes) {
    noc_async_read(get_noc_addr(my_x[noc_index], my_y[noc_index], src_addr), dst_addr, bytes);
}

// Row 0 of each of `tiles` float32 tiles at `base` -> rows [1, rows) of the same tile, by doubling copies inside
// L1 (a face is 16 rows of 16 elements, faces 0 and 1 hold the left and right halves of rows 0..15, faces 2 and 3
// those of rows 16..31). `rows` is 32, or the real rows of a padded tile row (the rows past them are zeroed).
template <uint32_t rows>
inline void replicate_row0(const Noc& noc, CircularBuffer& cb, uint32_t base, uint32_t tiles) {
    constexpr uint32_t es = sizeof(uint32_t);
    constexpr uint32_t tile_bytes = TILE_ELEMS * es;
    constexpr uint32_t upper_rows = rows < FACE_ROW_ELEMS ? rows : FACE_ROW_ELEMS;
    constexpr uint32_t lower_rows = rows - upper_rows;
    if constexpr (rows < TILE_ROWS) {
        // Everything behind row 0 of the left faces and of the right faces: two contiguous runs per tile.
        for (uint32_t tile = 0; tile < tiles; ++tile) {
            const uint32_t offset = (base - cb.get_write_ptr()) + tile * tile_bytes;
            noc.async_write_zeros(
                cb, (FACE_ELEMS - FACE_ROW_ELEMS) * es, {.offset_bytes = offset + FACE_ROW_ELEMS * es});
            noc.async_write_zeros(
                cb,
                (3 * FACE_ELEMS - FACE_ROW_ELEMS) * es,
                {.offset_bytes = offset + (FACE_ELEMS + FACE_ROW_ELEMS) * es});
        }
        noc.write_zeros_l1_barrier();
    }
    for (uint32_t have = 1; have < upper_rows; have *= 2) {
        const uint32_t more = (upper_rows - have < have) ? (upper_rows - have) : have;
        for (uint32_t tile = 0; tile < tiles; ++tile) {
            for (uint32_t face = 0; face < 2; ++face) {
                const uint32_t rows0 = base + tile * tile_bytes + face * FACE_ELEMS * es;
                l1_copy(rows0, rows0 + have * FACE_ROW_ELEMS * es, more * FACE_ROW_ELEMS * es);
            }
        }
        noc_async_read_barrier();
    }
    if constexpr (lower_rows > 0) {
        // Faces 0 and 1 (adjacent) -> faces 2 and 3. A padded tail copies each face's real rows only.
        for (uint32_t tile = 0; tile < tiles; ++tile) {
            const uint32_t upper = base + tile * tile_bytes;
            if constexpr (lower_rows == FACE_ROW_ELEMS) {
                l1_copy(upper, upper + 2 * FACE_ELEMS * es, 2 * FACE_ELEMS * es);
            } else {
                l1_copy(upper, upper + 2 * FACE_ELEMS * es, lower_rows * FACE_ROW_ELEMS * es);
                l1_copy(upper + FACE_ELEMS * es, upper + 3 * FACE_ELEMS * es, lower_rows * FACE_ROW_ELEMS * es);
            }
        }
        noc_async_read_barrier();
    }
}

// The two spread matrices: M[c', c] = k where lanes c' and c lie in the same group_lanes-wide segment, else 0.
// The tiles are zeroed over the NoC; only the lanes that carry the pattern are written, and a full face of k
// (segments of 16 or 32 lanes) is grown from one face row by doubling NoC copies.
// Straddling groups. Tile i of cb_group_spread: element (lane, g) = 1 where channel 32 (first_col + i) + lane of
// the group period belongs to group g of the period (at most 32 groups), else 0. `first_col` is the block's
// first tile column inside its period: 0, or the chunk's own when the period is cut into chunks (spread exchange). The
// compute kernel multiplies the row tiles by these (lanes -> group sums) and the group tile by their transposes (group
// -> its lanes). One element per lane is written; everything else is zeroed over the NoC.
inline void build_membership_tiles(const Noc& noc, uint32_t first_col) {
    constexpr uint32_t es = stat_elem_bytes;
    constexpr uint32_t tile_bytes = TILE_ELEMS * es;
    CircularBuffer spread(cb_group_spread);
    spread.reserve_back(spread_matrices);
    const uint32_t base = spread.get_write_ptr();
    for (uint32_t i = 0; i < spread_matrices; ++i) {
        noc.async_write_zeros(spread, tile_bytes, {.offset_bytes = i * tile_bytes});
    }
    noc.write_zeros_l1_barrier();
    uint32_t group = first_col * TILE_ROWS / channels_per_group;
    uint32_t lane_in_group = first_col * TILE_ROWS % channels_per_group;
    for (uint32_t i = 0; i < spread_matrices; ++i) {
        const uint32_t channels_left = spread_channels - (first_col + i) * TILE_ROWS;
        const uint32_t lanes = channels_left < TILE_ROWS ? channels_left : TILE_ROWS;
        for (uint32_t lane = 0; lane < lanes; ++lane) {
            const uint32_t face = (lane / FACE_ROW_ELEMS) * 2 + group / FACE_ROW_ELEMS;
            const uint32_t elem = face * FACE_ELEMS + (lane % FACE_ROW_ELEMS) * FACE_ROW_ELEMS + group % FACE_ROW_ELEMS;
            const uint32_t addr = base + i * tile_bytes + elem * es;
            if constexpr (es == 4) {
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr) = one_bits(es);
            } else {
                *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(addr) = static_cast<uint16_t>(one_bits(es));
            }
            if (++lane_in_group == channels_per_group) {
                lane_in_group = 0;
                ++group;
            }
        }
    }
    spread.push_back(spread_matrices);
}

// The 0/1 row mask of the sample's last tile row: rows [0, tail_valid_rows) are 1, the padding rows 0.
// One run of ones is written in face 0; the other faces are NoC copies of it.
inline void build_tail_mask(const Noc& noc) {
    constexpr uint32_t es = in_elem_bytes;
    constexpr uint32_t upper_rows = tail_valid_rows < FACE_ROW_ELEMS ? tail_valid_rows : FACE_ROW_ELEMS;
    constexpr uint32_t lower_rows = tail_valid_rows - upper_rows;
    CircularBuffer mask(cb_tail_mask);
    mask.reserve_back(1);
    const uint32_t tile = mask.get_write_ptr();
    noc.async_write_zeros(mask, TILE_ELEMS * es);
    noc.write_zeros_l1_barrier();
    dataflow_kernel_lib::fill_l1_range<es>(tile, upper_rows * FACE_ROW_ELEMS * es, one_bits(es));
    l1_copy(tile, tile + FACE_ELEMS * es, upper_rows * FACE_ROW_ELEMS * es);
    if constexpr (lower_rows > 0) {
        l1_copy(tile, tile + 2 * FACE_ELEMS * es, lower_rows * FACE_ROW_ELEMS * es);
        l1_copy(tile, tile + 3 * FACE_ELEMS * es, lower_rows * FACE_ROW_ELEMS * es);
    }
    noc_async_read_barrier();
    mask.push_back(1);
}

// Row selectors of the packed solve (stat format), one pair per row r of a solve tile:
//   cb_row_pack   tile r: element (r, 0) = 1. As the left matmul operand it puts row 0 of a row tile on row r.
//   cb_row_unpack tile r: element (0, r) = 1 (the transpose): it puts row r of a solve tile back on row 0.
// Everything else is zeroed over the NoC; one element per tile is written.
inline void build_row_selectors(const Noc& noc, CircularBuffer& pack, CircularBuffer& unpack) {
    constexpr uint32_t es = stat_elem_bytes;
    constexpr uint32_t tile_bytes = TILE_ELEMS * es;
    const uint32_t pack_base = pack.get_write_ptr();
    const uint32_t unpack_base = unpack.get_write_ptr();
    noc.async_write_zeros(pack, row_select_tiles * tile_bytes);
    noc.async_write_zeros(unpack, row_select_tiles * tile_bytes);
    noc.write_zeros_l1_barrier();
    for (uint32_t r = 0; r < row_select_tiles; ++r) {
        // (r, 0): first element of the left half of row r. (0, r): element r of row 0 (face 0 or face 1).
        const uint32_t pack_elem = row_left_elem(r);
        const uint32_t unpack_elem = (r / FACE_ROW_ELEMS) * FACE_ELEMS + r % FACE_ROW_ELEMS;
        dataflow_kernel_lib::fill_l1_range<es>(pack_base + r * tile_bytes + pack_elem * es, es, one_bits(es));
        dataflow_kernel_lib::fill_l1_range<es>(unpack_base + r * tile_bytes + unpack_elem * es, es, one_bits(es));
    }
    pack.push_back(row_select_tiles);
    unpack.push_back(row_select_tiles);
}

inline void build_spread_matrices(const Noc& noc) {
    constexpr uint32_t es = stat_elem_bytes;
    constexpr uint32_t tile_bytes = TILE_ELEMS * es;
    constexpr uint32_t bits[] = {pivot_spread_bits, stats_spread_bits};
    constexpr bool full_faces = group_lanes >= FACE_ROW_ELEMS;

    CircularBuffer spread(cb_group_spread);
    spread.reserve_back(spread_matrices);
    const uint32_t base = spread.get_write_ptr();

    if constexpr (group_lanes < 2 * FACE_ROW_ELEMS) {
        noc.async_write_zeros(spread, spread_matrices * tile_bytes);
        noc.write_zeros_l1_barrier();
    }
    for (uint32_t m = 0; m < spread_matrices; ++m) {
        const uint32_t tile = base + m * tile_bytes;
        if constexpr (full_faces) {
            dataflow_kernel_lib::fill_l1_range<es>(tile, FACE_ROW_ELEMS * es, bits[m]);
        } else {
            for (uint32_t row = 0; row < FACE_ROW_ELEMS; ++row) {
                const uint32_t segment = (row / group_lanes) * group_lanes;
                dataflow_kernel_lib::fill_l1_range<es>(
                    tile + (row * FACE_ROW_ELEMS + segment) * es, group_lanes * es, bits[m]);
            }
        }
    }
    if constexpr (full_faces) {
        for (uint32_t elems = FACE_ROW_ELEMS; elems < FACE_ELEMS; elems *= 2) {
            for (uint32_t m = 0; m < spread_matrices; ++m) {
                const uint32_t tile = base + m * tile_bytes;
                l1_copy(tile, tile + elems * es, elems * es);
            }
            noc_async_read_barrier();
        }
    }
    // Face 0 -> face 3 (the lower-right diagonal block); a 32-lane segment fills faces 1 and 2 as well.
    for (uint32_t m = 0; m < spread_matrices; ++m) {
        const uint32_t tile = base + m * tile_bytes;
        l1_copy(tile, tile + 3 * FACE_ELEMS * es, FACE_ELEMS * es);
        if constexpr (group_lanes == 2 * FACE_ROW_ELEMS) {
            l1_copy(tile, tile + FACE_ELEMS * es, FACE_ELEMS * es);
            l1_copy(tile, tile + 2 * FACE_ELEMS * es, FACE_ELEMS * es);
        }
    }
    noc_async_read_barrier();
    spread.push_back(spread_matrices);
}

}  // namespace

void kernel_main() {
    constexpr auto input_args = TensorAccessorArgs<0>();
    [[maybe_unused]] constexpr auto weight_args = TensorAccessorArgs<input_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto bias_args = TensorAccessorArgs<weight_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto mean_args = TensorAccessorArgs<bias_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto rstd_args = TensorAccessorArgs<mean_args.next_compile_time_args_offset()>();

    namespace rt = ::aten_group_norm::engine::reader_rt;
    namespace common = ::aten_group_norm::engine::reader_common;
    const uint32_t num_blocks_this_core = get_arg_val<uint32_t>(rt::NUM_BLOCKS);
    const uint32_t first_tile_row = get_arg_val<uint32_t>(rt::FIRST_TILE_ROW);
    const uint32_t block_rows_tiles = get_arg_val<uint32_t>(rt::BLOCK_ROWS_TILES);  // this core's actual rows per block
    const uint32_t block_col_start = get_arg_val<uint32_t>(rt::BLOCK_COL_START);
    [[maybe_unused]] const bool masks_tail =
        get_arg_val<uint32_t>(rt::MASKS_TAIL) != 0;  // owns a sample's last tile row
    // First stick of this core's channel chunk in the packed weight / bias (root): chunks are packed one after
    // the other, each padded to whole sticks.
    [[maybe_unused]] const uint32_t affine_stick_start = get_arg_val<uint32_t>(rt::AFFINE_STICK_START);
    // Column this core's bank-order walks start at (0 when nothing is loaded: a resident shard).
    [[maybe_unused]] const uint32_t stagger_col = get_arg_val<uint32_t>(rt::STAGGER_COL);
    // Chunks the load may run ahead of the compute kernel (0: not throttled, no credit is exchanged).
    [[maybe_unused]] const uint32_t load_ahead_chunks = get_arg_val<uint32_t>(rt::LOAD_AHEAD_CHUNKS);
    // Slots of this core's block: its tile columns, or (banked split) the row ranges it owns.
    const uint32_t num_slots = row_slots ? get_arg_val<uint32_t>(rt::NUM_SLOTS) : block_width_tiles;
    // Tile rows of the block's last slot (streamed two pass: what the core's rows leave for it).
    [[maybe_unused]] const uint32_t last_slot_rows =
        two_pass ? get_arg_val<uint32_t>(rt::LAST_SLOT_ROWS) : block_rows_tiles;
    [[maybe_unused]] const uint32_t input_addr = get_common_arg_val<uint32_t>(common::INPUT_ADDR);
    [[maybe_unused]] const uint32_t weight_addr = get_common_arg_val<uint32_t>(common::WEIGHT_ADDR);
    [[maybe_unused]] const uint32_t bias_addr = get_common_arg_val<uint32_t>(common::BIAS_ADDR);
    [[maybe_unused]] const uint32_t mean_addr = get_common_arg_val<uint32_t>(common::MEAN_ADDR);
    [[maybe_unused]] const uint32_t rstd_addr = get_common_arg_val<uint32_t>(common::RSTD_ADDR);

    Noc noc;

    // ---------------- mean / rstd (root; see the file header) ----------------
    // Runtime arguments behind the ones every core has (host: _stats_roles): the sample of block 0, the groups
    // [g_lo, g_hi) this root owns, its row in the landing of the window it contributes to (0: none) and that
    // window's owner, and the contributors to its own last window.
    [[maybe_unused]] auto write_block_stats = [&](uint32_t block_idx) {
        const uint32_t stats_sample0 = get_arg_val<uint32_t>(rt::STATS_SAMPLE);
        const uint32_t stats_g_lo = get_arg_val<uint32_t>(rt::STATS_G_LO);
        const uint32_t stats_g_hi = get_arg_val<uint32_t>(rt::STATS_G_HI);
        const uint32_t stats_rank = get_arg_val<uint32_t>(rt::STATS_RANK);
        const uint32_t owner_x = get_arg_val<uint32_t>(rt::STATS_OWNER_X);
        const uint32_t owner_y = get_arg_val<uint32_t>(rt::STATS_OWNER_Y);
        const uint32_t stats_contributors = get_arg_val<uint32_t>(rt::STATS_CONTRIBUTORS);

        constexpr uint32_t out_elem_bytes = stats_row_bytes / TILE_ROWS;  // the output dtype: 2 or 4
        constexpr uint32_t half_row_bytes = FACE_ROW_ELEMS * out_elem_bytes;
        constexpr uint32_t stat_cols_tiles = (num_groups + TILE_ROWS - 1) / TILE_ROWS;
        constexpr uint32_t stat_tile_bytes = TILE_ELEMS * stat_elem_bytes;
        constexpr uint32_t images_bytes = num_stats * stats_windows * stats_row_bytes;
        constexpr uint32_t landing_block_bytes = num_stats * TILE_ROWS * stats_row_bytes;
        const uint32_t sample = stats_sample0 + block_idx;
        const uint32_t w_first = stats_g_lo / TILE_ROWS;
        const uint32_t w_end = stats_g_hi > stats_g_lo ? (stats_g_hi - 1) / TILE_ROWS + 1 : w_first;

        CircularBuffer stage(cb_stats_stage);  // never pushed: the same address on every core
        const uint32_t image_base = stage.get_write_ptr();
        const uint32_t landing_base = image_base + images_bytes;  // block b: + b * landing_block_bytes
        auto image = [&](uint32_t stat, uint32_t window) {
            return image_base + (stat * stats_windows + window - w_first) * stats_row_bytes;
        };
        if (w_end > w_first) {
            // Lanes of groups this root does not own stay 0 (an owner ORs its contributors' rows into it).
            noc.async_write_zeros(stage, images_bytes);
            noc.write_zeros_l1_barrier();
        }

        // The value of each owned group: the lane of its first channel, row 0 of its column's mean / rstd tile.
        CircularBuffer stats_rows(cb_stats_rows);
        stats_rows.wait_front(handoff_tiles);
        const uint32_t rows_base = stats_rows.get_read_ptr();
        for (uint32_t g = stats_g_lo; g < stats_g_hi; ++g) {
            const uint32_t channel = g * channels_per_group;
            const uint32_t lane = channel % TILE_ROWS;
            const uint32_t lane_elem = lane < FACE_ROW_ELEMS ? lane : FACE_ELEMS + lane - FACE_ROW_ELEMS;
            const uint32_t col = channel / TILE_ROWS - block_col_start;
            for (uint32_t stat = 0; stat < num_stats; ++stat) {
                const uint32_t src =
                    rows_base + (stat * block_width_tiles + col) * stat_tile_bytes + lane_elem * stat_elem_bytes;
                const uint32_t bits = stat_elem_bytes == 4
                                          ? reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src)[0]
                                          : uint32_t(reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src)[0]) << 16;
                const uint32_t dst = image(stat, g / TILE_ROWS) + (g % TILE_ROWS) * out_elem_bytes;
                if constexpr (out_elem_bytes == 4) {
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst)[0] = bits;
                } else {
                    reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dst)[0] = float32_to_bfloat16_rne(bits);
                }
            }
        }
        stats_rows.pop_front(handoff_tiles);

        // A first window owned by another root: this root's row image goes to row `stats_rank` of its landing tile.
        uint32_t first_owned = w_first;
        if (w_end > w_first && stats_rank > 0) {
            const uint32_t landing = landing_base + block_idx * landing_block_bytes;
            for (uint32_t stat = 0; stat < num_stats; ++stat) {
                noc_async_write(
                    image(stat, w_first),
                    get_noc_addr(owner_x, owner_y, landing + (stat * TILE_ROWS + stats_rank) * stats_row_bytes),
                    stats_row_bytes);
            }
            noc_async_write_barrier();  // the rows have landed before the arrival is counted
            Semaphore<> arrived(sem_stats);
            arrived.up(noc, owner_x, owner_y, 1);
            noc_async_atomic_barrier();
            first_owned = w_first + 1;
        }

        // Owned windows: row sample % 32 of tile (sample / 32, window), the left and the right face row of each
        // statistic; behind the last sample, zeros down to the end of the tile.
        const auto mean_accessor = TensorAccessor(mean_args, mean_addr);
        const auto rstd_accessor = TensorAccessor(rstd_args, rstd_addr);
        const uint32_t row = sample % TILE_ROWS;
        const uint32_t left = row_left_elem(row) * out_elem_bytes;
        const bool zero_below = sample + 1 == num_samples && row + 1 < TILE_ROWS;
        auto write_zeros = [&](const auto& accessor, uint32_t page, uint32_t offset, uint32_t bytes) {
            for (uint32_t done = 0; done < bytes; done += MEM_ZEROS_SIZE) {
                const uint32_t run = bytes - done < MEM_ZEROS_SIZE ? bytes - done : MEM_ZEROS_SIZE;
                noc_async_write(MEM_ZEROS_BASE, accessor.get_noc_addr(page, offset + done), run);
            }
        };
        auto write_window = [&](const auto& accessor, uint32_t stat, uint32_t window) {
            const uint32_t page = (sample / TILE_ROWS) * stat_cols_tiles + window;
            const uint32_t src = image(stat, window);
            noc_async_write(src, accessor.get_noc_addr(page, left), half_row_bytes);
            noc_async_write(
                src + half_row_bytes, accessor.get_noc_addr(page, left + FACE_ELEMS * out_elem_bytes), half_row_bytes);
            if (zero_below) {
                // Rows [row + 1, 32): the rest of the left and the right upper face, then both lower faces whole.
                constexpr uint32_t face_bytes = FACE_ELEMS * out_elem_bytes;
                const uint32_t first = row + 1;
                if (first < FACE_ROW_ELEMS) {
                    const uint32_t rest = (FACE_ROW_ELEMS - first) * half_row_bytes;
                    write_zeros(accessor, page, first * half_row_bytes, rest);
                    write_zeros(accessor, page, face_bytes + first * half_row_bytes, rest);
                    write_zeros(accessor, page, 2 * face_bytes, 2 * face_bytes);
                } else {
                    const uint32_t rest = (TILE_ROWS - first) * half_row_bytes;
                    const uint32_t from = (first - FACE_ROW_ELEMS) * half_row_bytes;
                    write_zeros(accessor, page, 2 * face_bytes + from, rest);
                    write_zeros(accessor, page, 3 * face_bytes + from, rest);
                }
            }
        };
        for (uint32_t window = first_owned; window < w_end; ++window) {
            if (window + 1 == w_end && stats_contributors > 0) {
                // The contributors' rows: zeros except on their own groups' lanes, so OR merges them.
                Semaphore<> arrived(sem_stats);
                arrived.wait_min((block_idx + 1) * stats_contributors);
                const uint32_t landing = landing_base + block_idx * landing_block_bytes;
                for (uint32_t stat = 0; stat < num_stats; ++stat) {
                    auto* own = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(image(stat, window));
                    for (uint32_t rank = 1; rank <= stats_contributors; ++rank) {
                        auto* theirs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                            landing + (stat * TILE_ROWS + rank) * stats_row_bytes);
                        for (uint32_t word = 0; word < stats_row_bytes / sizeof(uint32_t); ++word) {
                            own[word] = own[word] | theirs[word];
                        }
                    }
                }
            }
            write_window(mean_accessor, 0, window);
            write_window(rstd_accessor, 1, window);
        }
        noc_async_write_barrier();  // the image pages are zeroed again by the next block
    };
    // The CB the block is handed over on: tiles, or the rows of a ROW_MAJOR shard.
    CircularBuffer input_tiles(input_row_major ? cb_input_sticks : cb_input_tiles);
    const uint32_t tile_bytes = input_tiles.get_tile_size();
    // Interleaved source only; never used (and bound to no tensor) when the block is a resident shard.
    [[maybe_unused]] const auto input_accessor = TensorAccessor(input_args, input_addr);
    const uint32_t block_tiles = block_rows_tiles * num_slots;

    // First tile row of block `b`: a core with several blocks owns whole consecutive samples.
    [[maybe_unused]] auto block_first_row = [&](uint32_t block_idx) {
        return first_tile_row + block_idx * block_rows_tiles;
    };
    [[maybe_unused]] auto page_of = [&](uint32_t tile_row, uint32_t col) {
        return tile_row * tensor_cols_tiles + block_col_start + col;
    };
    // Page of tile `row` of slot `slot`, the slot holding tensor column `col` of the block (row split) or the
    // slot-th row range of the block's one column (banked split).
    [[maybe_unused]] auto slot_page = [&](uint32_t first_row, uint32_t slot, uint32_t row, uint32_t col) {
        if constexpr (row_slots) {
            return page_of(first_row + slot * block_rows_tiles + row, 0);
        } else {
            return page_of(first_row + row, col);
        }
    };

    // Root: the pivot rows of a block, row-major. On a shard of several blocks the id is handed the whole block,
    // so that it stands at the next block's first rows afterwards.
    const uint32_t pivot_handover_tiles = multi_block_shard ? block_tiles : pivot_rows_tiles * block_width_tiles;
    [[maybe_unused]] uint32_t pivot_rows_addr = 0;  // where the pivot rows of the block in hand are (TILE input)
    auto read_pivot_rows = [&](uint32_t block_idx, bool issue_only) {
        CircularBuffer pivot(cb_pivot_src_tiles);
        if (issue_only) {
            pivot.reserve_back(pivot_handover_tiles);
            pivot_rows_addr = pivot.get_write_ptr();
            if constexpr (!shard_resident) {
                uint32_t dst = pivot.get_write_ptr();
                for (uint32_t row = 0; row < pivot_rows_tiles; ++row) {
                    for (uint32_t col = 0; col < block_width_tiles; ++col) {
                        noc_async_read(
                            input_accessor.get_noc_addr(page_of(block_first_row(block_idx) + row, col)),
                            dst,
                            tile_bytes);
                        dst += tile_bytes;
                    }
                }
            }
        } else {
            noc_async_read_barrier();
            if constexpr (pivot_tail_rows > 0) {
                // The pivot rows end in the sample's padded tile row: its padding rows [pivot_tail_rows, 32)
                // must not enter the pivot. Left faces and right faces: two contiguous runs per tile.
                constexpr uint32_t es = in_elem_bytes;
                constexpr uint32_t left = (pivot_tail_rows < FACE_ROW_ELEMS
                                               ? pivot_tail_rows * FACE_ROW_ELEMS
                                               : 2 * FACE_ELEMS + (pivot_tail_rows - FACE_ROW_ELEMS) * FACE_ROW_ELEMS) *
                                          es;
                constexpr uint32_t left_end = (pivot_tail_rows < FACE_ROW_ELEMS ? FACE_ELEMS : 3 * FACE_ELEMS) * es;
                constexpr uint32_t right = left + FACE_ELEMS * es;
                for (uint32_t col = 0; col < block_width_tiles; ++col) {
                    const uint32_t tile = ((pivot_rows_tiles - 1) * block_width_tiles + col) * TILE_ELEMS * es;
                    noc.async_write_zeros(pivot, left_end - left, {.offset_bytes = tile + left});
                    noc.async_write_zeros(pivot, TILE_ELEMS * es - right, {.offset_bytes = tile + right});
                }
                noc.write_zeros_l1_barrier();
            }
            pivot.push_back(pivot_handover_tiles);
        }
    };

    // Exact pivot (root): the per-group values of block `block_idx`, see the file header. The source is row 0 of
    // the block: of its first tiles (TILE input, landed by read_pivot_rows) or its first stick (ROW_MAJOR shard;
    // lanes past the shard width are padding and get 0). The reservation waits for the compute kernel to pop the
    // values of the block before, which it does at the end of that block: the pages are cb_handoff_out's, free
    // from then until this block's pivot hand-over, which overwrites them tile by tile behind its own reads.
    [[maybe_unused]] auto build_pivot_rep = [&](uint32_t block_idx) {
        constexpr uint32_t es = sizeof(uint32_t);
        constexpr uint32_t in_es = in_elem_bytes;  // an element of the input (es: of the values handed over)
        constexpr uint32_t rep_rows = pivot_tail_rows > 0 ? pivot_tail_rows : TILE_ROWS;
        // Channels of row 0 that can be read: the tile columns, or the sticks of a shard narrower than them.
        constexpr uint32_t row0_channels = sticks_padded ? shard_stick_bytes / in_es : block_width_tiles * TILE_ROWS;
        CircularBuffer rep(cb_pivot_rep);
        rep.reserve_back(handoff_tiles);
        const uint32_t dst = rep.get_write_ptr();
        uint32_t stick0 = 0;
        if constexpr (sticks_padded) {
            stick0 = CircularBuffer(cb_input_shard).get_read_ptr() +
                     block_idx * block_rows_tiles * TILE_ROWS * shard_stick_bytes;
        } else if constexpr (input_row_major) {
            stick0 = input_tiles.get_write_ptr();  // the id stands at this block's first rows
        }
        // Element (row, channel) of the block's first tile row.
        auto element = [&](uint32_t row, uint32_t channel) -> uint32_t {
            uint32_t addr;
            if constexpr (input_row_major) {
                constexpr uint32_t row_bytes =
                    sticks_padded ? shard_stick_bytes : block_width_tiles * TILE_ROWS * in_es;
                addr = stick0 + row * row_bytes + channel * in_es;
            } else {
                const uint32_t lane = channel % TILE_ROWS;
                const uint32_t face = (row / FACE_ROW_ELEMS) * 2 + lane / FACE_ROW_ELEMS;
                const uint32_t elem = (channel / TILE_ROWS) * TILE_ELEMS + face * FACE_ELEMS +
                                      (row % FACE_ROW_ELEMS) * FACE_ROW_ELEMS + lane % FACE_ROW_ELEMS;
                addr = pivot_rows_addr + elem * in_es;
            }
            if constexpr (in_es == sizeof(uint16_t)) {
                return *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(addr);
            } else {
                return *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
            }
        };
        // Grid pivot: the rounding constant of the group whose first channel is `channel` (see the file header),
        // in the statistic format. The bit patterns of two bfloat16 of one sign order as their magnitudes do, and
        // those of two signs are more than any tight distance apart.
        [[maybe_unused]] auto grid_constant = [&](uint32_t channel) -> uint32_t {
            const uint32_t first = element(0, channel);
            uint32_t largest = first & BFLOAT16_MAGNITUDE_MASK;
            bool tight = largest != 0;
            for (uint32_t sample = 1; sample < pivot_grid_samples; ++sample) {
                const uint32_t other =
                    element(sample % rep_rows, channel + sample * channels_per_group / pivot_grid_samples);
                const uint32_t apart = other > first ? other - first : first - other;
                tight = tight && apart < (1u << (BFLOAT16_MANTISSA_BITS - pivot_grid_tight_bits));
                const uint32_t magnitude = other & BFLOAT16_MAGNITUDE_MASK;
                if (magnitude > largest) {
                    largest = magnitude;
                }
            }
            // step = 2^(exponent - 7 + margin); c = 1.5 * 2^23 * step: a sum p + c then has the step as its last
            // bit at 24 bits, whatever way it is rounded.
            uint32_t exponent = (largest >> BFLOAT16_MANTISSA_BITS) + FLOAT32_MANTISSA_BITS - BFLOAT16_MANTISSA_BITS +
                                (tight ? pivot_grid_tight_margin_bits : pivot_grid_margin_bits);
            if (exponent > FLOAT_EXPONENT_MAX) {
                exponent = FLOAT_EXPONENT_MAX;
            }
            constexpr uint32_t stat_mantissa_bits =
                stat_elem_bytes == sizeof(uint32_t) ? FLOAT32_MANTISSA_BITS : BFLOAT16_MANTISSA_BITS;
            return (exponent << stat_mantissa_bits) | (1u << (stat_mantissa_bits - 1));
        };
        // The regime of the block (dynamic: a tight group makes it exact; see the file header). Tight: the
        // group's first element is not zero and every sample has its sign and lies within 2^-pivot_tight_bits
        // of it (the bit patterns of two floats of one sign order as their magnitudes do).
        bool tight = !pivot_regime_dynamic;
        if constexpr (pivot_regime_dynamic) {
            for (uint32_t channel = 0; !tight && channel + channels_per_group <= row0_channels;
                 channel += channels_per_group) {
                const uint32_t first = element(0, channel);
                if ((first << 1) == 0) {
                    continue;
                }
                bool close = true;
                for (uint32_t sample = 1; close && sample < PIVOT_SAMPLES; ++sample) {
                    const uint32_t other =
                        element(sample % rep_rows, channel + sample * channels_per_group / PIVOT_SAMPLES);
                    const uint32_t apart = other > first ? other - first : first - other;
                    close = ((other ^ first) >> 31) == 0 && apart < (1u << (FLOAT32_MANTISSA_BITS - pivot_tight_bits));
                }
                tight = close;
            }
            // The regime word, on the page behind the values (the pivot multicast sends it along).
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + block_width_tiles * TILE_ELEMS * es) = tight;
        }
        using stat_word_t = std::conditional_t<stat_elem_bytes == sizeof(uint32_t), uint32_t, uint16_t>;
        if constexpr (pivot_grid_scalar) {
            // Groups of whole tile columns: the compute kernel reads one word per column (the first of its tile).
            uint32_t value = 0;
            for (uint32_t col = 0; col < block_width_tiles; ++col) {
                const uint32_t channel = col * TILE_ROWS;
                if (channel % channels_per_group == 0) {
                    value = channel < row0_channels ? grid_constant(channel) : 0;
                }
                *reinterpret_cast<volatile tt_l1_ptr stat_word_t*>(dst + col * TILE_ELEMS * stat_elem_bytes) = value;
            }
        } else if (tight) {
            // The first element of each group (grid pivot: the group's rounding constant) onto row 0 of the
            // group's lanes, then (exact pivot) row 0 onto the other rows.
            uint32_t lane_in_group = 0;
            uint32_t value = 0;
            for (uint32_t col = 0; col < block_width_tiles; ++col) {
                for (uint32_t half = 0; half < 2; ++half) {
                    const uint32_t channel0 = col * TILE_ROWS + half * FACE_ROW_ELEMS;
                    volatile tt_l1_ptr stat_word_t* out = reinterpret_cast<volatile tt_l1_ptr stat_word_t*>(
                        dst + (col * TILE_ELEMS + half * FACE_ELEMS) * stat_elem_bytes);
                    for (uint32_t i = 0; i < FACE_ROW_ELEMS; ++i) {
                        if (lane_in_group == 0) {
                            if constexpr (pivot_grid) {
                                value = channel0 + i < row0_channels ? grid_constant(channel0 + i) : 0;
                            } else {
                                value = channel0 + i < row0_channels ? element(0, channel0 + i) : 0;
                            }
                        }
                        out[i] = value;
                        if (++lane_in_group == channels_per_group) {
                            lane_in_group = 0;
                        }
                    }
                }
            }
            if constexpr (!pivot_grid) {
                replicate_row0<rep_rows>(noc, rep, dst, block_width_tiles);
            }
        }
        rep.push_back(handoff_tiles);
    };

    // A block that is one load batch and one hand-over (`single_batch_load`): its reads are issued in one go
    // and landed by one barrier, so the first block's can be in flight behind the constants as well.
    const bool single_batch_load =
        !shard_resident && !row_slots && stream_cols == block_width_tiles && block_tiles <= load_batch_tiles;
    [[maybe_unused]] auto issue_single_batch = [&](uint32_t block_idx) {
        if constexpr (!shard_resident) {
            input_tiles.reserve_back(block_tiles);
            const uint32_t base = input_tiles.get_write_ptr();
            const uint32_t first_row = block_first_row(block_idx);
            // Bank order (rows outer, columns inner from the stagger column), each read on its column-major slot.
            for (uint32_t row = 0; row < block_rows_tiles; ++row) {
                uint32_t col = stagger_col;
                for (uint32_t slot = 0; slot < block_width_tiles; ++slot) {
                    noc_async_read(
                        input_accessor.get_noc_addr(page_of(first_row + row, col)),
                        base + (slot * block_rows_tiles + row) * tile_bytes,
                        tile_bytes);
                    if (++col == block_width_tiles) {
                        col = 0;
                    }
                }
            }
        }
    };

    // Streamed two pass: one walk of block `block_idx`, a sub-block (slot) at a time into the input ring. A
    // sub-block is reserved and pushed as `sub_block_tiles` pages (its real tiles at the front), read with
    // `load_batch_tiles` reads in flight, and handed over behind its last barrier.
    [[maybe_unused]] auto load_sub_blocks = [&](uint32_t block_idx) {
        const uint32_t first_row = block_first_row(block_idx);
        for (uint32_t slot = 0; slot < num_slots; ++slot) {
            const uint32_t rows = slot + 1 == num_slots ? last_slot_rows : block_rows_tiles;
            input_tiles.reserve_back(sub_block_tiles);
            uint32_t dst = input_tiles.get_write_ptr();
            uint32_t in_flight = 0;
            for (uint32_t row = 0; row < rows; ++row) {
                noc_async_read(input_accessor.get_noc_addr(slot_page(first_row, slot, row, 0)), dst, tile_bytes);
                dst += tile_bytes;
                if (++in_flight == load_batch_tiles) {
                    noc_async_read_barrier();
                    in_flight = 0;
                }
            }
            noc_async_read_barrier();
            input_tiles.push_back(sub_block_tiles);
        }
    };

    // ---------------- once per kernel ----------------
    // What gates the group first is the root's pivot: its rows, the spread constants (built here while the rows
    // are in flight) and the SUM scaler (built by the root's writer kernel, which is idle then, at the same time).
    if (num_blocks_this_core > 0) {
        if constexpr (feeds_pivot) {
            read_pivot_rows(0, true);  // in flight behind the spread constants
        }
        if (single_batch_load) {
            issue_single_batch(0);
        }
    }
    if constexpr (!writer_builds_scaler) {
        DataflowBuffer scaler(cb_scaler);
        dataflow_kernel_lib::
            calculate_and_prepare_reduce_scaler<cb_scaler, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_COL>(
                scaler);
    }
    if constexpr (is_root || compact_stats) {
        if constexpr (group_straddling) {
            build_membership_tiles(noc, block_col_start % group_period_tiles);
        } else {
            build_spread_matrices(noc);
        }
    }
    if constexpr (feeds_pivot) {
        if (num_blocks_this_core > 0) {
            read_pivot_rows(0, false);
        }
    }
    if constexpr (tail_valid_rows > 0) {
        if (masks_tail) {
            build_tail_mask(noc);
        }
    }

    for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {
        // ---------------- pivot rows (root) ----------------
        if constexpr (feeds_pivot) {
            if (block_idx > 0) {  // the first block's pivot rows went out ahead of the constants
                read_pivot_rows(block_idx, true);
                read_pivot_rows(block_idx, false);
            }
        }
        // Grid pivot, a block that is read from DRAM: the constants are integer work of this RISC, serial ahead of
        // the root's own load if done here, so they are built behind the block's first issued reads instead
        // (`grid_pending`: while those are in flight; the compute kernel needs them only after its reduce and
        // spread of the pivot rows). The exact pivot's values, and the constants of a block that is not read
        // (a resident shard) or is read in sub-blocks, are built here.
        constexpr bool grid_behind_reads = pivot_grid && builds_pivot_rep && !shard_resident && !two_pass;
        [[maybe_unused]] bool grid_pending = grid_behind_reads;
        if constexpr (builds_pivot_rep && !grid_behind_reads) {
            build_pivot_rep(block_idx);
        }

        // ---------------- load_block ----------------
        uint32_t credits_owed = 0;  // chunks of this block whose credit has not been taken yet
        if constexpr (sticks_padded) {
            // Shard rows -> rows of whole tiles in the staging block. The block is zeroed first (the lanes
            // past the shard width must be 0: they are kept out of every statistic that way), then each stick
            // is copied inside L1 by the NoC.
            constexpr uint32_t padded_row_bytes = block_width_tiles * TILE_ROWS * in_elem_bytes;
            uint32_t shard = CircularBuffer(cb_input_shard).get_read_ptr() +
                             block_idx * block_rows_tiles * TILE_ROWS * shard_stick_bytes;
            // `stage_rows_tiles` tile rows per hand-over (the staging block holds that many; the tilize takes
            // them a tile row at a time).
            for (uint32_t row = 0; row < block_rows_tiles; row += stage_rows_tiles) {
                const uint32_t rows =
                    (block_rows_tiles - row < stage_rows_tiles) ? (block_rows_tiles - row) : stage_rows_tiles;
                const uint32_t stage_tiles = rows * block_width_tiles;
                input_tiles.reserve_back(stage_tiles);
                const uint32_t staged = input_tiles.get_write_ptr();
                noc.async_write_zeros(input_tiles, stage_tiles * tile_bytes);
                noc.write_zeros_l1_barrier();
                const uint32_t sticks = rows * TILE_ROWS;
                uint32_t in_flight = 0;
                for (uint32_t stick = 0; stick < sticks; ++stick) {
                    l1_copy(shard + stick * shard_stick_bytes, staged + stick * padded_row_bytes, shard_stick_bytes);
                    if (++in_flight == load_batch_tiles * TILE_ROWS) {
                        noc_async_read_barrier();
                        in_flight = 0;
                    }
                }
                noc_async_read_barrier();
                input_tiles.push_back(stage_tiles);
                shard += sticks * shard_stick_bytes;
            }
        } else if constexpr (shard_resident) {
            // The shard is the block and it is already here: hand it to the compute kernel (tiles, or the
            // rows of a ROW_MAJOR shard: block_tiles pages of 32 rows x one tile column either way).
            input_tiles.reserve_back(block_tiles);
            input_tiles.push_back(block_tiles);
        } else if constexpr (two_pass) {
            load_sub_blocks(block_idx);  // pass 1: for the moments
        } else if (single_batch_load) {
            if (block_idx > 0) {  // the first block's reads went out ahead of the constants
                issue_single_batch(block_idx);
            }
            if constexpr (grid_behind_reads) {
                build_pivot_rep(block_idx);
            }
            noc_async_read_barrier();
            input_tiles.push_back(block_tiles);
        } else {
            // Chunks of `stream_cols` slots (columns from this core's stagger column on, so that the cores of
            // the grid are on different DRAM banks at any moment). A chunk is issued in BANK order: rows outer,
            // columns inner (consecutive pages of a tile row lie on consecutive banks). Every read lands on its
            // column-major slot of the resident block. One barrier per `load_batch_tiles` reads; behind each
            // barrier the chunks whose reads have all been issued are handed over.
            input_tiles.reserve_back(block_tiles);
            const uint32_t base = input_tiles.get_write_ptr();
            const uint32_t first_row = block_first_row(block_idx);
            uint32_t in_flight = 0;
            uint32_t issued_slots = 0;  // slots whose reads are all issued
            uint32_t pushed_slots = 0;
            auto land = [&]() {
                if constexpr (grid_behind_reads) {
                    if (grid_pending) {  // behind the first batch of reads, ahead of its barrier
                        build_pivot_rep(block_idx);
                        grid_pending = false;
                    }
                }
                noc_async_read_barrier();
                in_flight = 0;
                if (issued_slots > pushed_slots) {
                    input_tiles.push_back((issued_slots - pushed_slots) * block_rows_tiles);
                    pushed_slots = issued_slots;
                }
            };
            for (uint32_t slot = 0; slot < num_slots; slot += stream_cols) {
                const uint32_t chunk_cols = (num_slots - slot < stream_cols) ? (num_slots - slot) : stream_cols;
                const uint32_t first_col = row_slots ? 0 : (stagger_col + slot) % block_width_tiles;
                if (load_ahead_chunks > 0) {
                    if (credits_owed == load_ahead_chunks) {
                        // Hand over everything issued, then wait for the oldest outstanding chunk's credit.
                        land();
                        CircularBuffer load_credit(cb_load_credit);
                        load_credit.wait_front(1);
                        load_credit.pop_front(1);
                        --credits_owed;
                    }
                    ++credits_owed;
                }
                for (uint32_t row = 0; row < block_rows_tiles; ++row) {
                    uint32_t col = first_col;
                    for (uint32_t i = 0; i < chunk_cols; ++i) {
                        noc_async_read(
                            input_accessor.get_noc_addr(slot_page(first_row, slot + i, row, col)),
                            base + ((slot + i) * block_rows_tiles + row) * tile_bytes,
                            tile_bytes);
                        if (++col == block_width_tiles) {
                            col = 0;
                        }
                        if (++in_flight == load_batch_tiles) {
                            land();
                        }
                    }
                }
                issued_slots = slot + chunk_cols;
            }
            land();
        }

        // ---------------- affine rows and row selectors (root, once): solve only, so after the block ---------
        if constexpr (is_root) {
            if (block_idx == 0) {
                constexpr uint32_t es = affine_elem_bytes;
                constexpr uint32_t half_bytes = FACE_ROW_ELEMS * es;
                constexpr uint32_t stick_bytes = 2 * half_bytes;
                // Where the right half of a staged row starts: behind the left half (a packed stick, read whole),
                // or (the ATen TILE form, two reads) at the next NoC DRAM read alignment boundary, which the
                // halves' source offsets in the tile (0 and FACE_ELEMS elements) are on.
                constexpr uint32_t half_stride = affine_tiled
                                                     ? (half_bytes + NOC_DRAM_READ_ALIGNMENT_BYTES - 1) /
                                                           NOC_DRAM_READ_ALIGNMENT_BYTES * NOC_DRAM_READ_ALIGNMENT_BYTES
                                                     : half_bytes;
                constexpr uint32_t staged_bytes = 2 * half_stride;
                CircularBuffer affine(cb_affine_rows);
                const uint32_t affine_tile_bytes = affine.get_tile_size();
                affine.reserve_back(affine_tiles);
                const uint32_t base = affine.get_write_ptr();
                [[maybe_unused]] CircularBuffer row_pack(cb_row_pack);
                [[maybe_unused]] CircularBuffer row_unpack(cb_row_unpack);
                if constexpr (solve_packed) {
                    row_pack.reserve_back(row_select_tiles);
                    row_unpack.reserve_back(row_select_tiles);
                }
                if constexpr (has_weight || has_bias) {
                    // Stick affine_stick_start + j holds the channels of this block's tile column j. It becomes
                    // row j % solve_rows_per_tile of solve tile j / solve_rows_per_tile: a tile row is two
                    // 16-element face rows, so the stick is staged whole and its halves are copied inside L1
                    // by the NoC. Staging: packed solve -> the (not yet built) row-selector region; one row
                    // tile per column -> the lower half of the stick's own tile, which nothing reads.
                    static_assert(
                        !solve_packed || num_stats * block_width_tiles * staged_bytes <=
                                             row_select_tiles * TILE_ELEMS * stat_elem_bytes);
                    static_assert(
                        !compact_stats ||
                        num_stats * block_width_tiles * staged_bytes <= affine_stage_tiles * TILE_ELEMS * es);
                    static_assert(solve_packed || compact_stats || staged_bytes <= 2 * FACE_ELEMS * es);
                    auto tile_of = [&](uint32_t operand, uint32_t j) {
                        return base + (operand * solve_tiles + j / solve_rows_per_tile) * affine_tile_bytes;
                    };
                    auto staged_at = [&](uint32_t operand, uint32_t j) {
                        if constexpr (solve_packed) {
                            return row_pack.get_write_ptr() + (operand * block_width_tiles + j) * staged_bytes;
                        } else if constexpr (compact_stats) {
                            return base + affine_tiles * affine_tile_bytes +
                                   (operand * block_width_tiles + j) * staged_bytes;
                        } else {
                            return tile_of(operand, j) + 2 * FACE_ELEMS * es;
                        }
                    };
                    if constexpr (affine_rows_packed) {
                        // Rows no column lands on stay 0 (they go through the solve and are never selected).
                        noc.async_write_zeros(affine, affine_tiles * affine_tile_bytes);
                        noc.write_zeros_l1_barrier();
                    }
                    [[maybe_unused]] const auto weight_accessor = TensorAccessor(weight_args, weight_addr);
                    [[maybe_unused]] const auto bias_accessor = TensorAccessor(bias_args, bias_addr);
                    // One row of the operand's channels of tile column j: a packed stick, or row 0 of a tile.
                    auto read_row = [&](const auto& accessor, uint32_t page, uint32_t staged) {
                        if constexpr (affine_tiled) {
                            noc_async_read(accessor.get_noc_addr(page, 0), staged, half_bytes);
                            noc_async_read(
                                accessor.get_noc_addr(page, FACE_ELEMS * es), staged + half_stride, half_bytes);
                        } else {
                            noc_async_read(accessor.get_noc_addr(page), staged, stick_bytes);
                        }
                    };
                    for (uint32_t j = 0; j < block_width_tiles; ++j) {
                        if constexpr (has_weight) {
                            read_row(weight_accessor, affine_stick_start + j, staged_at(0, j));
                        }
                        if constexpr (has_bias) {
                            read_row(bias_accessor, affine_stick_start + j, staged_at(1, j));
                        }
                    }
                    noc_async_read_barrier();
                    for (uint32_t operand = 0; operand < num_stats; ++operand) {
                        if (!(operand == 0 ? has_weight : has_bias)) {
                            continue;
                        }
                        for (uint32_t j = 0; j < block_width_tiles; ++j) {
                            const uint32_t staged = staged_at(operand, j);
                            const uint32_t left = tile_of(operand, j) + row_left_elem(j % solve_rows_per_tile) * es;
                            l1_copy(staged, left, half_bytes);
                            l1_copy(staged + half_stride, left + FACE_ELEMS * es, half_bytes);
                        }
                    }
                    noc_async_read_barrier();
                }
                affine.push_back(affine_tiles);  // nominal count, operand present or not
                if constexpr (solve_packed) {
                    build_row_selectors(noc, row_pack, row_unpack);
                }
            }
        }

        if constexpr (two_pass) {
            // Pass 2: for the result. Its first sub-blocks are in the ring by the time scale / shift arrive.
            load_sub_blocks(block_idx);
        }

        // The credits of the block's last chunks (the compute kernel pushes one per chunk).
        for (; credits_owed > 0; --credits_owed) {
            CircularBuffer load_credit(cb_load_credit);
            load_credit.wait_front(1);
            load_credit.pop_front(1);
        }

        // ---------------- mean / rstd of the block's sample (root; see the file header) ----------------
        if constexpr (is_root && write_stats) {
            write_block_stats(block_idx);
        }
    }
    noc_async_read_barrier();
    noc_async_write_barrier();
}

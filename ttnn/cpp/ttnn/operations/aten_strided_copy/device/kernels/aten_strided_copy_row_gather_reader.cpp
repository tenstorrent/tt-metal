// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// aten_strided_copy reader, regime `row_gather` — block operation `gather_tile_block` (with the writer).
// Runs on NCRISC / NoC0 (ReaderConfigDescriptor). Selected for h_non_aligned views: an output tile's rows come from
// several source tiles (and in-tile rows), as 32-element pieces that start on 32-aligned source columns.
//
// A piece is two face-row halves (face column 0 and 1 of one tile row, `face_row_bytes` each). Blackhole's DRAM read
// rule (local and NoC address equal mod NOC_DRAM_READ_ALIGNMENT_BYTES = 64) forbids moving a bfloat16 face row to a
// row of the other parity straight from DRAM, so pieces are staged in cb_src_staging at an address congruent to their
// in-tile source offset, then moved into their slot rows by local L1 -> L1 NoC reads (16-B L1 rule: any face-row
// shift is legal). A lone piece whose offset already matches its slot row is read straight into the slot.
//
// Per block of block_tiles output tiles (walk order):
//   cb_reserve_back(cb_tile_block, block_tiles); each tile's start position, partial class and valid rows
//   uniform rows (row_tile_step valid — consecutive rows of every output tile are whole source matrices apart, as in
//   head split / merge, or the tile has one row): row r of tile t is row 0's piece shifted by r * row_tile_step
//   source tiles, so ONE band plan per block holds for every row (row_gather_common.hpp): runs of tiles whose row-0
//   pieces are consecutive rows of one source tile (the gather group puts such tiles next to each other), each run
//   staged by one DRAM read spanning both face columns when it has >= gather_merge_rows rows (small DRAM reads are
//   bound by request rate, not bytes). The plan goes to the writer through cb_gather_plan; this RISC then stages and
//   moves the even rows (all rows when not split) with row_gather::gather_rows — row chunks under NoC transaction
//   ids, so a chunk's moves overlap the later chunks' DRAM reads — while the writer does the odd rows on NoC1.
//   general (any other row step): an empty plan goes to the writer, and this RISC walks every piece:
//     pass A — staging, one read barrier: pieces output-row-major (row r of every tile, then r + 1). A piece
//              adjacent to the open band (same source tile, next row, same face pair) extends it; one already inside
//              it reuses it (stride-0 rows); any other closes the band and opens a new one. A closed band is two
//              reads (face column 0 and 1). Every piece's staged address (0 = landed directly) goes to a piece table.
//     pass B — assembly: replay the table; two local reads per staged piece.
//   general, consecutive source rows (row_delta = one source row: windows / narrowed rows, K^T windows; Perf 1): each
//     tile is walked as <= 4 segments of <= 16 rows cut at dst face, src face and src matrix boundaries instead of per
//     piece. A segment whose in-tile source offset is congruent to its slot address mod DRAM_ALIGN (bfloat16: an even
//     row shift; 4-byte dtypes: always) is read straight from DRAM into the slot, one read per face column (a whole
//     face pair: one read); any other is staged at a congruent address and moved by ONE local read per face column.
//     Measured (Perf 1, perf_experiments/general_direct_runs): k_transpose_window bf16 5.4 -> 2.9 us, window_rows 21.6
//     -> 3.9 us.
//   shared staging (GATHER_SHARE_STAGING, uniform rows only; row_gather_common.hpp): the core's tiles are one slice of
//   a gather group held by a share group of consecutive cores, so the plan is built over the WHOLE group (walk rewound
//   to the group start), this core's slots are its tiles [tile_lo, tile_hi), and row_gather::gather_rows_shared stages
//   this core's owner rows of every group band once, then moves its pieces from the owners' staging;
//   then the padding: zero-filled from MEM_ZEROS exactly as tile_copy does (the class zero runs + the column tails;
//   with ZERO_FILL_IN_WRITER the writer fills the class zero runs before it waits on the block,
//   partial_tile_common.hpp), disjoint from every moved byte (column-partial tiles move only their valid bytes; the
//   uniform path never reads them directly, since the writer may still be landing a row while this RISC zeroes its
//   padding columns); noc_async_read_barrier; cb_push_back(cb_tile_block, block_tiles).
//
// The walk is in element space: each position is (matrix, row, col) with row < H, col < W, and every walk / row
// delta is split the same way on the host, so a step is three adds and two conditional carries (no division).
// source tile = matrix * src_tiles_per_matrix + (row >> 5) * src_tile_cols + (col >> 5), in-tile row = row & 31.
// The walk keeps one position per level (level d = the tile whose digits 0..d-1 are zero), so a carry restores the
// lower levels by copying instead of rewinding with a multiply. A core's start digits and levels come from per-core
// runtime args, or, with CORE_START_FROM_INDEX, are derived here from its logical core index and common args
// (work_split_common.hpp): one division per live walk dim for the digits, two per live level for the positions.
//
// Helper use: the full-width piece moves (one constant `face_row_bytes` size) go through dataflow_kernel_lib::
// set_read_state / read_with_state (local_copy_helpers_dataflow.hpp). The column-partial moves and the zero fills
// have per-view runtime sizes, which that helper bakes in at compile time, so they use the raw stateful
// noc_async_read_set_state / noc_async_read_with_state (as tile_copy does). DRAM band reads use noc_async_read: their
// source bank changes per band. Measured and rejected: RISC word copies for the piece moves (Qwen3 prefill head
// split 17.9 us vs 11.2 us with local NoC reads), and an incremental bank-table address in place of get_noc_addr
// (no gain: the read issue is bound by DRAM request backpressure, not address math).

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"  // MaybeDeviceZoneScope: permanent stage zones
#include "api/dataflow/noc.h"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "element_walk_common.hpp"
#include "partial_tile_common.hpp"
#include "row_gather_common.hpp"
#include "work_split_common.hpp"
#include "aten_strided_copy_args.hpp"

namespace {
namespace ct = aten_strided_copy::row_gather_reader_ct;
namespace common_rt = aten_strided_copy::row_gather_reader_common;  // common runtime-arg slots
// ---- compile-time: kernel-shape constants (host: the program factory, slots in aten_strided_copy_args.hpp) ----
constexpr uint32_t cb_tile_block = get_compile_time_arg_val(ct::CB_OUT);
constexpr uint32_t block_tiles = get_compile_time_arg_val(ct::BLOCK_TILES);
constexpr uint32_t tile_bytes = get_compile_time_arg_val(ct::TILE_BYTES);
constexpr uint32_t cb_src_staging = get_compile_time_arg_val(ct::CB_STAGING);
constexpr uint32_t stage_half_bytes = get_compile_time_arg_val(ct::STAGE_HALF_BYTES);    // each face-column region
constexpr uint32_t stage_bytes = get_compile_time_arg_val(ct::STAGE_BYTES);              // the whole staging window
constexpr uint32_t gather_chunk_rows = get_compile_time_arg_val(ct::GATHER_CHUNK_ROWS);  // rows per trid chunk
constexpr uint32_t cb_gather_plan = get_compile_time_arg_val(ct::CB_PLAN);  // one page per block: the band plan
constexpr uint32_t plan_page_bytes = get_compile_time_arg_val(ct::PLAN_PAGE_BYTES);
constexpr uint32_t gather_merge_rows = get_compile_time_arg_val(ct::GATHER_MERGE_ROWS);  // >= rows: one DRAM read
constexpr bool split_rows = get_compile_time_arg_val(ct::SPLIT_ROWS) != 0;               // the writer does the odd rows
constexpr uint32_t MAX_WALK_RANK = get_compile_time_arg_val(ct::MAX_WALK_RANK);          // walk-descriptor slots
constexpr uint32_t MAX_DATA_RUNS = get_compile_time_arg_val(ct::MAX_DATA_RUNS);          // data runs (unused here)
constexpr uint32_t MAX_ZERO_RUNS = get_compile_time_arg_val(ct::MAX_ZERO_RUNS);          // zero runs per class table
constexpr uint32_t ROW_PARTIAL = get_compile_time_arg_val(ct::ROW_PARTIAL);  // class bit: on the last tile row
constexpr uint32_t COL_PARTIAL = get_compile_time_arg_val(ct::COL_PARTIAL);  // class bit: on the last tile column
constexpr bool zero_fill_in_writer = get_compile_time_arg_val(ct::ZERO_FILL_IN_WRITER) != 0;
constexpr bool start_from_core_index = get_compile_time_arg_val(ct::START_FROM_INDEX) != 0;  // no per-core args
constexpr bool share_staging = get_compile_time_arg_val(ct::SHARE_STAGING) != 0;             // group bands staged once
constexpr uint32_t plan_tiles = get_compile_time_arg_val(ct::PLAN_TILES);        // block_tiles, or the gather group
constexpr uint32_t share_sem_id = get_compile_time_arg_val(ct::SHARE_SEM_ID);    // the group semaphore
constexpr uint32_t share_stagers = get_compile_time_arg_val(ct::SHARE_STAGERS);  // 1 = this RISC stages alone
constexpr uint32_t SRC_ACCESSOR_CT_ARG = ct::COUNT;
// the general path's mechanism, after the accessor args (host: consecutive output rows are consecutive source rows):
// 1 = segment runs, 0 = per piece. Compile-time, so each view's kernel carries only its own general path (Perf 1:
// carrying both cost the per-piece views +4..5 % and the uniform decode head split's prologue ~4 %, by code placement)
constexpr bool general_runs =
    get_compile_time_arg_val(TensorAccessorArgs<SRC_ACCESSOR_CT_ARG>().next_compile_time_args_offset()) != 0;

using aten_strided_copy::POS_WORDS;  // (matrix, row, col)
using row_gather::DRAM_ALIGN;
using row_gather::FACE_DIM;
using row_gather::NUM_FACES;
using row_gather::TILE_DIM;               // validate() refuses any other tile shape
constexpr uint32_t NO_TILE = 0xFFFFFFFF;  // general path: no band open

using G = row_gather::Geometry<tile_bytes>;
constexpr uint32_t face_bytes = G::face_bytes;
constexpr uint32_t face_row_bytes = G::face_row_bytes;
constexpr uint32_t elem_bytes = G::elem_bytes;
using Plan = row_gather::GatherPlan<plan_tiles>;
static_assert(plan_tiles >= block_tiles, "the plan holds at least one block");
static_assert(sizeof(Plan) <= plan_page_bytes, "cb_gather_plan page too small");
// General-path staging bound (host sizes stage_half_bytes from the same rule): a band of n pieces takes n face rows
// plus < one DRAM-alignment unit of slack, and a block holds at most block_tiles * 32 pieces; the piece table follows
// the two face-column regions. (The uniform path's row sets are bounded on the host and checked per block.)
constexpr uint32_t piece_slot_bytes = DRAM_ALIGN > face_row_bytes ? DRAM_ALIGN : face_row_bytes;
static_assert(block_tiles * TILE_DIM * piece_slot_bytes <= stage_half_bytes, "cb_src_staging too small");
static_assert(2 * stage_half_bytes + block_tiles * TILE_DIM * sizeof(uint32_t) <= stage_bytes, "no room for the table");

// One partial class's run table, read in place from the common-runtime-arg region (same layout as tile_copy's; the
// data runs are tile_copy's band reads, unused by row_gather).
using ClassRuns = partial_tile::ClassRuns<MAX_DATA_RUNS, MAX_ZERO_RUNS>;
static_assert(sizeof(ClassRuns) == ClassRuns::WORDS * sizeof(uint32_t));
// the common-arg offsets (aten_strided_copy_args.hpp) count the full walk slots and the class-table words
static_assert(MAX_WALK_RANK == aten_strided_copy::MAX_WALK_RANK);
static_assert(aten_strided_copy::NUM_PARTIAL_CLASSES * ClassRuns::WORDS == aten_strided_copy::CLASS_TABLES_WORDS);

using element_walk::Pos;  // (matrix, row < H, col < W)

// in-tile byte offset of face column 0 of tile row `r`
FORCE_INLINE uint32_t row_offset(uint32_t r) { return G::row_offset(r); }
}  // namespace

void kernel_main() {
    constexpr auto src_args = TensorAccessorArgs<SRC_ACCESSOR_CT_ARG>();

    // ---- common runtime args: view geometry shared by every core ----
    const uint32_t src_addr = get_common_arg_val<uint32_t>(common_rt::SRC_ADDR);
    const uint32_t last_tile_valid_rows = get_common_arg_val<uint32_t>(common_rt::VALID_ROWS);
    const uint32_t last_tile_valid_cols = get_common_arg_val<uint32_t>(common_rt::VALID_COLS);
    const uint32_t W = get_common_arg_val<uint32_t>(common_rt::W);
    const uint32_t H = get_common_arg_val<uint32_t>(common_rt::H);
    const uint32_t src_tile_cols = get_common_arg_val<uint32_t>(common_rt::SRC_TILE_COLS);
    const uint32_t src_tiles_per_matrix = get_common_arg_val<uint32_t>(common_rt::SRC_TILES_PER_MATRIX);
    const uint32_t col_dim = get_common_arg_val<uint32_t>(common_rt::COL_DIM);  // walk dim of the output tile column
    const uint32_t row_dim = get_common_arg_val<uint32_t>(common_rt::ROW_DIM);  // walk dim of the output tile row
    const Pos row_delta{
        get_common_arg_val<uint32_t>(common_rt::ROW_DELTA),
        get_common_arg_val<uint32_t>(common_rt::ROW_DELTA + 1),
        get_common_arg_val<uint32_t>(common_rt::ROW_DELTA + 2)};
    // row_delta is whole matrices (or one row)
    const bool uniform_rows = get_common_arg_val<uint32_t>(common_rt::UNIFORM_ROWS) != 0;
    // uniform rows: source tiles per output row
    const uint32_t row_tile_step = get_common_arg_val<uint32_t>(common_rt::ROW_TILE_STEP);
    // general path, consecutive output rows = consecutive source rows: segment runs
    ASSERT(!general_runs || uniform_rows || (row_delta.m == 0 && row_delta.row == 1 && row_delta.col == 0));
    constexpr uint32_t walk_extent_arg = common_rt::WALK_EXTENT;
    constexpr uint32_t walk_delta_arg = common_rt::WALK_DELTA;
    constexpr uint32_t class_table_arg = common_rt::CLASS_TABLES;
    const tt_l1_ptr uint32_t* walk_extent =
        reinterpret_cast<const tt_l1_ptr uint32_t*>(get_common_arg_addr(walk_extent_arg));
    const tt_l1_ptr Pos* walk_delta = reinterpret_cast<const tt_l1_ptr Pos*>(get_common_arg_addr(walk_delta_arg));
    // class_runs[c - 1] is the table of partial class c (1..3)
    const tt_l1_ptr ClassRuns* class_runs =
        reinterpret_cast<const tt_l1_ptr ClassRuns*>(get_common_arg_addr(class_table_arg));
    // CORE_START_FROM_INDEX: [storage offset, work_split::SPLIT_ARGS]
    constexpr uint32_t start_arg = common_rt::START;
    // shared staging: [share group cores n, tiles per core c, core-set row width, NoC xy of every busy core]
    constexpr uint32_t share_arg = common_rt::share_offset(start_from_core_index);

    // ---- this core's contiguous range of the walk: tile count, walk digits, level positions ----
    uint32_t num_tiles;
    uint32_t walk_idx[MAX_WALK_RANK];
    Pos level[MAX_WALK_RANK];
    if constexpr (start_from_core_index) {
        const tt_l1_ptr uint32_t* start = reinterpret_cast<const tt_l1_ptr uint32_t*>(get_common_arg_addr(start_arg));
        const work_split::CoreShare share = work_split::core_share(start + (common_rt::SPLIT - common_rt::START));
        num_tiles = share.count;
        work_split::walk_digits<MAX_WALK_RANK>(share.first, walk_extent, share.live_rank, walk_idx);
        element_walk::start_levels(start[0], walk_delta, walk_idx, share.live_rank, W, H, level);
    } else {
        num_tiles = get_arg_val<uint32_t>(0);
        for (uint32_t d = 0; d < MAX_WALK_RANK; ++d) {
            walk_idx[d] = get_arg_val<uint32_t>(1 + d);
            const uint32_t a = 1 + MAX_WALK_RANK + POS_WORDS * d;
            level[d] = Pos{get_arg_val<uint32_t>(a), get_arg_val<uint32_t>(a + 1), get_arg_val<uint32_t>(a + 2)};
        }
    }

    // ---- shared staging: this core's slice [tile_lo, tile_lo + c) of its gather group (walk dim 0 = the gather dim,
    // extent = the group); rewind the walk to the group start (level 1 = the position with digit 0 at zero) ----
    uint32_t tile_lo = 0;
    row_gather::ShareGroup group{};
    if constexpr (share_staging) {
        const tt_l1_ptr uint32_t* share = reinterpret_cast<const tt_l1_ptr uint32_t*>(get_common_arg_addr(share_arg));
        const uint32_t core_tiles = share[1];
        group.n = share[0];
        group.member = walk_idx[0] / core_tiles;
        group.stagers = split_rows ? share_stagers : 1;
        group.movers = split_rows ? 2 : 1;
        group.sem_addr = get_semaphore(share_sem_id);
        const uint32_t core_idx = get_relative_logical_y() * share[2] + get_relative_logical_x();
        group.coords = share + 3 + (core_idx - group.member);
        tile_lo = group.member * core_tiles;
        ASSERT(num_tiles == core_tiles && walk_idx[0] == tile_lo && walk_extent[0] == group.n * core_tiles);
        walk_idx[0] = 0;
        level[0] = level[1];
    }

    const auto src_accessor = TensorAccessor(src_args, src_addr, tile_bytes);

    // position += delta: each component of delta is below its radix, so one carry per component at most
    auto advance = [W, H](Pos& p, const Pos& delta) { element_walk::advance(p, delta, W, H); };

    const uint32_t last_col_idx = walk_extent[col_dim] - 1;  // tiles there are column-partial when cols < 32
    const uint32_t last_row_idx = walk_extent[row_dim] - 1;
    const uint32_t extent0 = walk_extent[0];
    const Pos delta0 = walk_delta[0];
    const uint32_t col_partial_flag = last_tile_valid_cols < TILE_DIM ? COL_PARTIAL : 0;
    const uint32_t row_partial_flag = last_tile_valid_rows < TILE_DIM ? ROW_PARTIAL : 0;
    // valid bytes of face column 0 / 1 in a column-partial tile's rows, and its column tail (tile_copy's rule)
    const uint32_t col_left_bytes = (last_tile_valid_cols < FACE_DIM ? last_tile_valid_cols : FACE_DIM) * elem_bytes;
    const uint32_t col_right_bytes =
        (last_tile_valid_cols > FACE_DIM ? last_tile_valid_cols - FACE_DIM : 0) * elem_bytes;
    const bool has_col_tails = col_partial_flag != 0 && last_tile_valid_cols != FACE_DIM;
    const uint32_t tail_face_col = last_tile_valid_cols & (FACE_DIM - 1);
    const uint32_t tail_face_q = last_tile_valid_cols > FACE_DIM ? 1 : 0;
    const uint32_t tail_bytes = (FACE_DIM - tail_face_col) * elem_bytes;
    const uint32_t tail_in_row_offset = tail_face_q * face_bytes + tail_face_col * elem_bytes;
    const uint64_t local_noc_addr = get_noc_addr(MEM_ZEROS_BASE);  // this core: MEM_ZEROS and staging both live here

    // staging window: [face column 0 bands | face column 1 bands | piece table], reused by every block
    const uint32_t stage_left = get_write_ptr(cb_src_staging);
    ASSERT((stage_left & (DRAM_ALIGN - 1)) == 0);
    volatile tt_l1_ptr uint32_t* piece_table =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage_left + 2 * stage_half_bytes);

    Pos cur[plan_tiles];             // position of each plan tile's next piece
    uint8_t tile_class[plan_tiles];  // partial class of each plan tile
    uint8_t tile_rows[plan_tiles];   // valid rows of each plan tile

    // the padding of the block's partial tiles, from MEM_ZEROS: the class zero runs (rows past the valid rows, a
    // whole right face column when cols <= 16; unless the writer fills them) and the column tails of the valid rows.
    // Disjoint from every moved piece byte (pass B moves only valid bytes of column-partial tiles; direct pieces
    // landed before pass A's barrier), so it shares pass B's barrier. Needs the raw local read state
    // (noc_async_read_set_state).
    // (plan tiles [first, first + block_extent): the block's own tiles)
    auto zero_padding = [&](uint32_t block_base, uint32_t block_extent, uint32_t first) {
        for (uint32_t t = 0; t < block_extent; ++t) {
            const uint32_t cls = tile_class[first + t];
            if (cls == 0) {
                continue;
            }
            const uint32_t slot_addr = block_base + t * tile_bytes;
            if constexpr (!zero_fill_in_writer) {
                partial_tile::zero_class_runs(slot_addr, class_runs[cls - 1]);
            }
            if (has_col_tails && (cls & COL_PARTIAL)) {
                const uint32_t row0_addr = slot_addr + tail_in_row_offset;
                for (uint32_t r = 0; r < tile_rows[first + t]; ++r) {
                    const uint32_t dst = row0_addr + row_offset(r);
                    noc_async_read_with_state(
                        MEM_ZEROS_BASE + (dst & (NOC_L1_READ_ALIGNMENT_BYTES - 1)), dst, tail_bytes);
                }
            }
        }
    };

    Noc noc;
    const uint32_t num_blocks = (num_tiles + block_tiles - 1) / block_tiles;
    for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
        const uint32_t block_extent = (block_idx == num_blocks - 1) ? num_tiles - block_idx * block_tiles : block_tiles;

        // ===== gather_tile_block =====
        {
            MaybeDeviceZoneScope("rd_reserve");           // back-pressure: the writer has not freed the slots
            cb_reserve_back(cb_tile_block, block_tiles);  // nominal count (CB ring-wrap invariant)
        }
        const uint32_t block_base = get_write_ptr(cb_tile_block);

        // the plan's tiles (the block's, or with shared staging its whole gather group): start position, class, valid
        // rows; then advance the walk
        const uint32_t plan_extent = share_staging ? walk_extent[0] : block_extent;
        const uint32_t plan_base = block_base - tile_lo * tile_bytes;  // slot address of plan tile 0
        uint32_t max_rows = 0;
        uint32_t partial_tiles = 0;
        uint32_t col_tiles = 0;
        {
            MaybeDeviceZoneScope("rd_walk");  // the plan tiles' start positions, classes, valid rows
            if constexpr (share_staging) {
                // a gather group: only walk dim 0 (the gather dim) moves inside it, so every tile has the class of its
                // tile column / row; the positions are walked by the band pass below (no cur[] round trip)
                const uint32_t cls = ((walk_idx[col_dim] == last_col_idx) ? col_partial_flag : 0) |
                                     ((walk_idx[row_dim] == last_row_idx) ? row_partial_flag : 0);
                const uint32_t rows = (cls & ROW_PARTIAL) ? last_tile_valid_rows : TILE_DIM;
                for (uint32_t t = 0; t < plan_extent; ++t) {
                    tile_class[t] = cls;
                    tile_rows[t] = rows;
                }
                max_rows = rows;
                partial_tiles = cls != 0 ? plan_extent : 0;
                col_tiles = (cls & COL_PARTIAL) ? plan_extent : 0;
            }
            for (uint32_t t = 0; !share_staging && t < plan_extent; ++t) {
                cur[t] = level[0];
                const uint32_t cls = ((walk_idx[col_dim] == last_col_idx) ? col_partial_flag : 0) |
                                     ((walk_idx[row_dim] == last_row_idx) ? row_partial_flag : 0);
                tile_class[t] = cls;
                const uint32_t rows = (cls & ROW_PARTIAL) ? last_tile_valid_rows : TILE_DIM;
                tile_rows[t] = rows;
                max_rows = rows > max_rows ? rows : max_rows;
                partial_tiles += cls != 0 ? 1 : 0;
                col_tiles += (cls & COL_PARTIAL) ? 1 : 0;

                if (++walk_idx[0] < extent0) {  // the common step: dim 0, no carry
                    advance(level[0], delta0);
                    continue;
                }
                walk_idx[0] = 0;
                for (uint32_t d = 1; d < MAX_WALK_RANK; ++d) {
                    if (++walk_idx[d] < walk_extent[d]) {
                        advance(level[d], walk_delta[d]);
                        for (uint32_t e = 0; e < d; ++e) {
                            level[e] = level[d];
                        }
                        break;
                    }
                    walk_idx[d] = 0;
                }
            }
        }
        // publish this block's band plan to the writer; the reserve also waits until the writer has finished the
        // previous block's moves out of cb_src_staging
        {
            MaybeDeviceZoneScope("rd_plan_reserve");  // waits until the writer is done with the previous plan
            cb_reserve_back(cb_gather_plan, 1);
        }
        Plan& plan_page = *reinterpret_cast<Plan*>(get_write_ptr(cb_gather_plan));
        plan_page.block_base = plan_base;
        plan_page.num_bands = 0;
        plan_page.split = 0;
        plan_page.tile_lo = tile_lo;
        plan_page.tile_hi = tile_lo + block_extent;
        if (uniform_rows) {
            // ===== uniform rows: one band plan per block, replayed for every row =====
            // The plan is built in this RISC's local memory: the band loops below and gather_rows' hoist read it back,
            // and uncached L1 loads cost ~13 cycles each (Refinement 3: decode blocks are a few tiles, so this
            // bookkeeping is the cost). The writer gets the header always and the bands only when it gathers (split).
            Plan plan;
            {
                MaybeDeviceZoneScope("rd_plan");  // band plan built in local memory + published to the writer
                plan.block_base = plan_base;
                plan.tile_lo = tile_lo;
                plan.tile_hi = tile_lo + block_extent;
                // bands over the row-0 pieces: consecutive tiles of one class asking for consecutive rows of one source
                // tile, inside one face pair
                uint32_t num_bands = 0;
                uint32_t last_cls = 0;
                if constexpr (share_staging) {
                    // the group's positions: its start (level 0 after the rewind) stepped by the gather dim's delta,
                    // one class; bands kept in registers until they close
                    Pos p = level[0];
                    const uint32_t band_flags = (tile_class[0] & COL_PARTIAL) ? row_gather::BAND_COL_PARTIAL : 0;
                    const uint32_t rows_info = static_cast<uint32_t>(tile_rows[0]) << 24;
                    uint32_t band_tile = NO_TILE;
                    uint32_t band_next = 0;  // the in-tile row that would extend the open band
                    for (uint32_t t = 0; t < plan_extent; ++t) {
                        const uint32_t tile =
                            p.m * src_tiles_per_matrix + (p.row / TILE_DIM) * src_tile_cols + p.col / TILE_DIM;
                        const uint32_t srow = p.row & (TILE_DIM - 1);
                        if (tile == band_tile && srow == band_next && (srow % FACE_DIM) != 0) {
                            plan.band_info[num_bands - 1] += 1 << 16;  // one more tile in the band
                            ++band_next;
                        } else {
                            plan.band_tile[num_bands] = tile;
                            plan.band_info[num_bands] = srow | (t << 8) | (1 << 16) | rows_info;
                            plan.band_flags[num_bands] = band_flags;
                            ++num_bands;
                            band_tile = tile;
                            band_next = srow + 1;
                        }
                        advance(p, delta0);
                    }
                }
                for (uint32_t t = 0; !share_staging && t < plan_extent; ++t) {
                    const Pos& p = cur[t];
                    const uint32_t tile =
                        p.m * src_tiles_per_matrix + (p.row / TILE_DIM) * src_tile_cols + p.col / TILE_DIM;
                    const uint32_t srow = p.row & (TILE_DIM - 1);
                    const uint32_t cls = tile_class[t];
                    if (num_bands != 0) {
                        const uint32_t info = plan.band_info[num_bands - 1];
                        if (tile == plan.band_tile[num_bands - 1] &&
                            srow == row_gather::band_row0(info) + row_gather::band_size(info) &&
                            (srow % FACE_DIM) != 0 && cls == last_cls) {
                            plan.band_info[num_bands - 1] = info + (1 << 16);  // one more tile in the band
                            continue;
                        }
                    }
                    plan.band_tile[num_bands] = tile;
                    plan.band_info[num_bands] = srow | (t << 8) | (1 << 16) | (tile_rows[t] << 24);
                    plan.band_flags[num_bands] = (cls & COL_PARTIAL) ? row_gather::BAND_COL_PARTIAL : 0;
                    last_cls = cls;
                    ++num_bands;
                }
                // where each band lands inside one row's staging set: congruent to its source offset mod DRAM_ALIGN. A
                // band of at least gather_merge_rows rows is staged by one read spanning both face columns.
                auto place = [](uint32_t at, uint32_t mod) {
                    const uint32_t a = (at & ~(DRAM_ALIGN - 1)) + mod;
                    return a < at ? a + DRAM_ALIGN : a;
                };
                uint32_t set_bytes = 0;
                for (uint32_t b = 0; b < num_bands; ++b) {
                    const uint32_t info = plan.band_info[b];
                    const uint32_t n_bytes = row_gather::band_size(info) * face_row_bytes;
                    const uint32_t src_mod = row_offset(row_gather::band_row0(info)) & (DRAM_ALIGN - 1);
                    const uint32_t left = place(set_bytes, src_mod);
                    plan.band_stage[b] = left;
                    if (row_gather::band_size(info) >= gather_merge_rows) {
                        plan.band_flags[b] |= row_gather::BAND_MERGED;
                        plan.band_right[b] = left + face_bytes;
                        set_bytes = left + face_bytes + n_bytes;
                    } else {
                        const uint32_t right = place(left + n_bytes, src_mod);
                        plan.band_right[b] = right;
                        set_bytes = right + n_bytes;
                    }
                }
                // a step of 0 repeats row 0's pieces down the tile: stage them once, every row reads that set
                const bool repeat_rows = row_tile_step == 0 && max_rows > 1;
                plan.num_bands = num_bands;
                plan.max_rows = max_rows;
                plan.staged_rows = repeat_rows ? 1 : max_rows;
                plan.set_stride = repeat_rows ? 0 : (set_bytes + DRAM_ALIGN - 1) & ~(DRAM_ALIGN - 1);
                plan.row_tile_step = row_tile_step;
                // shared staging holds only this core's owner rows (the host never shares repeated rows)
                ASSERT(
                    (share_staging ? row_gather::share_owner_rows(max_rows, group.n) : plan.staged_rows) *
                        plan.set_stride <=
                    stage_bytes);
                ASSERT(!share_staging || !repeat_rows);
                // the writer takes the odd rows (it cannot see this RISC's NoC0 reads land, so not for a repeated set)
                plan.split = (split_rows && !repeat_rows && max_rows > 1) ? 1 : 0;
                // publish to the writer
                plan_page.num_bands = num_bands;
                plan_page.max_rows = plan.max_rows;
                plan_page.staged_rows = plan.staged_rows;
                plan_page.set_stride = plan.set_stride;
                plan_page.row_tile_step = plan.row_tile_step;
                plan_page.split = plan.split;
                ASSERT(!share_staging || plan.split == (split_rows ? 1 : 0));  // group.stagers
                if (plan.split) {
                    for (uint32_t b = 0; b < num_bands; ++b) {
                        plan_page.band_tile[b] = plan.band_tile[b];
                        plan_page.band_stage[b] = plan.band_stage[b];
                        plan_page.band_right[b] = plan.band_right[b];
                        plan_page.band_info[b] = plan.band_info[b];
                        plan_page.band_flags[b] = plan.band_flags[b];
                    }
                }
                invalidate_l1_cache();  // fence: the plan's stores land before the push publishes them
                cb_push_back(cb_gather_plan, 1);
            }

            {
                MaybeDeviceZoneScope("rd_gather");  // stage + move this RISC's rows (issued, not landed)
                if constexpr (share_staging) {
                    // this RISC stages every owner row (stagers 1) or the even ones; it moves the even rows when split
                    row_gather::gather_rows_shared<tile_bytes, plan_tiles>(
                        plan,
                        src_accessor,
                        stage_left,
                        true,
                        0,
                        group.stagers - 1,
                        0,
                        plan.split,
                        col_left_bytes,
                        col_right_bytes,
                        group);
                } else {
                    row_gather::gather_rows<tile_bytes, plan_tiles, gather_chunk_rows>(
                        plan, src_accessor, stage_left, 0, plan.split, col_left_bytes, col_right_bytes);
                }
            }
            // padding left to this RISC: everything (no writer fill), else only the column tails
            if (zero_fill_in_writer ? (has_col_tails && col_tiles != 0) : partial_tiles != 0) {
                MaybeDeviceZoneScope("rd_pad");  // padding zero fill (issue only)
                noc_async_read_set_state(local_noc_addr);
                zero_padding(block_base, block_extent, tile_lo);
            }
        } else if constexpr (general_runs) {
            // ===== general, consecutive source rows (row_delta = one source row): segment runs =====
            // Row r of tile t is source row start.row + r (a matrix carry moves to the next matrix's row 0). A segment
            // is a maximal run of rows inside one dst face, one src face and one src matrix (<= 16 rows, <= 4 per full
            // tile). A segment whose in-tile source offset is congruent to its slot address mod DRAM_ALIGN (bfloat16:
            // an even row shift; 4-byte dtypes: always) is read straight from DRAM into the slot, one read per face
            // column; any other is staged at a congruent address (one read per face column) and moved into the slot
            // by ONE local read per face column (the rows are contiguous on both sides).
            auto run_path = [&]() {
                ASSERT(!share_staging);
                cb_push_back(cb_gather_plan, 1);  // empty plan: the writer only stores
                auto for_each_segment = [&](uint32_t t, auto&& fn) {
                    Pos q = cur[t];
                    const uint32_t rows = tile_rows[t];
                    const uint32_t slot = block_base + t * tile_bytes;
                    uint32_t r = 0;
                    while (r < rows) {
                        const uint32_t tile =
                            q.m * src_tiles_per_matrix + (q.row / TILE_DIM) * src_tile_cols + q.col / TILE_DIM;
                        const uint32_t srow = q.row & (TILE_DIM - 1);
                        uint32_t n = FACE_DIM - (r & (FACE_DIM - 1));
                        const uint32_t n_src = FACE_DIM - (srow & (FACE_DIM - 1));
                        n = n_src < n ? n_src : n;
                        n = H - q.row < n ? H - q.row : n;
                        n = rows - r < n ? rows - r : n;
                        fn(tile, srow, slot + row_offset(r), n);
                        r += n;
                        q.row += n;
                        if (q.row >= H) {
                            q.row -= H;
                            ++q.m;
                        }
                    }
                };
                auto place = [](uint32_t at, uint32_t mod) {
                    const uint32_t a = (at & ~(DRAM_ALIGN - 1)) + mod;
                    return a < at ? a + DRAM_ALIGN : a;
                };
                auto direct = [](uint32_t dst, uint32_t src_off) { return ((dst ^ src_off) & (DRAM_ALIGN - 1)) == 0; };
                uint32_t staged_segments = 0;
                {
                    MaybeDeviceZoneScope("rd_runsA");  // segment walk + direct / staged DRAM reads (issue only)
                    uint32_t stage_ptr = stage_left;
                    for (uint32_t t = 0; t < block_extent; ++t) {
                        // column-partial: the right face column carries no data when cols <= 16 (and the writer may be
                        // zeroing it); the padding columns of the left one are zeroed after the barrier
                        const bool read_right = (tile_class[t] & COL_PARTIAL) == 0 || col_right_bytes != 0;
                        for_each_segment(t, [&](uint32_t tile, uint32_t srow, uint32_t dst, uint32_t n) {
                            const uint32_t src_off = row_offset(srow);
                            const uint64_t src_noc_addr = src_accessor.get_noc_addr(tile, src_off);
                            const uint32_t n_bytes = n * face_row_bytes;
                            if (n == FACE_DIM && read_right && direct(dst, src_off)) {
                                // n == 16 only when the segment starts a face pair on both sides: a whole face pair,
                                // both face columns one contiguous range
                                noc_async_read<G::face_pair_bytes>(src_noc_addr, dst, G::face_pair_bytes);
                            } else if (direct(dst, src_off)) {
                                noc_async_read<face_bytes>(src_noc_addr, dst, n_bytes);
                                if (read_right) {
                                    noc_async_read<face_bytes>(src_noc_addr + face_bytes, dst + face_bytes, n_bytes);
                                }
                            } else {
                                const uint32_t a = place(stage_ptr, src_off & (DRAM_ALIGN - 1));
                                noc_async_read<face_bytes>(src_noc_addr, a, n_bytes);
                                noc_async_read<face_bytes>(src_noc_addr + face_bytes, a + stage_half_bytes, n_bytes);
                                stage_ptr = a + n_bytes;
                                ++staged_segments;
                            }
                        });
                    }
                    ASSERT(
                        stage_ptr <= stage_left + stage_half_bytes);  // <= 32 face rows + 4 alignment slacks per tile
                }
                {
                    MaybeDeviceZoneScope("rd_runsA_barrier");
                    noc_async_read_barrier();  // direct segments in their slots, staged segments in staging
                }
                if (staged_segments != 0 || partial_tiles != 0) {
                    MaybeDeviceZoneScope("rd_runsB");  // staged segments' moves + padding (issue only)
                    // variable sizes (n face rows per segment): raw stateful local reads
                    noc_async_read_set_state(local_noc_addr);
                    uint32_t stage_ptr = stage_left;  // the same placement replayed
                    for (uint32_t t = 0; staged_segments != 0 && t < block_extent; ++t) {
                        const bool col_partial = (tile_class[t] & COL_PARTIAL) != 0;
                        for_each_segment(t, [&](uint32_t tile, uint32_t srow, uint32_t dst, uint32_t n) {
                            const uint32_t src_off = row_offset(srow);
                            if (direct(dst, src_off)) {
                                return;
                            }
                            const uint32_t a = place(stage_ptr, src_off & (DRAM_ALIGN - 1));
                            const uint32_t n_bytes = n * face_row_bytes;
                            stage_ptr = a + n_bytes;
                            if (!col_partial) {
                                noc_async_read_with_state(a, dst, n_bytes);
                                noc_async_read_with_state(a + stage_half_bytes, dst + face_bytes, n_bytes);
                                return;
                            }
                            for (uint32_t i = 0; i < n; ++i) {  // valid bytes only
                                const uint32_t off = i * face_row_bytes;
                                noc_async_read_with_state(a + off, dst + off, col_left_bytes);
                                if (col_right_bytes != 0) {
                                    noc_async_read_with_state(
                                        a + stage_half_bytes + off, dst + face_bytes + off, col_right_bytes);
                                }
                            }
                        });
                    }
                    if (partial_tiles != 0) {
                        zero_padding(block_base, block_extent, 0);
                    }
                }
            };
            run_path();
        } else {
            // ===== general: per-piece positions, bands formed on the fly, piece table =====
            ASSERT(!share_staging);           // the host shares uniform-rows views only
            cb_push_back(cb_gather_plan, 1);  // empty plan: the writer only stores
            // ---- pass A: stage bands (one barrier) ----
            {
                MaybeDeviceZoneScope("rd_passA");  // general path: per-piece walk + band staging (issue only)
                uint32_t stage_ptr = stage_left;   // next free byte of the face-column-0 region
                uint32_t k = 0;                    // piece-table index
                // the open band
                uint32_t band_tile = NO_TILE;
                uint32_t band_row0 = 0;   // first in-tile row
                uint32_t band_next = 0;   // one past the last in-tile row
                uint32_t band_uses = 0;   // pieces that point into it
                uint32_t band_left = 0;   // staged address of band_row0, face column 0
                uint32_t band_start = 0;  // stage_ptr before the band was placed
                uint32_t band_k = 0;      // table index of its first piece
                uint32_t band_dst = 0;    // slot address of its first piece (face column 0)
                // a lone direct piece reads face column 1 unless its tile is column-partial with <= 16 valid columns
                // (view constant hoisted; the tile's class is looked up only in that case)
                const bool lone_right_always = col_partial_flag == 0 || col_right_bytes != 0;

                auto close_band = [&]() {
                    if (band_tile == NO_TILE) {
                        return;
                    }
                    const uint32_t n = band_next - band_row0;
                    const uint32_t src_off = row_offset(band_row0);
                    const uint64_t src_noc_addr = src_accessor.get_noc_addr(band_tile, src_off);
                    if (n == 1 && band_uses == 1 && ((band_dst ^ src_off) & (DRAM_ALIGN - 1)) == 0) {
                        // a lone piece already in its slot's alignment class: straight into the slot
                        noc_async_read<face_bytes>(src_noc_addr, band_dst, face_row_bytes);
                        // a column-partial tile with <= 16 valid columns has no data in face column 1, and with
                        // ZERO_FILL_IN_WRITER the writer is zeroing it right now: reading it would put source bytes in
                        // the output padding (a bit-exactness bug before Perf 1)
                        if (lone_right_always ||
                            (tile_class[(band_dst - block_base) / tile_bytes] & COL_PARTIAL) == 0) {
                            noc_async_read<face_bytes>(
                                src_noc_addr + face_bytes, band_dst + face_bytes, face_row_bytes);
                        }
                        piece_table[band_k] = 0;
                        stage_ptr = band_start;
                    } else {
                        noc_async_read<face_bytes>(src_noc_addr, band_left, n * face_row_bytes);
                        noc_async_read<face_bytes>(
                            src_noc_addr + face_bytes, band_left + stage_half_bytes, n * face_row_bytes);
                        stage_ptr = band_left + n * face_row_bytes;
                    }
                };

                for (uint32_t r = 0; r < max_rows; ++r) {
                    const uint32_t dst_off = row_offset(r);
                    for (uint32_t t = 0; t < block_extent; ++t) {
                        if (r >= tile_rows[t]) {
                            continue;
                        }
                        Pos& p = cur[t];
                        const uint32_t tile =
                            p.m * src_tiles_per_matrix + (p.row / TILE_DIM) * src_tile_cols + p.col / TILE_DIM;
                        const uint32_t srow = p.row & (TILE_DIM - 1);
                        advance(p, row_delta);

                        if (tile == band_tile) {
                            if (srow >= band_row0 && srow < band_next) {  // inside the band (a repeated row)
                                ++band_uses;
                                piece_table[k++] = band_left + (srow - band_row0) * face_row_bytes;
                                continue;
                            }
                            if (srow == band_next && (srow % FACE_DIM) != 0) {  // the next row, same face pair
                                ++band_next;
                                ++band_uses;
                                piece_table[k++] = band_left + (srow - band_row0) * face_row_bytes;
                                continue;
                            }
                        }
                        close_band();
                        // open a band at srow: its staged address is congruent to its in-tile offset mod DRAM_ALIGN
                        const uint32_t src_mod = row_offset(srow) & (DRAM_ALIGN - 1);
                        uint32_t a = (stage_ptr & ~(DRAM_ALIGN - 1)) + src_mod;
                        if (a < stage_ptr) {
                            a += DRAM_ALIGN;
                        }
                        band_tile = tile;
                        band_row0 = srow;
                        band_next = srow + 1;
                        band_uses = 1;
                        band_left = a;
                        band_start = stage_ptr;
                        band_k = k;
                        band_dst = block_base + t * tile_bytes + dst_off;
                        piece_table[k++] = a;
                    }
                }
                close_band();
            }
            {
                MaybeDeviceZoneScope("rd_passA_barrier");
                noc_async_read_barrier();  // staged bands + direct pieces of the whole block
            }

            // ---- pass B: move staged pieces into their slots, zero the padding (one barrier) ----
            {
                MaybeDeviceZoneScope("rd_passB");  // general path: piece moves + padding (issue only)
                // full-width pieces: one constant face-row size (helper state)
                dataflow_kernel_lib::set_read_state<face_row_bytes>(noc, stage_left);
                uint32_t k = 0;
                for (uint32_t r = 0; r < max_rows; ++r) {
                    const uint32_t dst_off = row_offset(r);
                    for (uint32_t t = 0; t < block_extent; ++t) {
                        if (r >= tile_rows[t]) {
                            continue;
                        }
                        const uint32_t staged = piece_table[k++];
                        if (staged == 0 || (tile_class[t] & COL_PARTIAL)) {
                            continue;
                        }
                        const uint32_t dst = block_base + t * tile_bytes + dst_off;
                        dataflow_kernel_lib::read_with_state<face_row_bytes>(noc, dst, staged);
                        dataflow_kernel_lib::read_with_state<face_row_bytes>(
                            noc, dst + face_bytes, staged + stage_half_bytes);
                    }
                }

                // variable sizes: column-partial pieces (valid bytes only) and the zero fills, raw stateful reads
                if (partial_tiles != 0) {
                    noc_async_read_set_state(local_noc_addr);
                    if (col_tiles != 0) {
                        k = 0;
                        for (uint32_t r = 0; r < max_rows; ++r) {
                            const uint32_t dst_off = row_offset(r);
                            for (uint32_t t = 0; t < block_extent; ++t) {
                                if (r >= tile_rows[t]) {
                                    continue;
                                }
                                const uint32_t staged = piece_table[k++];
                                if (staged == 0 || (tile_class[t] & COL_PARTIAL) == 0) {
                                    continue;
                                }
                                const uint32_t dst = block_base + t * tile_bytes + dst_off;
                                noc_async_read_with_state(staged, dst, col_left_bytes);
                                if (col_right_bytes != 0) {
                                    noc_async_read_with_state(
                                        staged + stage_half_bytes, dst + face_bytes, col_right_bytes);
                                }
                            }
                        }
                    }
                    zero_padding(block_base, block_extent, 0);
                }
            }
        }
        {
            MaybeDeviceZoneScope("rd_barrier");  // this RISC's moves + padding have landed
            noc_async_read_barrier();
        }
        if constexpr (share_staging) {
            MaybeDeviceZoneScope("rd_share_done");
            row_gather::share_done(group);  // this RISC's moves out of the owners' staging have landed
        }

        cb_push_back(cb_tile_block, block_tiles);  // nominal count; unused pages of a ragged block are never written
    }
    if constexpr (share_staging) {
        MaybeDeviceZoneScope("rd_share_acked");  // the group signals' atomic acks (off the critical path: block pushed)
        row_gather::share_signals_acked();       // no NoC atomic outstanding when the kernel returns
    }
}

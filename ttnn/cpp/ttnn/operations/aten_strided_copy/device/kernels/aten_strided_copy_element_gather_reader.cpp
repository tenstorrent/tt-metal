// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// aten_strided_copy reader, regime `element_gather_tile`, FACE mechanism (w_non_aligned views aligned at face
// granularity: every output 16 x 16 face is one source face at the same in-face positions — a 16-element shift, e.g.
// head dim 80, x[..., 16:]) — block operation `gather_tile_block`. Runs on NCRISC / NoC0 (ReaderConfigDescriptor). The
// writer is the tile_copy writer (store_tile_block; with ZERO_FILL_IN_WRITER it also fills the class zero runs).
//
// Each output face with data is ONE DRAM read of its valid face rows, straight from the source face into the slot face.
// Both sit at a face boundary (a multiple of face_bytes, itself a multiple of 64), so the Blackhole DRAM rule (local
// and NoC address equal mod 64) holds without staging. This is tile_copy's band read at face granularity: <= 4 reads
// per tile. Every other element gather view (any other shift; element_gather_general) takes the SEGMENT mechanism,
// aten_strided_copy_element_segment_reader.cpp (Perf 1; this file's SEGMENT branch was replaced by it).
//
// Padding: the class zero runs (rows past the valid rows, the right face column when cols <= 16) are filled by the
// writer (ZERO_FILL_IN_WRITER) or here; column tails (padding columns inside valid rows) here, after the data barrier
// (they overlap the face reads, as in tile_copy).
//
// Per block of block_tiles output tiles (walk order; a ragged last block narrows only its work):
//   cb_reserve_back(block_tiles); per tile its start position and class; FACE reads; padding; barrier;
//   cb_push_back(block_tiles).
//
// The core's range (slot count, walk digits, level positions) comes from per-core runtime args, or, with
// CORE_START_FROM_INDEX, is derived here from its logical core index and common args (work_split_common.hpp). With a
// repeat dim (stride 0, size > 1: expand) the walk here has the repeat dims removed: each distinct output tile is
// gathered once and the tile_copy writer's REPEAT_WALK branch writes it to every page of its repeat group.
//
// Raw dataflow, no kernel_lib helper: the face reads are per-face DRAM reads of runtime sizes; the zero fills follow
// tile_copy (op_design.md -> API Mapping -> Helpers considered and rejected).

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"  // MaybeDeviceZoneScope: permanent stage zones
#include "element_walk_common.hpp"
#include "partial_tile_common.hpp"
#include "work_split_common.hpp"
#include "aten_strided_copy_args.hpp"

namespace {
namespace ct = aten_strided_copy::element_reader_ct;
namespace common_rt = aten_strided_copy::element_reader_common;  // common runtime-arg slots
// ---- compile-time: kernel-shape constants (host: the program factory, slots in aten_strided_copy_args.hpp) ----
constexpr uint32_t cb_tile_block = get_compile_time_arg_val(ct::CB_OUT);  // tile_transpose: cb_src_tiles
constexpr uint32_t block_tiles = get_compile_time_arg_val(ct::BLOCK_TILES);
constexpr uint32_t tile_bytes = get_compile_time_arg_val(ct::TILE_BYTES);
static_assert(get_compile_time_arg_val(ct::FACE_MODE) != 0, "FACE mechanism only (SEGMENT: the segment reader)");
// CB_STAGING / STAGE_TILES are the SEGMENT reader's; unused here (shared CT layout)
constexpr uint32_t MAX_WALK_RANK = get_compile_time_arg_val(ct::MAX_WALK_RANK);  // walk-descriptor slots
constexpr uint32_t MAX_DATA_RUNS = get_compile_time_arg_val(ct::MAX_DATA_RUNS);  // partial-class table layout
constexpr uint32_t MAX_ZERO_RUNS = get_compile_time_arg_val(ct::MAX_ZERO_RUNS);
constexpr uint32_t ROW_PARTIAL = get_compile_time_arg_val(ct::ROW_PARTIAL);  // class bit: on the last tile row
constexpr uint32_t COL_PARTIAL = get_compile_time_arg_val(ct::COL_PARTIAL);  // class bit: on the last tile column
constexpr bool zero_fill_in_writer = get_compile_time_arg_val(ct::ZERO_FILL_IN_WRITER) != 0;
constexpr bool start_from_core_index = get_compile_time_arg_val(ct::START_FROM_INDEX) != 0;  // no per-core args
constexpr uint32_t SRC_ACCESSOR_CT_ARG = ct::COUNT;

constexpr uint32_t TILE_DIM = tt::constants::TILE_HEIGHT;  // validate() refuses any other tile shape
constexpr uint32_t FACE_DIM = tt::constants::FACE_HEIGHT;
constexpr uint32_t NUM_FACES = tt::constants::TILE_HW / tt::constants::FACE_HW;
constexpr uint32_t face_bytes = tile_bytes / NUM_FACES;
constexpr uint32_t face_row_bytes = face_bytes / FACE_DIM;
constexpr uint32_t elem_bytes = face_row_bytes / FACE_DIM;
static_assert(elem_bytes == 2 || elem_bytes == 4, "element size: 2 (bfloat16) or 4 (float32, int32) bytes");

using element_walk::Pos;
using ClassRuns = partial_tile::ClassRuns<MAX_DATA_RUNS, MAX_ZERO_RUNS>;
static_assert(sizeof(ClassRuns) == ClassRuns::WORDS * sizeof(uint32_t));
static_assert(sizeof(Pos) == aten_strided_copy::POS_WORDS * sizeof(uint32_t));
// the common-arg offsets (aten_strided_copy_args.hpp) count the full walk slots and the class-table words
static_assert(MAX_WALK_RANK == aten_strided_copy::MAX_WALK_RANK);
static_assert(aten_strided_copy::NUM_PARTIAL_CLASSES * ClassRuns::WORDS == aten_strided_copy::CLASS_TABLES_WORDS);
// [SEGMENT's two 16-entry in-face step tables (4 entries per word), unused here]
static_assert(common_rt::WALK_EXTENT - common_rt::SEGMENT_TABLES == 2 * FACE_DIM / 4);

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
    // [one output row, one output column, 16 output rows, 16 output columns] as split element deltas (FACE: the last
    // two)
    constexpr uint32_t step_arg = common_rt::STEPS;
    const tt_l1_ptr Pos* steps = reinterpret_cast<const tt_l1_ptr Pos*>(get_common_arg_addr(step_arg));
    const Pos face_row_step = steps[2];
    const Pos face_col_step = steps[3];
    constexpr uint32_t walk_extent_arg = common_rt::WALK_EXTENT;
    constexpr uint32_t walk_delta_arg = common_rt::WALK_DELTA;
    constexpr uint32_t class_table_arg = common_rt::CLASS_TABLES;
    // CORE_START_FROM_INDEX: [storage offset, repeat extent, work_split::SPLIT_ARGS], then the start table
    constexpr uint32_t start_arg = common_rt::START;
    const tt_l1_ptr uint32_t* walk_extent =
        reinterpret_cast<const tt_l1_ptr uint32_t*>(get_common_arg_addr(walk_extent_arg));
    const tt_l1_ptr Pos* walk_delta = reinterpret_cast<const tt_l1_ptr Pos*>(get_common_arg_addr(walk_delta_arg));
    // class_runs[c - 1] is the table of partial class c (1..3)
    const tt_l1_ptr ClassRuns* class_runs =
        reinterpret_cast<const tt_l1_ptr ClassRuns*>(get_common_arg_addr(class_table_arg));

    // ---- this core's contiguous range of the walk: slot count (distinct output tiles), walk digits, levels ----
    uint32_t num_tiles;
    uint32_t walk_idx[MAX_WALK_RANK];
    Pos level[MAX_WALK_RANK];
    if constexpr (start_from_core_index) {
        // Perf 2: the host's per-core start table (_reader_start_table): entry (7 words) [slots, digit 0, digit 1,
        // level 0 (m, row, col), first walk position]; a one-slot core runs no division (cols_from_16 f32 2857 -> 2511
        // ns). Its digits >= 2 stay 0 and levels >= 1 unset: the walk step after its last tile never feeds a read.
        constexpr uint32_t ENT = aten_strided_copy::FACE_START_ENTRY;
        constexpr uint32_t table_arg = common_rt::START_TABLE;
        const tt_l1_ptr uint32_t* tab = reinterpret_cast<const tt_l1_ptr uint32_t*>(get_common_arg_addr(table_arg));
        const tt_l1_ptr uint32_t* ent = tab + 1 + (get_relative_logical_y() * tab[0] + get_relative_logical_x()) * ENT;
        // the one-slot prefix first, unconditionally (independent loads issue back to back, not behind ent[0])
        num_tiles = ent[0];
        walk_idx[0] = ent[1];
        walk_idx[1] = ent[2];
        for (uint32_t d = 2; d < MAX_WALK_RANK; ++d) {
            walk_idx[d] = 0;
        }
        level[0] = Pos{ent[3], ent[4], ent[5]};
        if (num_tiles > 1) {
            const tt_l1_ptr uint32_t* start =
                reinterpret_cast<const tt_l1_ptr uint32_t*>(get_common_arg_addr(start_arg));
            const uint32_t live = start[common_rt::LIVE_RANK - common_rt::START];
            work_split::walk_digits<MAX_WALK_RANK>(ent[6], walk_extent, live, walk_idx);
            element_walk::start_levels(start[0], walk_delta, walk_idx, live, W, H, level);
        }
    } else {
        num_tiles = get_arg_val<uint32_t>(0);
        for (uint32_t d = 0; d < MAX_WALK_RANK; ++d) {
            walk_idx[d] = get_arg_val<uint32_t>(1 + d);
            const uint32_t a = 1 + MAX_WALK_RANK + 3 * d;
            level[d] = Pos{get_arg_val<uint32_t>(a), get_arg_val<uint32_t>(a + 1), get_arg_val<uint32_t>(a + 2)};
        }
    }

    const auto src_accessor = TensorAccessor(src_args, src_addr, tile_bytes);
    auto src_tile = [&](const Pos& p) {
        return p.m * src_tiles_per_matrix + (p.row / TILE_DIM) * src_tile_cols + p.col / TILE_DIM;
    };
    auto advance = [W, H](Pos& p, const Pos& delta) { element_walk::advance(p, delta, W, H); };

    // Tile classes are fixed per view: a tile on the last tile column / row is partial when the view ends mid-tile
    // there.
    const uint32_t last_col_idx = walk_extent[0] - 1;
    const uint32_t last_row_idx = walk_extent[1] - 1;
    const uint32_t col_partial_flag = last_tile_valid_cols < TILE_DIM ? COL_PARTIAL : 0;
    const uint32_t row_partial_flag = last_tile_valid_rows < TILE_DIM ? ROW_PARTIAL : 0;
    partial_tile::ColumnTails<tile_bytes> tails;
    tails.init(last_tile_valid_cols);
    const uint64_t zeros_noc_addr = get_noc_addr(MEM_ZEROS_BASE);

    Pos cur[block_tiles];             // source position of each block tile's element (0, 0)
    uint8_t tile_class[block_tiles];  // partial class of each block tile
    auto rows_of = [&](uint32_t t) -> uint32_t {
        return (tile_class[t] & ROW_PARTIAL) ? last_tile_valid_rows : TILE_DIM;
    };
    auto cols_of = [&](uint32_t t) -> uint32_t {
        return (tile_class[t] & COL_PARTIAL) ? last_tile_valid_cols : TILE_DIM;
    };

    const uint32_t num_blocks = (num_tiles + block_tiles - 1) / block_tiles;
    for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
        const uint32_t block_extent = (block_idx == num_blocks - 1) ? num_tiles - block_idx * block_tiles : block_tiles;

        // ===== gather_tile_block =====
        {
            MaybeDeviceZoneScope("rd_reserve");           // back-pressure: the consumer has not freed the slots
            cb_reserve_back(cb_tile_block, block_tiles);  // nominal count (CB ring-wrap invariant)
        }
        const uint32_t block_base = get_write_ptr(cb_tile_block);

        // the block's tiles: start position and class; then step the walk
        uint32_t partial_tiles = 0;
        uint32_t tail_tiles = 0;
        {
            MaybeDeviceZoneScope("rd_walk");  // the block's tiles: start positions + classes
            for (uint32_t t = 0; t < block_extent; ++t) {
                cur[t] = level[0];
                const uint32_t cls = ((walk_idx[0] == last_col_idx) ? col_partial_flag : 0) |
                                     ((walk_idx[1] == last_row_idx) ? row_partial_flag : 0);
                tile_class[t] = cls;
                partial_tiles += cls != 0 ? 1 : 0;
                tail_tiles += (cls & COL_PARTIAL) ? 1 : 0;
                element_walk::step<MAX_WALK_RANK>(walk_idx, level, walk_extent, walk_delta, W, H);
            }
        }
        const bool any_tails = tails.any && tail_tiles != 0;

        {
            // ===== FACE: one DRAM read per output face with data, source face -> slot face =====
            {
                MaybeDeviceZoneScope("rd_issue");  // FACE reads (+ reader zero fill) issued
                for (uint32_t t = 0; t < block_extent; ++t) {
                    const uint32_t slot = block_base + t * tile_bytes;
                    const uint32_t rows = rows_of(t);
                    const uint32_t cols = cols_of(t);
                    Pos pair_pos = cur[t];
                    for (uint32_t p = 0; p < 2; ++p) {
                        const uint32_t n_p =
                            rows > FACE_DIM * p ? (rows - FACE_DIM * p < FACE_DIM ? rows - FACE_DIM * p : FACE_DIM) : 0;
                        if (n_p == 0) {
                            break;
                        }
                        if (p == 1) {
                            advance(pair_pos, face_row_step);
                        }
                        Pos face_pos = pair_pos;
                        for (uint32_t q = 0; q < 2; ++q) {
                            if (q == 1) {
                                if (cols <= FACE_DIM) {
                                    break;
                                }
                                advance(face_pos, face_col_step);
                            }
                            ASSERT(((face_pos.row | face_pos.col) & (FACE_DIM - 1)) == 0);
                            const uint32_t src_face =
                                ((face_pos.row / FACE_DIM) & 1) * 2 + ((face_pos.col / FACE_DIM) & 1);
                            noc_async_read<tile_bytes>(
                                src_accessor.get_noc_addr(src_tile(face_pos), src_face * face_bytes),
                                slot + (2 * p + q) * face_bytes,
                                n_p * face_row_bytes);
                        }
                    }
                }
                // the class zero runs, unless the writer fills them: disjoint from the face reads, same barrier
                if constexpr (!zero_fill_in_writer) {
                    if (partial_tiles != 0) {
                        noc_async_read_set_state(zeros_noc_addr);
                        for (uint32_t t = 0; t < block_extent; ++t) {
                            if (tile_class[t] != 0) {
                                partial_tile::zero_class_runs(
                                    block_base + t * tile_bytes, class_runs[tile_class[t] - 1]);
                            }
                        }
                    }
                }
            }
            {
                MaybeDeviceZoneScope("rd_barrier");
                noc_async_read_barrier();
            }
            // column tails overwrite bytes the face reads wrote: after the barrier
            if (any_tails) {
                MaybeDeviceZoneScope("rd_tails");  // column tails: issue + their barrier
                noc_async_read_set_state(zeros_noc_addr);
                for (uint32_t t = 0; t < block_extent; ++t) {
                    if (tile_class[t] & COL_PARTIAL) {
                        tails.zero(block_base + t * tile_bytes, rows_of(t));
                    }
                }
                noc_async_read_barrier();
            }
        }

        cb_push_back(cb_tile_block, block_tiles);  // nominal count; unused pages of a ragged block are never written
    }
}

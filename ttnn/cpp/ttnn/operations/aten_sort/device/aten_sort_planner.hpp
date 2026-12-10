// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <vector>

#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/tensor/tensor_types.hpp>

// The Python planner (aten_sort_program_descriptor.py: sort_geometry, route_short_lines, split_geometry,
// block_tile_rows_for, long_geometry, long_topk_geometry and the scratch layouts) as one memoized solve. Integers
// in, a Plan out; create_descriptor and override_runtime_arguments take it by const&. Nothing here builds cores or
// descriptors: the factory does that from the plan (row-major first num_cores of the grid for the long regimes,
// split_work_to_cores row-wise for the short ones, as the Python).
namespace ttnn::operations::aten_sort::plan {

// ---- knobs (single source; values, units and reasons of the Python module) ----
// The topk network's slab: 2 key tiles (+ 2 position tiles) per DEST residency. A mechanism cap
// (ckernel_sfpu_topk.h dst_indices_offset), not a tunable; every CB capacity and push / pop quantum derives from it.
constexpr uint32_t SLAB_TILES = 2;
// Bytes of the resident work area (keys + positions) per core; bounds the short-line length (block_tile_rows).
constexpr uint32_t WORK_L1_BUDGET_BYTES = 512 * 1024;
// cb_x_tiles depth, in slabs (double buffering: slab s + 1 is read while slab s sorts).
constexpr uint32_t IN_DEPTH_SLABS = 2;
// cb_values_out / cb_indices_out depth, in slabs (double buffering).
constexpr uint32_t OUT_DEPTH_SLABS = 2;
// Outstanding 64-B x face-row reads per barrier (nan_patch).
constexpr uint32_t NAN_FETCH_SLOTS = 16;
// One face row of a 32-bit tile (the DRAM read alignment).
constexpr uint32_t NAN_FETCH_ROW_BYTES = 64;
// The position word's bound: (tie bit 30) | (2 pos + 1) stays below SENT_POS (aten_sort_common.h).
constexpr uint32_t MAX_LINE_POSITIONS = 1u << 29;
// topk_select mechanism caps, not tunables: the in-register network keeps one run of 8 (two SFPU vectors of 4 rows);
// a chunk's tiles sit in DEST tiles 0..3 below the running top 8.
constexpr uint32_t SELECT_RUN = 8;
constexpr uint32_t SELECT_CHUNK_TILES = 4;
// topk_select's cb_x_tiles depth, in chunks (the reader fills chunk c + 1 while compute selects c).
constexpr uint32_t IN_DEPTH_CHUNKS = 2;
// Lines of more tiles than a short resident line (row_length "long") split over cores.
constexpr uint32_t LONG_PATH_MIN_LINE_TILES = 65;
// long_line_sort: source tiles per core's slice (fewer when the grid runs out): under 2/3 of the minimum dense block,
// so a bucket (about one slice plus its granule neighbours) still sorts as a 2-tile block.
constexpr uint32_t LONG_SLICE_TILES = 40;
// Regular samples per core: >= 32 keeps every bucket >= 32 elements (one left neighbour per lead).
constexpr uint32_t LONG_SAMPLES = 32;
// Cap of the samples per core that fill the sample block (more samples shrink the bucket spread).
constexpr uint32_t LONG_SAMPLES_MAX = 64;
// Words per 16-B NoC granule: a pulled piece lands congruent to its source mod 4 words.
constexpr uint32_t LONG_GRANULE = 4;
// Bytes of circular buffers per core the long path may take (refused with ValueError instead of an allocation
// failure).
constexpr uint32_t LONG_L1_BUDGET_BYTES = 1024 * 1024;
// long_line_topk: source tiles per core's slice, one dense slab (fuller slices cut the collector's runs).
constexpr uint32_t LONG_TOPK_SLICE_TILES = 64;
// long_line_topk's cb_run_* depth, in slabs (compute sorts slab s + 1 while the reader selects s).
constexpr uint32_t RUN_DEPTH_SLABS = 2;
// long_merge_split: tiles per core at most (L1: work area + the partner's landed range, keys + positions =
// 4 x 32 x 4 KiB = 512 KiB).
constexpr uint32_t SPLIT_MAX_TILES = 32;
// across_tiles: the position field above a NaN's 24-bit payload holds 6 bits (aten_sort_common.h ACROSS_MAX_LINE).
constexpr uint32_t ACROSS_MAX_LINE = 64;
constexpr uint32_t CTRL_PAGE_BYTES = 64;  // one control page (a few words, a 64-B L1 slot)
// The Python's LONG_SORT_SPLIT_READS / LONG_SORT_WRITER_ASSIST / LONG_TOPK_SPLIT_READS are always true and
// LONG_SORT_READER_INDEX_ROWS always false: collapsed to those values (the kernels still take the flags).

enum class Regime : uint8_t {
    SlabSort,
    ResidentSort,
    TopkSelect,
    TopkTournament,
    TopkViaSort,
    AcrossTiles,
    LongMergeSplit,
    LongLineSort,
    LongLineTopk,
    DenseRow,
};

enum class DimKind : uint8_t { Last = 0, SecondLast = 1, Outer = 2 };  // the kernels' DIM_KIND values

// Everything the planner reads: the call's scalars and the device grid.
struct PlanInputs {
    std::vector<uint32_t> shape;  // x.shape (logical)
    uint32_t dim = 0;             // normalized
    uint32_t k = 0;               // 0: sort
    bool is_topk = false;
    tt::tt_metal::DataType dtype = tt::tt_metal::DataType::FLOAT32;
    CoreCoord grid;  // device->compute_with_storage_grid_size()
    bool operator==(const PlanInputs&) const = default;
};

// sort_geometry's dict (after route_short_lines).
struct Geometry {
    uint32_t n = 0;
    uint32_t out_n = 0;
    bool is_topk = false;
    DimKind dim_kind = DimKind::Last;
    uint32_t matrix_rows = 0;
    uint32_t matrix_tile_rows = 0;
    uint32_t matrix_tile_cols = 0;
    uint32_t last_tile_cols = 0;
    uint32_t tensor_tile_rows = 0;
    uint32_t units = 0;
    uint32_t unit_stride = 0;
    uint32_t tensor_line_tiles = 0;
    uint32_t out_line_tiles = 0;
    uint32_t line_tiles_padded = 0;
    uint32_t log2_line = 0;
    Regime regime = Regime::SlabSort;
    bool resident = false;
};

// split_geometry (long_merge_split).
struct SplitPlan {
    uint32_t split_tiles = 0;
    uint32_t topk_tiles = 0;
    uint32_t group = 0;
    uint32_t partner_bits = 0;
    uint32_t num_groups = 0;
};

// Short regimes + long_merge_split: the factory derives the cores and per-core units from these.
struct ShortPlan {
    uint32_t work_units = 0;       // split_work_to_cores units (2 x units on topk_select)
    uint32_t local_tiles = 0;      // line_tiles_padded, or split_tiles
    uint32_t block_tile_rows = 1;  // block_tile_rows_for
    uint32_t x_push_tiles = 0;     // slab or topk_select chunk
    uint32_t x_depth = 0;
    bool gen_pos_base = false;
    bool io16 = false;
};

// long_line_sort: long_geometry plus the scratch layout (byte offsets in cb_scratch).
struct LongSortPlan {
    uint32_t group = 0;
    std::vector<uint32_t> starts;  // group + 1 slice boundaries
    uint32_t block_a = 0, block_s = 0, samples = 0, sorters = 0, half = 0, land_cap = 0, work_cap = 0;
    uint32_t lines = 0, num_groups = 0, zero_units = 0;
    uint32_t table_stride = 0, split_stride = 0;
    uint32_t table_off = 0, split_off = 0, stage_off = 0, inbox_off = 0, zero_off = 0, plan_off = 0;
    uint32_t gate_off = 0, pull_off = 0, checkin_off = 0, scratch_bytes = 0;
};

// dense_row (one core per line).
struct DenseRowPlan {
    uint32_t lines = 0, num_cores = 0, zero_units = 0;
    uint32_t inbox_off = 0, zero_off = 0, zfront_off = 0, pull_off = 0, checkin_off = 0, scratch_bytes = 0;
};

// long_line_topk: long_topk_geometry plus the collector choices.
struct LongTopkPlan {
    uint32_t group = 0;
    std::vector<uint32_t> starts;
    std::vector<uint32_t> slabs;  // per slice
    uint32_t lines = 0, num_groups = 0, cores_per_group = 0, zero_units = 0;
    bool walk = false;                 // TK_WALK
    bool dedicated_collector = false;  // TK_COLLECTOR_CORE
    uint32_t run_stride = 0;
    uint32_t land_off = 0, tags_off = 0, tickets_off = 0, ret_off = 0, stage_off = 0, co_off = 0, out_off = 0;
    uint32_t zero_off = 0, scratch_bytes = 0;
};

struct Plan {
    Geometry geom;
    uint32_t value_kind = 0;  // 0 float32, 1 bfloat16, 2 int32 (aten_sort_common.h KIND_*)
    uint32_t num_cores = 0;   // long regimes: the first num_cores of the grid, row-major
    ShortPlan short_plan;     // short regimes and long_merge_split
    SplitPlan split;          // long_merge_split
    LongSortPlan long_sort;   // long_line_sort
    DenseRowPlan dense_row;   // dense_row
    LongTopkPlan long_topk;   // long_line_topk
};

// The memoized solve. Throws std::invalid_argument where the Python raised ValueError (a long line that does not
// fit split_geometry's L1; the long path's LONG_L1_BUDGET_BYTES is checked by the factory against the program's own
// circular buffers), TT_FATAL where it asserted. The reference stays valid for the process's life.
const Plan& solve_plan(const PlanInputs& inputs);

}  // namespace ttnn::operations::aten_sort::plan

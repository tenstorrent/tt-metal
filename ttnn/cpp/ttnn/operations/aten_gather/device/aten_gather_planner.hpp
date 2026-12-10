// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <variant>
#include <vector>

#include <tt-metalium/core_coord.hpp>

#include "aten_gather_device_operation_types.hpp"
#include "kernels/aten_gather_args.hpp"

// The C++ form of aten_gather_program_descriptor.py's planner (snapshot): regime selection, geometry, core
// rectangles, work assignment, and each realization's carve-outs. Everything is solved from shapes, dtypes, the
// x buffer type and the device's fixed grid (never index values), so the default program hash fixes the plan;
// solve_plan memoizes it and hands out const references.
namespace ttnn::operations::aten_gather::planner {

// Knobs the source fixes (one value each; named once, kernel-visible ones become CT args).
// Streaming quantum (tuning choice, rows): a cb_staging page carries the row spans of STAGING_ROWS consecutive rows of
// one output tile behind one transaction id, so the writer moves a page's rows while the tile's later pages are still
// in flight. Measured (Qwen3 prefill, device kernel ns): 32 rows 15.0 us, 16 -> 14.8, 8 -> 14.5, 4 -> 15.6.
constexpr uint32_t STAGING_ROWS = 8;
// Buffering depth (tuning choice, cb_ids pages): the next segment's ids read is in flight while this segment's rows
// are read.
constexpr uint32_t IDS_DEPTH = 2;
// Buffering depth (tuning choice, cb_output_tiles slots): both RISCs assemble tile k + 1 while tile k's DRAM write
// drains; the writer hands a slot back OUT_DEPTH - 1 tiles after issuing its write, so 3 makes that wait free and 2
// would stall the writer on the write it just issued.
constexpr uint32_t OUT_DEPTH = 3;
// Landing alignment (bytes): a span lands in L1 congruent to its DRAM address mod this (Blackhole's DRAM read
// alignment, a multiple of Wormhole's and of the L1 read rule, so one value serves every placement of x).
constexpr uint32_t LANDING_ALIGN_BYTES = 64;
// Mechanism cap: NoC transaction ids 1..15; the reader tags each cb_ids page and each cb_staging page with its own id.
constexpr uint32_t NOC_MAX_TRANSACTION_ID = 0xF;
// Mechanism cap: reads outstanding per transaction id (one staging page carries <= STAGING_ROWS reads).
constexpr uint32_t NOC_MAX_TRANSACTION_ID_COUNT = 255;
constexpr uint32_t RESIDENT_BUDGET_BYTES = 1U << 20U;  // a gather stage above this is refused (SupportRefusal)
constexpr uint32_t MAX_RANK = 8;
// row_gather span: a staging page's header, STAGING_ROWS uint32 landing offsets rounded up to LANDING_ALIGN_BYTES
constexpr uint32_t HEADER_BYTES =
    ((STAGING_ROWS * sizeof(uint32_t) + LANDING_ALIGN_BYTES - 1) / LANDING_ALIGN_BYTES) * LANDING_ALIGN_BYTES;
constexpr uint32_t COL_BUDGET_BYTES = 640 * 1024;          // row_gather column-resident: resident column bytes per core
constexpr uint32_t TG_HEADER_BYTES = LANDING_ALIGN_BYTES;  // tile_gather: a tile page's header

// select_variant's result.
enum class Regime : uint8_t { RowGather, TileGather, ColSelect, GatherCols, GatherRows, GatherOuter };

// Which descriptor (program factory) a call builds.
enum class Realization : uint8_t { RowGatherSpan, RowGatherColumn, TileGather, ColSelect, GatherStaged, GatherDirect };

struct CoreWork {
    tt::tt_metal::CoreCoord core;
    uint32_t first = 0;
    uint32_t count = 0;
};

// gather_geometry(): shapes only (select_variant's resident predicate uses it too).
struct GatherGeometry {
    uint32_t regime = 0;  // ::aten_gather::regime
    uint32_t out_rows = 0, out_row_tiles = 0, out_col_tiles = 0, x_col_tiles = 0;
    uint32_t qt_tiles = 1, t_tiles = 1, compact = 0, num_tiles = 0, last_cols = 0;
    uint32_t inner = 0, last = 0, stage_count = 0, stage_stride = 0, stage_bytes = 0;
    // _map_args of map_a / map_b: MAX_MAP_DIMS (size, stride) pairs each, front-padded with (1, 0).
    std::array<uint32_t, 2 * ::aten_gather::MAX_MAP_DIMS> map_a{};
    std::array<uint32_t, 2 * ::aten_gather::MAX_MAP_DIMS> map_b{};
};

// _dtype_geometry() + _row_gather_geometry() + _column_geometry().
struct RowGatherGeometry {
    uint32_t elem_bytes = 0, face_row_bytes = 0, face_bytes = 0, x_page_bytes = 0;
    uint32_t ids_face_row_bytes = 0, ids_face_bytes = 0, ids_span_bytes = 0, ids_key_bytes = 0, index_page_bytes = 0;
    uint32_t table_rows = 0, tensor_rows = 0, tensor_row_tiles = 0, tensor_col_tiles = 0, last_cols = 0;
    uint32_t num_matrices = 0, ids_rows = 0, x_matrix_pages = 0, ids_b = 0, ids_row_tiles = 0, ids_col_tiles = 0;
    uint32_t num_tiles = 0, span_bytes = 0, slot_bytes = 0, tile_bytes = 0;
    uint32_t x_tile_rows = 0, n_x_mats = 0, mpk = 0, keys = 0, units_per_key = 0, col_bytes = 0;
};

struct RowGatherSpanPlan {
    RowGatherGeometry g;
    bool direct = false;
    bool sparse_write = false;
    bool split_read_nocs = false;  // east ceil(gx / 2) columns: reader NoC1 / writer NoC0 (second kernel pair)
    uint32_t reader_move_rows = 0;
    uint32_t staging_page_bytes = 0;
    tt::tt_metal::CoreRangeSet west;  // the first kernel pair's cores (the whole rect without the split)
    tt::tt_metal::CoreRangeSet east;  // empty without the split
};

struct RowGatherColumnPlan {
    RowGatherGeometry g;
    struct Core {
        CoreWork work;
        uint32_t share_role = 0;
        uint32_t mc_group = 0;     // share_role 1 / 2: the ordinal of its group's row in mc_rows
        uint32_t brisc_units = 0;  // nb: the BRISC takes [0, nb), the NCRISC [nb, n)
    };
    std::vector<Core> cores;  // the groups' members, then the rectangle's idle cores (count 0)
    // One row per multicast group (key), the same for each of its cores (virtual NoC coordinates); none when every
    // group is one core.
    std::vector<std::array<uint32_t, ::aten_gather::row_gather_column::mc_row::WORDS>> mc_rows;
};

struct TileGatherPlan {
    uint32_t src_dim = 0, num_ids = 0, qt_tiles = 0, num_tiles = 0, tiles_per_matrix = 0, mat_col_tiles = 0;
    uint32_t last_rows = 0, last_cols = 0, partial = 0, tile_bytes = 0, page_bytes = 0, elem_bytes = 0;
    uint32_t ids_face_row_bytes = 0, ids_face_bytes = 0, ids_span_bytes = 0, x_page_bytes = 0, index_page_bytes = 0;
};

struct ColSelectPlan {
    uint32_t elem_bytes = 0, face_row_bytes = 0, face_bytes = 0, tile_bytes = 0, x_page_bytes = 0;
    uint32_t ids_face_row_bytes = 0, ids_face_bytes = 0, ids_span_bytes = 0, index_page_bytes = 0;
    uint32_t tensor_rows = 0, tensor_row_tiles = 0, x_cols = 0, x_col_tiles = 0, num_ids = 0, out_col_tiles = 0;
    uint32_t num_tiles = 0, last_cols = 0;
    uint32_t rsplit = 1, stage_mode = 0, row_bytes = 0;
    std::vector<uint32_t> noc_table;            // row stage: x | y << 16 per walk position
    std::vector<std::vector<uint32_t>> blocks;  // row stage: CS_STAGE_DEPTH * CS_BLOCK_WORDS per walk position
};

struct GatherStagedPlan {
    GatherGeometry g;
    uint32_t elem_bytes = 0, face_row_bytes = 0, face_bytes = 0, tile_bytes = 0, x_page_bytes = 0;
    uint32_t ids_face_row_bytes = 0, ids_face_bytes = 0, index_page_bytes = 0, stage_page_bytes = 0;
    uint32_t bands = 1, band_rows = 0, stage_depth = 1, sparse = 0, num_trisc = 0;
    std::array<uint32_t, 5> cum{};
    // R5 shared row (stage_mcast): per walk position (first unit, units); empty without it. Root = logical (0, 0).
    std::vector<std::array<uint32_t, 2>> slices;
    tt::tt_metal::CoreCoord root_noc;  // virtual NoC coordinates of the root
    // I6 group share: on when some key has a group; per walk position GS_BLOCKS * GS_BLOCK_WORDS words.
    bool gs_on = false;
    std::vector<uint32_t> noc_table;
    std::vector<std::vector<uint32_t>> gs_blocks;
};

struct GatherDirectPlan {
    GatherGeometry g;
    uint32_t elem_bytes = 0, face_row_bytes = 0, face_bytes = 0, tile_bytes = 0, x_page_bytes = 0;
    uint32_t ids_face_row_bytes = 0, ids_face_bytes = 0, index_page_bytes = 0;
    uint32_t slot_elems = 0, slot_bytes = 0, sparse = 0;
};

struct AtenGatherPlan {
    Realization realization = Realization::RowGatherSpan;
    tt::tt_metal::CoreRangeSet rect;   // one rectangle, merged
    std::vector<CoreWork> assignment;  // walk order (rows bottom-up, x ascending); column: see RowGatherColumnPlan
    std::variant<
        RowGatherSpanPlan,
        RowGatherColumnPlan,
        TileGatherPlan,
        ColSelectPlan,
        GatherStagedPlan,
        GatherDirectPlan>
        detail;
};

// gather_geometry(regime, x_shape, index_shape, dim, elem_bytes); regime one of GatherCols / GatherRows / GatherOuter.
GatherGeometry gather_geometry(
    Regime regime, const ttnn::Shape& x_shape, const ttnn::Shape& index_shape, uint32_t dim, uint32_t elem_bytes);

// select_variant(axes, inputs, elem_bytes): throws SupportRefusal when a gather stage exceeds RESIDENT_BUDGET_BYTES.
// dim is normalized.
Regime select_variant(
    GatherMode mode, const ttnn::Shape& x_shape, const ttnn::Shape& index_shape, uint32_t dim, uint32_t elem_bytes);

// Which factory a call takes: the realization and, for the span realization, its NoC read split.
struct RealizationChoice {
    Realization realization = Realization::RowGatherSpan;
    bool split_read_nocs = false;
};

// The realization of a call from integers alone (mode, dim, shapes, x's dtype, page size and buffer type,
// the device's fixed grid and DRAM banks): no rectangles, assignments, CB sizing or memo.
// select_program_factory runs it on every call, a program-cache hit included; the planner decides the
// realization with the same predicates.
RealizationChoice choose_realization(const AtenGatherParams& attrs, const Tensor& x, const Tensor& index);

// The whole plan of a call (the regime's descriptor inputs), memoized on what it reads (mode, dim, shapes, padded
// shapes, dtypes, x's buffer type, output page count / size, the device). `output` is the tensor the op writes.
// Only a program-cache miss reaches it (the factories' create_descriptor).
const AtenGatherPlan& solve_plan(
    const AtenGatherParams& attrs, const Tensor& x, const Tensor& index, const Tensor& output);

}  // namespace ttnn::operations::aten_gather::planner

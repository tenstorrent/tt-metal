// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include <tt-metalium/core_coord.hpp>

#include "aten_cumsum_device_operation_types.hpp"

namespace ttnn::operations::aten_cumsum {

// ---- Planner knobs (aten_cumsum_program_descriptor.py, single source) ----
constexpr uint32_t BLOCK_TILES_MAX = 16;  // tiles per block
constexpr uint32_t CB_DEPTH = 2;          // blocks per streaming CB
constexpr bool FP32_DEST_ACC_EN = true;
constexpr bool DST_FULL_SYNC_EN = false;
constexpr uint32_t DEST_WINDOW_TILES = (DST_FULL_SYNC_EN ? 16 : 8) / (FP32_DEST_ACC_EN ? 2 : 1);
constexpr uint32_t MIN_CHUNK_TILES = 1;
constexpr uint32_t ROW0_COMPACT_MIN_CHUNK_TILES = 4;
constexpr uint32_t RESIDENT_CHUNK_TILES_MAX = 128;
constexpr uint32_t BAND_BYTES = 2 * 32 * 4;  // (hi, lo) of 32 fp32 lanes
constexpr uint32_t ROW_SPLIT_BLOCK_TILES_MAX = 1;
constexpr uint32_t ROW0_COMPACT_BLOCK_PAGES_MAX = 8;
constexpr uint32_t ROW_SPLIT_ALT_READ_PERIOD = 2;
constexpr uint32_t ROW_SPLIT_ALT_WRITE_PERIOD = 2;
constexpr uint32_t ROW0_L1_READER_PAD_PCT = 35;
constexpr uint32_t OUTER_LEGACY_MIN_GRID_FILLS = 2;
constexpr uint32_t OUTER_SLAB_CARRY_WINDOW_TILES = 3;
constexpr uint32_t SLAB_IMAGE_ROWS = 64;  // rows of the 32-bit DEST image of a tile
// BANK_STAGGER is False in the source (ISSUE_ROTATION never compiled, issue rotation always 0);
// ROW0_COMPACT_ENABLED is True: both collapse to those values.

enum class Regime : uint8_t { Rows, Columns, Outer, RowSplit, OuterSlab };

// What the planner reads: integers only, so the solve is memoizable.
struct PlanInputs {
    std::vector<uint32_t> shape;  // x's logical shape
    uint32_t dim = 0;             // canonical
    DimKind dim_kind = DimKind::Last;
    bool x_wide = false;    // x is float32 / int32 (row0_compact eligibility)
    bool out_wide = false;  // the output is float32 / int32
    uint32_t grid_x = 0;
    uint32_t grid_y = 0;
    bool operator==(const PlanInputs&) const = default;
};

struct CoreAssignment {
    uint32_t start_unit = 0;
    uint32_t core_units = 0;
    uint32_t start_s = 0;
    uint32_t core_s = 0;
    uint32_t chunk = 0;  // k: row split only
};

struct AtenCumsumPlan {
    Regime regime = Regime::Rows;
    // _scan_geometry (stream_outer_slab: units = positions)
    uint32_t units = 0, unit_stride = 0, scan_tiles = 0, w_tiles = 0, h_tiles = 0, w_tail = 0, h_tail = 0;
    // Work split: split_work_to_cores(grid, work_items, row_wise=true), cores in its row-wise order, group 1 first.
    uint32_t num_cores = 0;
    tt::tt_metal::CoreRangeSet all_cores;
    uint32_t num_g1 = 0;
    uint32_t items_1 = 0, items_2 = 0;
    std::vector<tt::tt_metal::CoreCoord> cores;
    // Stream program
    uint32_t num_chunks = 1;  // K
    bool compact = false;     // row0_compact
    uint32_t rows_per_page = 1;
    uint32_t alt_read_period = 0, alt_write_period = 0;
    uint32_t block_units = 0, block_scan = 0, block_tiles = 0, cb_pages = 0;
    uint32_t local_pages = 0;                 // CB_LOCAL_PREFIX pages (row split)
    std::vector<CoreAssignment> assignments;  // one per core, in `cores` order
    // Outer-slab program
    uint32_t slab_rows = 0;       // R
    uint32_t slabs_per_tile = 0;  // S
    uint32_t slab_tiles = 0;      // T
    bool slab_carry = false;
    uint32_t slab_upw = 0, slab_wsteps = 0, slab_block_tiles = 0;
    uint32_t slab_order = 0;  // order_arg: positions (slab-major) or 0
};

// The whole plan of create_program_descriptor / _outer_slab_program_descriptor, memoized on its inputs; the
// factory and the hit hook look it up by const&. bands_per_tile and acc page size depend on the accumulator tile
// size, which the factory derives from the dtype.
const AtenCumsumPlan& solve_plan(const PlanInputs& inputs);

// _row0_pad_runs: per core (plan.cores order) {writer run, reader run}, each {first, stride, count}. Reads the
// device's DRAM bank count and NOC_1 anchors; called on a cache miss only.
using PadRun = std::array<uint32_t, 3>;
std::vector<std::array<PadRun, 2>> row0_pad_runs(
    tt::tt_metal::distributed::MeshDevice* device,
    const std::vector<tt::tt_metal::CoreCoord>& cores,
    const Tensor& out);

}  // namespace ttnn::operations::aten_cumsum

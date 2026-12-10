// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/core_coord.hpp>

#include "aten_cumsum_device_operation_types.hpp"

namespace ttnn::operations::aten_cumsum {

// ---- Planner knobs: scheduling choices, measured on Blackhole p150b (single source: every CB page count and every
// kernel trip count derives from them; nothing is sized from a whole-op dimension) ----
// Tiles per block (block_units x block_scan): 4x the fp32 half-sync DEST window, past the point where batching more
// tiles per NoC barrier pays. _block_geometry lowers it so a core's assignment spans at least CB_DEPTH blocks.
constexpr uint32_t BLOCK_TILES_MAX = 16;  // tiles per block
// Blocks per streaming CB: the reader fills block k + 1 while compute scans block k, and compute packs k + 1 while
// the writer drains k.
constexpr uint32_t CB_DEPTH = 2;  // blocks per streaming CB
// The compute kernel's config, fixed by the contract (float32 accumulation on a 32-bit DEST, half-sync DEST); the
// DEST window the planner fills follows from it (ttnn::get_dest_reg_count, in the planner).
constexpr bool FP32_DEST_ACC_EN = true;
constexpr bool DST_FULL_SYNC_EN = false;
// row_split_exchange: fewest W tiles per chunk core. 1 spreads a row of tiles over every idle core however short its
// chunks get: the exchange's fixed cost is smaller than the parallel DRAM and scan time it buys.
constexpr uint32_t MIN_CHUNK_TILES = 1;  // tiles per chunk
// row0_compact keeps 4 (measured regression at 1): its chunk pays a compacted-page scan and a lane-offset pass
// whatever its length, so short chunks lose.
constexpr uint32_t ROW0_COMPACT_MIN_CHUNK_TILES = 4;  // tiles per chunk
// Most W pages one core holds resident: its local prefix stays in L1 between the scan and the offset add.
constexpr uint32_t RESIDENT_CHUNK_TILES_MAX = 128;  // pages per chunk
// One chunk's exported state: the (hi, lo) fp32 carry of its SFPU lanes, one lane per x row of a tile.
constexpr uint32_t BAND_BYTES = 2 * tt::constants::TILE_HEIGHT * static_cast<uint32_t>(sizeof(float));  // bytes
// Block cap inside a whole-tile chunk: the split serializes around the exchange, and with the both-NoC dataflow each
// DM RISC keeps a block in flight while compute scans one; 1 measured fastest.
constexpr uint32_t ROW_SPLIT_BLOCK_TILES_MAX = 1;  // tiles per block
// row0_compact's block cap, in compacted pages (TILE_WIDTH tiles' row 0 each; its own dataflow).
constexpr uint32_t ROW0_COMPACT_BLOCK_PAGES_MAX = 8;  // pages per block
// Both-NoC dataflow of the whole-tile row split: every P-th block of a chunk moves on the other DM RISC's NoC (the
// writer reads it, the reader writes it), so both NoCs carry each of the split's serialized DRAM phases.
constexpr uint32_t ROW_SPLIT_ALT_READ_PERIOD = 2;   // blocks
constexpr uint32_t ROW_SPLIT_ALT_WRITE_PERIOD = 2;  // blocks
// L1 output of row0_compact: the reader's share of each core's padding run (the padding is NoC-bound there).
constexpr uint32_t ROW0_L1_READER_PAD_PCT = 35;  // percent
// dim_kind outer keeps stream_outer (whole-page transfers) when the tile positions fill the grid this many times: the
// regime is DRAM-bound there with no parallelism for the slab-sliced scan to gain.
constexpr uint32_t OUTER_LEGACY_MIN_GRID_FILLS = 2;  // grid fills
// stream_outer_slab carry mode: x tiles per DEST window (the window's last slot holds the carry tile).
constexpr uint32_t OUTER_SLAB_CARRY_WINDOW_TILES = 3;  // tiles per window
// Rows of the 32-bit DEST image of a tile (FACE_WIDTH datums per DEST row).
constexpr uint32_t SLAB_IMAGE_ROWS = tt::constants::TILE_HW / tt::constants::FACE_WIDTH;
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

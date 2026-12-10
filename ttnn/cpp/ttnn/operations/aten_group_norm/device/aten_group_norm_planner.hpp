// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <compare>
#include <cstdint>
#include <optional>
#include <vector>

#include <tt-metalium/core_coord.hpp>

#include "ttnn/tensor/tensor.hpp"
#include "aten_group_norm_device_operation_types.hpp"
#include "kernels/aten_group_norm_args.hpp"

// The three planners of the Python op, reduced to what aten_group_norm reaches:
//   lanes  aten_group_norm_lanes._plan
//   nchw   aten_group_norm_nchw._plan (+ _core_nocs)
//   engine aten_group_norm_engine._select_plan / _build_plan / _stats_roles / _mcast_order, interleaved TILE input,
//          TILE output, inplace=False, fp32 DEST (stat dtype float32), weight / bias as (C,) TILE tensors: the shard
//          regime, ROW_MAJOR legs, compact statistics, the packed solve and the solo combine are unreachable.
// Every plan depends on device state only through the L1 budget it is solved against (free L1, quantised), so the
// budget is a plan input and the program key holds the solved plan's structure (plan_hash_fields).
namespace ttnn::operations::aten_group_norm::detail {

// ---- knobs the Python only ever uses at one value (units in the name) ----
constexpr uint32_t kEngineL1BudgetBytes = 1048576;  // engine / lanes L1_BUDGET_BYTES
constexpr uint32_t kL1BudgetQuantumBytes = 16384;   // engine L1_BUDGET_QUANTUM
constexpr uint32_t kL1FreeMarginBytes = 4096;       // engine L1_FREE_MARGIN_BYTES
constexpr uint32_t kNocRowReadBytes = 64;           // NOC_ROW_READ_BYTES (lanes, nchw)
constexpr uint32_t kSlotBytes = 16;                 // SLOT_BYTES (lanes, nchw)
constexpr uint32_t kSegWords = 4;                   // SEG_WORDS
constexpr uint32_t kFaceRowElems = 16;
// lanes
constexpr uint32_t kLanesLoadBatchTiles = 8;
constexpr uint32_t kLanesStoreBatchTiles = 8;
constexpr uint32_t kLanesOutputDepthBatches = 2;
constexpr uint32_t kLanesTableDepthWindows = 2;
constexpr uint32_t kLanesStreamRingBatches = 8;
constexpr uint32_t kLanesCoefsPerWindow = 3;
// nchw
constexpr uint32_t kNchwLoadBatchTiles = 8;
constexpr uint32_t kNchwStoreBatchTiles = 8;
constexpr uint32_t kNchwOutputDepthBatches = 2;
constexpr uint32_t kNchwStreamRingBatches = 8;
constexpr uint32_t kNchwMinTilesPerCore = 4;
constexpr uint32_t kNchwPivotElems = 16;
constexpr uint32_t kNchwWriteNoc1TopRows = 2;
constexpr uint32_t kNchwCoefWords = 2;
// engine (aten_group_norm_engine.py)
constexpr uint32_t kEnginePivotRowsTiles = 1;
constexpr uint32_t kEngineMinBlockRowsTiles = 1;
constexpr uint32_t kEngineLoadBatchTilesMax = 8;
constexpr uint32_t kEngineStoreBatchTilesMax = 2;
constexpr uint32_t kEngineOutputDepthBatches = 8;
constexpr uint32_t kEngineStreamChunkTiles = 10;
constexpr uint32_t kEngineStreamMinSampleTiles = 2048;
constexpr uint32_t kEngineLoadAheadChunks = 2;
constexpr uint32_t kEngineBankedLoadBatchTiles = 2;
constexpr uint32_t kEngineTwoPassRingChunks = 2;
constexpr uint32_t kEnginePivotTightBits = 6;
constexpr uint32_t kEnginePivotGridSamples = 4;
constexpr uint32_t kEnginePivotGridMinGroupChannels = 4;
constexpr uint32_t kEnginePivotGridMaxBlockGroups = 32;
constexpr uint32_t kEnginePivotGridTightBits = 2;
constexpr uint32_t kEnginePivotGridMarginBits = 4;
constexpr uint32_t kEnginePivotGridTightMarginBits = 0;
constexpr uint32_t kEnginePivotGridLooseZeroBits = 255;

// x's spec as the planners read it (integers only): the memo key of every solve.
struct PlanInputs {
    ProgramPath path = ProgramPath::NCHW;
    std::vector<uint32_t> shape;  // x's logical shape
    tt::tt_metal::DataType dtype = tt::tt_metal::DataType::BFLOAT16;
    uint32_t num_groups = 0;
    bool has_weight = false;
    bool has_bias = false;
    bool write_stats = false;
    uint32_t grid_x = 0;  // device->compute_with_storage_grid_size()
    uint32_t grid_y = 0;
    // The budget the plan is judged against: kEngineL1BudgetBytes (engine, lanes) or the quantised free L1
    // (nchw always; engine / lanes when their first plan's CBs do not fit the free L1: budget_for).
    uint32_t l1_budget_bytes = 0;
    // engine only: the DRAM bank -> grid column assignment (_banked_columns), empty when the device offers none.
    std::vector<uint32_t> banked_columns;
    auto operator<=>(const PlanInputs&) const = default;
};

// One CB of a plan's inventory, in the Python's order: `pages` pages of `page_bytes`, ids `indices` on one
// allocation, format `dtype`. The factory derives every CBDescriptor from it; l1_bytes is the sum of pages * bytes.
struct CbEntry {
    uint32_t pages = 0;
    uint32_t page_bytes = 0;
    tt::tt_metal::DataType dtype = tt::tt_metal::DataType::FLOAT32;
    std::vector<uint32_t> indices;
};

// ---------------- lanes ----------------
struct LanesCore {
    CoreCoord core;
    uint32_t unit_first = 0;
    uint32_t unit_count = 0;
};
struct LanesPlan {
    uint32_t mode = 0;  // ::aten_group_norm::lanes::mode
    uint32_t n_samples = 0, channels = 0, num_groups = 0, group_channels = 0, group_elems = 0;
    uint32_t mats = 0, rows = 0, cols = 0, row_tiles = 0, col_tiles = 0, last_rows = 0, last_cols = 0;
    uint32_t block_rows = 0, units_per_mat = 0, num_units = 0, unit_tiles = 0;
    bool streamed = false;
    uint32_t x_pages = 0, unit_groups = 0, wb_rows = 0, stat_tiles = 0, group_tiles = 0;
    uint32_t l1_bytes_per_core = 0;
    std::vector<LanesCore> cores;  // core 0 is the stats core
    CoreRangeSet all_cores;        // merged
    std::vector<CbEntry> cbs;
};

// ---------------- nchw ----------------
struct NchwCore {
    CoreCoord core;
    uint32_t start = 0, count = 0, rank = 0;
    CoreCoord root;                        // logical
    std::vector<CoreCoord> remote;         // logical, rank order
    uint32_t read_noc = 0, write_noc = 0;  // _core_nocs
};
struct NchwNocSet {  // one reader / writer pair per (read NoC, write NoC), first-appearance order
    uint32_t read_noc = 0, write_noc = 0;
    std::vector<uint32_t> core_indices;  // into NchwPlan::cores
    CoreRangeSet ranges;                 // merged
};
struct NchwPlan {
    uint32_t n_samples = 0, channels = 0, num_groups = 0, plane_tiles = 0, group_channels = 0, group_tiles = 0;
    uint32_t total_tiles = 0, group_elems = 0, h_tiles = 0, w_tiles = 0, last_rows = 0, last_cols = 0;
    bool resident = true;
    uint32_t prefix_tiles = 0, max_group_segments = 0, stat_tiles = 0, pivot_elems = 0;
    uint32_t l1_bytes_per_core = 0;
    std::vector<NchwCore> cores;  // core 0 is the stats core
    CoreRangeSet all_cores;
    std::vector<NchwNocSet> noc_sets;
    std::vector<CbEntry> cbs;
};

// ---------------- engine ----------------
struct EngineCore {
    CoreCoord core, root;  // logical
    uint32_t index_in_group = 0, num_blocks = 1, first_tile_row = 0, block_rows_tiles = 0, block_col_start = 0;
    uint32_t affine_stick_start = 0, masks_tail = 0, stagger_col = 0, num_slots = 0, last_slot_rows = 0;
    uint32_t moment_chunk_cols = 0, load_ahead_chunks = 0;
    // spread exchange (roots)
    uint32_t spread_peer_index = 0;
    std::vector<CoreCoord> spread_peer_roots;
    // mean / rstd roles (_stats_roles; roots)
    uint32_t stats_sample = 0, stats_g_lo = 0, stats_g_hi = 0, stats_rank = 0, stats_contributors = 0;
    CoreCoord stats_owner;
};
struct EngineVariant {  // root (is_root = 1) first, then worker; absent when it has no cores
    bool is_root = true;
    std::vector<uint32_t> core_indices;  // into EnginePlan::cores
    CoreRangeSet ranges;
};
struct EnginePlan {
    // Every named compile-time arg of create_program_descriptor's shared_named list that comes from the plan.
    bool two_pass = false, row_slots = false, solve_packed = false, solo_group = false;
    bool exact_pivot = false, pivot_regime_dynamic = false, pivot_grid = false, exact_stats = false;
    bool exact_spread = false, exact_normalize = false, zero_pivot = false, group_straddling = false;
    bool write_stats = false, stats_on_work_b = false;
    uint32_t pivot_grid_margin_bits = 0;
    uint32_t cores_per_sample = 0, block_rows_tiles = 0, block_width_tiles = 0, col_chunks = 1;
    uint32_t gather_tiles_per_col = 0, gather_rows = 0, slots_nominal = 0, handoff_slots = 0;
    uint32_t sub_block_tiles = 0, nominal_block_tiles = 0, sample_rows_tiles = 0, tensor_cols_tiles = 0;
    uint32_t pivot_rows_tiles = 0, load_batch_tiles = 0, store_batch_tiles = 0, stream_cols = 0;
    uint32_t output_window_tiles = 0, mcast_send_tiles = 0, group_lanes = 0, group_tiles = 0;
    uint32_t channels_per_group = 0, positions = 0, tail_valid_rows = 0, pivot_positions = 0, pivot_tail_rows = 0;
    uint32_t group_period_tiles = 0, spread_channels = 0, spread_tiles = 0, spread_peers = 0;
    uint32_t num_samples = 0, num_groups = 0;
    uint32_t stats_windows = 0, stats_landing_blocks = 0, stats_row_bytes = 0;
    uint32_t handoff_tiles = 0, gather_tiles = 0, solve_tiles = 0, solve_rows_per_tile = 0, row_select_tiles = 0;
    tt::tt_metal::DataType stat_dtype = tt::tt_metal::DataType::FLOAT32;
    tt::tt_metal::DataType affine_dtype = tt::tt_metal::DataType::BFLOAT16;
    uint32_t l1_bytes_per_core = 0;
    std::vector<EngineCore> cores;
    CoreRangeSet participating;
    std::vector<EngineVariant> variants;
    // _mcast_order: the Mcast receiver order (true: row-major) and the root's index inside each group.
    bool mcast_row_major = true;
    uint32_t mcast_sender_index = 0;
    std::vector<CbEntry> cbs;
};

// The path of a call (aten_group_norm()'s branch).
ProgramPath select_path(const AtenGroupNormParams& attrs, const Tensor& input);

// The inputs of a call, with the L1 budget its path plans with (budget_for) and the device's bank columns.
PlanInputs plan_inputs(const AtenGroupNormParams& attrs, const AtenGroupNormInputs& tensor_args);

// L1 below the device's lowest L1 allocation (engine._l1_free_bytes): lowest_occupied_compute_l1_address(), or the
// allocator's total L1 per bank when nothing is allocated. Read on every call (hash): integers only.
uint32_t l1_free_bytes(tt::tt_metal::IDevice* device);
// max(0, free - kL1FreeMarginBytes) rounded down to kL1BudgetQuantumBytes.
uint32_t quantised_free_budget(uint32_t free_bytes);

// The solves, memoized on their inputs (a hit of the program cache reads the memo through the hash, never builds).
// Each throws std::invalid_argument where the Python raised ValueError (no plan fits the budget).
const LanesPlan& solve_lanes(const PlanInputs& inputs);
const NchwPlan& solve_nchw(const PlanInputs& inputs);
const EnginePlan& solve_engine(const PlanInputs& inputs);

// The structural fields of the solved plan the program key hashes (regime, block geometry, prefix, l1 bytes, chunk
// count, two-pass sub-block): equal across budgets that give the same program.
std::vector<uint32_t> plan_hash_fields(const PlanInputs& inputs);

// The Python's find_max_block_size is not used by these planners; _core_range_set is CoreRangeSet::merge_ranges.

}  // namespace ttnn::operations::aten_group_norm::detail

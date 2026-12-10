// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <compare>
#include <cstdint>
#include <optional>
#include <variant>
#include <vector>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/tt_backend_api_types.hpp>

#include "ttnn/tensor/tensor.hpp"
#include "aten_group_norm_device_operation_types.hpp"
#include "kernels/aten_group_norm_args.hpp"

// The three planners of the Python op, reduced to what aten_group_norm reaches:
//   lanes  aten_group_norm_lanes._plan
//   nchw   aten_group_norm_nchw._plan (+ _core_nocs)
//   engine aten_group_norm_engine._select_plan / _build_plan / _stats_roles / _mcast_order, interleaved TILE input,
//          TILE output, inplace=False, fp32 DEST (stat dtype float32), weight / bias as (C,) TILE tensors: the shard
//          regime, ROW_MAJOR legs, compact statistics, the packed solve and the solo combine are unreachable.
// Every plan depends on device state only through the L1 budget it is solved against (free L1, quantised). Each solve
// is split in two:
//   - the regime (plan_call, on every call): integers in and integers out. It reads a budget-free layout memoized on
//     the inputs alone (lanes: arithmetic; nchw: the per-core maxima; engine: each candidate's integers), so a new
//     budget only compares numbers the shape already has. The program key holds the regime (plan_hash_fields).
//   - the plan (solve_*, on a program-cache miss): the per-core records, the merged core sets, the CB inventory and
//     the engine's finalize, memoized on the inputs and the regime, which fix it.
namespace ttnn::operations::aten_group_norm::detail {

// ---- tile geometry (hardware facts) ----
constexpr uint32_t kFaceRowElems = tt::constants::FACE_WIDTH;  // elements of one face row
// Bytes of one float32 word (the statistics, pivots and coefficients the reader keeps) and of one float64 (the
// lanes reader's group sums).
constexpr uint32_t kWordBytes = tt::datum_size(tt::DataFormat::Float32);
constexpr uint32_t kFloat64Bytes = static_cast<uint32_t>(sizeof(double));
// Bytes of one float32 face row: the run every small read (a face row of x, weight or bias) takes, NoC-aligned.
constexpr uint32_t kNocRowReadBytes = kFaceRowElems * kWordBytes;
// One statistics record: kSegWords float32 words [pivot, e, rstd, mean], one NoC L1 write of 16 bytes.
constexpr uint32_t kSegWords = 4;
constexpr uint32_t kSlotBytes = kSegWords * kWordBytes;

// ---- scheduling choices the Python only ever uses at one value (units in the name; reasons from its knobs) ----
// Per-core L1 a model is expected to leave to the op's CBs (engine / lanes L1_BUDGET_BYTES).
constexpr uint32_t kEngineL1BudgetBytes = 1048576;
// A plan chosen against the free L1 is chosen per quantum of it (one program per 16 KiB, not per byte), with a
// margin below the lowest L1 allocation (engine L1_BUDGET_QUANTUM, L1_FREE_MARGIN_BYTES).
constexpr uint32_t kL1BudgetQuantumBytes = 16384;
constexpr uint32_t kL1FreeMarginBytes = 4096;
// lanes: reads per reader barrier and writes per writer barrier; cb_out holds this many store batches (the writes
// of one batch overlap the next batch's compute); the pivot / coefficient / partial tables hold this many windows
// (the reader fills one while compute uses one); a streamed unit's ring holds this many load batches.
constexpr uint32_t kLanesLoadBatchTiles = 8;
constexpr uint32_t kLanesStoreBatchTiles = 8;
constexpr uint32_t kLanesOutputDepthBatches = 2;
constexpr uint32_t kLanesTableDepthWindows = 2;
constexpr uint32_t kLanesStreamRingBatches = 8;
constexpr uint32_t kLanesCoefsPerWindow = 3;  // the normalize tables of a window: mean, rstd * weight, bias
// nchw: as lanes; a core takes at least kNchwMinTilesPerCore tiles (the combine is a fixed cost, so a smaller
// shape uses fewer cores); the top kNchwWriteNoc1TopRows grid rows write on NoC1 (measured fastest, _core_nocs).
constexpr uint32_t kNchwLoadBatchTiles = 8;
constexpr uint32_t kNchwStoreBatchTiles = 8;
constexpr uint32_t kNchwOutputDepthBatches = 2;
constexpr uint32_t kNchwStreamRingBatches = 8;
constexpr uint32_t kNchwMinTilesPerCore = 4;
constexpr uint32_t kNchwPivotElems = kFaceRowElems;  // a group's pivot: the mean of its first face row
constexpr uint32_t kNchwWriteNoc1TopRows = 2;
constexpr uint32_t kNchwCoefWords = 2;  // words per channel entry of the [w, b] table
// engine (aten_group_norm_engine.py, its knobs): the pivot is the mean of the sample's first tile row; a core of a
// sample group owns at least one tile row; reads per reader barrier (row split / banked split: the readers of one
// bank flood its request path with more), writes per writer hand-over, cb_output_tiles depth in store batches; a
// streamed block hands over chunks of at least kEngineStreamChunkTiles tiles, only for samples of at least
// kEngineStreamMinSampleTiles tiles, and loads at most kEngineLoadAheadChunks chunks ahead of compute (all measured);
// the two-pass input ring holds two sub-blocks (the next loads while this one is worked on).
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
// The exact pivot is taken where a group's samples lie within 2^-kEnginePivotTightBits of its first element; the
// grid pivot looks at kEnginePivotGridSamples elements per group, applies to groups of at least
// kEnginePivotGridMinGroupChannels channels and blocks of at most kEnginePivotGridMaxBlockGroups narrow groups,
// and rounds to the step of the group's data times 2^(margin bits) (PIVOT_GRID_* of the engine).
constexpr uint32_t kEnginePivotTightBits = 6;
constexpr uint32_t kEnginePivotGridSamples = 4;
constexpr uint32_t kEnginePivotGridMinGroupChannels = 4;
constexpr uint32_t kEnginePivotGridMaxBlockGroups = 32;
constexpr uint32_t kEnginePivotGridTightBits = 2;
constexpr uint32_t kEnginePivotGridMarginBits = 4;
constexpr uint32_t kEnginePivotGridTightMarginBits = 0;
constexpr uint32_t kEnginePivotGridLooseZeroBits = 255;  // exact statistics: a loose group centres by zero
// The engine's statistics pages: float32, the format of the op's fp32 DEST (compute_kernel_config() is fixed). The
// packed solve and the solo combine need bfloat16 statistics, so neither is reachable.
constexpr tt::tt_metal::DataType kEngineStatDtype = tt::tt_metal::DataType::FLOAT32;

// x's spec as the planners read it (integers only, no budget): the memo key of every layout.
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
    // engine only: the DRAM bank -> grid column assignment (_banked_columns), empty when the device offers none.
    std::vector<uint32_t> banked_columns;
    auto operator<=>(const PlanInputs&) const = default;
};

// What the L1 budget decides, per path. With the inputs it fixes the whole plan, so it is the program key's part of
// the plan. The budget is kEngineL1BudgetBytes (engine, lanes) or the quantised free L1 (nchw always; engine / lanes
// when their first plan's CBs do not fit the free L1: plan_call).
struct LanesRegime {
    bool streamed = false;
    uint32_t x_pages = 0;
    uint32_t l1_bytes_per_core = 0;
    auto operator<=>(const LanesRegime&) const = default;
};
struct NchwRegime {
    bool resident = true;
    uint32_t prefix_tiles = 0;
    uint32_t l1_bytes_per_core = 0;
    auto operator<=>(const NchwRegime&) const = default;
};
// The candidate _select_plan takes (build_engine's arguments): channel chunks, the banked split, or the two-pass
// sub-block rows (0: no two-pass request).
struct EngineChoice {
    uint32_t col_chunks = 1;
    bool banked = false;
    uint32_t two_pass_rows = 0;
    auto operator<=>(const EngineChoice&) const = default;
};
struct EngineRegime {
    EngineChoice choice;
    uint32_t l1_bytes_per_core = 0;
    auto operator<=>(const EngineRegime&) const = default;
};

// One call's plan as far as the program key needs it: the inputs and the regime of the path (inputs.path).
struct PlanCall {
    PlanInputs inputs;
    std::variant<LanesRegime, NchwRegime, EngineRegime> regime;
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
// _geometry: arithmetic on the inputs, all the regime reads.
struct LanesGeometry {
    uint32_t mode = 0;  // ::aten_group_norm::lanes::mode
    uint32_t n_samples = 0, channels = 0, num_groups = 0, group_channels = 0, group_elems = 0;
    uint32_t mats = 0, rows = 0, cols = 0, row_tiles = 0, col_tiles = 0, last_rows = 0, last_cols = 0;
    uint32_t block_rows = 0, units_per_mat = 0, num_units = 0, unit_tiles = 0;
    uint32_t unit_groups = 0, wb_rows = 0, stat_tiles = 0, group_tiles = 0;
};
struct LanesPlan : LanesGeometry {
    bool streamed = false;
    uint32_t x_pages = 0;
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
// _geometry and the most group segments a core of the work split takes.
struct NchwGeometry {
    uint32_t n_samples = 0, channels = 0, num_groups = 0, plane_tiles = 0, group_channels = 0, group_tiles = 0;
    uint32_t total_tiles = 0, group_elems = 0, h_tiles = 0, w_tiles = 0, last_rows = 0, last_cols = 0;
    uint32_t max_group_segments = 0, stat_tiles = 0, pivot_elems = 0;
};
struct NchwPlan : NchwGeometry {
    bool resident = true;
    uint32_t prefix_tiles = 0;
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
    bool two_pass = false, row_slots = false;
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
    uint32_t spread_in_tiles_per_run = 0;
    uint32_t num_samples = 0, num_groups = 0;
    uint32_t stats_windows = 0, stats_landing_blocks = 0, stats_row_bytes = 0;
    uint32_t handoff_tiles = 0, gather_tiles = 0;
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

// The inputs of a call, the L1 budget its path plans with and the regime that budget gives. Runs on every
// call (hash): integers only, against budget-free layouts memoized on the inputs. Throws std::invalid_argument where
// the Python raised ValueError (no plan fits the budget).
PlanCall plan_call(const AtenGroupNormParams& attrs, const AtenGroupNormInputs& tensor_args);

// L1 below the device's lowest L1 allocation (engine._l1_free_bytes): lowest_occupied_compute_l1_address(), or the
// allocator's total L1 per bank when nothing is allocated. Read on every call (hash): integers only.
uint32_t l1_free_bytes(tt::tt_metal::IDevice* device);
// max(0, free - kL1FreeMarginBytes) rounded down to kL1BudgetQuantumBytes.
uint32_t quantised_free_budget(uint32_t free_bytes);

// The plan of a call's regime (program-cache miss only), memoized on the inputs and the regime.
const LanesPlan& solve_lanes(const PlanCall& call);
const NchwPlan& solve_nchw(const PlanCall& call);
const EnginePlan& solve_engine(const PlanCall& call);

// The regime's fields the program key hashes: equal across budgets that give the same program.
std::vector<uint32_t> plan_hash_fields(const PlanCall& call);

// The Python's find_max_block_size is not used by these planners; _core_range_set is CoreRangeSet::merge_ranges.

}  // namespace ttnn::operations::aten_group_norm::detail

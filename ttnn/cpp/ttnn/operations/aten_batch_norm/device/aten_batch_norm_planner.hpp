// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The Python planner (aten_batch_norm_program_descriptor.py: derive_geometry, param_staging, the eval / train work
// splits, TrainSplit / UnitSplit) as integer functions. Runs only on a program-cache miss.

#include <array>
#include <cstdint>
#include <vector>

#include <tt-metalium/core_coord.hpp>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace tt::tt_metal {
class IDevice;
}  // namespace tt::tt_metal

namespace ttnn::operations::aten_batch_norm::planner {

// ---- knobs that genuinely shape plans (the Python's module constants, measured choices, not hardware facts) ----
// Blocking: block_tiles <= kBlockTilesMax x tiles per read barrier / write barrier / CB push, shrunk so a short run
// still has >= kMinBlocksPerCore blocks (read / compute overlap).
constexpr uint32_t kBlockTilesMax = 16;
constexpr uint32_t kMinBlocksPerCore = 4;
// cb_x_tiles / cb_out_tiles depth, in blocks: double buffering (the next block is read / written during this one).
constexpr uint32_t kXCbDepthBlocks = 2;
constexpr uint32_t kOutCbDepthBlocks = 2;
// eval outer: grid sized to the work, num_cores = ceil(total_tiles / kMinTilesPerCore) x tiles (measured best 6).
constexpr uint32_t kMinTilesPerCore = 6;
constexpr uint32_t kTableTilesMax = 4;  // staging pages per parameter in one channel window
// eval_outer_param_mcast: when the whole table fits <= kParamMcastTableTilesMax staging tiles per parameter, and only
// on runs of <= kParamMcastMaxCoreTiles x tiles per core (where the parameter prologue is not hidden by the run).
constexpr uint32_t kParamMcastTableTilesMax = 1;
constexpr uint32_t kParamMcastMaxCoreTiles = 48;
constexpr uint32_t kRowcolTableTilesMax = 8;    // eval_rowcol window (blocks); also the rowcol mcast cap on Ct
constexpr uint32_t kRowcolMinTilesPerCore = 1;  // eval_rowcol: grid sized to the work at this many x tiles per core
constexpr uint32_t kRowcolTrainTableTiles = 1;  // train_rowcol: one block per pass (a block's statistics are one pass)
// Training: a channel of at most this many x tiles stays resident in L1 between the statistics and normalize passes
// (x read once); a larger one is read twice.
constexpr uint32_t kTrainResidentTilesMax = 128;
constexpr uint32_t kTrainSplitMinTiles = 16;  // train_split_combine: x tiles per core at least (grid sized to the work)
// train_split_combine keeps a core's whole unit resident: a unit of at most this many bytes of x tiles (the out ring,
// parameter windows and statistics pages take < 300 KB beside it).
constexpr uint32_t kTrainSplitResidentBytes = 768 * 1024;
constexpr uint32_t kInboxAlignBytes = 64;  // train_split_combine inbox CB size granule, bytes
constexpr uint32_t kStatRowsBytes = 256;   // cb_stat_rows: the outgoing record + one rm and one rv 16-channel chunk
// Collapsed (the Python only ever selects one value): READ_VALID_ROWS = WRITE_FLUSH_PER_BLOCK = TRAIN_SPLIT_COMBINE
// = true; TRAIN_CENTERED_PASS = false (stats_passes = 1); TRAIN_READ_DEPTH = 1 (read_depth = 1); TRAIN_READ_GROUPS = 1
// (no staggered start: every reader gets wait = 0, signal = 0, successor = its own NoC coord); TRAIN_SPREAD_CORES =
// false; MAX_CORES = None; ABLATE empty.

// x layouts (kernels: bn::LAYOUT_*).
enum class XLayout : uint32_t { OUTER = 0, LAST = 1, SECOND_LAST = 2 };

struct Geometry {
    uint32_t N = 0;  // images
    uint32_t C = 0;  // units: channels (outer) or 32-channel blocks (last / second_last)
    uint32_t plane_tiles = 0;
    uint32_t total_tiles = 0;
    uint32_t ht_tiles = 0;
    uint32_t wt_tiles = 0;
    uint32_t h_valid_last = 0;
    uint32_t w_valid_last = 0;
    uint32_t param_tiles = 0;
    XLayout layout = XLayout::OUTER;
    uint32_t channels = 0;  // x.shape[1]

    bool has_row_pad() const { return h_valid_last < tt::constants::TILE_HEIGHT; }
    bool has_col_pad() const { return w_valid_last < tt::constants::TILE_WIDTH; }
    bool rowcol() const { return layout != XLayout::OUTER; }
};

Geometry derive_geometry(const ttnn::Shape& x_logical_shape);

// Which of (weight, bias, running_mean, running_var) are given and their staging slots (absent: slot 0, unused).
struct ParamSlots {
    std::array<bool, 4> present{};
    std::array<uint32_t, 4> slots{};
    uint32_t num_params = 0;
};
ParamSlots assign_param_slots(const std::array<bool, 4>& present);

struct ParamStaging {
    tt::tt_metal::DataType dtype = tt::tt_metal::DataType::BFLOAT16;  // BFLOAT16 placeholder when no parameter
    uint32_t elem_bytes = 0;
    uint32_t page_bytes = 0;  // tt::tt_metal::tile_size(dtype)
    uint32_t slot_bytes = 0;  // max(hal::get_dram_alignment(), FACE_WIDTH * elem_bytes)
    uint32_t slot_elems = 0;
    uint32_t slots_per_stage_tile = 0;
    uint32_t table_tiles = 0;
    uint32_t window_channels_max = 0;
    uint32_t window_param_tiles_max = 0;
};
ParamStaging param_staging(tt::tt_metal::DataType param_dtype, uint32_t table_tiles);

// Everything the planner reads from the tensors and the device.
struct PlanInputs {
    ttnn::Shape x_shape;  // logical
    tt::tt_metal::DataType x_dtype;
    uint32_t x_page_bytes = 0;           // x.buffer()->page_size()
    tt::tt_metal::DataType param_dtype;  // shared dtype of the given parameters, BFLOAT16 when none
    std::array<bool, 4> present{};       // weight, bias, running_mean, running_var
    CoreCoord grid;                      // device->compute_with_storage_grid_size()
};

struct EvalPlan {
    Geometry geo;
    ParamSlots pslots;
    ParamStaging staging;
    bool param_mcast = false;   // eval_outer_param_mcast
    bool rowcol_mcast = false;  // eval_rowcol multicast
    uint32_t num_cores = 0;
    std::vector<CoreCoord> cores;  // grid_to_cores(num_cores, grid.x, grid.y, row_wise = true): k -> (k % x, k / x)
    CoreRangeSet core_ranges;      // num_cores_to_corerangeset(num_cores, grid, true)
    uint32_t block_tiles = 0;
    uint32_t window_units_max = 0;
    // per core k (in `cores` order)
    std::vector<uint32_t> tile_start, core_tiles, save_lo, save_count;
};
EvalPlan plan_eval(const PlanInputs& in);

struct TrainPlan {
    Geometry geo;
    ParamSlots pslots;
    ParamStaging staging;
    bool split_mode = false;
    bool resident = false;
    uint32_t channel_tiles = 0;
    uint32_t n_count = 0;  // logical elements per channel (>= 2: validated)
    uint32_t num_cores = 0;
    std::vector<CoreCoord> cores;
    CoreRangeSet core_ranges;
    uint32_t block_tiles = 0;
    uint32_t x_pages = 0;
    uint32_t out_pages = 0;
    uint32_t max_parts = 1;
    uint32_t max_owned_groups = 1;
    uint32_t num_gather_values = 0;  // 4 with running stats, else 2
    uint32_t read_depth = 1;  // TRAIN_READ_DEPTH = 1 (collapsed): one x block in flight
    uint32_t moments_inbox_bytes = 0;  // split only
    uint32_t scalars_inbox_bytes = 0;  // split only
    // Per-core runtime args, filled by the slot names of kernels/aten_batch_norm_args.hpp (no address: the addresses
    // are common args):
    //   reader_core[k]  = whole train_reader_rt list (split tail included)
    //   compute_core[k] = whole train_compute_rt list (split tail included)
    //   writer_core[k]  = whole train_writer_rt list (group and split tails included; NoC coords translated)
    std::vector<std::vector<uint32_t>> reader_core, compute_core, writer_core;
};
// device: worker_core_from_logical_core for the gather / combine NoC coordinates.
TrainPlan plan_train(const PlanInputs& in, tt::tt_metal::IDevice* device);

// The Python's _largest_divisor_at_most (find_max_block_size): the largest d <= cap dividing n, at least 1.
uint32_t largest_divisor_at_most(uint32_t n, uint32_t cap);

}  // namespace ttnn::operations::aten_batch_norm::planner

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

#include <tt-metalium/core_coord.hpp>

#include "aten_binary_device_operation_types.hpp"
#include "kernels/aten_binary_args.hpp"

// The Python planner of aten_binary_program_descriptor.py (regime, broadcast walker, work split, knobs), solved
// once per (shapes, dtype, op, has_alpha, grid) and memoized; create_descriptor and the hit path read it by const&.
namespace ttnn::operations::aten_binary::planner {

// The kernels' args header lives in the global ::aten_binary namespace, which this namespace's name hides.
using ::aten_binary::MAX_B_LEAD_GROUPS;

// Knobs the source fixes (aten_binary_program_descriptor.py).
constexpr uint32_t kBlockTilesCap = 8;
constexpr uint32_t kBufferDepth = 2;
constexpr uint32_t kHandoffTilesCap = 2;
constexpr uint32_t kRowColWalkMinTilesPerCore = 2;
constexpr uint32_t kRowColWalk32BitMaxTilesPerCore = 8;
constexpr uint32_t kNocSplit32BitPagedMaxTilesPerCore = 16;
// COMPUTE_SYNC_QUANTUM per chain ("fpu" is never selected: BF16_FPU_BINARY is off).
constexpr uint32_t kSyncQuantumBinary = 2;
constexpr uint32_t kSyncQuantumAlpha = 1;
static_assert(
    kHandoffTilesCap >= kBlockTilesCap || kBlockTilesCap % kHandoffTilesCap == 0,
    "aten_binary: kHandoffTilesCap must divide kBlockTilesCap (sub-blocks tile a full block)");
static_assert(
    kBlockTilesCap % kSyncQuantumBinary == 0 && kBlockTilesCap % kSyncQuantumAlpha == 0,
    "aten_binary: kBlockTilesCap must be a multiple of every chain variant's compute quantum");

enum class Regime : uint8_t { STREAM_NONE, STREAM_BCAST_INDEX, STREAM_BCAST_EXPANDED, SCALAR_ARG };

using Dims = std::vector<uint32_t>;

// One merged lead group: [a_extent, b_broadcast] (merged_lead_groups).
struct LeadGroup {
    uint32_t extent;
    bool b_broadcast;
};

// b padded with leading 1s to a's rank (pad_b_shape).
Dims pad_b_shape(const Dims& a_shape, const Dims& b_shape);
std::vector<LeadGroup> merged_lead_groups(const Dims& a_shape, const Dims& b_shape);
// (regime, expand mode as aten_binary::bcast) from shapes; b_shape nullopt = Python-number b.
struct RegimeChoice {
    Regime regime;
    uint32_t expand_mode;  // aten_binary::bcast::NONE / COL / ROW / SCALAR
};
RegimeChoice select_regime(const Dims& a_shape, const std::optional<Dims>& b_shape);

struct PlanInputs {
    Dims a_shape;                 // a's logical shape
    std::optional<Dims> b_shape;  // b's logical shape, nullopt for a Python-number b
    uint32_t b_num_pages = 0;     // b.buffer_num_pages() (the Python asserts the walker geometry against it)
    uint32_t a_num_pages = 0;     // a.buffer_num_pages()
    uint32_t page_size = 0;       // a.buffer_page_size()
    tt::tt_metal::DataType dtype = tt::tt_metal::DataType::BFLOAT16;
    BinaryOp op = BinaryOp::ADD;
    bool has_alpha = false;
    CoreCoord grid;  // device->compute_with_storage_grid_size()
};

struct Plan {
    RegimeChoice regime;
    uint32_t b_source = 0;  // aten_binary::b_source, after the column walk's override
    bool b_held = false;
    bool b_is_tensor = false;
    uint32_t tile_rows = 0, tile_cols = 0, tensor_flat_tiles = 0;
    // Broadcast walker (_b_walker; the scalar_arg defaults otherwise).
    std::array<uint32_t, MAX_B_LEAD_GROUPS> lead_ext{};
    std::array<uint32_t, MAX_B_LEAD_GROUPS> lead_stride{};
    uint32_t b_row_step = 0, b_col_step = 0, b_tile_cols = 1;
    // Chain and knobs.
    bool use_fused_rne = false;
    uint32_t trim_rows = 0;
    uint32_t sync_quantum = 0;
    bool col_walk = false;
    bool noc_split = false;
    // Held b's run: flat tiles sharing one b page (_held_run; the column walk's tile column), the same on every core;
    // 0 unless b is held.
    uint32_t run_len = 0;
    uint32_t elem_bytes = 0;
    uint32_t page_size = 0;
    uint32_t block_tiles = 0, subblock_tiles = 0, cb_pages = 0;
    // Work split (split_work_to_cores(grid, tensor_flat_tiles, row_wise=true)) and each core's tile count, in
    // row-wise core order with the counts reversed (EXTRA_TILE_CORES_LAST).
    uint32_t num_cores = 0;
    CoreRangeSet all_cores;
    std::vector<CoreCoord> cores;
    std::vector<uint32_t> counts;
};

// Memoized solve: the same inputs return the same Plan object. TT_FATALs the Python planner's asserts.
const Plan& solve_plan(const PlanInputs& inputs);

// Per-core walker starts (_core_walker_start / _core_col_walk_start / _held_run).
struct CoreStart {
    uint32_t c0 = 0, r0 = 0, b_page0 = 0, a_page0 = 0;
    std::array<uint32_t, MAX_B_LEAD_GROUPS> lead_idx0{};
    uint32_t run_pos0 = 0;
};
CoreStart core_start(const Plan& plan, uint32_t start_tile);

}  // namespace ttnn::operations::aten_binary::planner

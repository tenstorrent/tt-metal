// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <compare>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <tt-metalium/core_coord.hpp>

#include "ttnn/tensor/tensor.hpp"
#include "kernels/aten_layer_norm_args.hpp"

// The planner of gen_layer_norm_program_descriptor.select_plan, reduced to what aten_layer_norm reaches: the
// exact-statistics path of `row_resident` (TILE, bfloat16 / float32, interleaved, no residual, fp32 DEST), whole
// rows or the exact width split (Refinements 6 / 7), with the affine broadcast (packed), read waves, the reversed
// core line and the NoC swap of the right-hand columns. Every other regime of the engine is a refusal here
// (exact_path_or_refuse). It never reads device state beyond the grid: the L1 budget is the constant below.
namespace ttnn::operations::aten_layer_norm::detail {

// Knobs of the Python planner that the op only ever used at one value (units in the name).
constexpr uint32_t kL1BudgetBytes = 1048576;  // per-core allowance the model leaves to the op's CBs
constexpr uint32_t kInputDepthBlocks = 1;
constexpr uint32_t kOutputDepth = 2;  // fallback output ring depth (write batches)
constexpr uint32_t kWriteBatchTiles = 4;
constexpr uint32_t kWriteBatchTilesFloat32 = 1;
constexpr uint32_t kExactOutputDepth = 10;
constexpr uint32_t kExactStatsPages = 2;
constexpr uint32_t kExactNormalizeWindow = 3;
// The kernels' quanta (aten_layer_norm_args.hpp), one definition for the planner, the factory and the kernels.
constexpr uint32_t kExactAffineTilesPerPacked = ::aten_layer_norm::AFFINE_TILES_PER_PACKED;
constexpr uint32_t kStatisticsOutTiles = ::aten_layer_norm::STATISTICS_OUT_TILES;  // mean, rstd per tile-row
constexpr uint32_t kExactStatisticsOutRows = 2;
constexpr uint32_t kExactSplitGridShare = 2;
constexpr uint32_t kExactSplitMinWidthTiles = 16;
// The exact width split only while tile-rows x kExactSplitRowsPerWidth < width tiles: from there on the whole-row
// regime is the faster (the split's combine and its many-variant program cost ~2 us per tile-row; Blackhole p150b,
// bfloat16 + weight / bias, 2026-12-13: (1, 1500, 1280) 83.5 us split in 2 against 28.0 us whole rows; at 55
// tile-rows the split was 2.3-5x the whole-row time at 56 for widths 768-3072; at tile-rows = width tiles / 4 the
// split was still the slower: (1, 320, 1280) 25.8 us, (1, 512, 2048) 39.3).
constexpr uint32_t kExactSplitRowsPerWidth = 4;
constexpr uint32_t kExactSplitDepth = 2;
constexpr uint32_t kExactSplitMaxGroup = 128;
constexpr uint32_t kExactSplitPartialPages = 1;
constexpr uint32_t kAffineBroadcastMinCoresDram = 32;
constexpr uint32_t kAffineBroadcastMinCoresL1 = 40;
constexpr uint32_t kReadWavesNoAffine = 4;  // READ_WAVES["no_affine"] = (waves, min cores per wave)
constexpr uint32_t kReadWavesNoAffineMinCores = 8;
constexpr uint32_t kReadWavesFloat32Affine = 2;  // READ_WAVES["float32_affine"]
constexpr uint32_t kReadWavesFloat32AffineMinCores = 16;
constexpr uint32_t kInputPushTiles = 4;
constexpr uint32_t kNocTransactionIds = 15;
constexpr uint32_t kNocSwapColumns = 4;
constexpr uint32_t kMeanAccumulateTiles = 3;
constexpr uint32_t kCenterWindowTiles = 4;
constexpr uint32_t kPassWindowTiles = 4;
constexpr uint32_t kAffineInjectorIndex = 0;  // position in the work split of the broadcast's injector

// Everything the solve reads, as scalars: the memo key.
struct PlanInputs {
    std::vector<uint32_t> shape;  // x's logical shape
    tt::tt_metal::DataType dtype = tt::tt_metal::DataType::BFLOAT16;
    tt::tt_metal::DataType affine_dtype = tt::tt_metal::DataType::BFLOAT16;  // x's when n_affine == 0
    uint32_t n_affine = 0;
    bool has_weight = false;
    bool has_bias = false;
    tt::tt_metal::BufferType input_buffer_type = tt::tt_metal::BufferType::DRAM;
    bool statistics = false;
    uint32_t norm_dims = 1;
    uint32_t grid_x = 0;  // device->compute_with_storage_grid_size()
    uint32_t grid_y = 0;
    auto operator<=>(const PlanInputs&) const = default;
};

enum class KernelRole : uint8_t { READER, WRITER, COMPUTE };

// One core of the work split, in split order (core index i = position i of the line).
struct CoreWork {
    CoreCoord core;               // logical
    uint32_t first_tile_row = 0;  // plan tile-rows (groups for k >= 2)
    uint32_t tile_rows = 0;
    uint32_t member = 0;            // exact width split: slice index in its group (0 otherwise)
    uint32_t first_width_tile = 0;  // member * block_width_tiles
    uint32_t group = 0;             // exact width split: group index (its cores are cores[group * exact_split ...])
    uint32_t variant = 0;           // index into Plan::variants
};

// A compile-time variant of the kernels (Python `variants`): (width tiles, partial width, emits mean / rstd, last).
struct KernelVariant {
    uint32_t width_tiles = 0;
    uint32_t partial_width = 0;
    bool emits_statistics = false;
    bool last_member = false;
    uint32_t elements = 0;               // compute LOGICAL_WIDTH: W, N, or the slice's valid elements
    std::vector<uint32_t> core_indices;  // into Plan::cores
    CoreRangeSet ranges;                 // merged
};

// One kernel of the descriptor, in descriptor order (its index is its handle in the cached Program), the Python's
// order: per variant, a reader per NoC subset (unswapped first, swapped second), then the writers in the readers'
// order (one per reader), then the variant's compute.
struct KernelSlot {
    KernelRole role = KernelRole::READER;
    uint32_t variant = 0;
    bool noc_swap = false;               // reader on NoC1 / writer on NoC0 (noc_swapped)
    std::vector<uint32_t> core_indices;  // into Plan::cores
    CoreRangeSet ranges;                 // merged
};

struct Plan {
    // The call has an exact plan that emits mean / rstd iff statistics: otherwise the entry refuses
    // (UnsupportedAxisValue, message with regime and tensor_width_tiles as the Python's).
    bool exact_statistics = false;
    bool emit_statistics = false;
    std::string regime;  // "row_resident" or "width_split_combine" (refusal message only)

    uint32_t block_height = 0;
    uint32_t block_width_tiles = 0;  // the whole row, or a split slice
    uint32_t num_cores = 0;
    uint32_t tensor_tile_rows = 0;  // groups for k >= 2
    uint32_t tensor_width_tiles = 0;
    uint32_t max_core_tile_rows = 0;
    uint32_t output_depth = 0;
    uint32_t write_batch_tiles = 0;
    uint32_t read_batch_tiles = 0;
    uint32_t grid_x = 0;
    uint32_t grid_y = 0;

    bool affine_broadcast = false;
    bool packed_affine_broadcast = false;
    uint32_t exact_split = 1;  // cores per group; 1 = whole rows
    uint32_t split_last_tiles = 0;
    uint32_t split_groups = 0;
    uint32_t read_waves = 1;
    bool reversed_line = false;  // CORE_LINE_REVERSED (whole rows) vs row-wise

    // Geometry of x (tensor_geometry / group_geometry).
    uint32_t norm_dims = 1;
    uint32_t width = 0;   // W
    uint32_t height = 0;  // H (1 for rank 1)
    uint32_t partial_width = 0;
    uint32_t elements = 0;           // N
    uint32_t group_width_tiles = 0;  // 0 for k = 1
    bool exact_input = false;        // float32 x: unpack-to-DEST CBs
    uint32_t input_push_tiles = 0;
    uint32_t exact_normalize_window = 1;
    uint32_t truncated_intakes = 0;
    uint32_t statistics_out_pages = 0;

    std::vector<CoreWork> cores;
    CoreRangeSet all_cores;  // merged
    std::vector<KernelVariant> variants;
    std::vector<KernelSlot> kernels;
};

// The inputs of a call (x, its weight / bias, stats, k, and x's device grid).
PlanInputs plan_inputs(
    const Tensor& input,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    bool statistics,
    uint32_t norm_dims);

// select_plan (and the core placement of _work_split / _exact_split_assignment / noc_swapped), memoized on the
// inputs: the entry, the hash and create_descriptor all read the same Plan by const& (a cache hit reads none).
// A zero-volume x yields num_cores == 0 (the entry then launches nothing).
const Plan& solve_plan(const PlanInputs& inputs);

// The reader's INPUT_PUSH_TILES of a kernel built for `block_width_tiles` width tiles (input_push_tiles(): a variant
// of the exact width split may be narrower than Plan::block_width_tiles, whose value is Plan::input_push_tiles).
uint32_t input_push_tiles_for(const Plan& plan, uint32_t block_width_tiles);

}  // namespace ttnn::operations::aten_layer_norm::detail

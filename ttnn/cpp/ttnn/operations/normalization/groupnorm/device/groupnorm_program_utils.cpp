// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "groupnorm_program_utils.hpp"

#include <bit>
#include <cmath>
#include <limits>
#include <algorithm>
#include <string>
#include <tuple>

#include <tt-metalium/data_formats/data_format.hpp>  // tt::DataFormat, tt::tile_size
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <ttnn/tensor/types.hpp>                 // tt::tt_metal::datatype_to_dataformat_converter
#include "ttnn/operations/normalization/groupnorm/groupnorm_grid_utils.hpp"

namespace ttnn::prim {

void add_group_norm_mean_rstd_spec(
    tt::tt_metal::ProgramSpec& spec,
    tt::tt_metal::ProgramRunArgs& run_args,
    const std::vector<tt::tt_metal::KernelSpec*>& writers,
    const std::vector<tt::tt_metal::KernelSpec*>& computes,
    const GroupNormInputs& tensor_args,
    uint32_t tile_size,
    tt::DataFormat data_format) {
    using namespace tt::tt_metal;
    if (!tensor_args.mean.has_value() && !tensor_args.rstd.has_value()) {
        return;
    }
    for (KernelSpec* writer : writers) {
        writer->runtime_arg_schema.runtime_arg_names.insert(
            writer->runtime_arg_schema.runtime_arg_names.end(),
            {"stats_owner", "stats_first_batch", "stats_first_group", "stats_width_tiles"});
    }
    for (const auto& [stat, name, define] :
         {std::tuple{&tensor_args.mean, "mean", "MEAN_OUT"}, std::tuple{&tensor_args.rstd, "rstd", "RSTD_OUT"}}) {
        if (!stat->has_value()) {
            continue;
        }
        const auto& mesh_tensor = stat->value().mesh_tensor();
        spec.tensor_parameters.push_back(
            TensorParameter{.unique_id = TensorParamName{name}, .spec = mesh_tensor.tensor_spec()});
        run_args.tensor_args.emplace(TensorParamName{name}, mesh_tensor);
        const std::string dfb_name = std::string(name) + "_out";
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = DFBSpecName{dfb_name},
            .entry_size = tile_size,
            .num_entries = 1,
            .data_format_metadata = data_format,
        });
        for (KernelSpec* writer : writers) {
            writer->compiler_options.defines[define] = "1";
            writer->tensor_bindings.push_back(
                TensorBinding{.tensor_parameter_name = TensorParamName{name}, .accessor_name = name});
            writer->dfb_bindings.push_back(DFBBinding{
                .dfb_spec_name = DFBSpecName{dfb_name},
                .accessor_name = dfb_name,
                .endpoint_type = DFBEndpointType::CONSUMER});
        }
        for (KernelSpec* compute : computes) {
            compute->compiler_options.defines[define] = "1";
            compute->dfb_bindings.push_back(DFBBinding{
                .dfb_spec_name = DFBSpecName{dfb_name},
                .accessor_name = dfb_name,
                .endpoint_type = DFBEndpointType::PRODUCER});
        }
    }
}

void add_group_norm_mean_rstd_writer_args(
    tt::tt_metal::ProgramRunArgs::KernelRunArgs::RuntimeArgValues& values,
    const tt::tt_metal::CoreCoord& core,
    const GroupNormInputs& tensor_args,
    uint32_t out_tile_start_id,
    uint32_t width_tiles,
    uint32_t height_tiles_per_batch,
    uint32_t channels_per_group,
    uint32_t tile_width) {
    if (!tensor_args.mean.has_value() && !tensor_args.rstd.has_value()) {
        return;
    }
    const uint32_t start_row = out_tile_start_id / width_tiles;
    // mean/rstd are [1, 1, N, num_groups] in 32x32 tiles.
    const uint32_t num_groups = tensor_args.input.padded_shape()[3] / channels_per_group;
    tt::tt_metal::AddRuntimeArgsForNode(
        values,
        core,
        {
            {"stats_owner", static_cast<uint32_t>(start_row % height_tiles_per_batch == 0)},
            {"stats_first_batch", start_row / height_tiles_per_batch},
            {"stats_first_group", (out_tile_start_id % width_tiles) * tile_width / channels_per_group},
            {"stats_width_tiles", tt::div_up(num_groups, tt::constants::TILE_WIDTH)},
        });
}

uint32_t GroupNormPadCorrection::scaler_bits(uint32_t reduce_factor_w) const {
    const float sc =
        1.0f /
        std::sqrt(static_cast<float>(reduce_factor_w) * static_cast<float>(logical_hw) / static_cast<float>(padded_hw));
    return std::bit_cast<uint32_t>(sc);
}

GroupNormPadCorrection make_group_norm_pad_correction(
    uint32_t logical_hw, uint32_t padded_hw, bool use_welford, uint32_t tile_height) {
    // The SFPU two-pass path cannot express this: its kernels transpose H*W into the tile columns
    // and track the sample count in tile units, so the padding rows cannot be excluded.
    // ttnn::group_norm routes non-tile-aligned use_welford requests to the tile-reduction path.
    GroupNormPadCorrection pad;
    pad.active = !use_welford && (logical_hw != padded_hw);
    pad.logical_hw = logical_hw;
    pad.padded_hw = padded_hw;
    pad.kernel_logical_hw = pad.active ? logical_hw : padded_hw;
    // padded_hw is logical_hw rounded up to a tile, so active implies a non-zero remainder.
    pad.rows_in_last_tile = pad.active ? (logical_hw % tile_height) : 0;
    return pad;
}

bool groupnorm_needs_fp32_reconfig(std::initializer_list<tt::DataFormat> reconfig_formats) {
    return std::any_of(reconfig_formats.begin(), reconfig_formats.end(), [](tt::DataFormat format) {
        return format != tt::DataFormat::Float16_b;
    });
}

GroupNormInterleavedGeometry derive_groupnorm_interleaved_geometry(
    uint32_t height,
    uint32_t width,
    uint32_t logical_width,
    uint32_t num_batches,
    uint32_t num_groups,
    tt::tt_metal::CoreCoord grid,
    uint32_t tile_height,
    uint32_t tile_width) {
    GroupNormInterleavedGeometry geometry;
    if (height == 0 || width == 0 || logical_width == 0 || logical_width > width || num_batches == 0 ||
        num_groups == 0 || grid.x == 0 || grid.y == 0 || tile_height == 0 || tile_width == 0 ||
        height % tile_height != 0 || width % tile_width != 0 || logical_width % num_groups != 0) {
        return geometry;
    }

    geometry.height_tiles = height / tile_height;
    geometry.width_tiles = width / tile_width;
    if (tile_width == ttnn::types::TILE_SIZE) {
        // Same rule as the grid picker.
        geometry.num_virtual_cols = ttnn::operations::normalization::compute_num_virtual_cols(
            grid.x, static_cast<int>(num_groups), logical_width);
    } else if (logical_width % tile_width != 0) {
        // Non-32 tile with non-aligned C: one column.
        geometry.num_virtual_cols = 1;
    } else {
        geometry.num_virtual_cols = std::min<uint32_t>(grid.x, num_groups);
        while (geometry.num_virtual_cols > 0 &&
               ((width / geometry.num_virtual_cols) % tile_width != 0 || num_groups % geometry.num_virtual_cols != 0)) {
            --geometry.num_virtual_cols;
        }
    }
    if (geometry.num_virtual_cols == 0) {
        return geometry;
    }

    geometry.num_actual_cols = (grid.x / geometry.num_virtual_cols) * geometry.num_virtual_cols;
    geometry.num_actual_rows = grid.y;
    geometry.num_virtual_rows = (grid.x / geometry.num_virtual_cols) * geometry.num_actual_rows;
    geometry.num_cores = geometry.num_actual_cols * geometry.num_actual_rows;
    if (geometry.height_tiles < geometry.num_virtual_rows || geometry.height_tiles % geometry.num_virtual_rows != 0) {
        return geometry;
    }

    geometry.per_core_height_tiles_group_1 = geometry.height_tiles / geometry.num_virtual_rows;
    geometry.per_core_height_group_1 = geometry.per_core_height_tiles_group_1 * tile_height;
    geometry.per_core_width = width / geometry.num_virtual_cols;
    geometry.per_core_width_tiles = (geometry.per_core_width + tile_width - 1) / tile_width;
    // Groups come from the logical C; tile counts above stay on the padded width.
    geometry.channels_per_group = logical_width / num_groups;
    geometry.channels_per_group_mod_tile_width =
        geometry.channels_per_group % tile_width == 0 ? tile_width : geometry.channels_per_group % tile_width;
    geometry.num_row_shards = height / geometry.per_core_height_group_1;
    geometry.num_col_shards = width / geometry.per_core_width;
    if (geometry.num_row_shards == 0 || geometry.num_col_shards == 0) {
        return geometry;
    }
    geometry.num_cores_per_batch = num_batches > geometry.num_row_shards ? 1 : geometry.num_row_shards / num_batches;
    geometry.num_cores_per_group = num_groups > geometry.num_col_shards ? 1 : geometry.num_col_shards / num_groups;
    geometry.batches_per_core_group_1 =
        num_batches > geometry.num_row_shards ? num_batches / geometry.num_row_shards : 1;
    geometry.batches_per_core_group_2 = geometry.batches_per_core_group_1;
    // Non-aligned C split across cores: every core holds the same whole groups, and the last core's extra groups
    // cover only tile padding.
    const bool non_aligned_split = geometry.num_virtual_cols > 1 && logical_width % tile_width != 0;
    geometry.groups_per_core = non_aligned_split ? geometry.per_core_width / geometry.channels_per_group
                               : num_groups > geometry.num_col_shards ? num_groups / geometry.num_col_shards
                                                                      : 1;
    geometry.rows_per_batch_per_core_group_1 = geometry.per_core_height_group_1 / geometry.batches_per_core_group_1;
    const uint32_t span_width = non_aligned_split ? geometry.per_core_width : logical_width / geometry.num_virtual_cols;
    const auto [block_width_tiles, num_groups_per_reset] =
        find_max_tile_span(span_width, geometry.channels_per_group, tile_width);
    geometry.block_width_tiles = block_width_tiles;
    geometry.num_groups_per_reset = num_groups_per_reset;
    geometry.block_height_tiles_group_1 = geometry.per_core_height_tiles_group_1 / geometry.batches_per_core_group_1;
    geometry.last_block_width_tiles =
        (geometry.per_core_width_tiles + geometry.groups_per_core - 1) / geometry.groups_per_core;

    if (num_batches >= geometry.num_row_shards) {
        geometry.last_row_with_extra_batch = num_batches % geometry.num_row_shards;
        geometry.equal_batches_per_core = geometry.last_row_with_extra_batch == 0;
        if (!geometry.equal_batches_per_core) {
            --geometry.last_row_with_extra_batch;
            geometry.batches_per_core_group_2 = num_batches / geometry.num_row_shards;
            geometry.batches_per_core_group_1 = geometry.batches_per_core_group_2 + 1;

            if (geometry.height_tiles % num_batches != 0) {
                return geometry;
            }
            const uint32_t per_batch_tiles = geometry.height_tiles / num_batches;
            geometry.per_core_height_tiles_group_1 = geometry.batches_per_core_group_1 * per_batch_tiles;
            geometry.per_core_height_tiles_group_2 = geometry.batches_per_core_group_2 * per_batch_tiles;
            geometry.per_core_height_group_1 = geometry.per_core_height_tiles_group_1 * tile_height;
            geometry.per_core_height_group_2 = geometry.per_core_height_tiles_group_2 * tile_height;
            geometry.rows_per_batch_per_core_group_1 = per_batch_tiles * tile_height;
            geometry.rows_per_batch_per_core_group_2 = per_batch_tiles * tile_height;
            geometry.block_height_tiles_group_1 = per_batch_tiles;
            geometry.block_height_tiles_group_2 = per_batch_tiles;
        }
    }

    geometry.valid = true;
    return geometry;
}

uint32_t groupnorm_tilized_group_tiles(uint32_t block_ht, uint32_t num_out_blocks, uint32_t block_wt) {
    // Mirrors how the kernel pads num_out_blocks: a leftover remainder becomes extra full-size blocks.
    const uint32_t out_block_h_normal = block_ht / num_out_blocks;
    uint32_t num_out_blocks_padded = num_out_blocks;
    if (block_ht % num_out_blocks != 0) {
        const uint32_t residual = block_ht - num_out_blocks * out_block_h_normal;
        num_out_blocks_padded += residual / out_block_h_normal + 1;
    }
    return num_out_blocks_padded * out_block_h_normal * block_wt;
}

uint32_t groupnorm_heuristic_num_out_blocks(uint32_t volume, uint32_t num_virtual_cores) {
    constexpr uint32_t HEURISTIC_BLOCK_SIZE_BASE = 256 * 256;
    constexpr uint32_t MAX_HEURISTIC_NUM_OUT_BLOCKS = 256;
    if (num_virtual_cores == 0) {
        return 1;
    }
    uint32_t heuristic = volume / (HEURISTIC_BLOCK_SIZE_BASE * num_virtual_cores);
    heuristic = heuristic ? heuristic : 1;
    uint32_t num_out_blocks = 1;
    while (num_out_blocks < heuristic && num_out_blocks < MAX_HEURISTIC_NUM_OUT_BLOCKS) {
        num_out_blocks <<= 1;
    }
    return num_out_blocks;
}

bool groupnorm_legacy_rm_input_fits_l1(
    uint32_t Ht,
    uint32_t W,
    uint32_t per_batch_hw,
    uint32_t num_batches,
    uint32_t grid_x,
    uint32_t grid_y,
    uint32_t num_groups,
    int num_out_blocks_arg,
    uint32_t tile_width,
    uint32_t single_tile_size,
    bool has_gamma,
    bool has_beta,
    bool tilize_in,
    bool untilize_out,
    uint64_t available_l1) {
    // Grid geometry, same formulas as the program factory.
    uint32_t num_virtual_cols = std::min(grid_x, num_groups);
    while (num_virtual_cols > 0 && ((W / num_virtual_cols) % tile_width != 0 || (num_groups % num_virtual_cols) != 0)) {
        num_virtual_cols -= 1;
    }
    if (num_virtual_cols == 0) {
        return false;  // Invalid grid; report "does not fit" (fall back to the composite path)
    }
    const uint32_t num_virtual_rows = (grid_x / num_virtual_cols) * grid_y;
    if (num_virtual_rows == 0 || Ht < num_virtual_rows) {
        return false;
    }
    const uint32_t per_core_Mt = Ht / num_virtual_rows;
    const uint32_t per_core_N = W / num_virtual_cols;
    const uint32_t per_core_Nt = (per_core_N + tile_width - 1) / tile_width;
    const uint32_t num_channels_per_group = W / num_groups;

    const uint32_t block_wt = find_max_tile_span(per_core_N, num_channels_per_group).first;
    // Per-core tile height: many batches per core, or one batch split across rows.
    const uint32_t block_ht = (num_batches >= num_virtual_rows) ? (Ht / num_batches) : per_core_Mt;
    if (block_ht == 0) {
        return false;
    }

    // num_out_blocks: -1 means use the shared memory-based power-of-two heuristic.
    // Do not apply the factories' BF16 accuracy override here: retaining the larger,
    // unsplit per-out-block CBs keeps this L1-fit estimate conservative.
    uint32_t num_out_blocks;
    if (num_out_blocks_arg < 0) {
        num_out_blocks = groupnorm_heuristic_num_out_blocks(per_batch_hw * W, num_virtual_cols * num_virtual_rows);
    } else {
        num_out_blocks = num_out_blocks_arg == 0 ? 1 : static_cast<uint32_t>(num_out_blocks_arg);
    }
    num_out_blocks = std::min(num_out_blocks, block_ht);

    // CB footprint: seven per-out-block CBs, the resident group, and an allowance for the small ones.
    const uint64_t in0_block_tiles = static_cast<uint64_t>(block_ht / num_out_blocks) * block_wt;
    const uint64_t per_out_block_cb = in0_block_tiles * single_tile_size;
    // Only a row-major input allocates the resident group.
    const uint64_t resident_cb =
        tilize_in ? static_cast<uint64_t>(groupnorm_tilized_group_tiles(block_ht, num_out_blocks, block_wt)) *
                        single_tile_size
                  : 0;

    uint64_t est =
        resident_cb + 7 * per_out_block_cb + static_cast<uint64_t>(kGroupnormSmallCbAllowanceTiles) * single_tile_size;
    if (has_gamma) {
        est += static_cast<uint64_t>(per_core_Nt) * single_tile_size;
    }
    if (has_beta) {
        est += static_cast<uint64_t>(per_core_Nt) * single_tile_size;
    }
    // Mask CB; a mask is always allocated. Assumes bf16 tiles, which over-estimates on purpose.
    est += static_cast<uint64_t>(block_wt) * single_tile_size * 2;
    if (untilize_out) {
        est += 2 * per_out_block_cb;  // c_30 untilize out + c_20 reread
    }

    return est * 100 <= available_l1 * kGroupnormTilizedL1UsagePercent;
}

bool groupnorm_legacy_rm_prefer_composite_for_perf(
    uint32_t num_cores, uint32_t num_virtual_rows, uint32_t num_batches) {
    const bool imbalanced =
        num_virtual_rows != 0 && num_batches >= num_virtual_rows && (num_batches % num_virtual_rows) != 0;
    return num_cores <= kGroupnormLegacyRmMinCoresForOnChip || imbalanced;
}

bool groupnorm_use_sfpu_local_combine(bool use_welford, tt::ARCH arch, bool fp32_dest_acc_en, uint32_t tile_width) {
    const bool supported_arch = arch == tt::ARCH::WORMHOLE_B0 || arch == tt::ARCH::BLACKHOLE;
    return use_welford && supported_arch && fp32_dest_acc_en && tile_width == tt::constants::TILE_WIDTH;
}

tt::tt_metal::KernelBuildOptLevel groupnorm_compute_opt_level(tt::ARCH arch) {
    using tt::tt_metal::KernelBuildOptLevel;
    return arch == tt::ARCH::QUASAR ? KernelBuildOptLevel::O2 : KernelBuildOptLevel::O3;
}

int get_max_subblock(uint32_t n, uint32_t max_subblock_w) {
    if (n <= max_subblock_w) {
        return n;
    }

    for (int quotient = max_subblock_w; quotient > 1; --quotient) {
        if (n % quotient == 0) {
            return quotient;
        }
    }
    return 1;
}

bool is_rectangle_grid(const std::vector<tt::tt_metal::CoreCoord>& core_coords) {
    if (core_coords.empty()) {
        return true;
    }

    int min_x = std::numeric_limits<int>::max();
    int max_x = std::numeric_limits<int>::min();
    int min_y = std::numeric_limits<int>::max();
    int max_y = std::numeric_limits<int>::min();

    for (const auto& coord : core_coords) {
        min_x = std::min(min_x, static_cast<int>(coord.x));
        max_x = std::max(max_x, static_cast<int>(coord.x));
        min_y = std::min(min_y, static_cast<int>(coord.y));
        max_y = std::max(max_y, static_cast<int>(coord.y));
    }

    return ((max_x - min_x + 1) * (max_y - min_y + 1)) == static_cast<int>(core_coords.size());
}

void split_and_form_rectangle_grids(
    std::vector<tt::tt_metal::CoreCoord>& group,
    std::vector<tt::tt_metal::CoreCoord>& mcast_group_first,
    std::vector<tt::tt_metal::CoreCoord>& mcast_group_mid,
    std::vector<tt::tt_metal::CoreCoord>& mcast_group_last) {
    size_t remove_front = 0;
    size_t remove_back = 0;
    size_t min_total_removal = group.size();

    for (size_t front = 0; front <= group.size(); ++front) {
        for (size_t back = 0; front + back <= group.size(); ++back) {
            if (is_rectangle_grid(std::vector<tt::tt_metal::CoreCoord>(group.begin() + front, group.end() - back))) {
                size_t total_removal = front + back;
                if (total_removal < min_total_removal) {
                    min_total_removal = total_removal;
                    remove_front = front;
                    remove_back = back;
                }
            }
        }
    }

    // Pop and push the front outliers
    for (size_t i = 0; i < remove_front; ++i) {
        mcast_group_first.push_back(mcast_group_mid.front());
        mcast_group_mid.erase(mcast_group_mid.begin());
    }

    // Pop and push the back outliers
    for (size_t i = 0; i < remove_back; ++i) {
        mcast_group_last.push_back(mcast_group_mid.back());
        mcast_group_mid.pop_back();
    }
    std::reverse(mcast_group_last.begin(), mcast_group_last.end());
}

GroupNormSplitLayout make_groupnorm_split_layout(
    uint32_t num_core_cols, uint32_t channels_per_core, uint32_t group_size, uint32_t num_groups, uint32_t tile_width) {
    GroupNormSplitLayout layout;
    layout.segments.resize(num_core_cols);
    layout.left_share_step.assign(num_core_cols, kGroupNormNoShare);
    layout.right_share_step.assign(num_core_cols, kGroupNormNoShare);
    for (uint32_t c = 0; c < num_core_cols; ++c) {
        const uint32_t lo = c * channels_per_core;
        const uint32_t hi = lo + channels_per_core;
        std::vector<GroupNormSplitSegment> segs;
        for (uint32_t g = lo / group_size; g < num_groups && g * group_size < hi; ++g) {
            const uint32_t a = std::max(lo, g * group_size);
            const uint32_t b = std::min(hi, (g + 1) * group_size);
            segs.push_back({a - lo, b - a});
            const uint32_t span = (((a - lo) % tile_width) + (b - a) + tile_width - 1) / tile_width;
            layout.block_width_tiles = std::max(layout.block_width_tiles, span);
        }
        TT_FATAL(!segs.empty(), "group_norm: channel core {} holds no group", c);
        const bool has_l = (lo % group_size) != 0;  // column starts inside a group
        const bool has_r = (hi % group_size) != 0;  // column ends inside a group
        TT_FATAL(
            !(segs.size() == 1 && has_l && has_r),
            "group_norm: a group of {} channels spans more than 2 channel cores of {} channels; not supported",
            group_size,
            channels_per_core);
        // Order: the segment shared with the neighbour is at the same step on both columns.
        std::vector<GroupNormSplitSegment> interior(segs.begin() + (has_l ? 1 : 0), segs.end() - (has_r ? 1 : 0));
        const std::optional<GroupNormSplitSegment> l = has_l ? std::optional(segs.front()) : std::nullopt;
        const std::optional<GroupNormSplitSegment> r = has_r ? std::optional(segs.back()) : std::nullopt;
        const auto& first = (c % 2 == 0) ? r : l;
        const auto& second = (c % 2 == 0) ? l : r;
        auto& ordered = layout.segments[c];
        size_t next = 0;
        if (first) {
            ordered.push_back(*first);
        } else if (second) {
            // Keep `second` at step 1, where the neighbour has it: an interior segment, or an empty one if there is
            // none (e.g. 192 channels, 4 groups on 6 cores: column 2 holds only the tail of group 1).
            ordered.push_back(
                next < interior.size() ? interior[next++] : GroupNormSplitSegment{.start = 0, .width = 0});
        }
        if (second) {
            ordered.push_back(*second);
        }
        while (next < interior.size()) {
            ordered.push_back(interior[next++]);
        }
        for (uint32_t s = 0; s < ordered.size(); ++s) {
            if (ordered[s].width == 0) {
                continue;  // an empty segment also has start == 0
            }
            if (has_l && ordered[s].start == 0) {
                layout.left_share_step[c] = s;
            }
            if (has_r && ordered[s].start + ordered[s].width == channels_per_core) {
                layout.right_share_step[c] = s;
            }
        }
    }
    for (uint32_t c = 0; c + 1 < num_core_cols; ++c) {
        TT_FATAL(
            layout.right_share_step[c] == layout.left_share_step[c + 1],
            "group_norm: channel cores {} and {} reach their shared group at different steps ({} and {})",
            c,
            c + 1,
            layout.right_share_step[c],
            layout.left_share_step[c + 1]);
    }
    // Columns can hold different segment counts (320 channels, 32 groups on 5 cores: 7, 7, 8, 7, 7), but every core
    // runs the same number of rounds. Pad the shorter columns with empty segments: an empty segment's mask is all
    // zero, so it adds nothing to the statistics or the output.
    size_t max_segments = 0;
    for (const auto& segs : layout.segments) {
        max_segments = std::max(max_segments, segs.size());
    }
    for (auto& segs : layout.segments) {
        segs.resize(max_segments, GroupNormSplitSegment{.start = 0, .width = 0});
    }
    return layout;
}

std::pair<uint32_t, uint32_t> find_max_tile_span(uint32_t W, uint32_t group_size, uint32_t tile_width) {
    uint32_t current_position = 0;
    uint32_t max_tile_span = 0;
    uint32_t num_groups_before_start_again_at_tile_beginning = static_cast<uint32_t>(-1);
    bool calc_num_groups_before_start_again_at_tile_beginning = true;

    while (current_position < W) {
        uint32_t group_end = current_position + group_size;
        uint32_t start_tile = current_position / tile_width;
        uint32_t end_tile = (group_end - 1) / tile_width;
        uint32_t current_tile_span = end_tile - start_tile + 1;

        max_tile_span = std::max(max_tile_span, current_tile_span);

        current_position = group_end;

        if (current_position % tile_width == 0 && calc_num_groups_before_start_again_at_tile_beginning) {
            num_groups_before_start_again_at_tile_beginning = current_position / group_size;
            calc_num_groups_before_start_again_at_tile_beginning = false;
        }
    }

    return {max_tile_span, num_groups_before_start_again_at_tile_beginning};
}

uint32_t GroupNormShardedStaticCbSizes::total(const GroupNormShardedCbFlags& flags) const {
    uint32_t t = 0;
    t += in_CB_size;  // c_1 tilized input
    // The no-negative-mask path keeps a second full-shard copy for untilize-out (c_30); the
    // negative-mask path accumulates in place into c_1 and replaces c_30 with the (much
    // smaller) negative-mask CB (c_14). This one line is the whole L1 trade-off.
    t += flags.with_negative_mask ? in_negative_mask_CB_size : (flags.untilize_out ? in_CB_size : 0u);
    t += in2_CB_size;  // c_2 scaler
    t += in3_CB_size;  // c_3 eps
    if (!flags.use_welford) {
        t += in2_CB_size;  // c_4 scaler-c
    }
    if (flags.has_gamma) {
        t += in5_CB_size;  // c_5
    }
    if (flags.has_beta) {
        t += in6_CB_size;  // c_6
    }
    // c_7 is unconditional: the factory allocates it whether the writer NOC-reads a
    // caller-supplied mask or synthesizes one in L1, and one of those is always true.
    t += in_mask_CB_size;
    if (flags.reader_repack_output) {
        t += repack_CB_size;  // c_11/c_12
    }
    t += x_CB_size;           // c_13
    t += ex_partial_CB_size;  // c_8
    if (!flags.use_welford) {
        t += single_tile_size;  // c_10 ex_external
    }
    t += ex_global_CB_size;  // c_15 (c_9 aliases it under Welford)
    if (!flags.use_welford) {
        t += single_tile_size;  // c_9 ex, its own tile
    }
    t += ex2pe_CB_size;      // c_17
    t += scalar_tile_size;   // c_26 ones
    t += split_nbr_CB_size;  // c_24, 0 unless groups span channel cores
    if (flags.pad_correction_active) {
        // c_18 rowvalid + c_19 composed mask, created inline by the sharded factory (the
        // append_group_norm_pad_correction_cbs helper this once referred to no longer exists).
        t += rowvalid_CB_size + composed_mask_CB_size;
    }
    return t;
}

GroupNormShardedStaticCbSizes compute_sharded_gn_static_cb_sizes(
    const ttnn::Tensor& input,
    tt::tt_metal::DataType im_data_format,
    std::optional<tt::tt_metal::DataType> gamma_dtype,
    std::optional<tt::tt_metal::DataType> beta_dtype,
    std::optional<tt::tt_metal::DataType> input_mask_dtype,
    std::optional<tt::tt_metal::DataType> negative_mask_dtype,
    bool use_welford,
    uint32_t num_groups) {
    using tt::tt_metal::datatype_to_dataformat_converter;

    // Data formats, mirroring groupnorm_sharded_program_factory.cpp. Note beta overrides gamma
    // when both are present -- they share one CB format there, so they must here too.
    const tt::DataFormat in_data_format = datatype_to_dataformat_converter(input.dtype());
    const tt::DataFormat cb_data_format = datatype_to_dataformat_converter(im_data_format);
    tt::DataFormat gamma_beta_cb_data_format = tt::DataFormat::Float16_b;
    if (gamma_dtype.has_value()) {
        gamma_beta_cb_data_format = datatype_to_dataformat_converter(gamma_dtype.value());
    }
    if (beta_dtype.has_value()) {
        gamma_beta_cb_data_format = datatype_to_dataformat_converter(beta_dtype.value());
    }
    // Absent mask tensors mean the writer synthesizes them, which it does in bfloat16.
    const tt::DataFormat in_mask_cb_data_format = input_mask_dtype.has_value()
                                                      ? datatype_to_dataformat_converter(input_mask_dtype.value())
                                                      : tt::DataFormat::Float16_b;
    const tt::DataFormat in_negative_mask_cb_data_format =
        negative_mask_dtype.has_value() ? datatype_to_dataformat_converter(negative_mask_dtype.value())
                                        : tt::DataFormat::Float16_b;

    const uint32_t in_single_tile_size = tt::tile_size(in_data_format);
    const uint32_t single_tile_size = tt::tile_size(cb_data_format);
    const uint32_t gamma_beta_single_tile_size = tt::tile_size(gamma_beta_cb_data_format);
    const uint32_t in_mask_single_tile_size = tt::tile_size(in_mask_cb_data_format);
    const uint32_t in_negative_mask_single_tile_size = tt::tile_size(in_negative_mask_cb_data_format);

    // Geometry, again mirroring the factory. Only the derivations the CB sizes depend on.
    const uint32_t tile_height = input.tensor_spec().tile().get_height();
    const uint32_t tile_width = input.tensor_spec().tile().get_width();
    const auto& shard_spec = input.shard_spec().value();
    const uint32_t per_core_M = shard_spec.shape[0];
    const uint32_t per_core_N = shard_spec.shape[1];
    const uint32_t per_core_Mt = per_core_M / tile_height;
    const uint32_t per_core_Nt = (per_core_N + tile_width - 1) / tile_width;

    const auto& padded_shape = input.padded_shape();
    const uint32_t num_batches = padded_shape[0];
    const uint32_t H = padded_shape[2] * num_batches;
    const uint32_t W = padded_shape[3];
    // Groups come from the logical C; non-tile-aligned C has all channels on one core (the factory enforces it).
    const uint32_t C = input.logical_shape()[3];
    const uint32_t per_core_C = C == W ? per_core_N : C;
    const uint32_t group_size = C / num_groups;
    const uint32_t num_shards_r = H / per_core_M;
    const uint32_t num_shards_c = W / per_core_N;
    // Groups that span channel cores (#40280): the factory sizes the kernel blocks from the widest segment of the split
    // layout alone, so the circular buffers must use exactly that width.
    const bool split_groups = groupnorm_sharded_splits_groups(W, per_core_N, num_groups, per_core_N == W);
    const uint32_t block_wt =
        split_groups ? make_groupnorm_split_layout(num_shards_c, per_core_N, group_size, num_groups, tile_width)
                           .block_width_tiles
                     : find_max_tile_span(per_core_C, group_size).first;

    const uint32_t num_batches_per_core = num_batches > num_shards_r ? num_batches / num_shards_r : 1;
    const uint32_t num_groups_per_core = num_groups > num_shards_c ? num_groups / num_shards_c : 1;
    const uint32_t block_ht = per_core_Mt / num_batches_per_core;

    const uint32_t in0_block_tiles = per_core_Nt * per_core_Mt;
    const uint32_t interm_block_tiles = block_ht * block_wt;

    GroupNormShardedStaticCbSizes sizes;
    sizes.in_CB_size = in0_block_tiles * in_single_tile_size;
    // cb_xmm (c_2) double buffer. After the Welford mask-multiply reorder
    // (`((x - mu) * rsqrt) * mask`), only one tile is live in cb_xmm at a time, so the
    // Welford allocation is 2 rather than 3.
    // Scalar CBs are written as bf16 bit patterns, so they stay bf16 even on the legacy fp32
    // path where cb_data_format is Float32. Welford repurposes c_2 as the fp32 cb_xmm
    // intermediate; legacy uses it as the bf16 scaler. Mirrors the factory.
    const uint32_t scalar_tile_size = tt::tile_size(tt::DataFormat::Float16_b);
    const uint32_t in2_single_tile_size = use_welford ? single_tile_size : scalar_tile_size;
    sizes.in2_CB_size = in2_single_tile_size * (use_welford ? 2 : 1);
    sizes.in3_CB_size = scalar_tile_size;
    sizes.in5_CB_size = per_core_Nt * gamma_beta_single_tile_size;
    sizes.in6_CB_size = per_core_Nt * gamma_beta_single_tile_size;
    // Non-Welford: double-buffered single set. Caller masks may carry a row-masked second set
    // under the pad correction, but the sharded writer never streams it into c_7.
    sizes.in_mask_CB_size = block_wt * in_mask_single_tile_size * (use_welford ? num_groups_per_core : 2);
    sizes.in_negative_mask_CB_size = block_wt * in_negative_mask_single_tile_size * 2;
    sizes.repack_CB_size = per_core_Nt * in_single_tile_size * 2;
    sizes.x_CB_size = single_tile_size * (use_welford ? 1 : interm_block_tiles);
    // In welford, mean and var are both stored here, so double the size.
    sizes.ex_partial_CB_size = single_tile_size * (use_welford ? 2 : 1);
    sizes.ex_global_CB_size = sizes.ex_partial_CB_size * (use_welford ? num_groups_per_core : 1);
    sizes.ex2pe_CB_size = use_welford ? single_tile_size * num_groups_per_core : sizes.ex_partial_CB_size;
    sizes.single_tile_size = single_tile_size;
    sizes.scalar_tile_size = scalar_tile_size;
    // Pad-correction CBs (c_18 rowvalid, c_19 composed mask), both bf16. Computed
    // unconditionally; total() only counts them when the correction is active.
    sizes.rowvalid_CB_size = scalar_tile_size;
    sizes.composed_mask_CB_size = block_wt * scalar_tile_size;
    // Split groups: one tile of neighbour slots on every core (the sender's swap area).
    sizes.split_nbr_CB_size = split_groups ? single_tile_size : 0;
    return sizes;
}

}  // namespace ttnn::prim

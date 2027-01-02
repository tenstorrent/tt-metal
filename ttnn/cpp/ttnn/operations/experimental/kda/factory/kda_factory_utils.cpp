// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "kda_factory_utils.hpp"

#include <algorithm>
#include <array>
#include <enchantum/enchantum.hpp>
#include <iterator>
#include <set>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt_stl/assert.hpp>
#include <tt_stl/fmt.hpp>

namespace ttnn::experimental::prim::kda_factory_detail {

void check_allocated_device_tensor(
    const Tensor& tensor, std::string_view operation_name, std::string_view tensor_name) {
    TT_FATAL(
        tensor.storage_type() == StorageType::DEVICE && tensor.is_allocated(),
        "{}: {} must be an allocated device tensor",
        operation_name,
        tensor_name);
}

void check_layout(
    const Tensor& tensor,
    tt::tt_metal::Layout required_layout,
    std::string_view operation_name,
    std::string_view tensor_name) {
    TT_FATAL(
        tensor.layout() == required_layout,
        "{}: {} must use {} layout, got {}",
        operation_name,
        tensor_name,
        enchantum::to_string(required_layout),
        tensor.layout());
}

void check_dtype(
    const Tensor& tensor,
    tt::tt_metal::DataType required_dtype,
    std::string_view operation_name,
    std::string_view tensor_name) {
    TT_FATAL(
        tensor.dtype() == required_dtype,
        "{}: {} must be {}, got {}",
        operation_name,
        tensor_name,
        enchantum::to_string(required_dtype),
        tensor.dtype());
}

void check_dtype_in(
    const Tensor& tensor,
    std::span<const tt::tt_metal::DataType> accepted_dtypes,
    std::string_view accepted_dtype_names,
    std::string_view operation_name,
    std::string_view tensor_name) {
    TT_FATAL(!accepted_dtypes.empty(), "{}: accepted dtype set must not be empty", operation_name);
    TT_FATAL(
        std::find(accepted_dtypes.begin(), accepted_dtypes.end(), tensor.dtype()) != accepted_dtypes.end(),
        "{}: {} must be {}, got {}",
        operation_name,
        tensor_name,
        accepted_dtype_names,
        tensor.dtype());
}

void check_matching_dtype(
    const Tensor& lhs, const Tensor& rhs, std::string_view operation_name, std::string_view tensor_group_name) {
    TT_FATAL(
        lhs.dtype() == rhs.dtype(),
        "{}: {} must have matching dtypes, got {} and {}",
        operation_name,
        tensor_group_name,
        lhs.dtype(),
        rhs.dtype());
}

void check_same_device(
    const Tensor& reference,
    const Tensor& candidate,
    std::string_view operation_name,
    std::string_view candidate_name) {
    TT_FATAL(
        candidate.device() == reference.device(),
        "{}: {} must be on the same device as the other inputs",
        operation_name,
        candidate_name);
}

void check_interleaved(const Tensor& tensor, std::string_view operation_name, std::string_view tensor_name) {
    TT_FATAL(!tensor.is_sharded(), "{}: {} must use interleaved memory", operation_name, tensor_name);
}

void check_standard_32x32_tile(const Tensor& tensor, std::string_view operation_name, std::string_view tensor_name) {
    const auto& tile = tensor.tensor_spec().tile();
    TT_FATAL(
        tile.get_height() == tt::constants::TILE_HEIGHT && tile.get_width() == tt::constants::TILE_WIDTH &&
            !tile.get_transpose_within_face() && !tile.get_transpose_of_faces(),
        "{}: {} must use non-transposed 32x32 tiles (got {}x{}, transpose_within_face={}, transpose_of_faces={})",
        operation_name,
        tensor_name,
        tile.get_height(),
        tile.get_width(),
        tile.get_transpose_within_face(),
        tile.get_transpose_of_faces());
}

void check_unpadded_shape(const Tensor& tensor, std::string_view operation_name, std::string_view tensor_name) {
    TT_FATAL(
        tensor.padded_shape() == tensor.logical_shape(),
        "{}: {} must not carry sub-tile padding (logical {} vs padded {})",
        operation_name,
        tensor_name,
        tensor.logical_shape(),
        tensor.padded_shape());
}

void check_device_scalar(
    const Tensor& reference, const Tensor& scalar, std::string_view operation_name, std::string_view scalar_name) {
    check_allocated_device_tensor(scalar, operation_name, scalar_name);
    check_layout(scalar, tt::tt_metal::Layout::ROW_MAJOR, operation_name, scalar_name);
    check_dtype(scalar, tt::tt_metal::DataType::UINT32, operation_name, scalar_name);
    check_interleaved(scalar, operation_name, scalar_name);
    check_same_device(reference, scalar, operation_name, scalar_name);
    TT_FATAL(scalar.logical_shape().volume() == 1, "{}: {} must be a scalar", operation_name, scalar_name);
}

void check_allocated_on_device(
    const Tensor& reference,
    std::initializer_list<std::pair<const Tensor*, std::string_view>> tensors,
    std::string_view operation_name) {
    for (const auto& [tensor, name] : tensors) {
        if (tensor != nullptr) {
            check_allocated_device_tensor(*tensor, operation_name, name);
            check_same_device(reference, *tensor, operation_name, name);
        }
    }
}

void check_distinct_buffers(
    std::initializer_list<std::pair<const Tensor*, std::string_view>> tensors, std::string_view operation_name) {
    for (const auto* first = tensors.begin(); first != tensors.end(); ++first) {
        if (first->first == nullptr) {
            continue;
        }
        for (const auto* second = std::next(first); second != tensors.end(); ++second) {
            TT_FATAL(
                second->first == nullptr || first->first->buffer() != second->first->buffer(),
                "{}: {} and {} must be different tensors",
                operation_name,
                first->second,
                second->second);
        }
    }
}

void check_actual_start(const Tensor& reference, const Tensor& actual_start, std::string_view operation_name) {
    check_device_scalar(reference, actual_start, operation_name, "actual_start");
}

std::array<uint32_t, 4> slab_kernel_args(const Tensor* slab, uint32_t scale, uint32_t offset) {
    if (slab == nullptr) {
        return {0, 1, 1, 0};
    }
    return {1, 1 + (static_cast<uint32_t>(slab->logical_shape()[0]) - offset - 1) / scale, scale, offset};
}

void check_slab_index(
    const Tensor& reference,
    const Tensor& slab,
    const Tensor& slab_index,
    uint32_t scale,
    uint32_t offset,
    std::string_view operation_name) {
    check_allocated_device_tensor(slab, operation_name, "slab");
    // Kernels step entries by their logical size.
    TT_FATAL(slab.padded_shape() == slab.logical_shape(), "{}: slab must not be padded", operation_name);
    check_same_device(reference, slab, operation_name, "slab");
    TT_FATAL(
        slab.memory_config().buffer_type() == tt::tt_metal::BufferType::DRAM, "{}: slab not in DRAM", operation_name);
    check_device_scalar(reference, slab_index, operation_name, "slab_index");
    TT_FATAL(
        scale >= 1 && offset < slab.logical_shape()[0],
        "{}: slab_index_scale {} / slab_index_offset {} address no entry of the slab",
        operation_name,
        scale,
        offset);
}

void check_output_interleaved(const tt::tt_metal::MemoryConfig& memory_config, std::string_view operation_name) {
    TT_FATAL(
        !memory_config.is_sharded(),
        "{}: output memory layout must be INTERLEAVED, got {}",
        operation_name,
        enchantum::to_string(memory_config.memory_layout()));
}

void check_summary_memory_layout(
    const tt::tt_metal::MemoryConfig& memory_config, std::string_view operation_name, std::string_view tensor_name) {
    const auto memory_layout = memory_config.memory_layout();
    TT_FATAL(
        memory_layout == tt::tt_metal::TensorMemoryLayout::INTERLEAVED ||
            memory_layout == tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED ||
            memory_layout == tt::tt_metal::TensorMemoryLayout::ND_SHARDED,
        "{}: {} must use interleaved, height-sharded or ND-sharded memory, got {}",
        operation_name,
        tensor_name,
        enchantum::to_string(memory_layout));
}

PackedSummaryShape check_packed_summaries(const Tensor& summaries, std::string_view operation_name) {
    constexpr std::array accepted_dtypes = {tt::tt_metal::DataType::FLOAT32, tt::tt_metal::DataType::BFLOAT16};
    check_allocated_device_tensor(summaries, operation_name, "summaries");
    check_layout(summaries, tt::tt_metal::Layout::TILE, operation_name, "summaries");
    check_standard_32x32_tile(summaries, operation_name, "summaries");
    check_dtype_in(summaries, accepted_dtypes, "FLOAT32 or BFLOAT16", operation_name, "summaries");
    check_summary_memory_layout(summaries.memory_config(), operation_name, "summaries");
    const auto& shape = summaries.logical_shape();
    TT_FATAL(shape.rank() == 4, "{}: summaries must be rank 4 [S, N, K, K+V]", operation_name);
    TT_FATAL(shape[0] == 1 || shape[0] == 2, "{}: summaries must hold 1 or 2 slots, got {}", operation_name, shape[0]);
    TT_FATAL(shape[1] > 0, "{}: summaries must hold at least one transform", operation_name);
    const uint32_t key_dim = shape[2];
    TT_FATAL(
        key_dim > 0 && shape[3] > key_dim && key_dim % tt::constants::TILE_WIDTH == 0 &&
            shape[3] % tt::constants::TILE_WIDTH == 0,
        "{}: summary rows must be [E | B] with positive, tile-aligned K and V",
        operation_name);
    check_unpadded_shape(summaries, operation_name, "summaries");
    return {
        .slots = static_cast<uint32_t>(shape[0]),
        .transforms = static_cast<uint32_t>(shape[1]),
        .key_dim = key_dim,
        .value_dim = static_cast<uint32_t>(shape[3]) - key_dim};
}

void check_compute_config(const DeviceComputeKernelConfig& config, std::string_view operation_name) {
    TT_FATAL(
        !config.packer_l1_acc,
        "{}: packer_l1_acc=true is unsupported; kernels that accumulate in L1 enable it themselves",
        operation_name);
}

void check_fp32_dest_acc(
    const DeviceComputeKernelConfig& config, std::string_view operation_name, std::string_view reason) {
    TT_FATAL(config.fp32_dest_acc_en, "{}: fp32_dest_acc_en=false is unsupported because {}", operation_name, reason);
}

KdaPrepWorkDist distribute_prep(
    tt::tt_metal::CoreCoord grid, uint32_t total, uint32_t core_cap, std::optional<tt::tt_metal::CoreCoord> excluded) {
    const uint32_t grid_cores = grid.x * grid.y;
    const bool skips = excluded.has_value() && excluded->x < grid.x && excluded->y < grid.y;
    const uint32_t max_cores = std::min<uint32_t>(grid_cores - (skips ? 1u : 0u), core_cap);
    const uint32_t count = std::min(total, max_cores);
    TT_FATAL(count > 0, "KDA work distribution needs at least one item (total={})", total);
    const uint32_t base = total / count;
    const uint32_t remainder = total % count;

    KdaPrepWorkDist distribution;
    distribution.cores.reserve(count);
    distribution.wi_start.reserve(count);
    distribution.wi_count.reserve(count);
    std::vector<tt::tt_metal::CoreRange> ranges;
    uint32_t offset = 0;
    for (uint32_t position = 0; distribution.cores.size() < count; ++position) {
        const tt::tt_metal::CoreCoord core{position % grid.x, position / grid.x};
        if (skips && core == *excluded) {
            continue;
        }
        const uint32_t index = distribution.cores.size();
        const uint32_t item_count = base + (index < remainder ? 1u : 0u);
        distribution.cores.push_back(core);
        distribution.wi_start.push_back(offset);
        distribution.wi_count.push_back(item_count);
        offset += item_count;
        // Extend the row's current run, or start a new one.
        if (!ranges.empty() && ranges.back().end_coord.y == core.y && ranges.back().end_coord.x + 1 == core.x) {
            ranges.back().end_coord = core;
        } else {
            ranges.emplace_back(core, core);
        }
    }
    distribution.core_set = skips ? tt::tt_metal::CoreRangeSet(ranges).merge_ranges()
                                  : tt::tt_metal::num_cores_to_corerangeset(count, grid, true);
    return distribution;
}

ValueBlockDistribution distribute_value_blocks(
    tt::tt_metal::CoreCoord grid, uint32_t batch_heads, uint32_t value_tiles) {
    TT_FATAL(batch_heads <= grid.x * grid.y, "KDA heads {} exceed compute cores {}", batch_heads, grid.x * grid.y);
    // The most blocks each head can split into when its blocks share a line of `line` cores and there are `lines`.
    const auto best_split = [&](uint32_t line, uint32_t lines) {
        for (uint32_t candidate = std::min(value_tiles, line); candidate > 1; --candidate) {
            if (value_tiles % candidate == 0 && batch_heads <= (line / candidate) * lines) {
                return candidate;
            }
        }
        return 1u;
    };
    // Per-column math is identical for any split, but more blocks mean fewer value tiles and less L1 per core, so
    // keep the largest split. On a tie a head's blocks take one grid column: the worker rows are physically
    // contiguous, while a grid row can straddle non-worker columns, and value block 0's multicast over such a gap was
    // intermittently twice as slow.
    const uint32_t row_blocks = best_split(grid.x, grid.y);
    const bool vertical = row_blocks > 1 && best_split(grid.y, grid.x) == row_blocks;
    // When neither one orientation fits a larger split (11x10: 4 blocks fit 2 heads per row or column, 20 or 22 heads),
    // heads fill grid columns first and the rows the columns leave over take the rest, each head's blocks still in one
    // contiguous line.
    const auto grid_x = static_cast<uint32_t>(grid.x);
    const auto grid_y = static_cast<uint32_t>(grid.y);
    const auto mixed_capacity = [&](uint32_t blocks) {
        return (grid_y / blocks) * grid_x + (grid_y % blocks) * (grid_x / blocks);
    };
    uint32_t mixed_blocks = 1;
    for (uint32_t candidate = std::min(value_tiles, grid_y); candidate > row_blocks; --candidate) {
        if (value_tiles % candidate == 0 && batch_heads <= mixed_capacity(candidate)) {
            mixed_blocks = candidate;
            break;
        }
    }
    if (mixed_blocks > row_blocks) {
        const uint32_t heads_per_column = grid_y / mixed_blocks;
        const uint32_t column_heads = heads_per_column * grid_x;
        const uint32_t heads_per_row = grid_x / mixed_blocks;
        const uint32_t first_row = heads_per_column * mixed_blocks;
        ValueBlockDistribution result;
        result.value_blocks = mixed_blocks;
        result.value_tiles_per_core = value_tiles / mixed_blocks;
        std::vector<tt::tt_metal::CoreRange> lines;
        for (uint32_t head = 0; head < batch_heads; ++head) {
            const bool in_column = head < column_heads;
            const uint32_t x0 =
                in_column ? head / heads_per_column : (head - column_heads) % heads_per_row * mixed_blocks;
            const uint32_t y0 =
                in_column ? head % heads_per_column * mixed_blocks : first_row + (head - column_heads) / heads_per_row;
            for (uint32_t block = 0; block < mixed_blocks; ++block) {
                result.cores.push_back(
                    in_column ? tt::tt_metal::CoreCoord{x0, y0 + block} : tt::tt_metal::CoreCoord{x0 + block, y0});
                result.head.push_back(head);
                result.value_block.push_back(block);
            }
            lines.emplace_back(result.cores[result.cores.size() - mixed_blocks], result.cores.back());
        }
        result.core_set = tt::tt_metal::CoreRangeSet(lines).merge_ranges();
        return result;
    }
    const uint32_t value_blocks = row_blocks;
    const uint32_t line = vertical ? grid.y : grid.x;
    const uint32_t heads_per_line = line / value_blocks;
    ValueBlockDistribution result;
    result.value_blocks = value_blocks;
    result.value_tiles_per_core = value_tiles / value_blocks;
    const auto at = [&](uint32_t along, uint32_t across) {
        return vertical ? tt::tt_metal::CoreCoord{across, along} : tt::tt_metal::CoreCoord{along, across};
    };
    std::vector<tt::tt_metal::CoreRange> lanes;
    for (uint32_t lane = 0; lane * heads_per_line < batch_heads; ++lane) {
        const uint32_t lane_heads = std::min(heads_per_line, batch_heads - lane * heads_per_line);
        lanes.emplace_back(at(0, lane), at(lane_heads * value_blocks - 1, lane));
    }
    for (uint32_t head = 0; head < batch_heads; ++head) {
        for (uint32_t block = 0; block < value_blocks; ++block) {
            result.cores.push_back(at((head % heads_per_line) * value_blocks + block, head / heads_per_line));
            result.head.push_back(head);
            result.value_block.push_back(block);
        }
    }
    // Merged ranges keep dispatch to one multicast when the lanes fill the same span.
    result.core_set = tt::tt_metal::CoreRangeSet(lanes).merge_ranges();
    return result;
}

tt::tt_metal::CoreRangeSet merged_core_set(std::span<const tt::tt_metal::CoreCoord> cores) {
    return tt::tt_metal::CoreRangeSet(ttsl::Span<const tt::tt_metal::CoreCoord>(cores.data(), cores.size()))
        .merge_ranges();
}

bool same_cores(const tt::tt_metal::CoreRangeSet& set, std::span<const tt::tt_metal::CoreCoord> cores) {
    const auto set_cores = tt::tt_metal::corerange_to_cores(set);
    return std::set<tt::tt_metal::CoreCoord>(set_cores.begin(), set_cores.end()) ==
           std::set<tt::tt_metal::CoreCoord>(cores.begin(), cores.end());
}

std::vector<tt::tt_metal::CoreCoord> shard_cores(const Tensor& tensor) {
    const auto& shard = *tensor.memory_config().shard_spec();
    return tt::tt_metal::corerange_to_cores(
        shard.grid, std::nullopt, shard.orientation == tt::tt_metal::ShardOrientation::ROW_MAJOR);
}

tt::tt_metal::CBDescriptor cb_descriptor(
    uint32_t index,
    uint32_t pages,
    uint32_t page_size,
    tt::DataFormat format,
    const tt::tt_metal::CoreRangeSet& cores) {
    return tt::tt_metal::CBDescriptor{
        .total_size = pages * page_size,
        .core_ranges = cores,
        .format_descriptors = {{tt::tt_metal::CBFormatDescriptor{
            .buffer_index = index, .data_format = format, .page_size = page_size}}},
    };
}

tt::tt_metal::ComputeConfigDescriptor compute_config_descriptor(
    tt::ARCH arch, const DeviceComputeKernelConfig& compute_kernel_config) {
    const auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        ttnn::get_compute_kernel_config_args(arch, compute_kernel_config);
    return tt::tt_metal::ComputeConfigDescriptor{
        .math_fidelity = math_fidelity,
        .fp32_dest_acc_en = fp32_dest_acc_en,
        .dst_full_sync_en = dst_full_sync_en,
        .math_approx_mode = math_approx_mode};
}

}  // namespace ttnn::experimental::prim::kda_factory_detail

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/runtime_args_data.hpp>
#include <vector>

#include "clip_grad_norm_layout.hpp"
#include "metal/common/program_utils.hpp"
#include "metal/common/tensor_validation.hpp"
#include "metal/ttnn_all_includes.hpp"

// Host side of what the clip_grad_norm ops share. The tiles of all gradients, in list order, are split evenly over the
// compute grid, and each core walks its share as segments of whole gradients; the kernels read the segments with
// read_segment_args() (kernels/dataflow/grad_segments.hpp). Also the shared checks and kernel defines.
namespace ttml::metal::ops::clip_grad_norm::device {

// Words a Tensix kernel can take per core (max_runtime_args_tensix minus the two watcher count words).
constexpr uint32_t kMaxRuntimeArgs = 4094U;

// A gradient's tiles in the order the kernels walk them: rows of tiles_per_row tiles, rows_per_slice rows per 2D slice.
// A 1D gradient [N] is the one slice [1, N], as TILE layout stores it.
struct GradTiles {
    uint32_t num_tiles = 0U;
    uint32_t tiles_per_row = 0U;
    uint32_t rows_per_slice = 0U;
    uint32_t valid_rows = 0U;
    uint32_t valid_cols = 0U;
};

inline GradTiles grad_tiles(const ttnn::Tensor& grad) {
    using tt::constants::TILE_HEIGHT;
    using tt::constants::TILE_WIDTH;
    const auto& shape = grad.logical_shape();
    const uint32_t height = shape.rank() >= 2U ? shape[-2] : 1U;
    const uint32_t width = shape[-1];
    return GradTiles{
        .num_tiles = static_cast<uint32_t>(grad.physical_volume() / tt::constants::TILE_HW),
        .tiles_per_row = tt::div_up(width, TILE_WIDTH),
        .rows_per_slice = tt::div_up(height, TILE_HEIGHT),
        .valid_rows = height % TILE_HEIGHT == 0U ? TILE_HEIGHT : height % TILE_HEIGHT,
        .valid_cols = width % TILE_WIDTH == 0U ? TILE_WIDTH : width % TILE_WIDTH,
    };
}

// The split of all gradients' tiles over the grid. create_descriptor() and override_runtime_arguments() both compute
// it from the tensor specs, so the segments a cache hit rewrites are the ones the miss laid out.
struct GradSplit {
    std::vector<GradTiles> grads;
    WorkSplit work;  // units are tiles
};

inline GradSplit split_grads(const std::vector<ttnn::Tensor>& grads, const tt::tt_metal::CoreCoord& grid) {
    GradSplit split;
    split.grads.reserve(grads.size());
    uint32_t total_tiles = 0U;
    for (const auto& grad : grads) {
        split.grads.push_back(grad_tiles(grad));
        total_tiles += split.grads.back().num_tiles;
    }
    split.work = compute_work_split(grid, total_tiles);
    return split;
}

// Part of one gradient in a core's range.
struct GradSegment {
    uint32_t grad = 0U;  // index into the gradient list
    uint32_t first_tile = 0U;
    uint32_t num_tiles = 0U;
};

// Calls fn(work, segments) for each core that runs, in walk order; the segments cover the core's range of tiles and
// skip gradients without tiles. With no tiles at all, core 0 still runs, on no segments, since it writes the result.
template <typename Fn>
void for_each_core_segments(const GradSplit& split, Fn&& fn) {
    if (split.work.num_cores == 0U) {
        fn(CoreWork{.core = {0, 0}, .index = 0U, .num_units = 0U, .start = 0U, .in_group_1 = true},
           std::vector<GradSegment>{});
        return;
    }
    uint32_t grad = 0U;
    uint32_t offset = 0U;
    std::vector<GradSegment> segments;
    for_each_core_with_work(split.work, [&](const CoreWork& work) {
        segments.clear();
        for (uint32_t left = work.num_units; left > 0U;) {
            const uint32_t take = std::min(left, split.grads[grad].num_tiles - offset);
            if (take > 0U) {
                segments.push_back({.grad = grad, .first_tile = offset, .num_tiles = take});
            }
            left -= take;
            offset += take;
            if (offset == split.grads[grad].num_tiles) {
                ++grad;
                offset = 0U;
            }
        }
        fn(work, segments);
    });
}

// The cores for_each_core_segments() runs: those with tiles, or core 0 alone.
inline uint32_t num_running_cores(const GradSplit& split) {
    return std::max(split.work.num_cores, 1U);
}

// Runtime-arg words that append_segments() writes for `segments`: their count, then kSegmentWords words each.
inline uint32_t segment_words(const std::vector<GradSegment>& segments) {
    return 1U + kSegmentWords * static_cast<uint32_t>(segments.size());
}

// Index of word `word` of segment `i` in runtime args where append_segments() started writing at `offset`.
inline uint32_t segment_arg_index(uint32_t offset, size_t i, SegmentWord word) {
    return offset + 1U + static_cast<uint32_t>(i) * kSegmentWords + word;
}

// Fails clearly when `words` runtime-arg words, those of one kernel or of several of a core's kernels together, are
// more than one kernel can hold. Summing several kernels gives a conservative bound: the real one, the per-core
// kernel-config space that also holds the kernel binaries, is only checked when the program is finalized. Only a
// gradient list with hundreds of small tensors in one core's share of the tiles gets there.
inline void check_runtime_args(
    std::string_view op,
    const tt::tt_metal::CoreCoord& core,
    const std::vector<GradSegment>& segments,
    uint32_t words) {
    TT_FATAL(
        words <= kMaxRuntimeArgs,
        "{}: core {} would take parts of {} gradients, {} runtime-arg words where the limit is {}: a gradient list "
        "with this many small tensors per core is not supported",
        op,
        core.str(),
        segments.size(),
        words,
        kMaxRuntimeArgs);
}

// Appends the segment count and the segments to a core's runtime args, in the layout read_segment_args() expects.
inline void append_segments(
    tt::tt_metal::KernelDescriptor::RTArgList& args,
    const GradSplit& split,
    const std::vector<ttnn::Tensor>& grads,
    const std::vector<GradSegment>& segments) {
    args.push_back(static_cast<uint32_t>(segments.size()));
    for (const auto& segment : segments) {
        const auto& tiles = split.grads[segment.grad];
        std::array<uint32_t, kSegmentWords> words{};
        words[kSegFirstTile] = segment.first_tile;
        words[kSegNumTiles] = segment.num_tiles;
        words[kSegTilesPerRow] = tiles.tiles_per_row;
        words[kSegRowsPerSlice] = tiles.rows_per_slice;
        words[kSegValidRowsCols] = pack_valid_rows_cols(tiles.valid_rows, tiles.valid_cols);
        for (uint32_t word = 0; word < kSegmentWords; ++word) {
            if (word == kSegAddress) {
                // As a Buffer*, so the address is patched with the buffer.
                args.push_back(grads[segment.grad].buffer());
            } else {
                args.push_back(words[word]);
            }
        }
    }
}

// Rewrites the gradient addresses of the segments that append_segments() wrote at `offset` of a core's runtime args.
inline void rewrite_segment_addresses(
    tt::tt_metal::RuntimeArgsData& args,
    uint32_t offset,
    const std::vector<ttnn::Tensor>& grads,
    const std::vector<GradSegment>& segments) {
    for (size_t i = 0; i < segments.size(); ++i) {
        args[segment_arg_index(offset, i, kSegAddress)] = grads[segments[i].grad].buffer()->address();
    }
}

// The kernels' code path for p, as a define: |x| for p = 1, x^2 for p = 2, the SFPU power otherwise.
inline std::map<std::string, std::string> pow_defines(float p) {
    if (p == 1.0F) {
        return {{"POW_ONE", "1"}};
    }
    if (p == 2.0F) {
        return {{"POW_TWO", "1"}};
    }
    return {{"POW_GENERAL", "1"}};
}

// Checks what both ops require of the gradients: one dtype (bf16 or fp32) and one memory config, since the kernels
// take one set of accessor args and one data format for all of them; 32x32 tiles; and padding only up to whole tiles,
// since the tile walk takes rows and columns from the logical shape.
inline void check_grads(const std::vector<ttnn::Tensor>& grads, std::string_view op) {
    static const DeviceTensorRequirements kGradRequirements{
        .dtypes = {tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::DataType::FLOAT32}};
    for (const auto& grad : grads) {
        check_device_tensor(grad, op, "gradient", kGradRequirements);
        TT_FATAL(grad.logical_shape().rank() >= 1U, "{}: gradients must have rank 1 or more", op);
        check_default_tile(grad, op, "gradient");
        check_tile_padding(grad, op, "gradient");
        TT_FATAL(grad.dtype() == grads.front().dtype(), "{}: all gradients must share one dtype", op);
        TT_FATAL(
            grad.memory_config() == grads.front().memory_config(),
            "{}: all gradients must share one memory config",
            op);
        check_same_device(grad, grads.front(), op, "gradient", "first gradient");
    }
}

inline void check_p(float p, std::string_view op) {
    TT_FATAL(std::isfinite(p) && p > 0.0F, "{}: p must be finite and positive, got {}", op, p);
}

}  // namespace ttml::metal::ops::clip_grad_norm::device

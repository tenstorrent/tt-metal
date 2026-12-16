// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/operations/data_movement/reshape_view/reshape_common.hpp"

namespace ttnn {

enum class TileReshapeMapMode {
    CACHE,
    RECREATE,
    // Like CACHE, except that a tiled reshape that keeps the last dim runs on the
    // row factory, whose kernels take the shapes as runtime args. For interleaved
    // tensors with 32x32 tiles and a bfloat16, float32, int32 or uint32 dtype, one
    // program then serves every shape with the same last dim. Each call costs more
    // host time, because the per-core args are computed again.
    RUNTIME_ROWS,
};

namespace operations::data_movement {

std::pair<ttnn::Shape, ttnn::Shape> shape_corrector(
    const ttnn::Tensor& tensor, const ttnn::Shape& logical_shape, const ttnn::Shape& padded_shape);
std::pair<ttnn::Shape, ttnn::Shape> tiling_reshape_corrector(
    const ttnn::Shape& logical_shape, const ttnn::Shape& padded_shape);
ttnn::Tensor PerformView(
    const ttnn::Tensor& tensor,
    const ttnn::Shape& logical_shape,
    const ttnn::Shape& padded_shape,
    uint32_t tile_first_dim,
    uint32_t tile_second_dim);

}  // namespace operations::data_movement

// Free function declarations with default parameters
// `skip_padding_fill`: if true, `pad_value` is ignored and tile padding is left as-is.
//   Exception: BFLOAT8_B outputs always run the fill (skip is silently ignored) to prevent
//   shared-exponent corruption in 16-elem sub-blocks that straddle the logical/padded boundary.
ttnn::Tensor reshape(
    const ttnn::Tensor& input_tensor,
    const ttnn::Shape& logical_shape,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config = std::nullopt,
    const std::optional<PadValue>& pad_value = std::nullopt,
    TileReshapeMapMode reshape_map_mode = TileReshapeMapMode::CACHE,
    const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grid = std::nullopt,
    bool skip_padding_fill = false);

ttnn::Tensor reshape(
    const ttnn::Tensor& input_tensor,
    const ttnn::Shape& logical_input_shape,
    const ttnn::Shape& padded_input_shape,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config = std::nullopt,
    const std::optional<PadValue>& pad_value = std::nullopt,
    TileReshapeMapMode reshape_map_mode = TileReshapeMapMode::CACHE,
    const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grid = std::nullopt,
    bool skip_padding_fill = false);

ttnn::Tensor reshape(
    const ttnn::Tensor& input_tensor,
    ttsl::Span<const int32_t> shape_vector,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config = std::nullopt,
    const std::optional<PadValue>& pad_value = std::nullopt,
    TileReshapeMapMode reshape_map_mode = TileReshapeMapMode::CACHE,
    const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grid = std::nullopt,
    bool skip_padding_fill = false);

}  // namespace ttnn

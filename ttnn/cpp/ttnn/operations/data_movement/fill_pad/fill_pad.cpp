// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "fill_pad.hpp"
#include "device/fill_pad_device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/copy/typecast/typecast.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/operations/data_movement/reshape_view/reshape.hpp"
#include <utility>
#include <tt-metalium/utils/math.hpp>

namespace ttnn {

namespace {
// prim::fill_pad writes through the input buffer and returns that tensor, so the requested memory config
// never reaches the result. Honor it here instead of dropping it: move the filled tensor when the caller
// explicitly asked for a different config, and return the tensor untouched otherwise (same-config requests
// and omitted requests keep the current in-place aliasing).
Tensor move_to_requested_memory_config(const Tensor& tensor, const std::optional<MemoryConfig>& memory_config) {
    if (memory_config.has_value() &&
        !operations::data_movement::is_functionally_same_memory_config(tensor.memory_config(), *memory_config)) {
        return ttnn::to_memory_config(tensor, *memory_config, std::nullopt);
    }
    return tensor;
}
}  // namespace

Tensor fill_implicit_tile_padding(
    const Tensor& input_tensor,
    ttnn::PadValue fill_value,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    // if padded shape == logical shape for last 2 dims no padding should be present, and no fill pad is necessary
    uint32_t padded_height =
        tt::div_up(input_tensor.logical_shape()[-2], tt::constants::TILE_HEIGHT) * tt::constants::TILE_HEIGHT;
    uint32_t padded_width =
        tt::div_up(input_tensor.logical_shape()[-1], tt::constants::TILE_WIDTH) * tt::constants::TILE_WIDTH;
    if (padded_width == input_tensor.logical_shape()[-1] && padded_height == input_tensor.logical_shape()[-2]) {
        return move_to_requested_memory_config(input_tensor, memory_config);
    }
    auto mutable_input_tensor = input_tensor;
    auto output_memory_config = memory_config.value_or(input_tensor.memory_config());
    if (is_block_float(input_tensor.dtype())) {
        mutable_input_tensor =
            ttnn::typecast(mutable_input_tensor, DataType::BFLOAT16, std::nullopt, std::nullopt, sub_core_grids);
    }
    Tensor output_tensor;
    // if input_tensor is rank > 3, then we need to reshape it to rank 3 such that the last 2 dims are the same
    // Rank>3 interleaved tensors are collapsed to rank-3 before fill_pad. Sharded tensors keep
    // their rank so NdShardSpec stays aligned with logical_shape (reshard cannot collapse shard rank).
    if (mutable_input_tensor.logical_shape().rank() > 3 && !mutable_input_tensor.is_sharded()) {
        ttnn::Shape original_shape = mutable_input_tensor.logical_shape();

        uint32_t third_dim = 1;
        for (uint32_t i = 0; i < original_shape.rank() - 2; i++) {
            third_dim *= original_shape[i];
        }

        ttnn::Shape new_shape = ttnn::Shape{std::array<uint32_t, 3>{third_dim, original_shape[-2], original_shape[-1]}};
        // skip_padding_fill=true breaks a potential recursion: ttnn::reshape now calls fill_implicit_tile_padding
        // for tiled outputs, and this helper calls ttnn::reshape. The inner reshapes here should never touch
        // padding lanes (they are pure rank re-views), so opt out of the fill dispatch explicitly.
        auto reshaped_tensor = ttnn::reshape(
            mutable_input_tensor,
            new_shape,
            /*memory_config=*/std::nullopt,
            /*pad_value=*/std::nullopt,
            ttnn::TileReshapeMapMode::CACHE,
            sub_core_grids,
            /*skip_padding_fill=*/true);

        reshaped_tensor = ttnn::prim::fill_pad(reshaped_tensor, fill_value, output_memory_config, sub_core_grids);
        output_tensor = ttnn::reshape(
            reshaped_tensor,
            original_shape,
            /*memory_config=*/std::nullopt,
            /*pad_value=*/std::nullopt,
            ttnn::TileReshapeMapMode::CACHE,
            sub_core_grids,
            /*skip_padding_fill=*/true);
    } else {
        output_tensor = ttnn::prim::fill_pad(mutable_input_tensor, fill_value, output_memory_config, sub_core_grids);
    }
    // Block-float inputs were typecast to BFLOAT16 above for fill_pad; restore the original dtype on every
    // return path, including the rank>3 branch (previously the cast-back only fired on the rank<=3 path,
    // leaking BFLOAT16 for rank>3 block-float inputs).
    if (is_block_float(input_tensor.dtype())) {
        return move_to_requested_memory_config(
            ttnn::typecast(output_tensor, input_tensor.dtype(), std::nullopt, std::nullopt, sub_core_grids),
            memory_config);
    }
    return move_to_requested_memory_config(output_tensor, memory_config);
}

}  // namespace ttnn

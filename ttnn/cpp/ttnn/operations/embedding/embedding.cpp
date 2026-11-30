// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/embedding/embedding.hpp"

#include <utility>
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include "device/embedding_device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/operations/data_movement/unsqueeze/unsqueeze.hpp"
#include "ttnn/operations/data_movement/untilize/untilize_force.hpp"
#include <ttnn/operations/copy/typecast/typecast.hpp>

namespace ttnn {

ttnn::Tensor embedding(
    const Tensor& input_tensor,
    const Tensor& weight_arg,
    const std::optional<int>& pad_token,
    const std::optional<ttnn::Layout>& layout,
    ttnn::prim::EmbeddingsType embeddings_type,
    const std::optional<const DataType> dtype,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& optional_output_tensor,
    bool runtime_rows,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    if (pad_token.has_value()) {
        embeddings_type = ttnn::prim::EmbeddingsType::PADDED;
    }
    // A TILE weight is untilized before the lookup, which turns BFLOAT8_B into BFLOAT16: that is the dtype a
    // ROW_MAJOR output will actually have.
    const auto row_major_output_dtype = weight_arg.layout() == ttnn::TILE_LAYOUT
                                            ? operations::data_movement::untilize_output_dtype(weight_arg.dtype())
                                            : weight_arg.dtype();
    TT_FATAL(
        layout.value_or(weight_arg.layout()) == ttnn::TILE_LAYOUT || !dtype.has_value() ||
            dtype.value() == row_major_output_dtype,
        "Can only typecast output embeddings when producing TILE_LAYOUT output");
    // The device op checks these too, but only after the conversions below have run.
    if (sub_core_grids.has_value()) {
        TT_FATAL(sub_core_grids->num_cores() > 0, "Embedding sub_core_grids must not be empty");
        TT_FATAL(
            !input_tensor.is_sharded() && !weight_arg.is_sharded(),
            "Embedding with sub_core_grids does not support sharded inputs");
        TT_FATAL(
            !(memory_config.has_value() && memory_config->is_sharded()) &&
                !(optional_output_tensor.has_value() && optional_output_tensor->is_sharded()),
            "Embedding with sub_core_grids does not support a sharded output");
    }
    Tensor mutable_weight = weight_arg;

    if (mutable_weight.layout() == ttnn::TILE_LAYOUT) {
        // runtime_rows: untilize the interleaved table with the native multi-core program, which takes its
        // row count at runtime (the routed untilize may pick the shape-specific codegen program).
        mutable_weight =
            runtime_rows && !mutable_weight.is_sharded()
                ? ttnn::operations::data_movement::detail::untilize_force_native(
                      mutable_weight, std::nullopt, true, sub_core_grids, runtime_rows)
                : ttnn::to_layout(mutable_weight, ttnn::ROW_MAJOR_LAYOUT, std::nullopt, std::nullopt, sub_core_grids);
    }
    auto hidden_embedding_dim = mutable_weight.logical_shape()[-1];
    auto original_input_rank = input_tensor.logical_shape().rank();
    auto weight = ttnn::unsqueeze_to_4D(mutable_weight);

    // If indices tensor is 1 dimensional, batch size is 1
    auto batch_size = (input_tensor.logical_shape().rank() == 1) ? 1 : input_tensor.logical_shape()[0];
    auto sentence_size = input_tensor.logical_shape()[-1];
    auto embedding_input_tensor = input_tensor;
    if (input_tensor.layout() == ttnn::ROW_MAJOR_LAYOUT) {
        embedding_input_tensor = ttnn::reshape(
            input_tensor,
            ttnn::Shape({batch_size, 1, 1, sentence_size}),
            std::nullopt,
            std::nullopt,
            TileReshapeMapMode::CACHE,
            sub_core_grids);
    }

    // If layout is row major, OR if the input tensor is not a multiple of TILE_HEIGHT, then we cannot use tilized
    bool fused_tilized = false;
    if (embedding_input_tensor.padded_shape()[-1] % tt::constants::TILE_HEIGHT == 0 &&
        weight.padded_shape()[-1] % tt::constants::TILE_WIDTH == 0) {
        if (layout.has_value()) {
            if (layout.value() == ttnn::TILE_LAYOUT) {
                fused_tilized = true;
            }
        } else if (weight_arg.layout() == ttnn::TILE_LAYOUT) {
            fused_tilized = true;
        }
    }

    auto embeddings = ttnn::prim::embedding(
        embedding_input_tensor,
        weight,
        fused_tilized,
        embeddings_type,
        memory_config,
        pad_token,
        optional_output_tensor,
        runtime_rows,
        sub_core_grids);
    // Don't include batch_size if there was none
    const auto output_shape = original_input_rank == 1 ? Shape({sentence_size, hidden_embedding_dim})
                                                       : Shape({batch_size, sentence_size, hidden_embedding_dim});
    embeddings =
        ttnn::reshape(embeddings, output_shape, std::nullopt, std::nullopt, TileReshapeMapMode::CACHE, sub_core_grids);
    embeddings =
        ttnn::to_layout(embeddings, layout.value_or(weight_arg.layout()), std::nullopt, std::nullopt, sub_core_grids);
    if (embeddings.layout() == ttnn::TILE_LAYOUT && embeddings.dtype() != dtype.value_or(weight.dtype())) {
        embeddings =
            ttnn::typecast(embeddings, dtype.value_or(weight.dtype()), std::nullopt, std::nullopt, sub_core_grids);
    }
    return embeddings;
}

}  // namespace ttnn

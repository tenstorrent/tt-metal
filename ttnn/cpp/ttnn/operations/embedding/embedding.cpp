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
#include "ttnn/operations/core/to_memory_config/to_memory_config_op.hpp"
#include "ttnn/operations/data_movement/sharded/interleaved_to_sharded/interleaved_to_sharded.hpp"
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
    bool runtime_rows) {
    if (pad_token.has_value()) {
        embeddings_type = ttnn::prim::EmbeddingsType::PADDED;
    }
    const bool block_float_weight = tt::tt_metal::is_block_float(weight_arg.dtype());
    // Tiled block-float weights are expanded before the lookup.
    const auto row_major_output_dtype = block_float_weight ? DataType::BFLOAT16
                                        : weight_arg.layout() == ttnn::TILE_LAYOUT
                                            ? operations::data_movement::untilize_output_dtype(weight_arg.dtype())
                                            : weight_arg.dtype();
    TT_FATAL(
        layout.value_or(weight_arg.layout()) == ttnn::TILE_LAYOUT || !dtype.has_value() ||
            dtype.value() == row_major_output_dtype,
        "Can only typecast output embeddings when producing TILE_LAYOUT output");
    Tensor mutable_weight = weight_arg;

    // Block-float has no row-major form: untilize as bfloat16 and restore the caller's dtype at
    // the end (the restore below compares against weight_arg's dtype, not the untilized one).
    if (mutable_weight.layout() == ttnn::TILE_LAYOUT) {
        if (block_float_weight) {
            mutable_weight = ttnn::typecast(mutable_weight, DataType::BFLOAT16);
        }
        // runtime_rows: untilize the interleaved table with the native multi-core program, which takes its
        // row count at runtime (the routed untilize may pick the shape-specific codegen program).
        mutable_weight = runtime_rows && !mutable_weight.is_sharded()
                             ? ttnn::operations::data_movement::detail::untilize_force_native(
                                   mutable_weight, std::nullopt, true, std::nullopt, runtime_rows)
                             : ttnn::to_layout(mutable_weight, ttnn::ROW_MAJOR_LAYOUT);
    }
    auto hidden_embedding_dim = mutable_weight.logical_shape()[-1];
    auto original_input_rank = input_tensor.logical_shape().rank();
    auto weight = ttnn::unsqueeze_to_4D(mutable_weight);

    // If indices tensor is 1 dimensional, batch size is 1
    auto batch_size = (input_tensor.logical_shape().rank() == 1) ? 1 : input_tensor.logical_shape()[0];
    auto sentence_size = input_tensor.logical_shape()[-1];
    auto embedding_input_tensor = input_tensor;
    if (input_tensor.layout() == ttnn::ROW_MAJOR_LAYOUT) {
        embedding_input_tensor = ttnn::reshape(input_tensor, ttnn::Shape({batch_size, 1, 1, sentence_size}));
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

    // Tilized-indices writer pages whole rows; detour sub-row sharded outputs; row-major indices stay native.
    const auto requested_mem = optional_output_tensor.has_value()
                                   ? std::optional<MemoryConfig>(optional_output_tensor->memory_config())
                                   : memory_config;
    const bool rm_sharded_detour = requested_mem.has_value() && requested_mem->is_sharded() &&
                                   requested_mem->memory_layout() != TensorMemoryLayout::HEIGHT_SHARDED &&
                                   embedding_input_tensor.layout() == ttnn::TILE_LAYOUT;
    const std::optional<MemoryConfig> prim_mem =
        rm_sharded_detour
            ? std::optional<MemoryConfig>(MemoryConfig(TensorMemoryLayout::INTERLEAVED, requested_mem->buffer_type()))
            : memory_config;

    auto embeddings = ttnn::prim::embedding(
        embedding_input_tensor,
        weight,
        fused_tilized,
        embeddings_type,
        prim_mem,
        pad_token,
        rm_sharded_detour ? std::nullopt : optional_output_tensor,
        runtime_rows);
    // Don't include batch_size if there was none
    if (original_input_rank == 1) {
        embeddings = ttnn::reshape(embeddings, Shape({sentence_size, hidden_embedding_dim}));
    } else {
        embeddings = ttnn::reshape(embeddings, Shape({batch_size, sentence_size, hidden_embedding_dim}));
    }
    // The restore must compare against the caller's weight_arg dtype: block-float weights reach
    // RM as bfloat16, and weight (the untilized copy) reports bfloat16 for them.
    const auto output_layout = layout.value_or(weight_arg.layout());
    const auto output_dtype =
        dtype.value_or(output_layout == ttnn::TILE_LAYOUT && block_float_weight ? weight_arg.dtype() : weight.dtype());
    embeddings = ttnn::to_layout(
        embeddings,
        output_layout,
        output_layout == ttnn::TILE_LAYOUT && tt::tt_metal::is_block_float(output_dtype)
            ? std::optional<ttnn::DataType>(output_dtype)
            : std::nullopt);
    if (embeddings.layout() == ttnn::TILE_LAYOUT && embeddings.dtype() != output_dtype) {
        embeddings = ttnn::typecast(embeddings, output_dtype);
    }
    if (rm_sharded_detour) {
        if (optional_output_tensor.has_value()) {
            // interleaved_to_sharded requires the source layout to match the preallocated output's layout.
            if (embeddings.layout() != optional_output_tensor->layout()) {
                embeddings = ttnn::to_layout(embeddings, optional_output_tensor->layout());
            }
            embeddings = ttnn::interleaved_to_sharded(
                embeddings, *requested_mem, std::nullopt, std::nullopt, optional_output_tensor);
        } else {
            embeddings = ttnn::to_memory_config(embeddings, *requested_mem, std::nullopt);
        }
    }
    return embeddings;
}

}  // namespace ttnn

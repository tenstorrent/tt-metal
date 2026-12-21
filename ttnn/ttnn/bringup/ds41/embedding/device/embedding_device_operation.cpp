// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "embedding_device_operation.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

using namespace tt::constants;
using namespace std;
using namespace tt::tt_metal;

#define RISC_CORES_PER_TENSIX 2

namespace ttnn::prim::bringup::ds41 {

EmbeddingsDeviceOperation::program_factory_t EmbeddingsDeviceOperation::select_program_factory(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    if (operation_attributes.clamp_max.has_value()) {  // NC.9 server order
        return EmbeddingsServerOrderProgramFactory{};
    }
    TT_FATAL(
        tensor_args.input_tensor_arg.layout() == ttnn::ROW_MAJOR_LAYOUT,
        "embedding: ROW_MAJOR ids only (the tilized-indices program is not in this copy)");
    if (operation_attributes.tilized) {
        return EmbeddingsFusedProgramFactory{};
    }
    return EmbeddingsRMProgramFactory{};
}

void EmbeddingsDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto& a = tensor_args.input_tensor_arg;
    const auto& weights = tensor_args.weight_arg;

    TT_FATAL(
        weights.layout() == Layout::ROW_MAJOR, "Weights tensor layout must be ROW_MAJOR but got {}", weights.layout());
    TT_FATAL(a.dtype() == DataType::UINT32 or a.dtype() == DataType::BFLOAT16, "Input must be UINT32 or BFLOAT16");
    // PW.1: UINT8 rows (deepseek_v41_flash_d_p's 320 B bfloat4_b row records) on the ROW_MAJOR path: a byte copy
    TT_FATAL(
        weights.dtype() == DataType::BFLOAT16 || (weights.dtype() == DataType::UINT8 && !operation_attributes.tilized),
        "Weights tensor must have BFLOAT16 dtype (UINT8 only with a ROW_MAJOR output)");
    const uint32_t stride = operation_attributes.index_stride;
    TT_FATAL(stride >= 1, "embedding: index_stride must be >= 1");
    if (stride > 1) {  // PW.1 index stride
        TT_FATAL(
            !operation_attributes.tilized && !operation_attributes.clamp_max.has_value() &&
                operation_attributes.embeddings_type == EmbeddingsType::GENERIC && a.layout() == Layout::ROW_MAJOR &&
                a.dtype() == DataType::UINT32 && a.padded_shape()[0] == 1 &&
                !is_sharded(operation_attributes.output_mem_config.memory_layout()),
            "embedding index_stride: uint32 ROW_MAJOR ids of one batch, a GENERIC interleaved ROW_MAJOR output");
        TT_FATAL(
            a.padded_shape()[-1] % stride == 0,
            "embedding index_stride {}: the ids ({}) must be a multiple of it",
            stride,
            a.padded_shape()[-1]);
    }
    TT_FATAL(
        a.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
        "Embedding does not currently support sharded inputs");
    TT_FATAL(
        weights.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
        "Embedding does not currently support sharded weights");
    TT_FATAL(
        weights.padded_shape()[0] == 1 && weights.padded_shape()[1] == 1,
        "First two dimensions for the weights must be 1 but got {} and {}",
        weights.padded_shape()[0],
        weights.padded_shape()[1]);
    if (operation_attributes.tilized) {
        TT_FATAL(
            a.padded_shape()[-1] % TILE_HEIGHT == 0,
            "Input tensor width {} must be a multiple of tile height {} to have the output tensor tilized",
            a.padded_shape()[-1],
            TILE_HEIGHT);
        TT_FATAL(
            weights.padded_shape()[-1] % TILE_WIDTH == 0,
            "Number of columns in table {} must be factor of tile width {}",
            weights.padded_shape()[-1],
            TILE_WIDTH);
        if (is_sharded(operation_attributes.output_mem_config.memory_layout())) {
            const auto& shard_spec = operation_attributes.output_mem_config.shard_spec();
            TT_FATAL(shard_spec.has_value(), "Sharded memory config must have a shard spec");
            TT_FATAL(
                shard_spec->shape[0] > 0 && shard_spec->shape[1] > 0,
                "Shard shape must be non-zero, got [{}, {}]",
                shard_spec->shape[0],
                shard_spec->shape[1]);
            TT_FATAL(
                shard_spec->shape[0] % TILE_HEIGHT == 0,
                "Shard height {} must be a multiple of tile height {} to have the output tensor tilized",
                shard_spec->shape[0],
                TILE_HEIGHT);
            TT_FATAL(
                shard_spec->shape[1] % TILE_WIDTH == 0,
                "Shard width {} must be a multiple of tile width {} to have the output tensor tilized",
                shard_spec->shape[1],
                TILE_WIDTH);
            TT_FATAL(
                a.physical_volume() % shard_spec->shape[0] == 0,
                "Input tensor volume {} must be a multiple of shard height {}",
                a.physical_volume(),
                shard_spec->shape[0]);
            TT_FATAL(
                weights.padded_shape()[-1] % shard_spec->shape[1] == 0,
                "Number of columns in table {} must be factor of shard width {}",
                weights.padded_shape()[-1],
                shard_spec->shape[1]);
        }
    } else {
        if (is_sharded(operation_attributes.output_mem_config.memory_layout())) {
            TT_FATAL(
                operation_attributes.output_mem_config.memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED,
                "Embedding only supports height sharded Row Major outputs");
            TT_FATAL(
                operation_attributes.output_mem_config.is_l1(),
                "Embedding sharded Row Major output must be in L1: the reader writes rows straight into its own "
                "shard");
        }
    }
    if (tensor_args.keep.has_value()) {  // MK.1 keep: zero rows on the ROW_MAJOR program
        const auto& k = *tensor_args.keep;
        TT_FATAL(
            !operation_attributes.tilized && !operation_attributes.clamp_max.has_value() &&
                operation_attributes.embeddings_type == EmbeddingsType::GENERIC &&
                !is_sharded(operation_attributes.output_mem_config.memory_layout()),
            "embedding keep: a GENERIC interleaved ROW_MAJOR output");
        TT_FATAL(
            k.layout() == Layout::TILE && k.dtype() == DataType::BFLOAT16 &&
                k.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED && k.logical_shape()[-1] == 1,
            "embedding keep: a [.., R, 1] bfloat16 TILE interleaved column, got {} {} {}",
            k.logical_shape(),
            k.dtype(),
            k.layout());
        TT_FATAL(
            k.physical_volume() / k.padded_shape()[-1] >= weights.padded_shape()[-2],
            "embedding keep: {} rows for {} weight rows",
            k.physical_volume() / k.padded_shape()[-1],
            weights.padded_shape()[-2]);
    }
    if (operation_attributes.clamp_max.has_value()) {  // NC.9 server order
        const auto& mesh_shape = a.device()->shape();
        TT_FATAL(
            operation_attributes.tilized && a.layout() == Layout::ROW_MAJOR && a.dtype() == DataType::UINT32,
            "embedding server order: uint32 ROW_MAJOR ids, a TILE output");
        TT_FATAL(
            a.padded_shape()[0] == mesh_shape[0],
            "embedding server order: the ids of every mesh row ([SP, 1, W], SP {}), got {}",
            mesh_shape[0],
            a.padded_shape());
        TT_FATAL(
            operation_attributes.embeddings_type == EmbeddingsType::GENERIC,
            "embedding server order: GENERIC embeddings only");
        TT_FATAL(
            !is_sharded(operation_attributes.output_mem_config.memory_layout()),
            "embedding server order: an interleaved output");
    }
    if (a.layout() == Layout::ROW_MAJOR) {
        TT_FATAL(a.padded_shape()[1] == 1 && a.padded_shape()[2] == 1, "Only dim 0 && 3 for the input can be non 1");
    }
    switch (operation_attributes.embeddings_type) {
        case EmbeddingsType::PADDED:
            TT_FATAL(
                operation_attributes.pad_token.has_value(),
                "Pad token must be specified when PADDED Embeddings Type is specified");
            break;
        case EmbeddingsType::BINARY:
            TT_FATAL(
                weights.padded_shape()[-2] == 2, "Weight tensor must have 2 embeddings for BINARY Embeddings Type");
            break;
        default:
            TT_FATAL(
                !operation_attributes.pad_token.has_value(),
                "Pad token must not be specified when PADDED Embeddings Type is not specified");
    }
}

void EmbeddingsDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    validate_on_program_cache_miss(operation_attributes, tensor_args);
}

tt::tt_metal::TensorSpec EmbeddingsDeviceOperation::compute_output_specs(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args.input_tensor_arg;
    const auto& weight_tensor = tensor_args.weight_arg;
    auto num_output_embeddings = input_tensor.logical_shape()[-1] / operation_attributes.index_stride;
    // (NC.9 server order: every mesh row's ids in, the chip's own rows out)
    auto batch_num = operation_attributes.clamp_max.has_value() ? 1 : input_tensor.logical_shape()[0];
    auto num_embedding_dims = weight_tensor.logical_shape()[-1];

    ttnn::Shape output_shape({batch_num, 1, num_output_embeddings, num_embedding_dims});
    auto output_layout =
        (operation_attributes.tilized && input_tensor.layout() != Layout::TILE) ? Layout::TILE : Layout::ROW_MAJOR;
    if (tensor_args.optional_output_tensor.has_value()) {
        return tensor_args.optional_output_tensor->tensor_spec();
    }
    return tt::tt_metal::TensorSpec(
        output_shape,
        TensorLayout(weight_tensor.dtype(), PageConfig(output_layout), operation_attributes.output_mem_config));
}

Tensor EmbeddingsDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    if (tensor_args.optional_output_tensor.has_value()) {
        return *tensor_args.optional_output_tensor;
    }
    return create_device_tensor(
        compute_output_specs(operation_attributes, tensor_args), tensor_args.input_tensor_arg.device());
}

Tensor embedding(
    const Tensor& input_tensor_arg,
    const Tensor& weight_arg,
    bool tilized,
    EmbeddingsType embeddings_type,
    const std::optional<tt::tt_metal::MemoryConfig>& output_mem_config,
    const std::optional<uint32_t>& pad_token,
    const std::optional<Tensor>& optional_output_tensor,
    std::optional<tt::tt_metal::CoreCoord> max_grid,
    std::optional<uint32_t> clamp_max,
    uint32_t server_start,
    uint32_t server_valid,
    uint32_t index_stride,
    const std::optional<Tensor>& keep) {
    using OperationType = EmbeddingsDeviceOperation;
    auto memory_config = output_mem_config.value_or(input_tensor_arg.memory_config());
    auto operation_attributes = OperationType::operation_attributes_t{
        .output_mem_config = memory_config,
        .tilized = tilized,
        .embeddings_type = embeddings_type,
        .pad_token = pad_token,
        .max_grid = max_grid,
        .clamp_max = clamp_max,
        .server_start = server_start,
        .server_valid = server_valid,
        .index_stride = index_stride,
    };
    auto tensor_args = OperationType::tensor_args_t{
        .input_tensor_arg = input_tensor_arg,
        .weight_arg = weight_arg,
        .optional_output_tensor = optional_output_tensor,
        .keep = keep,
    };

    return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
}

}  // namespace ttnn::prim::bringup::ds41

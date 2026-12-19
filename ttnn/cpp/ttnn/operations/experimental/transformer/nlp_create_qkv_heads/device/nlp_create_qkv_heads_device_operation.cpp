// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "nlp_create_qkv_heads_device_operation.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

#include <array>
#include <utility>

#include <tt-metalium/utils/work_split.hpp>
#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/operations/common/hash_without_rows.hpp"

namespace ttnn::operations::experimental::transformer {
namespace {
namespace CMAKE_UNIQUE_NAMESPACE {
// Runtime rows apply to interleaved Q only; a sharded Q keeps the sharded factory.
bool runtime_rows_selected(
    const NlpCreateHeadsDeviceOperation::operation_attributes_t& operation_attributes,
    const NlpCreateHeadsDeviceOperation::tensor_args_t& tensor_args) {
    return operation_attributes.runtime_rows && !tensor_args.input_tensor_q.is_sharded();
}

void validate_q_head_split(
    const NlpCreateHeadsDeviceOperation::operation_attributes_t& operation_attributes,
    const NlpCreateHeadsDeviceOperation::tensor_args_t& tensor_args) {
    using namespace tt::constants;
    const auto& input_tensor = tensor_args.input_tensor_q;
    if (operation_attributes.q_head_split.has_value()) {
        const auto split = operation_attributes.q_head_split.value();
        TT_FATAL(!input_tensor.is_sharded(), "Q head split requires interleaved input");
        const auto tile_shape = input_tensor.tensor_spec().tile().get_tile_shape();
        TT_FATAL(tile_shape[0] == TILE_HEIGHT && tile_shape[1] == TILE_WIDTH, "Q head split requires standard tiles");
        TT_FATAL(
            operation_attributes.num_kv_heads == 0 && !tensor_args.input_tensor_kv.has_value() &&
                !operation_attributes.transpose_k_heads && !operation_attributes.kv_tied,
            "Q head split supports Q-only head creation");
        TT_FATAL(
            split > 0 && split < operation_attributes.head_dim && split % TILE_WIDTH == 0 &&
                operation_attributes.head_dim % TILE_WIDTH == 0,
            "Q head split requires two nonempty tile-aligned channel regions");
        TT_FATAL(tensor_args.optional_output_tensors.empty(), "Q head split does not accept preallocated outputs");
    }
}
}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

// Generic NLP CreateHeads op
void NlpCreateHeadsDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    using namespace tt::constants;
    const auto& input_tensor = tensor_args.input_tensor_q;
    const auto input_shape = input_tensor.padded_shape();

    // NOTE: Checks for head_dim and shape[3] is done in nlp_create_qkv_heads because it's needed to infer head_dim
    TT_FATAL(
        input_tensor.storage_type() == StorageType::DEVICE,
        "Operands to TM need to be on device! {}",
        input_tensor.storage_type());
    TT_FATAL(input_tensor.is_allocated(), "Operands to TM need to be allocated in buffers on device!");
    TT_FATAL(
        input_tensor.dtype() == tt::tt_metal::DataType::FLOAT32 ||
            input_tensor.dtype() == tt::tt_metal::DataType::BFLOAT16 ||
            input_tensor.dtype() == tt::tt_metal::DataType::BFLOAT8_B,
        "Unsupported data format");
    TT_FATAL(
        input_tensor.layout() == Layout::TILE, "Input tensor layout must be TILE but got {}", input_tensor.layout());

    TT_FATAL(input_shape[2] % TILE_HEIGHT == 0, "Unsupported input height {} is not tile aligned", input_shape[2]);
    TT_FATAL(input_shape[1] == 1, "Unsupported input sequence length {} is not equal to 1", input_shape[1]);

    CMAKE_UNIQUE_NAMESPACE::validate_q_head_split(operation_attributes, tensor_args);
    if (tensor_args.optional_output_tensors.size() == 3) {
        // The output shapes do not depend on the memory config. Build the expected specs with an interleaved one so a
        // sharded config that only fits the caller's own outputs cannot fail here.
        auto expected_attributes = operation_attributes;
        expected_attributes.output_mem_config = tt::tt_metal::MemoryConfig{};
        auto args_without_outputs = tensor_args;
        args_without_outputs.optional_output_tensors.clear();
        const auto [q_spec, k_spec, v_spec] = compute_output_specs(expected_attributes, args_without_outputs);
        const std::array<std::pair<const char*, ttnn::Shape>, 3> expected{
            {{"Q", q_spec.logical_shape()}, {"K", k_spec.logical_shape()}, {"V", v_spec.logical_shape()}}};
        for (size_t i = 0; i < expected.size(); ++i) {
            const auto& output = tensor_args.optional_output_tensors.at(i);
            TT_FATAL(output.has_value(), "Preallocated {} output is missing", expected[i].first);
            TT_FATAL(
                output->logical_shape() == expected[i].second,
                "Preallocated {} output shape {} must be {}",
                expected[i].first,
                output->logical_shape(),
                expected[i].second);
        }
    }
    if (operation_attributes.kv_tied) {
        // Every path reaches V from K's own columns rather than the section after them: the
        // interleaved reader rewinds its running tile id, and the sharded path points the writer's
        // V base address at K's. transpose_k_heads only selects which CB K lands in, so it is
        // orthogonal to both.
        const uint32_t num_q_heads = operation_attributes.num_q_heads;
        const uint32_t num_kv_heads = operation_attributes.num_kv_heads;
        const uint32_t head_dim = operation_attributes.head_dim;
        if (tensor_args.input_tensor_kv.has_value()) {
            // The single K/V section lives in the KV tensor, so this one carries Q alone.
            TT_FATAL(
                input_shape[3] == num_q_heads * head_dim,
                "kv_tied input width ({}) must be num_q_heads {} * head_dim {} when a KV tensor is given",
                input_shape[3],
                num_q_heads,
                head_dim);
            const auto kv_shape = tensor_args.input_tensor_kv.value().padded_shape();
            TT_FATAL(
                kv_shape[3] == num_kv_heads * head_dim,
                "kv_tied KV width ({}) must be num_kv_heads {} * head_dim {} -- one K/V section, not two",
                kv_shape[3],
                num_kv_heads,
                head_dim);
        } else {
            TT_FATAL(
                input_shape[3] == (num_q_heads + num_kv_heads) * head_dim,
                "kv_tied input width ({}) must be (num_q_heads {} + num_kv_heads {}) * head_dim {}",
                input_shape[3],
                num_q_heads,
                num_kv_heads,
                head_dim);
        }
    }
    if (input_tensor.is_sharded()) {
        TT_FATAL(
            input_tensor.shard_spec().value().shape[0] ==
                input_tensor.physical_volume() / input_tensor.padded_shape()[-1],
            "Shard spec shape[0] ({}) must equal physical volume / padded shape[-1] ({})",
            input_tensor.shard_spec().value().shape[0],
            input_tensor.physical_volume() / input_tensor.padded_shape()[-1]);
        TT_FATAL(
            operation_attributes.output_mem_config.is_sharded() &&
                operation_attributes.output_mem_config.memory_layout() != TensorMemoryLayout::WIDTH_SHARDED,
            "Output memory config must be sharded and not WIDTH_SHARDED but got memory_layout: {}",
            operation_attributes.output_mem_config.memory_layout());
        TT_FATAL(
            input_tensor.shard_spec().value().orientation == ShardOrientation::ROW_MAJOR,
            "Input tensor shard orientation must be ROW_MAJOR but got {}",
            input_tensor.shard_spec().value().orientation);
        auto core_grid = input_tensor.device()->compute_with_storage_grid_size();
        uint32_t num_cores = core_grid.x * core_grid.y;
        // 1 Head Per Core Max for now
        TT_FATAL(
            operation_attributes.num_q_heads <= num_cores,
            "Number of Q heads ({}) must be <= number of cores ({})",
            operation_attributes.num_q_heads,
            num_cores);
        TT_FATAL(
            operation_attributes.num_kv_heads <= num_cores,
            "Number of KV heads ({}) must be <= number of cores ({})",
            operation_attributes.num_kv_heads,
            num_cores);
        TT_FATAL(
            operation_attributes.num_kv_heads > 0 &&
                operation_attributes.num_q_heads >= operation_attributes.num_kv_heads,
            "Number of Q heads ({}) must be >= number of KV heads ({}), which must be greater than 0",
            operation_attributes.num_q_heads,
            operation_attributes.num_kv_heads);
        TT_FATAL(
            operation_attributes.num_q_heads % input_tensor.shard_spec().value().num_cores() == 0,
            "Number of Q heads ({}) must be divisible by number of cores ({})",
            operation_attributes.num_q_heads,
            input_tensor.shard_spec().value().num_cores());
        if (tensor_args.input_tensor_kv.has_value()) {
            TT_FATAL(tensor_args.input_tensor_kv.value().is_sharded(), "Input tensor KV must be sharded");
            TT_FATAL(
                input_tensor.shard_spec().value().grid == tensor_args.input_tensor_kv.value().shard_spec().value().grid,
                "Input tensor and KV tensor must have the same shard grid");
            TT_FATAL(
                input_tensor.shard_spec().value().orientation ==
                    tensor_args.input_tensor_kv.value().shard_spec().value().orientation,
                "Input tensor and KV tensor must have the same shard orientation");
            TT_FATAL(
                input_tensor.shard_spec().value().shape[1] ==
                    (operation_attributes.num_q_heads / operation_attributes.num_kv_heads) *
                        operation_attributes.head_dim,
                "Shard spec shape[1] ({}) must equal (num_q_heads / num_kv_heads) * head_dim ({})",
                input_tensor.shard_spec().value().shape[1],
                (operation_attributes.num_q_heads / operation_attributes.num_kv_heads) * operation_attributes.head_dim);
        } else {
            TT_FATAL(
                operation_attributes.num_kv_heads % input_tensor.shard_spec().value().num_cores() == 0,
                "Number of KV heads ({}) must be divisible by number of cores ({})",
                operation_attributes.num_kv_heads,
                input_tensor.shard_spec().value().num_cores());
            // One K/V section per core when tied, two otherwise.
            const uint32_t kv_sections = operation_attributes.kv_tied ? 1 : 2;
            TT_FATAL(
                input_tensor.shard_spec().value().shape[1] ==
                    (operation_attributes.num_q_heads / operation_attributes.num_kv_heads + kv_sections) *
                        operation_attributes.head_dim,
                "Shard spec shape[1] ({}) must equal (num_q_heads / num_kv_heads + {}) * head_dim ({})",
                input_tensor.shard_spec().value().shape[1],
                kv_sections,
                (operation_attributes.num_q_heads / operation_attributes.num_kv_heads + kv_sections) *
                    operation_attributes.head_dim);
        }
        TT_FATAL(!operation_attributes.transpose_k_heads, "Transpose K heads must be false");
    } else {
        TT_FATAL(
            operation_attributes.output_mem_config.memory_layout() == TensorMemoryLayout::INTERLEAVED,
            "Output memory config layout must be INTERLEAVED but got {}",
            operation_attributes.output_mem_config.memory_layout());
    }

    if (tensor_args.input_tensor_kv.has_value()) {
        const auto& input_tensor_kv = tensor_args.input_tensor_kv.value();
        const auto input_shape_kv = input_tensor_kv.padded_shape();

        TT_FATAL(input_tensor_kv.storage_type() == StorageType::DEVICE, "Operands to TM need to be on device!");
        TT_FATAL(input_tensor_kv.is_allocated(), "Operands to TM need to be allocated in buffers on device!");
        TT_FATAL(input_tensor_kv.dtype() == input_tensor.dtype(), "KV tensor dtype must be same as Q tensor dtype!");
        TT_FATAL(
            input_tensor_kv.layout() == Layout::TILE,
            "Input tensor KV layout must be TILE but got {}",
            input_tensor_kv.layout());

        TT_FATAL(input_shape_kv[0] == input_shape[0], "KV tensor batch dim must be same as Q tensor batch!");
        TT_FATAL(input_shape_kv[1] == 1, "Unsupported input shape {} is not equal to 1", input_shape_kv[1]);
        TT_FATAL(input_shape_kv[2] == input_shape[2], "KV tensor seq_len dim must be same as Q tensor seq_len!");
        if (input_tensor_kv.is_sharded()) {
            TT_FATAL(input_tensor.is_sharded(), "Input tensor must be sharded when KV tensor is sharded");
            TT_FATAL(
                input_tensor_kv.shard_spec().value().shape[0] ==
                    input_tensor_kv.physical_volume() / input_tensor_kv.padded_shape()[-1],
                "KV tensor shard spec shape[0] ({}) must equal physical volume / padded shape[-1] ({})",
                input_tensor_kv.shard_spec().value().shape[0],
                input_tensor_kv.physical_volume() / input_tensor_kv.padded_shape()[-1]);
            TT_FATAL(
                input_tensor_kv.shard_spec().value().orientation == ShardOrientation::ROW_MAJOR,
                "KV tensor shard orientation must be ROW_MAJOR but got {}",
                input_tensor_kv.shard_spec().value().orientation);
            // One K/V section per core when tied, two otherwise.
            const uint32_t kv_sections = operation_attributes.kv_tied ? 1 : 2;
            TT_FATAL(
                input_tensor_kv.shard_spec().value().shape[1] == kv_sections * operation_attributes.head_dim,
                "KV tensor shard spec shape[1] ({}) must equal {} * head_dim ({})",
                input_tensor_kv.shard_spec().value().shape[1],
                kv_sections,
                kv_sections * operation_attributes.head_dim);
            TT_FATAL(
                operation_attributes.num_kv_heads % input_tensor_kv.shard_spec().value().num_cores() == 0,
                "Number of KV heads ({}) must be divisible by KV tensor number of cores ({})",
                operation_attributes.num_kv_heads,
                input_tensor_kv.shard_spec().value().num_cores());
        }
    }
}

void NlpCreateHeadsDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    if (!CMAKE_UNIQUE_NAMESPACE::runtime_rows_selected(operation_attributes, tensor_args)) {
        return;
    }
    using namespace tt::constants;
    const auto& input_shape = tensor_args.input_tensor_q.padded_shape();
    TT_FATAL(input_shape[2] % TILE_HEIGHT == 0, "Unsupported input height {} is not tile aligned", input_shape[2]);
    TT_FATAL(input_shape[1] == 1, "Unsupported input sequence length {} is not equal to 1", input_shape[1]);
    if (tensor_args.input_tensor_kv.has_value()) {
        const auto& kv_shape = tensor_args.input_tensor_kv->padded_shape();
        TT_FATAL(
            kv_shape[0] == input_shape[0] && kv_shape[1] == 1 && kv_shape[2] == input_shape[2],
            "KV tensor shape {} must match the Q tensor shape {} outside the width",
            kv_shape,
            input_shape);
    }
    if (tensor_args.optional_output_tensors.size() == 3) {
        const auto& outputs = tensor_args.optional_output_tensors;
        const uint32_t k_rows_dim = operation_attributes.transpose_k_heads ? 3 : 2;
        TT_FATAL(
            outputs.at(0)->padded_shape()[2] == input_shape[2] &&
                outputs.at(1)->padded_shape()[k_rows_dim] == input_shape[2] &&
                outputs.at(2)->padded_shape()[2] == input_shape[2],
            "Preallocated outputs must have {} rows",
            input_shape[2]);
    }
}

ttsl::hash::hash_t NlpCreateHeadsDeviceOperation::compute_program_hash(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    if (!CMAKE_UNIQUE_NAMESPACE::runtime_rows_selected(operation_attributes, tensor_args)) {
        return ttsl::hash::hash_objects_with_default_seed(operation_attributes, tensor_args);
    }
    using ttnn::operations::common::hash_spec_without_rows;
    auto hash = tt::tt_metal::operation::hash_operation<NlpCreateHeadsDeviceOperation>(
        operation_attributes.num_q_heads,
        operation_attributes.num_kv_heads,
        operation_attributes.head_dim,
        operation_attributes.transpose_k_heads,
        operation_attributes.kv_tied,
        operation_attributes.output_mem_config,
        operation_attributes.q_head_split,
        operation_attributes.runtime_rows,
        hash_spec_without_rows(tensor_args.input_tensor_q),
        hash_spec_without_rows(tensor_args.input_tensor_kv),
        tensor_args.optional_output_tensors.size());
    for (std::size_t i = 0; i < tensor_args.optional_output_tensors.size(); ++i) {
        // A transposed K output is [B, Hkv, D, S]: its rows (the sequence) sit in the last dim.
        const int rows_dim = (i == 1 && operation_attributes.transpose_k_heads) ? -1 : -2;
        hash = ttsl::hash::hash_objects(hash, hash_spec_without_rows(tensor_args.optional_output_tensors[i], rows_dim));
    }
    return hash;
}

NlpCreateHeadsDeviceOperation::spec_return_value_t NlpCreateHeadsDeviceOperation::compute_output_specs(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    CMAKE_UNIQUE_NAMESPACE::validate_q_head_split(operation_attributes, tensor_args);
    using namespace tt::constants;
    if (tensor_args.optional_output_tensors.size() == 3) {
        const auto& output_tensors = tensor_args.optional_output_tensors;
        return {
            output_tensors.at(0)->tensor_spec(),
            output_tensors.at(1)->tensor_spec(),
            output_tensors.at(2)->tensor_spec()};
    }

    const auto& input_tensor = tensor_args.input_tensor_q;
    const auto input_shape = input_tensor.logical_shape();

    auto sequence_length = input_shape[2];
    auto head_dim = operation_attributes.head_dim;

    if (head_dim % TILE_WIDTH != 0) {
        head_dim = (head_dim / TILE_WIDTH + 1) * TILE_WIDTH;
    }

    const auto split = operation_attributes.q_head_split;
    const Shape q_output_shape(
        {input_shape[0], operation_attributes.num_q_heads, sequence_length, split.value_or(head_dim)});
    const Shape v_output_shape({input_shape[0], operation_attributes.num_kv_heads, sequence_length, head_dim});
    const Shape k_output_shape =
        split.has_value()
            ? Shape({input_shape[0], operation_attributes.num_q_heads, sequence_length, head_dim - split.value()})
        : operation_attributes.transpose_k_heads
            ? Shape({input_shape[0], operation_attributes.num_kv_heads, head_dim, sequence_length})
            : v_output_shape;

    if (operation_attributes.output_mem_config.is_sharded()) {
        auto core_grid = input_tensor.device()->compute_with_storage_grid_size();
        auto q_shard_grid = tt::tt_metal::num_cores_to_corerangeset(operation_attributes.num_q_heads, core_grid, true);
        tt::tt_metal::ShardSpec q_shard_spec{q_shard_grid, {TILE_HEIGHT, operation_attributes.head_dim}};
        auto q_mem_config = tt::tt_metal::MemoryConfig(
            operation_attributes.output_mem_config.memory_layout(),
            operation_attributes.output_mem_config.buffer_type(),
            q_shard_spec);
        auto kv_shard_grid =
            tt::tt_metal::num_cores_to_corerangeset(operation_attributes.num_kv_heads, core_grid, true);
        tt::tt_metal::ShardSpec kv_shard_spec{kv_shard_grid, {TILE_HEIGHT, operation_attributes.head_dim}};
        auto kv_mem_config = tt::tt_metal::MemoryConfig(
            operation_attributes.output_mem_config.memory_layout(),
            operation_attributes.output_mem_config.buffer_type(),
            kv_shard_spec);
        return {
            tt::tt_metal::TensorSpec(
                q_output_shape,
                tt::tt_metal::TensorLayout(
                    input_tensor.dtype(), tt::tt_metal::PageConfig(input_tensor.layout()), q_mem_config)),
            tt::tt_metal::TensorSpec(
                k_output_shape,
                tt::tt_metal::TensorLayout(
                    input_tensor.dtype(), tt::tt_metal::PageConfig(input_tensor.layout()), kv_mem_config)),
            tt::tt_metal::TensorSpec(
                v_output_shape,
                tt::tt_metal::TensorLayout(
                    input_tensor.dtype(), tt::tt_metal::PageConfig(input_tensor.layout()), kv_mem_config))};
    }

    return {
        tt::tt_metal::TensorSpec(
            q_output_shape,
            tt::tt_metal::TensorLayout(
                input_tensor.dtype(), tt::tt_metal::PageConfig(Layout::TILE), operation_attributes.output_mem_config)),
        tt::tt_metal::TensorSpec(
            k_output_shape,
            tt::tt_metal::TensorLayout(
                input_tensor.dtype(), tt::tt_metal::PageConfig(Layout::TILE), operation_attributes.output_mem_config)),
        tt::tt_metal::TensorSpec(
            v_output_shape,
            tt::tt_metal::TensorLayout(
                input_tensor.dtype(), tt::tt_metal::PageConfig(Layout::TILE), operation_attributes.output_mem_config))};
}

NlpCreateHeadsDeviceOperation::tensor_return_value_t NlpCreateHeadsDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    using namespace tt::constants;
    const auto& input_tensor = tensor_args.input_tensor_q;
    if (tensor_args.optional_output_tensors.size() == 3) {
        const auto& output_tensors = tensor_args.optional_output_tensors;
        return {output_tensors.at(0).value(), output_tensors.at(1).value(), output_tensors.at(2).value()};
    }
    auto output_specs = compute_output_specs(operation_attributes, tensor_args);
    return {
        create_device_tensor(std::get<0>(output_specs), input_tensor.device()),
        create_device_tensor(std::get<1>(output_specs), input_tensor.device()),
        create_device_tensor(std::get<2>(output_specs), input_tensor.device()),
    };
}

NlpCreateHeadsDeviceOperation::program_factory_t NlpCreateHeadsDeviceOperation::select_program_factory(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args.input_tensor_q;
    if (input_tensor.is_sharded()) {
        return Sharded{};
    }
    if (operation_attributes.runtime_rows) {
        return InterleavedRuntimeRows{};
    }
    return Interleaved{};
}

}  // namespace ttnn::operations::experimental::transformer

namespace ttnn::prim {

std::tuple<Tensor, Tensor, Tensor> nlp_create_qkv_heads(
    const Tensor& input_tensor_q,
    const std::optional<Tensor>& input_tensor_kv,
    uint32_t num_q_heads,
    std::optional<uint32_t> num_kv_heads,
    uint32_t head_dim,
    bool transpose_k_heads,
    bool kv_tied,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<std::vector<std::optional<Tensor>>>& optional_output_tensors,
    std::optional<uint32_t> q_head_split,
    bool runtime_rows) {
    using OperationType = ttnn::operations::experimental::transformer::NlpCreateHeadsDeviceOperation;

    auto operation_attributes = OperationType::operation_attributes_t{
        .num_q_heads = num_q_heads,
        .num_kv_heads = num_kv_heads.value_or(num_q_heads),
        .head_dim = head_dim,
        .transpose_k_heads = transpose_k_heads,
        .kv_tied = kv_tied,
        .output_mem_config = memory_config.value_or(input_tensor_q.memory_config()),
        .q_head_split = q_head_split,
        .runtime_rows = runtime_rows};
    auto tensor_args = OperationType::tensor_args_t{
        .input_tensor_q = input_tensor_q,
        .input_tensor_kv = input_tensor_kv,
        .optional_output_tensors = optional_output_tensors.value_or(std::vector<std::optional<Tensor>>{})};

    return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
}

}  // namespace ttnn::prim

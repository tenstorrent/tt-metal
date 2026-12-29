// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "moe_grouped_topk_device_operation.hpp"
#include <limits>

#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::moe_grouped_topk {

namespace {

void validate_labels_row(
    const MoeGroupedTopkDeviceOperation::operation_attributes_t& attributes,
    const MoeGroupedTopkDeviceOperation::tensor_args_t& tensor_args) {
    if (!tensor_args.expert_labels.has_value()) {
        return;
    }
    const auto& labels = *tensor_args.expert_labels;
    const auto rows = static_cast<uint32_t>(labels.logical_volume() / labels.logical_shape()[-1]);
    TT_FATAL(
        attributes.labels_row + attributes.label_slices <= rows,
        "labels_row {} + label_slices {} is outside the {} label rows",
        attributes.labels_row,
        attributes.label_slices,
        rows);
}

}  // namespace

void MoeGroupedTopkDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    validate_labels_row(attributes, tensor_args);
}

void MoeGroupedTopkDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    const auto& scores = tensor_args.scores;
    const auto& bias = tensor_args.bias;
    const auto& padding_config = tensor_args.padding_config;
    const auto& biased_scores = tensor_args.biased_scores;

    TT_FATAL(
        attributes.weights_layout == tt::tt_metal::Layout::TILE ||
            attributes.weights_layout == tt::tt_metal::Layout::ROW_MAJOR,
        "weights_layout must be TILE or ROW_MAJOR");
    if (attributes.weights_layout == tt::tt_metal::Layout::ROW_MAJOR) {
        TT_FATAL(!attributes.output_mem_config.is_sharded(), "ROW_MAJOR weights require interleaved output memory");
        TT_FATAL(attributes.n_activated_experts <= 32, "ROW_MAJOR weights support at most 32 activated experts");
    }
    TT_FATAL(
        attributes.indices_layout == tt::tt_metal::Layout::TILE ||
            attributes.indices_layout == tt::tt_metal::Layout::ROW_MAJOR,
        "indices_layout must be TILE or ROW_MAJOR");
    if (attributes.indices_layout == tt::tt_metal::Layout::ROW_MAJOR) {
        TT_FATAL(!attributes.output_mem_config.is_sharded(), "ROW_MAJOR indices require interleaved output memory");
        TT_FATAL(attributes.n_activated_experts <= 32, "ROW_MAJOR indices support at most 32 activated experts");
    }

    TT_FATAL(scores.storage_type() == ttnn::StorageType::DEVICE, "Scores tensor must be on device");
    TT_FATAL(bias.storage_type() == ttnn::StorageType::DEVICE, "Bias tensor must be on device");
    TT_FATAL(scores.is_allocated(), "Scores tensor must be allocated");
    TT_FATAL(bias.is_allocated(), "Bias tensor must be allocated");

    // Inputs may be FLOAT32 or BFLOAT16: the op computes internally in fp32 for precision and the
    // unpacker upcasts bf16 tiles for free.
    TT_FATAL(
        scores.dtype() == tt::tt_metal::DataType::FLOAT32 || scores.dtype() == tt::tt_metal::DataType::BFLOAT16,
        "Scores tensor must be FLOAT32 or BFLOAT16");
    TT_FATAL(scores.layout() == tt::tt_metal::Layout::TILE, "Scores tensor must be TILE layout");
    TT_FATAL(
        bias.dtype() == tt::tt_metal::DataType::FLOAT32 || bias.dtype() == tt::tt_metal::DataType::BFLOAT16,
        "Bias tensor must be FLOAT32 or BFLOAT16");
    TT_FATAL(bias.layout() == tt::tt_metal::Layout::TILE, "Bias tensor must be TILE layout");
    TT_FATAL(scores.logical_shape() == bias.logical_shape(), "Scores and bias must have the same shape");

    // Optional per-device [num_real_tokens, pad_side] config used to sentinel-mark padded token rows.
    if (padding_config.has_value()) {
        TT_FATAL(
            padding_config->storage_type() == ttnn::StorageType::DEVICE, "Padding config tensor must be on device");
        TT_FATAL(padding_config->is_allocated(), "Padding config tensor must be allocated");
        TT_FATAL(padding_config->dtype() == tt::tt_metal::DataType::UINT32, "Padding config tensor must be UINT32");
        TT_FATAL(
            padding_config->layout() == tt::tt_metal::Layout::ROW_MAJOR,
            "Padding config tensor must be ROW_MAJOR layout");
        TT_FATAL(
            padding_config->logical_shape()[-1] >= 2,
            "Padding config tensor must contain at least [num_real_tokens, pad_side]");
    }

    // Test-only optional debug output holding the full-width biased scores (same shape/precision as the
    // fp32 compute pipeline). Must be a device-allocated FLOAT32 TILE tensor matching the scores shape.
    if (biased_scores.has_value()) {
        TT_FATAL(biased_scores->storage_type() == ttnn::StorageType::DEVICE, "biased_scores tensor must be on device");
        TT_FATAL(biased_scores->is_allocated(), "biased_scores tensor must be allocated");
        TT_FATAL(biased_scores->dtype() == tt::tt_metal::DataType::FLOAT32, "biased_scores tensor must be FLOAT32");
        TT_FATAL(biased_scores->layout() == tt::tt_metal::Layout::TILE, "biased_scores tensor must be TILE layout");
        TT_FATAL(
            biased_scores->logical_shape() == scores.logical_shape(),
            "biased_scores tensor must have the same shape as scores");
        TT_FATAL(
            biased_scores->padded_shape() == scores.padded_shape(),
            "biased_scores tensor must have the same padded shape as scores");
        const auto& biased_tile = biased_scores->tensor_spec().page_config().get_tile();
        const auto& scores_tile = scores.tensor_spec().page_config().get_tile();
        TT_FATAL(
            biased_tile.get_width() == scores_tile.get_width() && biased_tile.get_height() == scores_tile.get_height(),
            "biased_scores tensor must have the same tile geometry as scores");
    }

    const uint32_t experts = scores.logical_shape()[-1];

    TT_FATAL(
        attributes.sentinel <= std::numeric_limits<uint16_t>::max(),
        "sentinel {} does not fit the UINT16 indices",
        attributes.sentinel);
    TT_FATAL(attributes.label_slices >= 1, "label_slices must be at least 1, got {}", attributes.label_slices);

    // Optional label table, label_slices rows per layer.
    if (tensor_args.expert_labels.has_value()) {
        const auto& labels = *tensor_args.expert_labels;
        TT_FATAL(labels.storage_type() == ttnn::StorageType::DEVICE, "expert_labels tensor must be on device");
        TT_FATAL(labels.is_allocated(), "expert_labels tensor must be allocated");
        TT_FATAL(labels.dtype() == tt::tt_metal::DataType::UINT32, "expert_labels tensor must be UINT32");
        TT_FATAL(labels.layout() == tt::tt_metal::Layout::ROW_MAJOR, "expert_labels tensor must be ROW_MAJOR layout");
        TT_FATAL(!labels.memory_config().is_sharded(), "expert_labels tensor must be interleaved");
        TT_FATAL(
            labels.logical_shape()[-1] == experts,
            "expert_labels rows must hold one label per expert ({}), got {}",
            experts,
            labels.logical_shape()[-1]);
        validate_labels_row(attributes, tensor_args);
    }

    if (attributes.n_groups == 1) {
        // Single expert group: grouped routing collapses to a plain top-k over all experts.
        // topk_groups / summed_experts_per_group are unused by the kernel on this path. The expert
        // count is variable (any tile-aligned width, e.g. Kimi's 384), not hardcoded to DeepSeek.
        TT_FATAL(experts % 32 == 0, "Number of experts must be a multiple of the tile width (32). Got {}", experts);
        TT_FATAL(attributes.n_activated_experts > 0, "n_activated_experts must be > 0");
        TT_FATAL(
            attributes.n_activated_experts <= 64,
            "n_activated_experts must be <= 64 (topk limit). Got {}",
            attributes.n_activated_experts);
        TT_FATAL(
            attributes.n_activated_experts <= experts,
            "n_activated_experts ({}) must be <= experts ({})",
            attributes.n_activated_experts,
            experts);
        return;
    }

    // Grouped path (e.g. DeepSeek). Group routing currently assumes one tile (32 experts) per group.
    TT_FATAL(
        attributes.summed_experts_per_group == 2,
        "summed_experts_per_group must be 2 at the moment. Got {}",
        attributes.summed_experts_per_group);

    TT_FATAL(attributes.n_groups == 8, "n_groups must be 8 at the moment. Got {}", attributes.n_groups);
    TT_FATAL(attributes.topk_groups == 4, "topk_groups must be 4 at the moment. Got {}", attributes.topk_groups);

    TT_FATAL(experts == 256, "Experts must be 256. Got {}", experts);

    TT_FATAL(
        attributes.n_activated_experts == 8,
        "n_activated_experts must be 8 at the moment. Got {}",
        attributes.n_activated_experts);
}

MoeGroupedTopkDeviceOperation::spec_return_value_t MoeGroupedTopkDeviceOperation::compute_output_specs(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    const auto& scores = tensor_args.scores;
    auto shape = scores.logical_shape();

    auto output_shape = shape;
    output_shape[-1] = attributes.n_activated_experts;

    return std::array<tt::tt_metal::TensorSpec, 2>{
        tt::tt_metal::TensorSpec(
            output_shape,
            tt::tt_metal::TensorLayout(
                tt::tt_metal::DataType::BFLOAT16,
                tt::tt_metal::PageConfig(attributes.weights_layout),
                attributes.output_mem_config)),
        tt::tt_metal::TensorSpec(
            output_shape,
            tt::tt_metal::TensorLayout(
                tt::tt_metal::DataType::UINT16,
                tt::tt_metal::PageConfig(attributes.indices_layout),
                attributes.output_mem_config))};
}

std::vector<tt::tt_metal::DynamicRuntimeArg> MoeGroupedTopkDeviceOperation::get_dynamic_runtime_args(
    const operation_attributes_t& attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& /*tensor_return_value*/,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_coordinate*/) {
    if (!tensor_args.expert_labels.has_value()) {
        return {};
    }
    return {
        {.kernel_idx = ProgramFactory::kWriterKernel,
         .arg_idx = ProgramFactory::kLabelsRowArg,
         .value = attributes.labels_row,
         .is_common = true}};
}

MoeGroupedTopkDeviceOperation::tensor_return_value_t MoeGroupedTopkDeviceOperation::create_output_tensors(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    auto specs = compute_output_specs(attributes, tensor_args);
    return std::array<Tensor, 2>{
        create_device_tensor(specs[0], tensor_args.scores.device()),
        create_device_tensor(specs[1], tensor_args.scores.device())};
}

}  // namespace ttnn::operations::experimental::deepseek_prefill::moe_grouped_topk

namespace ttnn::prim {

ttnn::operations::experimental::deepseek_prefill::moe_grouped_topk::MoeGroupedTopkDeviceOperation::tensor_return_value_t
moe_grouped_topk(
    const Tensor& scores,
    const Tensor& bias,
    uint32_t n_groups,
    uint32_t summed_experts_per_group,
    uint32_t topk_groups,
    uint32_t n_activated_experts,
    float route_scale,
    float epsilon,
    bool stable_sort,
    ttnn::operations::experimental::deepseek_prefill::moe_grouped_topk::ScoreFunc score_func,
    const std::optional<tt::tt_metal::MemoryConfig>& output_mem_config,
    const std::optional<Tensor>& padding_config,
    const std::optional<Tensor>& biased_scores,
    tt::tt_metal::Layout weights_layout,
    tt::tt_metal::Layout indices_layout,
    const std::optional<Tensor>& expert_labels,
    uint32_t labels_row,
    uint32_t label_slices,
    const std::optional<uint32_t>& sentinel) {
    using OperationType =
        ttnn::operations::experimental::deepseek_prefill::moe_grouped_topk::MoeGroupedTopkDeviceOperation;

    auto operation_attributes = OperationType::operation_attributes_t{
        n_groups,
        summed_experts_per_group,
        topk_groups,
        n_activated_experts,
        route_scale,
        epsilon,
        stable_sort,
        score_func,
        output_mem_config.value_or(scores.memory_config()),
        weights_layout,
        indices_layout,
        label_slices,
        sentinel.value_or(scores.logical_shape()[-1]),
        labels_row};
    auto tensor_args = OperationType::tensor_args_t{scores, bias, padding_config, biased_scores, expert_labels};

    return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
}

}  // namespace ttnn::prim

namespace ttnn::operations::experimental::deepseek_prefill::moe_grouped_topk {

}  // namespace ttnn::operations::experimental::deepseek_prefill::moe_grouped_topk

// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/experimental/program_descriptor_patching.hpp>

namespace ttnn::operations::experimental::deepseek_prefill::moe_grouped_topk {

// Router affinity activation applied to the gate logits before bias-add / top-k.
// Sigmoid is DeepSeek-V3 / Kimi; SqrtSoftplus (== sqrt(softplus(x))) is DeepSeek-V4.
enum class ScoreFunc : uint32_t {
    Sigmoid = 0,
    SqrtSoftplus = 1,
};

struct MoeGroupedTopkDeviceOperation {
    struct operation_attributes_t {
        uint32_t n_groups;
        uint32_t summed_experts_per_group;
        uint32_t topk_groups;
        uint32_t n_activated_experts;
        float route_scale;
        float epsilon;
        bool stable_sort;
        ScoreFunc score_func;
        tt::tt_metal::MemoryConfig output_mem_config;
        tt::tt_metal::Layout weights_layout = tt::tt_metal::Layout::TILE;
        tt::tt_metal::Layout indices_layout = tt::tt_metal::Layout::TILE;
        // Label rows dealt over token rows.
        uint32_t label_slices = 1;
        // Index written to pad rows.
        uint32_t sentinel = 0;
        // Runtime arg: one program serves every row.
        uint32_t labels_row = 0;

        static constexpr auto attribute_names = std::forward_as_tuple(
            "n_groups",
            "summed_experts_per_group",
            "topk_groups",
            "n_activated_experts",
            "route_scale",
            "epsilon",
            "stable_sort",
            "score_func",
            "output_mem_config",
            "weights_layout",
            "indices_layout",
            "label_slices",
            "sentinel");
        auto attribute_values() const {
            return std::forward_as_tuple(
                n_groups,
                summed_experts_per_group,
                topk_groups,
                n_activated_experts,
                route_scale,
                epsilon,
                stable_sort,
                score_func,
                output_mem_config,
                weights_layout,
                indices_layout,
                label_slices,
                sentinel);
        }
    };

    struct tensor_args_t {
        const Tensor& scores;
        const Tensor& bias;
        std::optional<Tensor> padding_config;
        std::optional<Tensor> biased_scores;
        std::optional<Tensor> expert_labels;
    };

    using spec_return_value_t = std::array<tt::tt_metal::TensorSpec, 2>;
    using tensor_return_value_t = std::array<Tensor, 2>;

    struct ProgramFactory {
        // Writer push index, labels_row common arg.
        static constexpr uint32_t kWriterKernel = 2;
        static constexpr uint32_t kLabelsRowArg = 1;

        static tt::tt_metal::ProgramDescriptor create_descriptor(
            const operation_attributes_t& operation_attributes,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& tensor_return_value);
    };

    using program_factory_t = std::variant<ProgramFactory>;

    static void validate_on_program_cache_miss(
        const operation_attributes_t& attributes, const tensor_args_t& tensor_args);

    // labels_row is unhashed: bound-check it on hits too.
    static void validate_on_program_cache_hit(
        const operation_attributes_t& attributes, const tensor_args_t& tensor_args);

    static spec_return_value_t compute_output_specs(
        const operation_attributes_t& attributes, const tensor_args_t& tensor_args);

    static tensor_return_value_t create_output_tensors(
        const operation_attributes_t& attributes, const tensor_args_t& tensor_args);

    // Re-applies labels_row on cache hits.
    static std::vector<tt::tt_metal::DynamicRuntimeArg> get_dynamic_runtime_args(
        const operation_attributes_t& attributes,
        const tensor_args_t& tensor_args,
        tensor_return_value_t& tensor_return_value,
        const std::optional<ttnn::MeshCoordinate>& mesh_coordinate);
};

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
    bool stable_sort = false,
    ttnn::operations::experimental::deepseek_prefill::moe_grouped_topk::ScoreFunc score_func =
        ttnn::operations::experimental::deepseek_prefill::moe_grouped_topk::ScoreFunc::Sigmoid,
    const std::optional<tt::tt_metal::MemoryConfig>& output_mem_config = std::nullopt,
    const std::optional<Tensor>& padding_config = std::nullopt,
    const std::optional<Tensor>& biased_scores = std::nullopt,
    tt::tt_metal::Layout weights_layout = tt::tt_metal::Layout::TILE,
    tt::tt_metal::Layout indices_layout = tt::tt_metal::Layout::TILE,
    const std::optional<Tensor>& expert_labels = std::nullopt,
    uint32_t labels_row = 0,
    uint32_t label_slices = 1,
    const std::optional<uint32_t>& sentinel = std::nullopt);

}  // namespace ttnn::prim

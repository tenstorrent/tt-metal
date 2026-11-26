// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/operations/transformer/sdpa/device/sdpa_device_operation_types.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/transformer/sdpa_config.hpp"
#include "ttnn/operations/core/core.hpp"
#include <optional>
#include <variant>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

namespace ttnn::prim {

struct SDPAOperation {
    using operation_attributes_t = SDPAParams;
    using tensor_args_t = SDPAInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;

    struct SDPAProgramFactory {
        static tt::tt_metal::ProgramDescriptor create_descriptor(
            const operation_attributes_t& operation_attributes,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& tensor_return_value);
    };

    // With runtime_seq_len it is the same program, keyed without the sequence
    // lengths; a cache hit at another length rebuilds the descriptor and
    // applies its runtime args (the work split and the K/V chains follow the
    // length). It is a factory of its own so that the other callers keep the
    // binding-only hit path.
    struct SDPARuntimeSeqLenFactory {
        static tt::tt_metal::ProgramDescriptor create_descriptor(
            const operation_attributes_t& operation_attributes,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& tensor_return_value);

        static void override_runtime_arguments(
            tt::tt_metal::Program& program,
            const operation_attributes_t& operation_attributes,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& tensor_return_value,
            const std::optional<ttnn::MeshCoordinate>& mesh_coordinate);
    };

    using program_factory_t = std::variant<SDPAProgramFactory, SDPARuntimeSeqLenFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);

    static tensor_return_value_t create_output_tensors(const operation_attributes_t& attrs, const tensor_args_t&);

    static tt::tt_metal::operation::OpPerformanceModelGeneral<tensor_return_value_t> create_op_performance_model(
        const operation_attributes_t& args, const tensor_args_t& tensor_args, tensor_return_value_t& output_tensor);
};

// Returns 2 when a core may get more than one Q chunk and 1 otherwise. The
// factor sizes the Q circular buffer, so a runtime_seq_len program keys on it.
// Mirrors the factory's global Q split for the non-causal calls runtime_seq_len
// allows.
uint32_t sdpa_q_buffer_factor(const SDPAParams& operation_attributes, const SDPAInputs& tensor_args);

Tensor sdpa(
    const Tensor& input_tensor_q,
    const Tensor& input_tensor_k,
    const std::optional<Tensor>& input_tensor_v,
    const std::optional<Tensor>& attn_mask,
    const std::optional<Tensor>& page_table_tensor,
    const std::optional<Tensor>& attention_sink,
    bool is_causal,
    std::optional<float> scale,
    std::optional<uint32_t> sliding_window_size,
    std::optional<int64_t> chunk_start_idx,
    const std::optional<Tensor>& chunk_start_idx_tensor,
    bool use_mla,
    std::optional<uint32_t> head_dim_v,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    std::optional<ttnn::operations::transformer::SDPAProgramConfig> program_config,
    ttnn::DeviceComputeKernelConfig compute_kernel_config,
    const std::optional<Tensor>& cu_window_seqlens = std::nullopt,
    uint32_t windowed_q_token_offset = 0,
    const std::optional<Tensor>& windowed_q_token_offset_tensor = std::nullopt,
    std::optional<ttnn::operations::transformer::PagedCacheGeometryOverride> paged_cache_geometry = std::nullopt,
    bool output_concat_heads = false,
    const std::optional<Tensor>& attn_mask_block_map = std::nullopt,
    bool runtime_seq_len = false);

}  // namespace ttnn::prim

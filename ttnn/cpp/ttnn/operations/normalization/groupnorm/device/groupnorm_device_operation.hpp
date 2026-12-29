// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <variant>

#include "ttnn/tensor/tensor.hpp"

#include "groupnorm_device_operation_types.hpp"
#include "ttnn/types.hpp"
#include "ttnn/metal_v2_artifacts.hpp"

namespace ttnn::prim {

// L1-dependent identity of an interleaved GroupNorm descriptor. The second
// core group exists only for uneven non-multicast batch distributions.
struct GroupNormInterleavedPlan {
    bool replay_group_1 = false;
    bool replay_group_2 = false;
    // num_out_blocks the plan is sized for; empty when no plan applies (sharded or not Welford).
    std::optional<std::uint32_t> num_out_blocks;
    // Whether normalize uses the FP32 row_affine DFB (Blackhole); off when the DFBs would not fit in L1 with it.
    bool row_affine = false;
};

struct GroupNormDeviceOperation {
    using operation_attributes_t = GroupNormParams;
    using tensor_args_t = GroupNormInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;

    struct GroupNormShardedProgramFactory {
        static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
            const operation_attributes_t& operation_attributes,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& tensor_return_value);
    };

    struct GroupNormNoMcastProgramFactory {
        static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
            const operation_attributes_t& operation_attributes,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& tensor_return_value);
    };

    struct GroupNormMcastProgramFactory {
        static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
            const operation_attributes_t& operation_attributes,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& tensor_return_value);
    };

    using program_factory_t =
        std::variant<GroupNormShardedProgramFactory, GroupNormNoMcastProgramFactory, GroupNormMcastProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);

    static GroupNormInterleavedPlan select_interleaved_plan(const operation_attributes_t&, const tensor_args_t&);

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);

    static tensor_return_value_t create_output_tensors(const operation_attributes_t& args, const tensor_args_t&);
};

Tensor group_norm(
    const Tensor& input,
    float eps,
    uint32_t num_groups,
    const MemoryConfig& output_mem_config,
    const GroupNormProgramConfig& program_config,
    const DeviceComputeKernelConfig& compute_kernel_config,
    bool use_welford,
    std::optional<Tensor> gamma,
    std::optional<Tensor> beta,
    std::optional<Tensor> input_mask,
    std::optional<Tensor> negative_mask,
    bool synthesize_negative_mask = false,
    std::optional<Tensor> mean = std::nullopt,
    std::optional<Tensor> rstd = std::nullopt);

}  // namespace ttnn::prim

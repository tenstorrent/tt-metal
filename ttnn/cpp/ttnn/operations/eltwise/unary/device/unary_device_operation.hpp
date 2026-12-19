// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/metal_v2_artifacts.hpp"
#include "ttnn/operations/eltwise/unary/common/unary_op_types.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/distributed/types.hpp"

namespace ttnn::operations::unary {

void validate_integer_input_dtype(const std::vector<EltwiseUnaryWithParam>& op_chain, DataType input_dtype);

// Rejects an op that is inf or nan at zero when its output is MX and the shape has implicit tile padding.
// For the device op run directly: ttnn's unary entry point clears the padding in BFLOAT16 before the MX pack instead.
void validate_mx_tile_padding(
    const std::vector<EltwiseUnaryWithParam>& op_chain, const ttnn::Shape& logical_shape, DataType output_dtype);

struct UnaryDeviceOperation {
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;

    struct operation_attributes_t {
        std::vector<unary::EltwiseUnaryWithParam> op_chain;
        DataType output_dtype;
        tt::tt_metal::MemoryConfig memory_config;
        bool fp32_dest_acc_en = false;
        bool preserve_fp32_precision = false;
        bool bfp8_pack_precise = false;
        const CoreRangeSet worker_grid;
        std::optional<CoreRangeSet> sub_core_grids;

        ttsl::hash::hash_t to_hash() const;
    };

    struct tensor_args_t {
        const Tensor& input;
        std::optional<Tensor> output_tensor;
    };

    struct ProgramFactory {
        static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
            const operation_attributes_t& operation_attributes,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& output);

        // Cache-hit re-apply of all per-dispatch state (per-core args + tensor bindings, which also back the
        // sharded-path DFB addresses), since the hash excludes volume. See the .cpp.
        static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
            const operation_attributes_t& operation_attributes,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& output,
            const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
    };

    using program_factory_t = std::variant<ProgramFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
    static bool skip_launch(const operation_attributes_t&, const tensor_args_t&, const tensor_return_value_t&);
};

}  // namespace ttnn::operations::unary

namespace ttnn::prim {

Tensor unary(
    const Tensor& input,
    const std::vector<ttnn::operations::unary::EltwiseUnaryWithParam>& op_chain,
    DataType output_dtype,
    const MemoryConfig& output_memory_config,
    bool fp32_dest_acc_en,
    bool preserve_fp32_precision,
    bool bfp8_pack_precise,
    const std::optional<Tensor>& optional_output_tensor = std::nullopt,
    const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt);

}  // namespace ttnn::prim

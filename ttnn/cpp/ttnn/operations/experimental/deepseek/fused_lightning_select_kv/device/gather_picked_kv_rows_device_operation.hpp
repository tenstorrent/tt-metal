// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <variant>

#include "ttnn/device_operation.hpp"
#include "ttnn/metal_v2_artifacts.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::experimental::deepseek::fused_lightning_select_kv {

// Gathers the rows an earlier fused_lightning_select_kv picked (its picks_output) from another cache.
struct GatherPickedKvRowsDeviceOperation {
    struct operation_attributes_t {
        // Query row j's picks go to output rows [output_row_offset + j * output_row_stride, ...).
        uint32_t output_row_offset = 0;
        uint32_t output_row_stride = 0;
    };

    struct tensor_args_t {
        const Tensor& picks;
        const Tensor& kv_cache;
        const Tensor& page_table_tensor;
        const Tensor& output_tensor;
    };

    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;

    struct ProgramFactory {
        static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
            const operation_attributes_t& args, const tensor_args_t& tensor_args, tensor_return_value_t& output);
    };

    using program_factory_t = std::variant<ProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace ttnn::operations::experimental::deepseek::fused_lightning_select_kv

namespace ttnn::prim {

ttnn::Tensor gather_picked_kv_rows(
    const ttnn::Tensor& picks,
    const ttnn::Tensor& kv_cache,
    const ttnn::Tensor& page_table_tensor,
    const ttnn::Tensor& output_tensor,
    uint32_t output_row_offset,
    std::optional<uint32_t> output_row_stride);

}  // namespace ttnn::prim

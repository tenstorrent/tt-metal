// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <variant>
#include <vector>

#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/types.hpp"
#include "aten_batch_norm_device_operation_types.hpp"
#include "aten_batch_norm_program_factory.hpp"

namespace ttnn::operations::aten_batch_norm {

struct AtenBatchNormDeviceOperation {
    using operation_attributes_t = AtenBatchNormParams;
    using tensor_args_t = AtenBatchNormInputs;
    using spec_return_value_t = std::vector<tt::tt_metal::TensorSpec>;
    using tensor_return_value_t = std::vector<Tensor>;
    using program_factory_t = std::variant<AtenBatchNormEvalProgramFactory, AtenBatchNormTrainProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);

    // The whole contract plus the preallocated outputs.
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    // The key fixes every input spec; only the preallocated outputs (left out of the key) are checked again.
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);

    // Leaves eps and momentum out (per-call common runtime args re-applied by override_runtime_arguments).
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// The Python _check_contract (std::invalid_argument) and SUPPORTED (UnsupportedAxisValue), in the Python's order.
// memory_config_given: whether the caller passed memory_config (a sharded one is refused).
void check_support(const AtenBatchNormParams& attrs, const AtenBatchNormInputs& t, bool memory_config_given);

}  // namespace ttnn::operations::aten_batch_norm

namespace ttnn::prim {

std::vector<Tensor> aten_batch_norm(
    const ttnn::operations::aten_batch_norm::AtenBatchNormParams& params,
    const ttnn::operations::aten_batch_norm::AtenBatchNormInputs& inputs);

}  // namespace ttnn::prim

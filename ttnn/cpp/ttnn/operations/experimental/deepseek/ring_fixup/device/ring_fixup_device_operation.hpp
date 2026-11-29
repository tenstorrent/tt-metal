// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <variant>
#include <vector>

#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::experimental::deepseek::ring_fixup {

struct RingFixupParams {
    uint32_t max_workers = 128;
};

struct RingFixupInputs {
    std::vector<Tensor> rings;
    std::vector<Tensor> shadows;
    Tensor info;
};

struct RingFixupSharedVariables {
    std::vector<tt::tt_metal::KernelHandle> kernels;  // per worker
    std::vector<CoreCoord> cores;                     // per worker
};

struct RingFixupProgramFactory {
    using shared_variables_t = RingFixupSharedVariables;
    using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;

    static cached_program_t create(const RingFixupParams&, const RingFixupInputs&, Tensor&);
    static void override_runtime_arguments(cached_program_t&, const RingFixupParams&, const RingFixupInputs&, Tensor&);
};

struct RingFixupDeviceOperation {
    using operation_attributes_t = RingFixupParams;
    using tensor_args_t = RingFixupInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<RingFixupProgramFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace ttnn::operations::experimental::deepseek::ring_fixup

namespace ttnn::prim {
Tensor spec_ring_fixup(const std::vector<Tensor>& rings, const std::vector<Tensor>& shadows, const Tensor& info);
}  // namespace ttnn::prim

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <variant>

#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/types.hpp"
#include "a2a_wkv_b2_device_operation_types.hpp"
#include "a2a_wkv_b2_program_factory.hpp"

namespace ttnn::operations::a2a_wkv_b2 {

// Every attribute is structural: the default key (attributes + tensor specs) covers the program.
struct A2aWkvB2DeviceOperation {
    using operation_attributes_t = A2aWkvB2Params;
    using tensor_args_t = A2aWkvB2Inputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<A2aWkvB2MeshWorkloadFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);

    // The full support contract and shape contract.
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    // An equal key already passed the miss check: shapes, dtypes, layouts, memory configs and every
    // attribute are in it, so nothing is left to check.
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// HiFi2, no fp32 DEST accumulation, exact math (the Python default_compute_kernel_config()).
tt::tt_metal::ComputeConfigDescriptor default_compute_kernel_config();

// The Python contract check of a2a_wkv_b2.py: SUPPORTED axes (UnsupportedAxisValue), the shape contract
// (std::invalid_argument), then num_links (NumLinksNotImplemented), in that order.
void check_support(const A2aWkvB2Params& attrs, const A2aWkvB2Inputs& t);

}  // namespace ttnn::operations::a2a_wkv_b2

namespace ttnn::prim {

Tensor a2a_wkv_b2(
    const Tensor& input_tensor, const Tensor& weight, const ttnn::operations::a2a_wkv_b2::A2aWkvB2Params& params);

}  // namespace ttnn::prim

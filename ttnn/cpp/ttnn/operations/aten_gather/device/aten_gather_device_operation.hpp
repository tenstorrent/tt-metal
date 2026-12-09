// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/types.hpp"
#include "aten_gather_device_operation_types.hpp"
#include "aten_gather_program_factory.hpp"

namespace ttnn::operations::aten_gather {

// Every attribute is structural (mode, normalized dim, output memory config), so the default program hash (attributes
// + tensor specs, the output's included) fixes the plan; the factories rewrite only tensor addresses on a hit.
struct AtenGatherDeviceOperation {
    using operation_attributes_t = AtenGatherParams;
    using tensor_args_t = AtenGatherInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = AtenGatherProgramFactories;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    // Field comparisons only (the output's spec, aliasing): the default hit validator reuses it.
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// The Python validate(): contract (std::invalid_argument), SUPPORTED (UnsupportedAxisValue), and select_variant's
// resident budget (SupportRefusal). Returns the resolved attributes.
AtenGatherParams check_support(
    const Tensor& x,
    int32_t dim,
    const Tensor& index,
    const std::string& mode,
    const std::optional<MemoryConfig>& memory_config);

// The spec of the tensor the op writes (Python: allocate_tensor_on_device(out_shape, x.dtype, TILE, memory_config)).
tt::tt_metal::TensorSpec aten_gather_output_spec(const AtenGatherParams& attrs, const Tensor& x, const Tensor& index);

}  // namespace ttnn::operations::aten_gather

namespace ttnn::prim {

Tensor aten_gather(
    const Tensor& x,
    const Tensor& index,
    const std::optional<Tensor>& output,
    const ttnn::operations::aten_gather::AtenGatherParams& params);

}  // namespace ttnn::prim

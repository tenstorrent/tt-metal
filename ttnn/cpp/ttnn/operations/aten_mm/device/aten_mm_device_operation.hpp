// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <variant>

#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/types.hpp"
#include "aten_mm_device_operation_types.hpp"
#include "aten_mm_program_factory.hpp"
#include "aten_mm_sharded_program_factory.hpp"

namespace ttnn::operations::aten_mm {

// Keeps the default program hash: every attribute and every tensor spec changes the program.
struct AtenMmDeviceOperation {
    using operation_attributes_t = AtenMmParams;
    using tensor_args_t = AtenMmInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<AtenMmProgramFactory, AtenMmShardedProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    // An equal key passed the full contract; only the preallocated output (and its aliasing) is checked again.
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// aten_mm.py's validate(): the contract (std::invalid_argument, Python ValueError), then SUPPORTED
// (UnsupportedAxisValue). fp32_dest_acc_en is the caller's config field (not an attribute).
void check_support(const AtenMmParams& attrs, const AtenMmInputs& t, bool fp32_dest_acc_en);

}  // namespace ttnn::operations::aten_mm

namespace ttnn::prim {

Tensor aten_mm(
    const Tensor& a,
    const Tensor& b,
    const std::optional<Tensor>& bias,
    const std::optional<Tensor>& output,
    const ttnn::operations::aten_mm::AtenMmParams& params,
    const std::optional<Tensor>& residual = std::nullopt);

}  // namespace ttnn::prim

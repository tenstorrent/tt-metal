// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <variant>

#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/types.hpp"
#include "ds41_kv_compressor_device_operation_types.hpp"
#include "ds41_kv_compressor_program_factory.hpp"

namespace ttnn::operations::ds41_kv_compressor {

// Call order per launch: outputs created, compute_program_hash, then on a hit validate_on_program_cache_hit and
// the factory's override_runtime_arguments, on a miss validate_on_program_cache_miss and create_descriptor.
struct Ds41KvCompressorDeviceOperation {
    using operation_attributes_t = Ds41KvCompressorParams;
    using tensor_args_t = Ds41KvCompressorInputs;
    using spec_return_value_t = Ds41KvCompressorSpecs;
    using tensor_return_value_t = Ds41KvCompressorOutputs;
    using program_factory_t = std::variant<Ds41KvCompressorProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    // The key fixes every spec; only valid, the preallocated outputs and their aliasing are checked again.
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// The Python validate(): SUPPORTED refusals (UnsupportedAxisValue) in SUPPORTED order, then the contract
// violations (std::invalid_argument). Returns the resolved attributes.
Ds41KvCompressorParams check_support(
    const Tensor& p,
    const Tensor& norm_weight,
    const Tensor& cos,
    const Tensor& sin,
    int64_t valid,
    double eps,
    const std::string& bf16_rounding,
    const std::optional<tt::tt_metal::ComputeConfigDescriptor>& compute_kernel_config);

}  // namespace ttnn::operations::ds41_kv_compressor

namespace ttnn::prim {

ttnn::operations::ds41_kv_compressor::Ds41KvCompressorOutputs ds41_kv_compressor(
    const Tensor& p,
    const Tensor& norm_weight,
    const Tensor& cos,
    const Tensor& sin,
    const std::optional<Tensor>& latent_output,
    const std::optional<Tensor>& records_output,
    const ttnn::operations::ds41_kv_compressor::Ds41KvCompressorParams& params);

}  // namespace ttnn::prim

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <string_view>
#include <variant>

#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/types.hpp"
#include "aten_compare_device_operation_types.hpp"
#include "aten_compare_program_factory.hpp"

namespace ttnn::operations::aten_compare {

constexpr uint32_t kMaxRank = 5;

// aten_compare.py _check_contract's op check: the compute op code (aten_compare::CMP_* / LOGICAL_*) of an op name of
// OPS, else std::nullopt.
std::optional<uint32_t> find_op_code(std::string_view op);

// The refusal of an op outside OPS: std::invalid_argument (the Python's ValueError) naming `shown`, the op as Python's
// repr() shows it.
[[noreturn]] void refuse_op(std::string_view shown);

// torch's broadcast shape of a's and b's logical shapes (b absent: a Python number). Throws std::invalid_argument
// when they do not broadcast.
ttnn::Shape broadcast_output_shape(const ttnn::Shape& a, const std::optional<ttnn::Shape>& b);

// Hook order (ttnn/api/ttnn/device_operation.hpp): create_output_tensors, compute_program_hash, then on a hit
// validate_on_program_cache_hit + the factory's override_runtime_arguments, on a miss validate_on_program_cache_miss
// + create_descriptor.
struct AtenCompareDeviceOperation {
    using operation_attributes_t = AtenCompareParams;
    using tensor_args_t = AtenCompareInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<AtenCompareProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    // The key fixes every input spec; a hit checks only what it leaves out, a preallocated output's spec and device.
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// SUPPORTED of aten_compare.py: every tensor operand TILE, else UnsupportedAxisValue. Called by the public entry
// before the output is allocated.
void check_support(const AtenCompareParams& attrs, const AtenCompareInputs& t);

}  // namespace ttnn::operations::aten_compare

namespace ttnn::prim {

Tensor aten_compare(
    const Tensor& a,
    const std::optional<Tensor>& b,
    const std::optional<Tensor>& output,
    const ttnn::operations::aten_compare::AtenCompareParams& params);

}  // namespace ttnn::prim

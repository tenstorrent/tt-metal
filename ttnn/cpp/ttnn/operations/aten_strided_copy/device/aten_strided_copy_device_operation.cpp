// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_strided_copy_device_operation.hpp"

#include <cstdint>
#include <limits>
#include <stdexcept>

#include <fmt/format.h>
#include <tt_stl/fmt.hpp>

#include <tt-metalium/constants.hpp>
#include <tt_stl/reflection.hpp>

#include "aten_strided_copy_planner.hpp"

namespace ttnn::operations::aten_strided_copy {

using namespace tt::tt_metal;

namespace {

constexpr size_t kMaxRank = 8;  // len(size) bound of the contract

// The message is built only for a refusal: the public entry runs these checks on every call.
template <typename MessageFn>
void refuse_value(bool ok, const MessageFn& message) {
    if (!ok) {
        throw std::invalid_argument(message());
    }
}

// The last element the view addresses, or nullopt when it lies past `numel` (computed without overflow).
std::optional<uint64_t> last_element(const AtenStridedCopyParams& params, uint64_t numel) {
    auto last = static_cast<uint64_t>(params.storage_offset);
    if (last >= numel) {
        return std::nullopt;
    }
    for (size_t k = 0; k < params.size.size(); ++k) {
        const uint64_t z = params.size[k] - 1;
        const auto t = static_cast<uint64_t>(params.stride[k]);
        if (z == 0 || t == 0) {
            continue;
        }
        if (t > (numel - last) / z) {
            return std::nullopt;
        }
        last += z * t;
        if (last >= numel) {
            return std::nullopt;
        }
    }
    return last;
}

// Whether two tensors share memory on one device: the same buffer type and overlapping per-bank ranges.
bool shares_memory(const Tensor& a, const Tensor& b) {
    const Buffer* x = a.buffer();
    const Buffer* y = b.buffer();
    if (a.device() != b.device() || x->buffer_type() != y->buffer_type()) {
        return false;
    }
    const uint64_t x_lo = x->address();  // smuggled-rta-ok: aliasing check, never a kernel argument
    const uint64_t y_lo = y->address();  // smuggled-rta-ok: aliasing check, never a kernel argument
    return x_lo < y_lo + y->aligned_size_per_bank() && y_lo < x_lo + x->aligned_size_per_bank();
}

void validate_output(const AtenStridedCopyParams& params, const AtenStridedCopyInputs& inputs) {
    if (!inputs.output.has_value()) {
        return;
    }
    const Tensor& out = *inputs.output;
    const TensorSpec expected = AtenStridedCopyDeviceOperation::compute_output_specs(params, inputs);
    TT_FATAL(
        out.logical_shape() == expected.logical_shape(),
        "aten_strided_copy: output_tensor shape {} != {}",
        out.logical_shape(),
        expected.logical_shape());
    TT_FATAL(
        out.dtype() == expected.data_type(),
        "aten_strided_copy: output_tensor dtype {} != {}",
        out.dtype(),
        expected.data_type());
    TT_FATAL(
        out.layout() == expected.layout(),
        "aten_strided_copy: output_tensor layout {} != {}",
        out.layout(),
        expected.layout());
    TT_FATAL(
        out.memory_config() == expected.memory_config(),
        "aten_strided_copy: output_tensor memory_config {} != {}",
        out.memory_config(),
        expected.memory_config());
    TT_FATAL(
        out.tensor_spec() == expected, "aten_strided_copy: output_tensor spec {} != {}", out.tensor_spec(), expected);
    TT_FATAL(out.device() == inputs.src.device(), "aten_strided_copy: output_tensor must be on src's device");
}

// In place is refused: a core's reads of src tiles another core writes would race (the view reads arbitrary tiles).
void validate_not_in_place(const AtenStridedCopyInputs& inputs) {
    if (inputs.output.has_value()) {
        TT_FATAL(
            !shares_memory(inputs.src, *inputs.output),
            "aten_strided_copy: output_tensor shares memory with src (in place is not supported)");
    }
}

}  // namespace

void check_support(const AtenStridedCopyParams& params, const AtenStridedCopyInputs& inputs) {
    const Tensor& src = inputs.src;
    const auto& size = params.size;
    const auto& stride = params.stride;
    refuse_value(size.size() == stride.size(), [&] {
        return fmt::format("aten_strided_copy: len(size)={} != len(stride)={}", size.size(), stride.size());
    });
    refuse_value(!size.empty() && size.size() <= kMaxRank, [&] {
        return fmt::format("aten_strided_copy: view rank {} outside [1, {}]", size.size(), kMaxRank);
    });
    for (const uint32_t z : size) {
        refuse_value(z >= 1, [&] { return fmt::format("aten_strided_copy: every size must be >= 1, got {}", size); });
    }
    bool non_negative = params.storage_offset >= 0;
    for (const int64_t t : stride) {
        non_negative = non_negative && t >= 0;
    }
    refuse_value(non_negative, [&] {
        return fmt::format(
            "aten_strided_copy: strides and storage_offset must be >= 0, got stride={}, storage_offset={}",
            stride,
            params.storage_offset);
    });
    const uint64_t numel = src.logical_shape().volume();
    refuse_value(last_element(params, numel).has_value(), [&] {
        return fmt::format(
            "aten_strided_copy: the view addresses an element outside the storage of {} elements", numel);
    });
    refuse_value(!src.memory_config().is_sharded(), [] {
        return std::string("aten_strided_copy: src must be interleaved, got a sharded tensor");
    });
    refuse_value(!params.output_memory_config.is_sharded(), [] {
        return std::string("aten_strided_copy: the output memory_config must be interleaved, got a sharded one");
    });

    const DataType dtype = src.dtype();
    if (dtype != DataType::BFLOAT16 && dtype != DataType::FLOAT32 && dtype != DataType::INT32) {
        throw UnsupportedAxisValue(
            fmt::format("aten_strided_copy: dtype={} not in SUPPORTED [bfloat16, float32, int32]", dtype));
    }
    if (src.layout() != Layout::TILE) {
        throw UnsupportedAxisValue(fmt::format("aten_strided_copy: layout={} not in SUPPORTED [TILE]", src.layout()));
    }
    const auto tile = src.tensor_spec().tile().get_tile_shape();
    if (tile[0] != tt::constants::TILE_HEIGHT || tile[1] != tt::constants::TILE_WIDTH) {
        throw UnsupportedAxisValue(fmt::format(
            "aten_strided_copy: tile shape ({}, {}) is not ({}, {})",
            tile[0],
            tile[1],
            tt::constants::TILE_HEIGHT,
            tt::constants::TILE_WIDTH));
    }
}

AtenStridedCopyDeviceOperation::program_factory_t AtenStridedCopyDeviceOperation::select_program_factory(
    const operation_attributes_t& /*params*/, const tensor_args_t& /*inputs*/) {
    return AtenStridedCopyMeshWorkloadFactory{};
}

void AtenStridedCopyDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& params, const tensor_args_t& inputs) {
    check_support(params, inputs);
    validate_output(params, inputs);
    validate_not_in_place(inputs);
}

void AtenStridedCopyDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& /*params*/, const tensor_args_t& inputs) {
    validate_not_in_place(inputs);
}

ttsl::hash::hash_t AtenStridedCopyDeviceOperation::compute_program_hash(
    const operation_attributes_t& params, const tensor_args_t& inputs) {
    // stride and storage_offset are not hashed: what they change in the program (compile-time args, CB sizes, core
    // sets, arg counts) is in the plan's structure_hash, and the runtime-arg values they set (the walk, start tables,
    // per-core starts) are rewritten by AtenStridedCopyMeshWorkloadFactory::override_runtime_arguments on a hit whose
    // view differs from the last one the program ran. So a view that moves only its storage_offset reuses the
    // program, as it did under generic_op.
    const auto plan = solve_plan(plan_inputs(params, inputs.src));
    ttsl::hash::hash_t hash = ttsl::hash::hash_objects_with_default_seed(
        params.size,
        params.output_memory_config,
        inputs.src.tensor_spec(),
        plan->structure_hash,
        inputs.output.has_value());
    if (inputs.output.has_value()) {
        hash = ttsl::hash::hash_objects(hash, inputs.output->tensor_spec());
    }
    return hash;
}

AtenStridedCopyDeviceOperation::spec_return_value_t AtenStridedCopyDeviceOperation::compute_output_specs(
    const operation_attributes_t& params, const tensor_args_t& inputs) {
    return TensorSpec(
        ttnn::Shape(params.size),
        TensorLayout(inputs.src.dtype(), PageConfig(Layout::TILE), params.output_memory_config));
}

AtenStridedCopyDeviceOperation::tensor_return_value_t AtenStridedCopyDeviceOperation::create_output_tensors(
    const operation_attributes_t& params, const tensor_args_t& inputs) {
    if (inputs.output.has_value()) {
        return *inputs.output;
    }
    return create_device_tensor(compute_output_specs(params, inputs), inputs.src.device());
}

}  // namespace ttnn::operations::aten_strided_copy

namespace ttnn::prim {

Tensor aten_strided_copy(
    const Tensor& src,
    const std::optional<Tensor>& output,
    const ttnn::operations::aten_strided_copy::AtenStridedCopyParams& params) {
    using OperationType = ttnn::operations::aten_strided_copy::AtenStridedCopyDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        params, OperationType::tensor_args_t{.src = src, .output = output});
}

}  // namespace ttnn::prim

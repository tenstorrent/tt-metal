// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_unary_device_operation.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include <fmt/format.h>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/math.hpp>

#include "ttnn/tensor/tensor_utils.hpp"

namespace ttnn::operations::aten_unary {

using namespace tt::tt_metal;

namespace {

uint32_t default_tile_padding(uint32_t logical_dim, uint32_t tile_dim) {
    return tile_dim * std::max<uint32_t>(1, tt::div_up(logical_dim, tile_dim));
}

// A contract violation, raised as the Python's ValueError. The message is formatted only when the check fails, so a
// call that passes builds no string.
template <typename... Args>
void refuse_unless(bool ok, fmt::format_string<Args...> message, Args&&... args) {
    if (!ok) {
        throw std::invalid_argument(fmt::format(message, std::forward<Args>(args)...));
    }
}

// What the program key leaves out of a preallocated output, checked on every call, hits included: its device, and
// whether it shares x's memory. In place is refused: an edge tile's zero spans are written from the zero page by the
// core owning its sub 0 at the head of a block, while another core may still be reading that tile's other units, and
// the reader reads whole logical faces whose row tails another core's writes zero.
void check_output_placement(const AtenUnaryInputs& t) {
    if (!t.output_tensor.has_value()) {
        return;
    }
    TT_FATAL(t.output_tensor->device() == t.input.device(), "aten_unary: output_tensor must be on x's device");
    const Buffer* in = t.input.buffer();
    const Buffer* out = t.output_tensor->buffer();
    if (in->buffer_type() != out->buffer_type()) {
        return;
    }
    const uint64_t in_begin = in->address();    // smuggled-rta-ok: aliasing check, not a kernel argument
    const uint64_t out_begin = out->address();  // smuggled-rta-ok: aliasing check, not a kernel argument
    const uint64_t in_end = in_begin + in->aligned_size_per_bank();
    const uint64_t out_end = out_begin + out->aligned_size_per_bank();
    TT_FATAL(
        out_end <= in_begin || in_end <= out_begin,
        "aten_unary: output_tensor shares memory with x; in place is not supported");
}

void check_output(const AtenUnaryParams& attrs, const AtenUnaryInputs& t) {
    if (!t.output_tensor.has_value()) {
        return;
    }
    const Tensor& out = *t.output_tensor;
    const TensorSpec expected = AtenUnaryDeviceOperation::compute_output_specs(attrs, t);
    TT_FATAL(
        out.logical_shape() == expected.logical_shape(),
        "aten_unary: output_tensor shape {} does not match {}",
        out.logical_shape(),
        expected.logical_shape());
    TT_FATAL(
        out.dtype() == expected.data_type(),
        "aten_unary: output_tensor dtype {} does not match {}",
        out.dtype(),
        expected.data_type());
    TT_FATAL(
        out.layout() == expected.layout(),
        "aten_unary: output_tensor layout {} does not match {}",
        out.layout(),
        expected.layout());
    TT_FATAL(
        out.memory_config() == expected.memory_config(),
        "aten_unary: output_tensor memory_config {} does not match {}",
        out.memory_config(),
        expected.memory_config());
    TT_FATAL(
        out.tensor_spec() == expected,
        "aten_unary: output_tensor spec {} does not match {}",
        out.tensor_spec(),
        expected);
}

}  // namespace

void check_support(const AtenUnaryParams& attrs, bool memory_config_given, const AtenUnaryInputs& t) {
    const Tensor& x = t.input;
    const DataType dtype = x.dtype();
    // 2. dtype
    refuse_unless(
        dtype == DataType::BFLOAT16 || dtype == DataType::FLOAT32 || dtype == DataType::INT32,
        "aten_unary: x.dtype={} is not bfloat16, float32 or int32",
        dtype);
    // 3. int32 only with the integer ops
    refuse_unless(
        dtype != DataType::INT32 || aten_unary_op_supports_int32(attrs.op),
        "aten_unary: op='{}' is not defined on int32 (only [neg, abs, relu, square]); cast x to float",
        aten_unary_op_name(attrs.op));
    // 4. interleaved, on device
    refuse_unless(ttnn::is_device_tensor(x), "aten_unary: x must be on device");
    refuse_unless(!x.memory_config().is_sharded(), "aten_unary: a sharded x is not accepted (interleaved only)");
    refuse_unless(
        !memory_config_given || !attrs.output_memory_config.is_sharded(),
        "aten_unary: a sharded output memory_config is not accepted (interleaved only)");
    // 5. TILE geometry: 32x32 tiles with the default tile padding
    if (x.layout() == Layout::TILE) {
        const auto tile_shape = x.tensor_spec().tile().get_tile_shape();
        refuse_unless(
            tile_shape[0] == tt::constants::TILE_HEIGHT && tile_shape[1] == tt::constants::TILE_WIDTH,
            "aten_unary: tile shape [{}, {}] is not 32x32",
            tile_shape[0],
            tile_shape[1]);
        const auto& shape = x.logical_shape();
        const auto& padded = x.padded_shape();
        const uint32_t h = shape.rank() >= 2 ? shape[-2] : 1;
        const uint32_t w = shape.rank() >= 1 ? shape[-1] : 1;
        const uint32_t padded_h = padded.rank() >= 2 ? padded[-2] : 1;
        const uint32_t padded_w = padded.rank() >= 1 ? padded[-1] : 1;
        refuse_unless(
            padded_h == default_tile_padding(h, tt::constants::TILE_HEIGHT) &&
                padded_w == default_tile_padding(w, tt::constants::TILE_WIDTH),
            "aten_unary: x's padded shape {} is not the default tile padding of its shape {}",
            padded,
            shape);
    }
    // 6. SUPPORTED["layout"]
    if (x.layout() != Layout::TILE) {
        throw UnsupportedAxisValue(fmt::format("aten_unary: layout={} not in SUPPORTED [Layout.TILE]", x.layout()));
    }
}

AtenUnaryDeviceOperation::program_factory_t AtenUnaryDeviceOperation::select_program_factory(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& /*tensor_args*/) {
    return AtenUnaryProgramFactory{};
}

void AtenUnaryDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
    check_output(attrs, tensor_args);
    check_output_placement(tensor_args);
}

void AtenUnaryDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& tensor_args) {
    check_output_placement(tensor_args);
}

AtenUnaryDeviceOperation::spec_return_value_t AtenUnaryDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
    const Tensor& x = tensor_args.input;
    return TensorSpec(x.logical_shape(), TensorLayout(x.dtype(), PageConfig(Layout::TILE), attrs.output_memory_config));
}

AtenUnaryDeviceOperation::tensor_return_value_t AtenUnaryDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
    if (tensor_args.output_tensor.has_value()) {
        return *tensor_args.output_tensor;
    }
    return create_device_tensor(compute_output_specs(attrs, tensor_args), tensor_args.input.device());
}

}  // namespace ttnn::operations::aten_unary

namespace ttnn::prim {

Tensor aten_unary(
    const Tensor& input,
    const std::optional<Tensor>& output_tensor,
    const ttnn::operations::aten_unary::AtenUnaryParams& params) {
    using OperationType = ttnn::operations::aten_unary::AtenUnaryDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        params, OperationType::tensor_args_t{.input = input, .output_tensor = output_tensor});
}

}  // namespace ttnn::prim

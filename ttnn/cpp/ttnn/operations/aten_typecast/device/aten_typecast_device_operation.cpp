// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_typecast_device_operation.hpp"

#include <stdexcept>
#include <string>

#include <fmt/format.h>

#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::operations::aten_typecast {

using namespace tt::tt_metal;

namespace {

constexpr const char* kDtypeList =
    "('float32', 'bfloat16', 'float8_e4m3fn', 'bool', 'int64', 'int32', 'int16', 'int8', 'uint8')";

void check_tile_layout(const Tensor& x) {
    if (x.layout() != Layout::TILE) {
        throw UnsupportedAxisValue(fmt::format("aten_typecast: layout={} not in SUPPORTED [Layout::TILE]", x.layout()));
    }
}

void validate_output_spec(const AtenTypecastParams& attrs, const AtenTypecastInputs& t) {
    if (!t.output.has_value()) {
        return;
    }
    const Tensor& out = *t.output;
    const TensorSpec expected = AtenTypecastDeviceOperation::compute_output_specs(attrs, t);
    TT_FATAL(
        out.logical_shape() == expected.logical_shape(),
        "aten_typecast: output_tensor shape {} differs from {}",
        out.logical_shape(),
        expected.logical_shape());
    TT_FATAL(
        out.dtype() == expected.data_type(),
        "aten_typecast: output_tensor dtype {} differs from {}",
        out.dtype(),
        expected.data_type());
    TT_FATAL(
        out.layout() == expected.layout(),
        "aten_typecast: output_tensor layout {} differs from {}",
        out.layout(),
        expected.layout());
    TT_FATAL(
        out.memory_config() == expected.memory_config(),
        "aten_typecast: output_tensor memory_config {} differs from {}",
        out.memory_config(),
        expected.memory_config());
    TT_FATAL(
        out.tensor_spec() == expected,
        "aten_typecast: output_tensor spec {} differs from {}",
        out.tensor_spec(),
        expected);
}

// The program runs on x's device with the output's address in it; the cache key holds no device, so a hit checks too.
void validate_output_device(const AtenTypecastInputs& t) {
    TT_FATAL(
        !t.output.has_value() || t.output->device() == t.input.device(),
        "aten_typecast: output_tensor must be on x's device");
}

// Each core reads page p of x before it writes page p of out (reader -> compute -> writer on one core, the same walk),
// so sharing x's buffer is safe only when a page of out is exactly the page of x (equal page sizes).
void validate_in_place(const AtenTypecastInputs& t) {
    if (!t.output.has_value()) {
        return;
    }
    const Buffer* in = t.input.buffer();
    const Buffer* out = t.output->buffer();
    const bool shared = in->device() == out->device() && in->buffer_type() == out->buffer_type() &&
                        in->address() == out->address();  // smuggled-rta-ok: aliasing check, not a runtime arg
    if (shared) {
        TT_FATAL(
            in->page_size() == out->page_size(),
            "aten_typecast: output_tensor shares x's buffer with a different page size ({} vs {} B): cores would "
            "overwrite pages other cores have not read",
            out->page_size(),
            in->page_size());
    }
}

}  // namespace

void check_support(const Tensor& x, std::string_view src, std::string_view dst) {
    if (!is_known_dtype(src)) {
        throw std::invalid_argument(fmt::format("aten_typecast: src='{}' is not one of {}", src, kDtypeList));
    }
    if (!is_known_dtype(dst)) {
        throw std::invalid_argument(fmt::format("aten_typecast: dst='{}' is not one of {}", dst, kDtypeList));
    }
    if (x.dtype() != holder_of(src)) {
        throw std::invalid_argument(
            fmt::format("aten_typecast: x.dtype={} is not src '{}''s holder {}", x.dtype(), src, holder_of(src)));
    }
    check_tile_layout(x);
}

AtenTypecastDeviceOperation::program_factory_t AtenTypecastDeviceOperation::select_program_factory(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& /*tensor_args*/) {
    return AtenTypecastProgramFactory{};
}

void AtenTypecastDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
    check_tile_layout(tensor_args.input);
    validate_output_device(tensor_args);
    validate_output_spec(attrs, tensor_args);
    validate_in_place(tensor_args);
}

void AtenTypecastDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& tensor_args) {
    validate_output_device(tensor_args);
    validate_in_place(tensor_args);
}

AtenTypecastDeviceOperation::spec_return_value_t AtenTypecastDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
    return TensorSpec(
        tensor_args.input.logical_shape(),
        TensorLayout(attrs.output_dtype, PageConfig(Layout::TILE), attrs.output_memory_config));
}

AtenTypecastDeviceOperation::tensor_return_value_t AtenTypecastDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
    if (tensor_args.output.has_value()) {
        return *tensor_args.output;
    }
    return create_device_tensor(compute_output_specs(attrs, tensor_args), tensor_args.input.device());
}

}  // namespace ttnn::operations::aten_typecast

namespace ttnn::prim {

Tensor aten_typecast(
    const Tensor& x,
    const std::optional<Tensor>& output,
    const ttnn::operations::aten_typecast::AtenTypecastParams& params) {
    using OperationType = ttnn::operations::aten_typecast::AtenTypecastDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        params, OperationType::tensor_args_t{.input = x, .output = output});
}

}  // namespace ttnn::prim

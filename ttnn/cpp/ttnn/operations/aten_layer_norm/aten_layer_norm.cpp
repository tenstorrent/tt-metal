// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_layer_norm.hpp"

#include <stdexcept>
#include <string>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include "device/aten_layer_norm_device_operation.hpp"
#include "ttnn/tensor/tensor_utils.hpp"

namespace ttnn {

namespace {

using operations::aten_layer_norm::AtenLayerNormInputs;
using operations::aten_layer_norm::AtenLayerNormParams;

bool on_device(const Tensor& t) { return is_device_tensor(t) && t.is_allocated(); }

std::vector<int64_t> shape_list(const Tensor& t) {
    const auto& shape = t.logical_shape();
    std::vector<int64_t> dims;
    dims.reserve(shape.rank());
    for (size_t i = 0; i < shape.rank(); ++i) {
        dims.push_back(static_cast<int64_t>(shape[static_cast<int32_t>(i)]));
    }
    return dims;
}

std::string list_text(const std::vector<int64_t>& dims) { return fmt::format("[{}]", fmt::join(dims, ", ")); }

// _check_call of the Python entry: malformed calls (ValueError), before any support decision.
void check_call(
    const Tensor& x,
    const std::vector<int64_t>& norm,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    const std::optional<MemoryConfig>& memory_config) {
    if (!on_device(x)) {
        throw std::invalid_argument("aten_layer_norm: x must be a ttnn.Tensor allocated on a device");
    }
    const std::vector<int64_t> shape = shape_list(x);
    if (norm.empty()) {
        throw std::invalid_argument(
            "aten_layer_norm: Expected normalized_shape to be at least 1-dimensional, i.e., containing at least one "
            "element, but got normalized_shape = []");
    }
    const bool suffix_matches =
        norm.size() <= shape.size() && std::equal(norm.begin(), norm.end(), shape.end() - norm.size());
    if (!suffix_matches) {
        throw std::invalid_argument(fmt::format(
            "aten_layer_norm: Given normalized_shape={}, expected input with shape [*, {}], but got input of size{}",
            list_text(norm),
            fmt::join(norm, ", "),
            list_text(shape)));
    }
    if (std::find(norm.begin(), norm.end(), 0) != norm.end()) {
        throw std::invalid_argument(
            fmt::format("aten_layer_norm: normalized_shape={} has groups of zero elements", list_text(norm)));
    }
    if (x.memory_config().memory_layout() != TensorMemoryLayout::INTERLEAVED) {
        throw std::invalid_argument(
            "aten_layer_norm: x must be interleaved (DRAM or L1); sharded x is not part of the contract");
    }
    for (const auto& [name, p] :
         {std::pair<const char*, const std::optional<Tensor>&>{"weight", weight},
          std::pair<const char*, const std::optional<Tensor>&>{"bias", bias}}) {
        if (!p.has_value()) {
            continue;
        }
        if (!on_device(*p) || p->device()->id() != x.device()->id()) {
            throw std::invalid_argument(
                fmt::format("aten_layer_norm: {} must be a ttnn.Tensor on x's device, or None", name));
        }
        if (shape_list(*p) != norm) {
            throw std::invalid_argument(fmt::format(
                "aten_layer_norm: Expected {} to be of same shape as normalized_shape, but got {} of shape {} and "
                "normalized_shape = {}",
                name,
                name,
                list_text(shape_list(*p)),
                list_text(norm)));
        }
        if (p->dtype() != x.dtype() || p->layout() != x.layout()) {
            throw std::invalid_argument(fmt::format(
                "aten_layer_norm: {} must have x's dtype and layout ({}, {}), got ({}, {})",
                name,
                x.dtype(),
                x.layout(),
                p->dtype(),
                p->layout()));
        }
    }
    if (memory_config.has_value() && memory_config->memory_layout() != TensorMemoryLayout::INTERLEAVED) {
        throw std::invalid_argument("aten_layer_norm: memory_config must be an interleaved ttnn.MemoryConfig, or None");
    }
}

}  // namespace

std::tuple<Tensor, std::optional<Tensor>, std::optional<Tensor>> aten_layer_norm(
    const Tensor& x,
    const std::vector<int64_t>& normalized_shape,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    double eps,
    bool stats,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<std::vector<std::optional<Tensor>>>& output_tensors) {
    namespace op = operations::aten_layer_norm;
    check_call(x, normalized_shape, weight, bias, memory_config);
    // None (Python) / nullopt: allocate every output.
    const std::vector<std::optional<Tensor>> no_outputs;
    const std::vector<std::optional<Tensor>>& given = output_tensors.has_value() ? *output_tensors : no_outputs;
    const AtenLayerNormParams params{
        .eps = eps,
        .normalized_dims = static_cast<uint32_t>(normalized_shape.size()),
        .stats = stats,
        .output_memory_config = memory_config.has_value() ? *memory_config : ttnn::DRAM_MEMORY_CONFIG,
    };
    const AtenLayerNormInputs inputs{.input = x, .weight = weight, .bias = bias, .output_tensors = given};
    // The framework allocates the outputs before it validates: a refused call is refused here, allocating nothing.
    op::check_support(params, inputs);

    std::vector<std::optional<Tensor>> outputs;
    if (x.logical_shape().volume() == 0) {
        // No rows: the outputs exist, no program runs.
        op::AtenLayerNormDeviceOperation::validate_outputs(params, inputs);
        outputs = op::AtenLayerNormDeviceOperation::create_output_tensors(params, inputs);
    } else {
        outputs = ttnn::prim::aten_layer_norm(x, weight, bias, given, params);
    }
    return {
        *outputs[op::output_index::OUT],
        std::move(outputs[op::output_index::MEAN]),
        std::move(outputs[op::output_index::RSTD])};
}

}  // namespace ttnn

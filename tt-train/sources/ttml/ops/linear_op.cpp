// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "linear_op.hpp"

#include "autograd/auto_context.hpp"
#include "autograd/graph_utils.hpp"
#include "core/compute_kernel_config.hpp"
#include "core/distributed/distributed.hpp"
#include "ttnn/operations/creation/creation.hpp"
#include "ttnn/operations/matmul/matmul.hpp"
#include "ttnn/operations/moreh/moreh_linear_backward/moreh_linear_backward.hpp"
#include "ttnn/types.hpp"
#include "ttnn_fixed/matmuls.hpp"
#include "ttnn_fixed/trivial_ttnn_ops.hpp"

using namespace tt::constants;

namespace ttml::ops {

void ttnn_linear_backward(
    const autograd::TensorPtr& tensor,
    const autograd::TensorPtr& weight,
    const autograd::TensorPtr& bias,
    const autograd::TensorPtr& out) {
    const bool tensor_needs_grad = tensor->get_requires_grad();
    const bool weight_needs_grad = weight->get_requires_grad();
    const bool bias_needs_grad = bias != nullptr && bias->get_requires_grad();
    if (!tensor_needs_grad && !weight_needs_grad && !bias_needs_grad) {
        return;
    }

    const auto& tensor_value = tensor->get_value();
    auto volume_without_features =
        tensor_value.logical_volume() / static_cast<uint64_t>(tensor_value.logical_shape()[-1]);

    auto reshaped_grad = ttnn::reshape(
        out->get_grad(),
        ttnn::Shape({static_cast<uint32_t>(volume_without_features), out->get_grad().logical_shape()[-1]}));
    // Skip any backward op whose target does not require a gradient (e.g. a frozen weight or data input);
    // add_grad would discard the result anyway.
    if (weight_needs_grad) {
        auto reshaped_tensor = ttnn::reshape(
            tensor_value,
            ttnn::Shape({static_cast<uint32_t>(volume_without_features), tensor_value.logical_shape()[-1]}));
        auto reshaped_weight_grad =
            ttnn_fixed::matmul(reshaped_grad, reshaped_tensor, /* transpose_a */ true, /* transpose_b */ false);
        auto weight_grad = ttnn::reshape(reshaped_weight_grad, weight->get_value().logical_shape());
        core::distributed::label_grad_like_parameter_shards(weight->get_value(), weight_grad);
        weight->add_grad(weight_grad);
    }
    if (tensor_needs_grad) {
        auto reshaped_tensor_grad =
            ttnn_fixed::matmul(reshaped_grad, weight->get_value(), /* transpose_a */ false, /* transpose_b */ false);
        auto tensor_grad = ttnn::reshape(reshaped_tensor_grad, tensor_value.logical_shape());
        tensor->add_grad(tensor_grad);
    }
    if (bias_needs_grad) {
        auto reshaped_bias_grad = ttnn_fixed::sum_over_dim(reshaped_grad, /* axis */ 0);
        auto bias_grad = ttnn::reshape(reshaped_bias_grad, bias->get_value().logical_shape());
        core::distributed::label_grad_like_parameter_shards(bias->get_value(), bias_grad);
        bias->add_grad(bias_grad);
    }
}

void moreh_linear_backward(
    const autograd::TensorPtr& tensor,
    const autograd::TensorPtr& weight,
    const autograd::TensorPtr& bias,
    const autograd::TensorPtr& out) {
    const bool tensor_needs_grad = tensor->get_requires_grad();
    const bool weight_needs_grad = weight->get_requires_grad();
    const bool bias_needs_grad = bias != nullptr && bias->get_requires_grad();
    if (!tensor_needs_grad && !weight_needs_grad && !bias_needs_grad) {
        return;
    }

    auto res = ttnn::moreh_linear_backward(
        out->get_grad(),
        tensor->get_value(),
        weight->get_value(),
        /* are required outputs */ std::vector<bool>{tensor_needs_grad, weight_needs_grad, bias_needs_grad},
        bias != nullptr ? std::optional<ttnn::Tensor>(bias->get_value()) : std::optional<ttnn::Tensor>(std::nullopt),
        tensor_needs_grad ? std::optional<ttnn::Tensor>(ttnn::empty_like(tensor->get_value())) : std::nullopt,
        weight_needs_grad ? std::optional<ttnn::Tensor>(ttnn::empty_like(weight->get_value())) : std::nullopt,
        bias_needs_grad ? std::optional<ttnn::Tensor>(ttnn::empty_like(bias->get_value())) : std::nullopt,
        /* input_grad_mem_config */ std::nullopt,
        /* weight_grad_mem_config */ std::nullopt,
        /* bias_grad_mem_config */ std::nullopt,
        /* compute_kernel_config */ core::ComputeKernelConfig::matmul());

    if (tensor_needs_grad) {
        if (!res[0].has_value()) {
            throw std::runtime_error("Tensor gradient is not available");
        }
        tensor->add_grad(res[0].value());
    }

    if (weight_needs_grad) {
        if (!res[1].has_value()) {
            throw std::runtime_error("Weight gradient is not available");
        }
        weight->add_grad(res[1].value());
    }

    if (bias_needs_grad) {
        if (!res[2].has_value()) {
            throw std::runtime_error("Bias gradient is not available");
        }
        bias->add_grad(res[2].value());
    }
}

namespace {

// Works around a ttnn bug, https://github.com/tenstorrent/tt-metal/issues/64288: ttnn labels a matmul's output with
// its operands' shard dims copied as they are. A weight stored [out, in] and sharded by output rows is Shard(-2), so
// the output is labelled Shard(-2), the sequence, though each device holds a slice of its last dim. Remove this once
// ttnn labels matmul outputs itself.
void fix_ttnn_linear_output_topology(const ttnn::Tensor& weight, ttnn::Tensor& output) {
    using Shard = tt::tt_metal::distributed::MeshMapperConfig::Shard;
    if (weight.device() == nullptr || weight.device()->shape().mesh_size() == 1U) {
        return;
    }
    const auto weight_placements = core::distributed::placements_per_axis(weight);
    const int weight_rank = static_cast<int>(weight.logical_shape().rank());
    // The output's label is read only if it needs fixing, which most linears' outputs do not.
    std::optional<ttsl::SmallVector<tt::tt_metal::distributed::MeshMapperConfig::Placement>> placements;
    for (size_t axis = 0; axis < weight_placements.size(); ++axis) {
        if (core::distributed::shard_dim(weight_placements[axis], weight_rank) == weight_rank - 2) {
            if (!placements) {
                placements = core::distributed::placements_per_axis(output);
            }
            (*placements)[axis] = Shard{static_cast<int>(output.logical_shape().rank()) - 1};
        }
    }
    if (placements) {
        core::distributed::set_placements_per_axis(output, *placements);
    }
}

}  // namespace

autograd::TensorPtr linear_op(
    const autograd::TensorPtr& tensor, const autograd::TensorPtr& weight, const autograd::TensorPtr& bias) {
    auto out = autograd::create_tensor();

    const auto grid_size = tensor->get_value().device()->compute_with_storage_grid_size();
    auto core_grid = std::make_optional<ttnn::CoreGrid>(grid_size.x, grid_size.y);

    auto value = ttnn::linear(
        tensor->get_value(),
        weight->get_value(),
        bias != nullptr ? std::optional<ttnn::Tensor>(bias->get_value()) : std::optional<ttnn::Tensor>(std::nullopt),
        /* transpose_a */ false,
        /* tranpose_b */ true,
        /* memory_config */ std::nullopt,
        /* dtype */ std::nullopt,
        /* program_config */ std::nullopt,
        /* activation */ std::nullopt,
        /* compute_kernel_config */ core::ComputeKernelConfig::matmul(),
        /* core_grid */ core_grid);
    fix_ttnn_linear_output_topology(weight->get_value(), value);
    out->set_value(value);

    autograd::GradFunction grad = [weight, bias, tensor, out]() {
        auto tensor_shape = tensor->get_value().logical_shape();
        auto grad_shape = out->get_grad().logical_shape();
        ttnn_linear_backward(tensor, weight, bias, out);
    };

    out->set_node(autograd::add_backward_node(std::move(grad), out, weight, tensor, bias));
    return out;
}

}  // namespace ttml::ops

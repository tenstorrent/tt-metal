// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "linear_op.hpp"

#include "autograd/auto_context.hpp"
#include "autograd/graph_utils.hpp"
#include "core/compute_kernel_config.hpp"
#include "core/distributed/distributed.hpp"
#include "ttnn/operations/copy/typecast/typecast.hpp"
#include "ttnn/operations/creation/creation.hpp"
#include "ttnn/operations/data_movement/fill_pad/fill_pad.hpp"
#include "ttnn/operations/data_movement/transpose/transpose.hpp"
#include "ttnn/operations/eltwise/binary/binary.hpp"
#include "ttnn/operations/matmul/matmul.hpp"
#include "ttnn/operations/moreh/moreh_linear_backward/moreh_linear_backward.hpp"
#include "ttnn/types.hpp"
#include "ttnn_fixed/distributed/ttnn_ops.hpp"
#include "ttnn_fixed/matmuls.hpp"
#include "ttnn_fixed/trivial_ttnn_ops.hpp"

using namespace tt::constants;

namespace ttml::ops {

namespace {

ttnn::Tensor flatten_rows(const ttnn::Tensor& tensor) {
    const uint32_t width = tensor.logical_shape()[-1];
    const auto rows = static_cast<uint32_t>(tensor.logical_volume() / width);
    return ttnn::reshape(tensor, ttnn::Shape({rows, width}));
}

void add_bias_grad(const autograd::TensorPtr& bias, const ttnn::Tensor& flat_out_grad) {
    if (bias && bias->get_requires_grad()) {
        auto reshaped_bias_grad = ttnn_fixed::sum_over_dim(flat_out_grad, /* axis */ 0);
        auto bias_grad = ttnn::reshape(reshaped_bias_grad, bias->get_value().logical_shape());
        core::distributed::label_grad_like_parameter_shards(bias->get_value(), bias_grad);
        bias->add_grad(bias_grad);
    }
}

}  // namespace

void ttnn_linear_backward(
    const autograd::TensorPtr& tensor,
    const autograd::TensorPtr& weight,
    const autograd::TensorPtr& bias,
    const autograd::TensorPtr& out) {
    const auto& tensor_value = tensor->get_value();
    auto volume_without_features =
        tensor_value.logical_volume() / static_cast<uint64_t>(tensor_value.logical_shape()[-1]);

    auto reshaped_grad = ttnn::reshape(
        out->get_grad(),
        ttnn::Shape({static_cast<uint32_t>(volume_without_features), out->get_grad().logical_shape()[-1]}));

    if (weight->get_requires_grad()) {
        auto reshaped_tensor = ttnn::reshape(
            tensor_value,
            ttnn::Shape({static_cast<uint32_t>(volume_without_features), tensor_value.logical_shape()[-1]}));
        auto reshaped_weight_grad =
            ttnn_fixed::matmul(reshaped_grad, reshaped_tensor, /* transpose_a */ true, /* transpose_b */ false);
        auto weight_grad = ttnn::reshape(reshaped_weight_grad, weight->get_value().logical_shape());
        core::distributed::label_grad_like_parameter_shards(weight->get_value(), weight_grad);
        weight->add_grad(weight_grad);
    }

    if (tensor->get_requires_grad()) {
        auto reshaped_tensor_grad =
            ttnn_fixed::matmul(reshaped_grad, weight->get_value(), /* transpose_a */ false, /* transpose_b */ false);
        auto tensor_grad = ttnn::reshape(reshaped_tensor_grad, tensor_value.logical_shape());
        tensor->add_grad(tensor_grad);
    }

    add_bias_grad(bias, reshaped_grad);
}

void moreh_linear_backward(
    const autograd::TensorPtr& tensor,
    const autograd::TensorPtr& weight,
    const autograd::TensorPtr& bias,
    const autograd::TensorPtr& out) {
    auto tensor_grad = ttnn::empty_like(tensor->get_value());
    auto weight_grad = ttnn::empty_like(weight->get_value());

    auto res = ttnn::moreh_linear_backward(
        out->get_grad(),
        tensor->get_value(),
        weight->get_value(),
        /* are required outputs */ std::vector<bool>{true, true, bias != nullptr},
        bias != nullptr ? std::optional<ttnn::Tensor>(bias->get_value()) : std::optional<ttnn::Tensor>(std::nullopt),
        tensor_grad,
        weight_grad,
        bias ? std::optional<ttnn::Tensor>(ttnn::empty_like(bias->get_value()))
             : std::optional<ttnn::Tensor>(std::nullopt),
        /* input_grad_mem_config */ std::nullopt,
        /* weight_grad_mem_config */ std::nullopt,
        /* bias_grad_mem_config */ std::nullopt,
        /* compute_kernel_config */ core::ComputeKernelConfig::matmul());

    if (!res[0].has_value()) {
        throw std::runtime_error("Tensor gradient is not available");
    }
    tensor->add_grad(res[0].value());

    if (!res[1].has_value()) {
        throw std::runtime_error("Weight gradient is not available");
    }
    weight->add_grad(res[1].value());

    if (res[2].has_value()) {
        bias->add_grad(res[2].value());
    }
}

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
    // Works around https://github.com/tenstorrent/tt-metal/issues/64288: ttnn labels a matmul's output with its
    // operands' shard dims copied as they are. A weight stored [out, in] and sharded by output rows is Shard(-2), so
    // the output is labelled Shard(-2), the sequence, though each device holds a slice of its last dim. Remove this
    // once ttnn labels matmul outputs itself.
    core::distributed::relabel_output_shard_dim(weight->get_value(), -2, value, -1);
    out->set_value(value);

    autograd::GradFunction grad = [weight, bias, tensor, out]() {
        auto tensor_shape = tensor->get_value().logical_shape();
        auto grad_shape = out->get_grad().logical_shape();
        ttnn_linear_backward(tensor, weight, bias, out);
    };

    out->set_node(autograd::add_backward_node(std::move(grad), out, weight, tensor, bias));
    return out;
}

void sharded_weight_linear_backward(
    const autograd::TensorPtr& tensor,
    const autograd::TensorPtr& weight,
    const autograd::TensorPtr& bias,
    const autograd::TensorPtr& out,
    const std::optional<uint32_t> cluster_axis,
    const int32_t dim,
    const uint32_t ring_size,
    const std::optional<ttnn::DataType> reduce_dtype) {
    const auto& tensor_value = tensor->get_value();
    const auto& out_grad = out->get_grad();
    const auto& stripe = weight->get_value();
    const auto& stripe_shape = stripe.logical_shape();
    const uint32_t in_features = tensor_value.logical_shape()[-1];
    const uint32_t out_features = out_grad.logical_shape()[-1];

    if (tensor->get_requires_grad()) {
        tensor->add_grad(
            ttnn_fixed::distributed::all_gather_matmul(out_grad, stripe, cluster_axis, dim, /* transpose_b */ false));
    }

    if (weight->get_requires_grad()) {
        // dW[out, in] = out_grad^T @ tensor, reduce-scattered along the dim the weight is sharded on. The fused op
        // scatters a product along its rows. Those are dW's output features. For a weight sharded along its input
        // features the op computes dW^T = tensor^T @ out_grad instead, whose rows are the input features, and the
        // stripe it leaves on the device is transposed back.
        const auto resolved_reduce_dtype = core::distributed::resolve_reduce_dtype(reduce_dtype);
        const bool fp32_reduce = resolved_reduce_dtype == ttnn::DataType::FLOAT32;
        const uint32_t scattered_features = dim == -2 ? out_features : in_features;
        const uint32_t other_features = dim == -2 ? in_features : out_features;
        ttnn::Tensor weight_grad;
        if (!fp32_reduce &&
            ttnn_fixed::distributed::supports_matmul_reduce_scatter(scattered_features, other_features, cluster_axis)) {
            const bool zero_pad = tensor_value.logical_shape()[-2] % tt::constants::TILE_HEIGHT != 0U;
            const auto d_out = zero_pad ? ttnn::fill_implicit_tile_padding(out_grad, 0.0F) : out_grad;
            const auto x_in = zero_pad ? ttnn::fill_implicit_tile_padding(tensor_value, 0.0F) : tensor_value;
            if (dim == -2) {
                weight_grad = ttnn_fixed::distributed::matmul_reduce_scatter(d_out, x_in, cluster_axis);
            } else {
                weight_grad =
                    ttnn::transpose(ttnn_fixed::distributed::matmul_reduce_scatter(x_in, d_out, cluster_axis), -2, -1);
            }
        } else {
            auto whole_weight_grad = ttnn_fixed::matmul(
                flatten_rows(out_grad), flatten_rows(tensor_value), /* transpose_a */ true, /* transpose_b */ false);
            ttnn::Shape whole_shape(stripe_shape);
            whole_shape[dim] = whole_shape[dim] * ring_size;
            whole_weight_grad = ttnn::reshape(whole_weight_grad, whole_shape);
            if (fp32_reduce && whole_weight_grad.dtype() != ttnn::DataType::FLOAT32) {
                whole_weight_grad = ttnn::typecast(whole_weight_grad, ttnn::DataType::FLOAT32);
            }
            // A column-parallel dW inherits the activation's last-dim TP shard, which can collide with
            // the FSDP scatter. Restore the weight's shard on the other dimension, leaving DP labels intact.
            const int tp_dim = dim == -2 ? -1 : -2;
            core::distributed::relabel_output_shard_dim(stripe, tp_dim, whole_weight_grad, tp_dim);
            weight_grad = ttnn_fixed::distributed::reduce_scatter(
                whole_weight_grad, static_cast<int>(stripe_shape.rank()) + dim, cluster_axis);
        }
        weight_grad = ttnn::multiply(weight_grad, 1.0F / static_cast<float>(ring_size), weight_grad.dtype());
        core::distributed::label_grad_like_parameter_shards(stripe, weight_grad);
        weight->add_grad(weight_grad);
    }

    if (bias && bias->get_requires_grad()) {
        add_bias_grad(bias, flatten_rows(out_grad));
    }
}

autograd::TensorPtr sharded_weight_linear_op(
    const autograd::TensorPtr& tensor,
    const autograd::TensorPtr& weight,
    const autograd::TensorPtr& bias,
    const std::optional<uint32_t> cluster_axis,
    const int32_t dim,
    const std::optional<ttnn::DataType> reduce_dtype) {
    const auto& weight_value = weight->get_value();
    core::distributed::check_sharded_on_axis(weight_value, cluster_axis, dim, "sharded_weight_linear_op", "weight");

    auto out = autograd::create_tensor();

    auto value = ttnn_fixed::distributed::all_gather_matmul(tensor->get_value(), weight_value, cluster_axis, dim);
    if (bias != nullptr) {
        value = ttnn::add(value, bias->get_value());
    }
    out->set_value(value);

    autograd::GradFunction grad = [weight, bias, tensor, out, cluster_axis, dim, reduce_dtype]() {
        const auto features = dim == -2 ? out->get_grad().logical_shape()[-1] : tensor->get_value().logical_shape()[-1];
        const auto held = weight->get_value().logical_shape()[dim];
        if (held == features) {
            // The weight was gathered since the forward.
            ttnn_linear_backward(tensor, weight, bias, out);
            return;
        }
        sharded_weight_linear_backward(tensor, weight, bias, out, cluster_axis, dim, features / held, reduce_dtype);
    };

    out->set_node(autograd::add_backward_node(std::move(grad), out, weight, tensor, bias));
    return out;
}

}  // namespace ttml::ops

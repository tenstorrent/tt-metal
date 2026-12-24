// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "linear_op.hpp"

#include "autograd/auto_context.hpp"
#include "autograd/graph_utils.hpp"
#include "core/compute_kernel_config.hpp"
#include "core/distributed/distributed.hpp"
#include "ops/distributed/comm_ops.hpp"
#include "ttnn/operations/copy/typecast/typecast.hpp"
#include "ttnn/operations/creation/creation.hpp"
#include "ttnn/operations/data_movement/fill_pad/fill_pad.hpp"
#include "ttnn/operations/data_movement/transpose/transpose.hpp"
#include "ttnn/operations/eltwise/binary/binary.hpp"
#include "ttnn/operations/experimental/minimal_matmul/minimal_matmul.hpp"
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

// a^T @ b for two matrices with the same rows, a [R, A] and b [R, B]: [A, B]. Batch entries of both are more rows.
// a is transposed first for ttnn's minimal matmul; caller ensures A fills whole tiles.
ttnn::Tensor transposed_matmul(const ttnn::Tensor& a, const ttnn::Tensor& b) {
    const auto a_matrix = flatten_rows(a);
    const auto b_matrix = flatten_rows(b);
    // Subblocks of 4 x 1 tiles: the fastest shape that fits the fp32 accumulation, measured on these products.
    const ttnn::experimental::prim::MinimalMatmulConfig config{
        /* M_block_size */ 8U,
        /* K_block_size */ 8U,
        /* N_block_size */ 8U,
        /* subblock_h */ 4U,
        /* subblock_w */ 1U,
        a.device()->compute_with_storage_grid_size()};
    return ttnn::experimental::minimal_matmul(
        ttnn::transpose(a_matrix, -2, -1),
        b_matrix,
        /* bias_tensor */ std::nullopt,
        /* fused_activation */ std::nullopt,
        config,
        /* memory_config */ std::nullopt,
        /* dtype */ std::nullopt,
        core::ComputeKernelConfig::matmul());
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

autograd::TensorPtr all_gather_linear_op(
    const autograd::TensorPtr& tensor,
    const autograd::TensorPtr& weight,
    const autograd::TensorPtr& bias,
    const std::optional<uint32_t> cluster_axis) {
    const auto& tensor_value = tensor->get_value();
    const auto& stripe_shape = tensor_value.logical_shape();
    const int rows_dim = static_cast<int>(stripe_shape.rank()) - 2;
    core::distributed::check_sharded_on_axis(tensor_value, cluster_axis, -2, "all_gather_linear_op", "tensor");

    // Fused only where the backward is fused too: its activation's grad is a matmul + reduce-scatter of the whole rows,
    // and its weight grad's minimal_matmul requires whole-tile output features per device.
    const uint32_t out_features = weight->get_value().logical_shape()[-2];
    if (out_features % tt::constants::TILE_HEIGHT != 0U ||
        !ttnn_fixed::distributed::supports_matmul_reduce_scatter(
            stripe_shape[-2], stripe_shape[-1], cluster_axis, /* rows_are_sharded */ true)) {
        return linear_op(
            distributed::all_gather(tensor, rows_dim, cluster_axis, distributed::GradOutputType::SHARDED),
            weight,
            bias);
    }
    auto out = autograd::create_tensor();
    // The weight's grad needs the gathered input again, so with a backward to come the op keeps it in its buffer.
    const bool keep = weight->get_requires_grad() && autograd::ctx().get_gradient_mode() == autograd::GradMode::ENABLED;
    auto [value, whole] = ttnn_fixed::distributed::all_gather_rows_matmul(
        tensor->get_value(), weight->get_value(), cluster_axis, /* transpose_b */ true, keep);
    if (bias != nullptr) {
        value = ttnn::add(value, bias->get_value());
    }
    out->set_value(value);

    autograd::GradFunction grad =
        [weight, bias, tensor, out, cluster_axis, rows_dim, whole = std::move(whole)]() mutable {
            const auto& out_grad = out->get_grad();
            const auto& stripe = tensor->get_value();
            const auto& weight_value = weight->get_value();

            // The weight's grad, out_grad^T @ all_gather(tensor), runs first so the kept gathered input can be freed
            // before matmul_reduce_scatter allocates its own full-sequence workspace.
            if (weight->get_requires_grad()) {
                // The forward kept the gathered tensor, unless the weight was frozen then.
                const auto gathered =
                    whole.has_value() ? *whole : ttnn_fixed::distributed::all_gather(stripe, rows_dim, cluster_axis);
                auto weight_grad = ttnn::reshape(transposed_matmul(out_grad, gathered), weight_value.logical_shape());
                whole.reset();
                core::distributed::label_grad_like_parameter_shards(weight_value, weight_grad);
                weight->add_grad(weight_grad);
            } else {
                whole.reset();
            }

            // The activation's grad, out_grad @ weight, is a partial sum on every device: summed over the axis, every
            // device keeps the rows of its own stripe.
            if (tensor->get_requires_grad()) {
                tensor->add_grad(ttnn_fixed::distributed::matmul_reduce_scatter(
                    out_grad, weight_value, cluster_axis, /* transpose_a */ false, /* transpose_b */ false));
            }

            if (bias && bias->get_requires_grad()) {
                add_bias_grad(bias, flatten_rows(out_grad));
            }
        };

    out->set_node(autograd::add_backward_node(std::move(grad), out, weight, tensor, bias));
    return out;
}

autograd::TensorPtr reduce_scatter_linear_op(
    const autograd::TensorPtr& tensor, const autograd::TensorPtr& weight, const std::optional<uint32_t> cluster_axis) {
    const auto& input_shape = tensor->get_value().logical_shape();
    const int rows_dim = static_cast<int>(input_shape.rank()) - 2;
    const uint32_t rows = input_shape[-2];
    const uint32_t out_features = weight->get_value().logical_shape()[-2];
    if (!ttnn_fixed::distributed::supports_matmul_reduce_scatter(rows, out_features, cluster_axis)) {
        return distributed::reduce_scatter(linear_op(tensor, weight, nullptr), rows_dim, cluster_axis);
    }
    auto out = autograd::create_tensor();
    out->set_value(ttnn_fixed::distributed::matmul_reduce_scatter(
        tensor->get_value(), weight->get_value(), cluster_axis, /* transpose_a */ false, /* transpose_b */ true));

    autograd::GradFunction grad = [weight, tensor, out, cluster_axis, rows_dim]() {
        const auto& out_grad = out->get_grad();
        const auto& tensor_value = tensor->get_value();
        const auto& weight_value = weight->get_value();

        const bool weight_needs_grad = weight->get_requires_grad();
        // Every device holds its stripe of the output's grad along the rows. The activation's grad,
        // all_gather(out_grad) @ weight, gathers the stripes inside its matmul.
        std::optional<ttnn::Tensor> whole_grad;
        if (tensor->get_requires_grad()) {
            auto [tensor_grad, gathered_grad] = ttnn_fixed::distributed::all_gather_rows_matmul(
                out_grad, weight_value, cluster_axis, /* transpose_b */ false, weight_needs_grad);
            whole_grad = std::move(gathered_grad);
            tensor->add_grad(tensor_grad);
        }

        // The weight's grad, all_gather(out_grad)^T @ tensor, needs no second gather: that op left the gathered grad
        // in its buffer. Without an activation's grad to compute there is no such op, and the grad is gathered alone.
        if (weight_needs_grad) {
            const auto gathered = whole_grad.has_value()
                                      ? *whole_grad
                                      : ttnn_fixed::distributed::all_gather(out_grad, rows_dim, cluster_axis);
            // The forward is tensor @ weight^T: the weight is that matmul's second operand.
            auto weight_grad = *ttnn_fixed::matmul_backward(
                                    tensor_value,
                                    weight_value,
                                    gathered,
                                    /* transpose_a */ false,
                                    /* transpose_b */ true,
                                    {.a = false, .b = true})
                                    .second;
            core::distributed::label_grad_like_parameter_shards(weight_value, weight_grad);
            weight->add_grad(weight_grad);
        }
    };

    out->set_node(autograd::add_backward_node(std::move(grad), out, weight, tensor));
    return out;
}

}  // namespace ttml::ops

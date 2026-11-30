// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "losses.hpp"

#include <stdexcept>
#include <ttnn/types.hpp>

#include "autograd/auto_context.hpp"
#include "autograd/graph_utils.hpp"
#include "core/compute_kernel_config.hpp"
#include "core/sub_devices.hpp"
#include "core/tt_tensor_utils.hpp"
#include "metal/operations.hpp"
#include "ops/binary_ops.hpp"
#include "ops/unary_ops.hpp"
#include "ttnn/operations/moreh/moreh_nll_loss/moreh_nll_loss.hpp"
#include "ttnn/operations/moreh/moreh_nll_loss_backward/moreh_nll_loss_backward.hpp"
#include "ttnn/operations/reduction/generic/generic_reductions.hpp"
#include "ttnn_fixed/trivial_ttnn_ops.hpp"

namespace ttml::ops {

autograd::TensorPtr mse_loss(
    const autograd::TensorPtr& prediction, const autograd::TensorPtr& target, ReduceType reduce) {
    auto difference = ops::sub(target, prediction);  // TODO: @rfurko-tt use "ttnn::squared_difference"
    auto squared_difference =
        ops::mul(difference, difference);  // TODO: need to add backward "ttnn::squared_difference_bw" might be faster
    if (reduce == ReduceType::MEAN) {
        return ops::mean(squared_difference);
    } else {
        throw std::logic_error("Unsupported MSE reduction type");
    }
}

autograd::TensorPtr cross_entropy_loss(
    const autograd::TensorPtr& prediction, const autograd::TensorPtr& target, ReduceType reduce) {
    if (reduce != ReduceType::NONE && reduce != ReduceType::MEAN) {
        throw std::logic_error(fmt::format(
            "Unsupported cross entropy reduction type, only NONE and MEAN are supported. Got: {}",
            enchantum::to_string(reduce)));
    }

    auto prediction_shape = prediction->get_shape();
    auto target_shape = target->get_shape();

    if (prediction_shape.rank() != 4U || target_shape.rank() != 2U) {
        throw std::logic_error(
            fmt::format(
                "Cross entropy loss expects: prediction rank = 4, target rank = 2.\n"
                "Got: prediction shape {}, target shape {}",
                prediction_shape,
                target_shape));
    }

    if (prediction_shape[0] != target_shape[0]) {
        throw std::logic_error(
            fmt::format(
                "Cross entropy loss: batch dimension (dim 0) must match.\n"
                "Got: prediction shape {}, target shape {}",
                prediction_shape,
                target_shape));
    }

    if (prediction_shape[-2] != target_shape[-1]) {
        throw std::logic_error(
            fmt::format(
                "Cross entropy loss: prediction dim -2 must equal target dim -1.\n"
                "Got: prediction shape {}, target shape {}",
                prediction_shape,
                target_shape));
    }

    auto loss = ttml::metal::cross_entropy_fw(prediction->get_value(), target->get_value());
    autograd::TensorPtr out;

    if (reduce == ReduceType::NONE) {
        out = autograd::create_tensor(loss);
    } else {
        auto shape = ttnn::Shape({1, 1, 1, 1});
        out = autograd::create_tensor(core::empty(shape, &autograd::ctx().get_device(), loss.memory_config()));
        ttnn::mean(
            loss,
            /* dim */ std::nullopt,
            /* keepdim */ true,
            /* memory_config */ std::nullopt,
            /* compute_kernel_config */ core::ComputeKernelConfig::precise(),
            /* scalar */ 1.0F,
            core::sub_core_grids(),
            /* fast_and_approximate_mode */ false,
            /* output_layout */ std::nullopt,
            /* output */ out->get_value());
    }
    autograd::GradFunction grad = [target, prediction, out, reduce]() {
        float scaler = 1.0F;
        if (reduce == ReduceType::MEAN) {
            auto volume = target->get_value().logical_volume();
            scaler = 1.0F / static_cast<float>(volume);
        }
        auto grad =
            ttml::metal::cross_entropy_bw(prediction->get_value(), target->get_value(), out->get_grad(), scaler);
        prediction->add_grad(grad);
    };

    out->set_node(autograd::add_backward_node(std::move(grad), out, prediction, target));
    return out;
}

autograd::TensorPtr nll_loss(
    const autograd::TensorPtr& prediction, const autograd::TensorPtr& target, ReduceType reduce) {
    if (reduce != ReduceType::MEAN) {
        throw std::logic_error("Unsupported NLL reduction type, only MEAN is supported");
    }

    auto* device = &autograd::ctx().get_device();
    auto divisor = core::empty(ttnn::Shape({1, 1}), device, prediction->get_value().memory_config());

    auto tensor_shape = prediction->get_value().logical_shape();
    uint32_t Ndim = tensor_shape[0] * tensor_shape[1] * tensor_shape[2];
    uint32_t Cdim = tensor_shape[3];
    auto reshaped_tensor = ttnn::reshape(prediction->get_value(), ttnn::Shape({Ndim, Cdim}));
    auto loss_tensor = ttnn::moreh_nll_loss(
        reshaped_tensor,
        target->get_value(),
        /* reduction */ "mean",
        /* weight_tensor */ std::nullopt,
        /* divisor_tensor */ divisor,
        /* output_tensor */ std::nullopt,
        /* ignore_index */ -100,
        /* memory_config */ prediction->get_value().memory_config(),
        /* compute_kernel_config */ core::ComputeKernelConfig::precise());
    auto out = autograd::create_tensor(loss_tensor);

    autograd::GradFunction grad = [prediction, target, out, Ndim, Cdim, device, divisor]() {
        auto out_grad = core::empty(ttnn::Shape({Ndim, Cdim}), device, prediction->get_value().memory_config());
        auto grad = ttnn::moreh_nll_loss_backward(
            target->get_value(),
            out->get_grad(),
            /* reduction_mean */ true,
            /* weight_tensor */ std::nullopt,
            /* input_grad_tensor */ out_grad,
            /* divisor_tensor */ divisor,
            /* ignore_index */ -100,
            /* memory_config */ std::nullopt,
            /* compute_kernel_config */ core::ComputeKernelConfig::precise());
        grad = ttnn::reshape(grad, prediction->get_value().logical_shape());
        prediction->add_grad(grad);
    };
    out->set_node(autograd::add_backward_node(std::move(grad), out, prediction, target));

    return out;
}

}  // namespace ttml::ops

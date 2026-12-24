// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "moreh_softmax_backward_nanobind.hpp"

#include <optional>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include "moreh_softmax_backward.hpp"
#include "ttnn-nanobind/bind_function.hpp"
#include "ttnn-nanobind/deprecation.hpp"
#include "ttnn-nanobind/export_enum.hpp"

namespace ttnn::operations::moreh::moreh_softmax_backward {
namespace {
Tensor moreh_softmax_backward_with_warning(
    const Tensor& output_tensor,
    const Tensor& output_grad_tensor,
    uint32_t dim,
    const std::optional<Tensor>& input_grad_tensor,
    MorehSoftmaxBackwardOp op,
    MorehSoftmaxBackwardOpParallelizationStrategy strategy,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config) {
    ttnn::warn_deprecated(
        "ttnn.moreh_softmax_backward", "ttml.ops.metal.softmax_backward from tt-train (last dimension only)");
    return ttnn::moreh_softmax_backward(
        output_tensor, output_grad_tensor, dim, input_grad_tensor, op, strategy, memory_config, compute_kernel_config);
}

Tensor moreh_softmin_backward_with_warning(
    const Tensor& output_tensor,
    const Tensor& output_grad_tensor,
    uint32_t dim,
    const std::optional<Tensor>& input_grad_tensor,
    MorehSoftmaxBackwardOp op,
    MorehSoftmaxBackwardOpParallelizationStrategy strategy,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config) {
    ttnn::warn_deprecated(
        "ttnn.moreh_softmin_backward",
        "the negated ttml.ops.metal.softmax_backward from tt-train (last dimension only)");
    return ttnn::moreh_softmin_backward(
        output_tensor, output_grad_tensor, dim, input_grad_tensor, op, strategy, memory_config, compute_kernel_config);
}

Tensor moreh_logsoftmax_backward_with_warning(
    const Tensor& output_tensor,
    const Tensor& output_grad_tensor,
    uint32_t dim,
    const std::optional<Tensor>& input_grad_tensor,
    MorehSoftmaxBackwardOp op,
    MorehSoftmaxBackwardOpParallelizationStrategy strategy,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config) {
    ttnn::warn_deprecated(
        "ttnn.moreh_logsoftmax_backward", "ttml.ops.unary.log_softmax from tt-train and its autograd backward");
    return ttnn::moreh_logsoftmax_backward(
        output_tensor, output_grad_tensor, dim, input_grad_tensor, op, strategy, memory_config, compute_kernel_config);
}
}  // namespace

void bind_moreh_softmax_backward_operation(nb::module_& mod) {
    export_enum<MorehSoftmaxBackwardOp>(mod, "MorehSoftmaxBackwardOp");
    export_enum<MorehSoftmaxBackwardOpParallelizationStrategy>(mod, "MorehSoftmaxBackwardOpParallelizationStrategy");

    const auto* moreh_softmax_backward_doc =
        R"doc(
        Moreh Softmax Backward Operation

        .. deprecated:: 0.86
           For the last dimension, use ``ttml.ops.metal.softmax_backward`` from tt-train.
           There is no drop-in replacement for other dimensions.
        )doc";

    ttnn::bind_function<"moreh_softmax_backward">(
        mod,
        moreh_softmax_backward_doc,
        &moreh_softmax_backward_with_warning,
        nb::arg("output_tensor"),
        nb::arg("output_grad_tensor"),
        nb::arg("dim"),
        nb::kw_only(),
        nb::arg("input_grad_tensor") = nb::none(),
        nb::arg("op") = MorehSoftmaxBackwardOp::SOFTMAX,
        nb::arg("strategy") = MorehSoftmaxBackwardOpParallelizationStrategy::NONE,
        nb::arg("memory_config") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none());

    const auto* moreh_softmin_backward_doc =
        R"doc(
        Moreh Softmin Backward Operation

        .. deprecated:: 0.86
           There is no drop-in replacement. For the last dimension, negate the result of
           ``ttml.ops.metal.softmax_backward`` from tt-train, called with the softmin output.
        )doc";

    ttnn::bind_function<"moreh_softmin_backward">(
        mod,
        moreh_softmin_backward_doc,
        &moreh_softmin_backward_with_warning,
        nb::arg("output_tensor"),
        nb::arg("output_grad_tensor"),
        nb::arg("dim"),
        nb::kw_only(),
        nb::arg("input_grad_tensor") = nb::none(),
        nb::arg("op") = MorehSoftmaxBackwardOp::SOFTMIN,
        nb::arg("strategy") = MorehSoftmaxBackwardOpParallelizationStrategy::NONE,
        nb::arg("memory_config") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none());

    const auto* moreh_logsoftmax_backward_doc =
        R"doc(
        Moreh LogSoftmax Backward Operation

        .. deprecated:: 0.86
           There is no drop-in replacement. For tt-train autograd tensors, ``ttml.ops.unary.log_softmax``
           computes this gradient in its backward.
        )doc";

    ttnn::bind_function<"moreh_logsoftmax_backward">(
        mod,
        moreh_logsoftmax_backward_doc,
        &moreh_logsoftmax_backward_with_warning,
        nb::arg("output_tensor"),
        nb::arg("output_grad_tensor"),
        nb::arg("dim"),
        nb::kw_only(),
        nb::arg("input_grad_tensor") = nb::none(),
        nb::arg("op") = MorehSoftmaxBackwardOp::LOGSOFTMAX,
        nb::arg("strategy") = MorehSoftmaxBackwardOpParallelizationStrategy::NONE,
        nb::arg("memory_config") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none());
}

}  // namespace ttnn::operations::moreh::moreh_softmax_backward

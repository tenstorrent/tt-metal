// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/eltwise/binary/binary.hpp"

#include <numbers>
#include <algorithm>
#include <cstdint>
#include <fmt/format.h>
#include "ttnn/operations/eltwise/unary/unary.hpp"

#include "ttnn/operations/data_movement/slice/slice.hpp"
#include "ttnn/operations/data_movement/copy/copy.hpp"
#include "ttnn/operations/data_movement/bcast/bcast.hpp"
#include "ttnn/operations/eltwise/unary/device/unary_composite_op.hpp"
#include "ttnn/operations/eltwise/unary/unary_composite.hpp"
#include "ttnn/operations/eltwise/binary/binary_composite.hpp"
#include "ttnn/operations/eltwise/unary_backward/unary_backward.hpp"
#include "ttnn/operations/eltwise/binary_backward/binary_backward.hpp"
#include "ttnn/operations/eltwise/binary_backward/device/binary_backward_device_operation.hpp"
#include "ttnn/operations/eltwise/binary_backward/device/binary_backward_op_types.hpp"
#include "ttnn/operations/eltwise/binary_backward/device/binary_backward_op_utils.hpp"
#include "ttnn/operations/eltwise/complex_unary/complex_unary.hpp"
#include "ttnn/operations/reduction/generic/generic_reductions.hpp"
#include "ttnn/operations/data_movement/reshape_view/reshape.hpp"
#include "ttnn/common/constants.hpp"
#include "ttnn/operations/eltwise/ternary/ternary.hpp"
#include "ttnn/operations/creation/creation.hpp"
#include "tools/profiler/op_profiler.hpp"

namespace ttnn::operations::binary_backward {

namespace detail {

// to be used for all binary backward ops to create an empty tensor when there's no preallocated output_tensor
void preallocated_tensors_check(
    std::optional<Tensor>& input_grad,
    std::optional<Tensor>& other_grad,
    const Tensor& input,
    const Tensor& other,
    const std::array<bool, 2>& required_outputs,
    const std::optional<MemoryConfig>& memory_config) {
    TT_FATAL(required_outputs[0] || required_outputs[1], "At least one gradient is expected to be calculated.");

    if (required_outputs[0] && !input_grad.has_value()) {
        input_grad = ttnn::empty_like(input, std::nullopt, std::nullopt, std::nullopt, memory_config);
    }
    if (required_outputs[1] && !other_grad.has_value()) {
        other_grad = ttnn::empty_like(other, std::nullopt, std::nullopt, std::nullopt, memory_config);
    }
}

// addalpha_bw/subalpha_bw fill the first required gradient with ttnn::assign and concat_bw with
// ttnn::slice before the op that fills the second gradient (multiply / neg / slice) validates it,
// so a caller error in the second preallocated grad used to raise only after the first grad was
// already overwritten. Validate every caller-supplied preallocated grad up front instead, the way
// add_bw/sub_bw/rsub_bw do via hard_invariants_reason.
// Only caller-supplied tensors are checked (auto-allocated ones are built to match by
// preallocated_tensors_check), and layout/dtype only where the op that fills the tensor enforces
// them: multiply (addalpha's second grad) and the converting assign/unary writers accept layout or
// dtype mismatches, while slice (concat_bw) requires dtype and page layout to match its spec.
std::optional<std::string> preallocated_grad_reject_reason(
    std::string_view op_name,
    const std::optional<Tensor>& grad,
    const ttnn::Shape& expected_shape,
    const Tensor& spec_reference,
    std::string_view role,
    bool check_layout,
    bool check_dtype) {
    if (!grad.has_value()) {
        return std::nullopt;
    }
    const auto& out = grad.value();
    if (out.storage_type() != StorageType::DEVICE) {
        return fmt::format(
            "{} requires the preallocated {} to be on device, got storage_type={}", op_name, role, out.storage_type());
    }
    if (!out.is_allocated()) {
        return fmt::format(
            "{} requires the preallocated {} to be allocated in a buffer on the device; buffer is null", op_name, role);
    }
    if (out.device() != spec_reference.device()) {
        return fmt::format("{} requires the preallocated {} to be on the same device as the gradient", op_name, role);
    }
    if (out.logical_shape() != expected_shape) {
        return fmt::format(
            "{} requires the preallocated {} logical shape to be {} (the gradient shape the op writes), got {}",
            op_name,
            role,
            expected_shape,
            out.logical_shape());
    }
    if (check_layout && out.layout() != spec_reference.layout()) {
        return fmt::format(
            "{} requires the preallocated {} layout {} to match the gradient tensor's {}",
            op_name,
            role,
            out.layout(),
            spec_reference.layout());
    }
    if (check_dtype && out.dtype() != spec_reference.dtype()) {
        return fmt::format(
            "{} requires the preallocated {} dtype {} to match the gradient tensor's {}",
            op_name,
            role,
            out.dtype(),
            spec_reference.dtype());
    }
    return std::nullopt;
}

// Sum-reduce broadcast axes back to operand shape (mirrors tt-train unbroadcast_grad).
// bf16 ttnn::sum caps ULP tightness; fused broadcast+reduce kernel tracked in #58284.
Tensor reduce_grad_to_operand_shape(
    const Tensor& grad, const ttnn::Shape& operand_shape, const std::optional<MemoryConfig>& memory_config) {
    const auto axes = broadcast_reduce_axes(operand_shape, grad.logical_shape());
    if (axes.empty() && grad.logical_shape().rank() == operand_shape.rank()) {
        return grad;
    }
    Tensor reduced = grad;
    if (!axes.empty()) {
        ttsl::SmallVector<int> axes_int(axes.begin(), axes.end());
        reduced = ttnn::sum(
            grad,
            std::variant<int, int64_t, ttsl::SmallVector<int>>{axes_int},
            /*keepdim=*/true,
            memory_config);
    }
    // sum with keepdim preserves rank; drop leading 1s when operand had fewer axes.
    if (reduced.logical_shape().rank() != operand_shape.rank()) {
        reduced = ttnn::reshape(reduced, operand_shape, memory_config);
    }
    return reduced;
}

// Sum-reduce each gradient back to its operand's shape, so a broadcast operand gets a gradient of its
// own shape, as torch.autograd returns it (mul_bw does the same).
void reduce_grads_to_operand_shapes(
    std::vector<Tensor>& grads,
    const Tensor& input,
    const Tensor& other,
    const std::optional<MemoryConfig>& memory_config) {
    const Tensor* operands[2] = {&input, &other};
    for (size_t i = 0; i < std::min<size_t>(grads.size(), 2); ++i) {
        const auto& shape = operands[i]->logical_shape();
        if (is_broadcasted_over(shape, grads[i].logical_shape())) {
            grads[i] =
                reduce_grad_to_operand_shape(grads[i], shape, memory_config.value_or(operands[i]->memory_config()));
        }
    }
}

// Allocates the required outputs whose operand is not broadcast, shaped like alloc_input / alloc_other. A broadcast
// operand's gradient is reduced by operand_grad and written into a preallocated output only if the caller passed one.
void preallocate_unbroadcast_outputs(
    std::optional<Tensor>& input_grad,
    std::optional<Tensor>& other_grad,
    const Tensor& alloc_input,
    const Tensor& alloc_other,
    const std::vector<bool>& required,
    const Tensor& grad,
    const Tensor& input,
    const Tensor& other,
    const std::optional<MemoryConfig>& memory_config) {
    TT_FATAL(required.at(0) || required.at(1), "At least one gradient is expected to be calculated.");
    const bool allocate_input = required.at(0) && !is_broadcasted_over(input.logical_shape(), grad.logical_shape());
    const bool allocate_other = required.at(1) && !is_broadcasted_over(other.logical_shape(), grad.logical_shape());
    if (allocate_input || allocate_other) {
        preallocated_tensors_check(
            input_grad, other_grad, alloc_input, alloc_other, {allocate_input, allocate_other}, memory_config);
    }
}

// Gradient for one operand of an op with optional preallocated outputs. compute(out) produces the gradient
// at grad's shape, writing into out when given. For a broadcast operand it is computed unwritten, reduced
// to the operand's shape, then copied into the preallocated output if there is one.
template <typename Compute>
std::optional<Tensor> operand_grad(
    const Tensor& grad,
    const Tensor& operand,
    std::optional<Tensor>& preallocated,
    const std::optional<MemoryConfig>& memory_config,
    const Compute& compute) {
    if (!is_broadcasted_over(operand.logical_shape(), grad.logical_shape())) {
        Tensor out = compute(preallocated);
        return preallocated.has_value() ? preallocated : std::optional<Tensor>{out};
    }
    Tensor reduced = reduce_grad_to_operand_shape(
        compute(std::nullopt), operand.logical_shape(), memory_config.value_or(operand.memory_config()));
    if (preallocated.has_value()) {
        ttnn::assign(reduced, preallocated.value());
        return preallocated;
    }
    return reduced;
}

}  // namespace detail

// template parameter min_or_max = TRUE for MAX, FALSE for MIN
template <bool min_or_max>
std::vector<Tensor> _min_or_max_bw(
    const Tensor& grad,
    const Tensor& input,
    const Tensor& other,
    const std::optional<MemoryConfig>& output_mem_config) {
    std::vector<Tensor> grad_tensor;
    grad_tensor.reserve(2);
    Tensor t_scale_grad = ttnn::multiply(grad, 0.5f, std::nullopt, output_mem_config);
    Tensor t_sub = ttnn::subtract(other, input, std::nullopt, output_mem_config);
    Tensor t_sub_gtz = ttnn::gtz(t_sub, output_mem_config);
    // Compare directly: other - input is NaN for two equal infinities, which would hide the tie.
    Tensor t_eq = ttnn::eq(other, input, std::nullopt, output_mem_config);
    Tensor t_sub_ltz = ttnn::ltz(t_sub, output_mem_config);
    // Selects rather than mask multiplies: in float32, 0 * inf and 0 * nan are NaN.
    Tensor tie = ttnn::where(t_eq, t_scale_grad, 0.0f, output_mem_config);
    Tensor grad_other = ttnn::where(t_sub_ltz, grad, tie, output_mem_config);
    Tensor grad_input = ttnn::where(t_sub_gtz, grad, tie, output_mem_config);

    if (min_or_max) {
        // MAX
        grad_tensor.emplace_back(std::move(grad_other));
        grad_tensor.emplace_back(std::move(grad_input));
    } else {
        // MIN
        grad_tensor.emplace_back(std::move(grad_input));
        grad_tensor.emplace_back(std::move(grad_other));
    }
    return grad_tensor;
}

template std::vector<Tensor> _min_or_max_bw<true>(
    const Tensor& grad, const Tensor& input, const Tensor& other, const std::optional<MemoryConfig>& output_mem_config);

template std::vector<Tensor> _min_or_max_bw<false>(
    const Tensor& grad, const Tensor& input, const Tensor& other, const std::optional<MemoryConfig>& output_mem_config);

}  // namespace ttnn::operations::binary_backward

namespace ttnn {

std::vector<Tensor> atan2_bw(
    const Tensor& grad_tensor,
    const Tensor& input_a,
    const Tensor& other,
    const std::optional<MemoryConfig>& output_mem_config) {
    std::vector<Tensor> grad;
    float t_nan = std::nanf("");
    using ttnn::operations::unary::EltwiseUnaryWithParam;
    using ttnn::operations::unary::UnaryOpType;
    std::vector<EltwiseUnaryWithParam> ops_chain = {
        EltwiseUnaryWithParam{UnaryOpType::SQUARE}, EltwiseUnaryWithParam{UnaryOpType::RECIP}};
    Tensor recip_mul = ttnn::multiply(
        grad_tensor,
        ttnn::unary_chain(ttnn::hypot(input_a, other, output_mem_config), ops_chain, output_mem_config),
        std::nullopt,
        output_mem_config);
    Tensor grad_a = ttnn::multiply(other, recip_mul, std::nullopt, output_mem_config);
    Tensor cond = ttnn::logical_and(ttnn::eqz(input_a, output_mem_config), ttnn::eqz(other, output_mem_config));
    grad_a = ttnn::where(cond, t_nan, grad_a, output_mem_config);
    grad.emplace_back(grad_a);
    Tensor grad_b = ttnn::multiply(ttnn::neg(input_a), recip_mul, std::nullopt, output_mem_config);
    grad_b = ttnn::where(cond, t_nan, grad_b, output_mem_config);
    recip_mul.deallocate();
    cond.deallocate();
    grad.emplace_back(grad_b);
    operations::binary_backward::detail::reduce_grads_to_operand_shapes(grad, input_a, other, output_mem_config);
    return grad;
}

std::vector<std::optional<Tensor>> addalpha_bw(
    const Tensor& grad_tensor,
    const Tensor& input_a,
    const Tensor& other,
    float alpha,
    const std::vector<bool>& are_required_outputs,
    const std::optional<MemoryConfig>& output_mem_config,
    std::optional<Tensor> input_grad,
    std::optional<Tensor> other_grad) {
    std::vector<std::optional<Tensor>> result = {std::nullopt, std::nullopt};

    // Each grad has its operand's shape (a broadcast operand's grad is reduced to it), so a preallocated
    // grad must have that shape too. Validate before any write so a bad second grad cannot leave the first
    // overwritten.
    if (auto reason = operations::binary_backward::detail::preallocated_grad_reject_reason(
            "addalpha_bw",
            are_required_outputs[0] ? input_grad : std::nullopt,
            input_a.logical_shape(),
            grad_tensor,
            "input_a_grad",
            /*check_layout=*/true,
            /*check_dtype=*/false);
        reason.has_value()) {
        TT_FATAL(!reason.has_value(), "{}", reason.value_or(std::string{}));
    }
    if (auto reason = operations::binary_backward::detail::preallocated_grad_reject_reason(
            "addalpha_bw",
            are_required_outputs[1] ? other_grad : std::nullopt,
            other.logical_shape(),
            grad_tensor,
            "input_b_grad",
            /*check_layout=*/false,
            /*check_dtype=*/false);
        reason.has_value()) {
        TT_FATAL(!reason.has_value(), "{}", reason.value_or(std::string{}));
    }

    namespace detail = operations::binary_backward::detail;
    detail::preallocate_unbroadcast_outputs(
        input_grad, other_grad, input_a, other, are_required_outputs, grad_tensor, input_a, other, output_mem_config);

    if (are_required_outputs.at(0)) {
        result[0] = detail::operand_grad(
            grad_tensor, input_a, input_grad, output_mem_config, [&](const std::optional<Tensor>& out) {
                return out.has_value() ? ttnn::assign(grad_tensor, out.value()) : grad_tensor;
            });
    }
    if (are_required_outputs.at(1)) {
        result[1] = detail::operand_grad(
            grad_tensor, other, other_grad, output_mem_config, [&](const std::optional<Tensor>& out) {
                return ttnn::multiply(grad_tensor, alpha, std::nullopt, output_mem_config, out);
            });
    }
    return result;
}

std::vector<std::optional<Tensor>> subalpha_bw(
    const Tensor& grad_tensor,
    const Tensor& input_a,
    const Tensor& other,
    float alpha,
    const std::vector<bool>& are_required_outputs,
    const std::optional<MemoryConfig>& output_mem_config,
    std::optional<Tensor> input_grad,
    std::optional<Tensor> other_grad) {
    std::vector<std::optional<Tensor>> result = {std::nullopt, std::nullopt};
    // See addalpha_bw: validate before any write; neg additionally rejects a layout that differs
    // from grad_tensor's, so the second grad's layout is checked here too.
    if (auto reason = operations::binary_backward::detail::preallocated_grad_reject_reason(
            "subalpha_bw",
            are_required_outputs.at(0) ? input_grad : std::nullopt,
            input_a.logical_shape(),
            grad_tensor,
            "input_grad",
            /*check_layout=*/true,
            /*check_dtype=*/false);
        reason.has_value()) {
        TT_FATAL(!reason.has_value(), "{}", reason.value_or(std::string{}));
    }
    if (auto reason = operations::binary_backward::detail::preallocated_grad_reject_reason(
            "subalpha_bw",
            are_required_outputs.at(1) ? other_grad : std::nullopt,
            other.logical_shape(),
            grad_tensor,
            "other_grad",
            /*check_layout=*/true,
            /*check_dtype=*/false);
        reason.has_value()) {
        TT_FATAL(!reason.has_value(), "{}", reason.value_or(std::string{}));
    }
    namespace detail = operations::binary_backward::detail;
    detail::preallocate_unbroadcast_outputs(
        input_grad, other_grad, input_a, other, are_required_outputs, grad_tensor, input_a, other, output_mem_config);
    if (are_required_outputs.at(0)) {
        result[0] = detail::operand_grad(
            grad_tensor, input_a, input_grad, output_mem_config, [&](const std::optional<Tensor>& out) {
                return out.has_value() ? ttnn::assign(grad_tensor, out.value()) : grad_tensor;
            });
    }
    if (are_required_outputs.at(1)) {
        result[1] = detail::operand_grad(
            grad_tensor, other, other_grad, output_mem_config, [&](const std::optional<Tensor>& out) {
                Tensor negated = ttnn::neg(grad_tensor, output_mem_config, out);
                return ttnn::multiply(negated, alpha, std::nullopt, output_mem_config, out);
            });
    }

    return result;
}

std::vector<std::optional<Tensor>> add_bw(
    const Tensor& grad_tensor,
    const Tensor& input_tensor,
    float /*alpha*/,
    const std::optional<MemoryConfig>& output_mem_config,
    std::optional<Tensor> input_grad) {
    std::vector<std::optional<Tensor>> result;
    if (!input_grad.has_value()) {
        input_grad = ttnn::empty_like(input_tensor, std::nullopt, std::nullopt, std::nullopt, output_mem_config);
    }
    ttnn::assign(grad_tensor, input_grad.value());
    result.emplace_back(input_grad);
    return result;
}

std::vector<std::optional<Tensor>> add_bw(
    const Tensor& grad_tensor_arg,
    const Tensor& input_tensor_arg,
    const Tensor& other_tensor_arg,
    const std::vector<bool>& are_required_outputs,
    const std::optional<MemoryConfig>& output_mem_config,
    std::optional<Tensor> input_grad,
    std::optional<Tensor> other_grad) {
    // Drop preallocated grads for masked-off slots so the fused op never validates or
    // threads a spec it won't emit (compute_output_specs returns preallocated->spec() as-is).
    if (!are_required_outputs.at(0)) {
        input_grad.reset();
    }
    if (!are_required_outputs.at(1)) {
        other_grad.reset();
    }
    const auto hard = operations::binary_backward::BinaryBackwardDeviceOperation::hard_invariants_reason(
        operations::binary_backward::BinaryBackwardOpType::ADD_BW,
        grad_tensor_arg,
        input_tensor_arg,
        other_tensor_arg,
        input_grad,
        other_grad);
    TT_FATAL(!hard.has_value(), "{}", hard.value_or(std::string{}));
    const auto soft = operations::binary_backward::BinaryBackwardDeviceOperation::soft_fallback_reason(
        operations::binary_backward::BinaryBackwardOpType::ADD_BW,
        grad_tensor_arg,
        input_tensor_arg,
        other_tensor_arg,
        {output_mem_config.value_or(input_tensor_arg.memory_config()),
         output_mem_config.value_or(other_tensor_arg.memory_config())},
        {are_required_outputs.at(0), are_required_outputs.at(1)},
        input_grad,
        other_grad);
    if (!soft.has_value()) {
        auto outs = operations::binary_backward::launch_binary_backward(
            operations::binary_backward::BinaryBackwardOpType::ADD_BW,
            grad_tensor_arg,
            input_tensor_arg,
            other_tensor_arg,
            tt::tt_metal::DataType::INVALID,
            {output_mem_config.value_or(input_tensor_arg.memory_config()),
             output_mem_config.value_or(other_tensor_arg.memory_config())},
            {are_required_outputs.at(0), are_required_outputs.at(1)},
            input_grad,
            other_grad);
        return {
            are_required_outputs.at(0) ? std::optional<Tensor>{outs[0]} : std::nullopt,
            are_required_outputs.at(1) ? std::optional<Tensor>{outs[1]} : std::nullopt};
    }

    std::vector<std::optional<Tensor>> result = {std::nullopt, std::nullopt};
    operations::binary_backward::detail::preallocated_tensors_check(
        input_grad,
        other_grad,
        input_tensor_arg,
        other_tensor_arg,
        {are_required_outputs[0], are_required_outputs[1]},
        output_mem_config);

    // d(a+b)/da = grad, d(a+b)/db = grad. Both slots reduce back to operand shape when
    // the forward broadcast, so grads always match operand.shape.
    const auto input_needs_reduce = operations::binary_backward::is_broadcasted_over(
        input_tensor_arg.logical_shape(), grad_tensor_arg.logical_shape());
    const auto other_needs_reduce = operations::binary_backward::is_broadcasted_over(
        other_tensor_arg.logical_shape(), grad_tensor_arg.logical_shape());

    if (are_required_outputs.at(0)) {
        if (input_needs_reduce) {
            Tensor grad_a = operations::binary_backward::detail::reduce_grad_to_operand_shape(
                grad_tensor_arg, input_tensor_arg.logical_shape(), output_mem_config);
            ttnn::assign(grad_a, input_grad.value());
        } else {
            ttnn::assign(grad_tensor_arg, input_grad.value());
        }
        result[0] = input_grad;
    }
    if (are_required_outputs.at(1)) {
        if (other_needs_reduce) {
            Tensor grad_b = operations::binary_backward::detail::reduce_grad_to_operand_shape(
                grad_tensor_arg, other_tensor_arg.logical_shape(), output_mem_config);
            ttnn::assign(grad_b, other_grad.value());
        } else {
            ttnn::assign(grad_tensor_arg, other_grad.value());
        }
        result[1] = other_grad;
    }
    return result;
}

std::vector<ComplexTensor> add_bw(
    const ComplexTensor& grad_tensor,
    const ComplexTensor& /*input_a*/,
    const ComplexTensor& /*other*/,
    float alpha,
    const std::optional<MemoryConfig>& output_mem_config) {
    std::vector<ComplexTensor> grad_tensor_res;
    ComplexTensor grad_a = grad_tensor;
    grad_tensor_res.emplace_back(grad_a);
    const Tensor& grad_r = grad_tensor.real();
    const Tensor& grad_i = grad_tensor.imag();
    ComplexTensor grad_b = ComplexTensor(
        {ttnn::multiply(grad_r, alpha, std::nullopt, output_mem_config),
         ttnn::multiply(grad_i, alpha, std::nullopt, output_mem_config)});
    grad_tensor_res.emplace_back(grad_b);
    return grad_tensor_res;
}

std::vector<std::optional<Tensor>> sub_bw(
    const Tensor& grad_tensor,
    const Tensor& input_tensor,
    float /*alpha*/,
    const std::optional<MemoryConfig>& output_mem_config,
    std::optional<Tensor> input_grad) {
    std::vector<std::optional<Tensor>> result;
    result.emplace_back(
        input_grad.has_value()
            ? ttnn::assign(grad_tensor, input_grad.value())
            : ttnn::assign(
                  grad_tensor,
                  ttnn::empty_like(input_tensor, std::nullopt, std::nullopt, std::nullopt, output_mem_config)));
    return result;
}

std::vector<std::optional<Tensor>> sub_bw(
    const Tensor& grad_tensor_arg,
    const Tensor& input_tensor_arg,
    const Tensor& other_tensor_arg,
    const std::vector<bool>& are_required_outputs,
    const std::optional<MemoryConfig>& output_mem_config,
    const std::optional<Tensor>& input_grad_in,
    const std::optional<Tensor>& other_grad_in) {
    std::optional<Tensor> input_grad = input_grad_in;
    std::optional<Tensor> other_grad = other_grad_in;
    if (!are_required_outputs.at(0)) {
        input_grad.reset();
    }
    if (!are_required_outputs.at(1)) {
        other_grad.reset();
    }
    const auto hard = operations::binary_backward::BinaryBackwardDeviceOperation::hard_invariants_reason(
        operations::binary_backward::BinaryBackwardOpType::SUB_BW,
        grad_tensor_arg,
        input_tensor_arg,
        other_tensor_arg,
        input_grad,
        other_grad);
    TT_FATAL(!hard.has_value(), "{}", hard.value_or(std::string{}));
    const auto soft = operations::binary_backward::BinaryBackwardDeviceOperation::soft_fallback_reason(
        operations::binary_backward::BinaryBackwardOpType::SUB_BW,
        grad_tensor_arg,
        input_tensor_arg,
        other_tensor_arg,
        {output_mem_config.value_or(input_tensor_arg.memory_config()),
         output_mem_config.value_or(other_tensor_arg.memory_config())},
        {are_required_outputs.at(0), are_required_outputs.at(1)},
        input_grad,
        other_grad);
    if (!soft.has_value()) {
        auto outs = operations::binary_backward::launch_binary_backward(
            operations::binary_backward::BinaryBackwardOpType::SUB_BW,
            grad_tensor_arg,
            input_tensor_arg,
            other_tensor_arg,
            tt::tt_metal::DataType::INVALID,
            {output_mem_config.value_or(input_tensor_arg.memory_config()),
             output_mem_config.value_or(other_tensor_arg.memory_config())},
            {are_required_outputs.at(0), are_required_outputs.at(1)},
            input_grad,
            other_grad);
        return {
            are_required_outputs.at(0) ? std::optional<Tensor>{outs[0]} : std::nullopt,
            are_required_outputs.at(1) ? std::optional<Tensor>{outs[1]} : std::nullopt};
    }

    std::vector<std::optional<Tensor>> result = {std::nullopt, std::nullopt};
    operations::binary_backward::detail::preallocated_tensors_check(
        input_grad,
        other_grad,
        input_tensor_arg,
        other_tensor_arg,
        {are_required_outputs[0], are_required_outputs[1]},
        output_mem_config);

    // d(a-b)/da = grad, d(a-b)/db = -grad. Broadcast reduce writes grads at operand shape.
    const auto input_needs_reduce = operations::binary_backward::is_broadcasted_over(
        input_tensor_arg.logical_shape(), grad_tensor_arg.logical_shape());
    const auto other_needs_reduce = operations::binary_backward::is_broadcasted_over(
        other_tensor_arg.logical_shape(), grad_tensor_arg.logical_shape());

    if (are_required_outputs.at(0)) {
        if (input_needs_reduce) {
            Tensor grad_a = operations::binary_backward::detail::reduce_grad_to_operand_shape(
                grad_tensor_arg, input_tensor_arg.logical_shape(), output_mem_config);
            ttnn::assign(grad_a, input_grad.value());
        } else {
            ttnn::assign(grad_tensor_arg, input_grad.value());
        }
        result[0] = input_grad;
    }
    if (are_required_outputs.at(1)) {
        if (other_needs_reduce) {
            Tensor grad_b = ttnn::neg(grad_tensor_arg, output_mem_config);
            grad_b = operations::binary_backward::detail::reduce_grad_to_operand_shape(
                grad_b, other_tensor_arg.logical_shape(), output_mem_config);
            ttnn::assign(grad_b, other_grad.value());
        } else {
            ttnn::neg(grad_tensor_arg, output_mem_config, other_grad);
        }
        result[1] = other_grad;
    }
    return result;
}

std::vector<ComplexTensor> sub_bw(
    const ComplexTensor& grad_tensor,
    const ComplexTensor& /*input_a*/,
    const ComplexTensor& /*other*/,
    float alpha,
    const std::optional<MemoryConfig>& output_mem_config) {
    std::vector<ComplexTensor> grad_tensor_res;
    grad_tensor_res.emplace_back(grad_tensor);
    const Tensor& grad_r = grad_tensor.real();
    const Tensor& grad_i = grad_tensor.imag();
    using ttnn::operations::unary::EltwiseUnaryWithParam;
    using ttnn::operations::unary::UnaryOpType;
    std::vector<EltwiseUnaryWithParam> ops_chain = {
        EltwiseUnaryWithParam{UnaryOpType::NEG}, EltwiseUnaryWithParam{UnaryOpType::MUL_UNARY_SFPU, alpha}};
    ComplexTensor grad_b = ComplexTensor(
        {ttnn::unary_chain(grad_r, ops_chain, output_mem_config),
         ttnn::unary_chain(grad_i, ops_chain, output_mem_config)});
    grad_tensor_res.emplace_back(grad_b);
    return grad_tensor_res;
}

std::vector<Tensor> xlogy_bw(
    const Tensor& grad_tensor,
    const Tensor& input_a,
    const Tensor& other,
    const std::optional<MemoryConfig>& output_mem_config) {
    std::vector<Tensor> grad;
    using ttnn::operations::unary::EltwiseUnaryWithParam;
    using ttnn::operations::unary::UnaryOpType;
    const std::array reciprocal_it = {EltwiseUnaryWithParam{UnaryOpType::RECIP}};

    Tensor grad1_result = ttnn::log(other, true, output_mem_config);
    // eqz(a), eqz(grad) and le(b, 0) all stay standalone dispatches. Folded as operand
    // activations the two EQZ would run after the LLK broadcast datacopy on a
    // subtile-broadcast operand, which reads a bfloat16 subnormal as zero, so the guard
    // would fire for an a or a grad that is not zero. Folding LEZ would separately change
    // which b counts as zero, since le(b, 0.0f) is denormals-are-zero and LEZ is not.
    //
    // torch takes grad_a as zero for a zero upstream gradient whenever b is not nan, so a
    // zero gradient joins the a == 0 case rather than reaching the multiply and forming
    // 0 * -inf (b == 0) or 0 * nan (b < 0). b == nan still falls through, since le(nan, 0)
    // is false.
    grad1_result = ttnn::where(
        ttnn::logical_and(
            ttnn::logical_or(
                ttnn::eqz(input_a, output_mem_config),
                ttnn::eqz(grad_tensor, output_mem_config),
                std::nullopt,
                output_mem_config),
            ttnn::le(other, 0.0f, std::nullopt, output_mem_config),
            std::nullopt,
            output_mem_config),
        0.0f,
        ttnn::where(ttnn::ltz(other, output_mem_config), std::nanf(" "), grad1_result, output_mem_config),
        output_mem_config);
    // A where on eq(input_a, nan) stood here. Nothing is equal to nan, itself
    // included, so it never selected and cost two dispatches to never select.
    // Removing it is not a behaviour change; torch.xlogy takes log(b) as the
    // gradient in a whatever a is, so it would have been wrong if it had fired.
    grad1_result = ttnn::multiply(grad_tensor, grad1_result, std::nullopt, output_mem_config);

    grad.emplace_back(grad1_result);
    Tensor div_result =
        ttnn::multiply(input_a, other, std::nullopt, output_mem_config, std::nullopt, {}, {}, reciprocal_it);
    Tensor grad2_result = ttnn::multiply(grad_tensor, div_result, std::nullopt, output_mem_config);
    // A where on eqz(b) selecting sign(grad) * inf stood here. It never read a, so it had
    // the wrong sign for every negative a and returned an infinity where a == 0 asks for
    // nan. The arithmetic it overrode gets those right: grad_b is grad * (a * reciprocal(b)),
    // and reciprocal(0) is inf, so it gives sign(grad * a) * inf, and nan for 0 / 0 in
    // float32. The multiply takes 0 * x as 0 on this hardware, so there 0 / 0 gives 0. A subnormal
    // grad or a is the one case it gets wrong: the multiply reads it as zero, so the result
    // is nan (0 in bfloat16) where torch and the removed where give an infinity.
    // The matching where on eq(b, nan) is gone because nothing is equal to nan. What it
    // was reaching for is a real gap and is filed on its own: grad_b is 0 or inf where b
    // is nan and torch.xlogy has nan.
    grad.emplace_back(grad2_result);
    operations::binary_backward::detail::reduce_grads_to_operand_shapes(grad, input_a, other, output_mem_config);
    return grad;
}

std::vector<Tensor> hypot_bw(
    const Tensor& grad_tensor,
    const Tensor& input_a,
    const Tensor& other,
    const std::optional<MemoryConfig>& output_mem_config) {
    std::vector<Tensor> grad;
    auto output_memory_config = output_mem_config.value_or(input_a.memory_config());
    Tensor result_recip = ttnn::reciprocal(ttnn::hypot(input_a, other, output_memory_config), output_memory_config);
    Tensor grad_a = ttnn::multiply(
        grad_tensor,
        ttnn::multiply(input_a, result_recip, std::nullopt, output_memory_config),
        std::nullopt,
        output_memory_config);
    grad.emplace_back(grad_a);
    Tensor grad_b = ttnn::multiply(
        grad_tensor,
        ttnn::multiply(other, result_recip, std::nullopt, output_memory_config),
        std::nullopt,
        output_memory_config);
    grad.emplace_back(grad_b);
    operations::binary_backward::detail::reduce_grads_to_operand_shapes(grad, input_a, other, output_mem_config);
    return grad;
}

std::vector<Tensor> ldexp_bw(
    const Tensor& grad_tensor,
    const Tensor& input_a,
    const Tensor& other,
    const std::optional<MemoryConfig>& output_mem_config) {
    std::vector<Tensor> grad;
    using ttnn::operations::unary::EltwiseUnaryWithParam;
    using ttnn::operations::unary::UnaryOpType;
    auto output_memory_config = output_mem_config.value_or(input_a.memory_config());

    // The 2^b is the right operand of the multiply that reads it, so it needs no
    // dispatch of its own. The scaling by ln2 stays a multiply: as an SFPU
    // activation on bfloat16 the constant is rounded into the operand and the
    // answer moves.
    const std::array two_to_the = {EltwiseUnaryWithParam{UnaryOpType::RPOW, 2.0f}};
    Tensor tpow_o =
        ttnn::multiply(grad_tensor, other, std::nullopt, output_memory_config, std::nullopt, {}, {}, two_to_the);
    grad.emplace_back(tpow_o);
    Tensor result = ttnn::multiply(
        input_a,
        ttnn::multiply(tpow_o, std::numbers::ln2_v<float>, std::nullopt, output_memory_config),
        std::nullopt,
        output_memory_config);
    grad.emplace_back(result);
    operations::binary_backward::detail::reduce_grads_to_operand_shapes(grad, input_a, other, output_mem_config);
    return grad;
}

std::vector<Tensor> logaddexp_bw(
    const Tensor& grad_tensor,
    const Tensor& input_a,
    const Tensor& other,
    const std::optional<MemoryConfig>& output_mem_config) {
    TT_FATAL(
        !(tt::tt_metal::is_block_float(input_a.dtype()) || tt::tt_metal::is_block_float(grad_tensor.dtype()) ||
          tt::tt_metal::is_block_float(other.dtype())),
        "BFLOAT8_B/BFLOAT4_B dtypes are not supported !!");

    std::vector<Tensor> grad;
    using ttnn::operations::unary::EltwiseUnaryWithParam;
    using ttnn::operations::unary::UnaryOpType;

    // The exp is the subtract's post-activation and the reciprocal is the right
    // operand of the multiply that reads it, so neither needs a dispatch. The
    // add of 1 stays a binary op: as an SFPU activation on bfloat16 the constant
    // is rounded into the operand and the answer moves.
    const std::array to_exp = {EltwiseUnaryWithParam{UnaryOpType::EXP, 0.0f}};
    const std::array reciprocal_it = {EltwiseUnaryWithParam{UnaryOpType::RECIP}};

    Tensor opexp = ttnn::add(
        ttnn::subtract(other, input_a, std::nullopt, output_mem_config, std::nullopt, to_exp),
        1,
        std::nullopt,
        output_mem_config);
    Tensor grad_a =
        ttnn::multiply(grad_tensor, opexp, std::nullopt, output_mem_config, std::nullopt, {}, {}, reciprocal_it);
    grad.emplace_back(grad_a);
    opexp = ttnn::add(
        ttnn::subtract(input_a, other, std::nullopt, output_mem_config, std::nullopt, to_exp),
        1,
        std::nullopt,
        output_mem_config);
    Tensor grad_b =
        ttnn::multiply(grad_tensor, opexp, std::nullopt, output_mem_config, std::nullopt, {}, {}, reciprocal_it);
    grad.emplace_back(grad_b);
    operations::binary_backward::detail::reduce_grads_to_operand_shapes(grad, input_a, other, output_mem_config);
    return grad;
}

std::vector<Tensor> logaddexp2_bw(
    const Tensor& grad_tensor,
    const Tensor& input_a,
    const Tensor& other,
    const std::optional<MemoryConfig>& output_mem_config) {
    TT_FATAL(
        !(tt::tt_metal::is_block_float(input_a.dtype()) || tt::tt_metal::is_block_float(grad_tensor.dtype()) ||
          tt::tt_metal::is_block_float(other.dtype())),
        "BFLOAT8_B/BFLOAT4_B dtypes are not supported !!");

    std::vector<Tensor> grad;
    using ttnn::operations::unary::EltwiseUnaryWithParam;
    using ttnn::operations::unary::UnaryOpType;
    auto output_memory_config = output_mem_config.value_or(input_a.memory_config());

    // 2 to the difference is the subtract's post-activation and the reciprocal is the right
    // operand of the multiply that reads it. The add of 1 stays a binary op: as an SFPU
    // activation on bfloat16 the constant is rounded into the operand and the answer moves.
    const std::array to_two_to_the = {EltwiseUnaryWithParam{UnaryOpType::RPOW, 2.0f}};

    Tensor oppow = ttnn::add(
        ttnn::subtract(other, input_a, std::nullopt, output_memory_config, std::nullopt, to_two_to_the),
        1,
        std::nullopt,
        output_memory_config);
    const std::array reciprocal_it = {EltwiseUnaryWithParam{UnaryOpType::RECIP}};
    Tensor grad_a =
        ttnn::multiply(grad_tensor, oppow, std::nullopt, output_memory_config, std::nullopt, {}, {}, reciprocal_it);
    grad.emplace_back(grad_a);
    oppow = ttnn::add(
        ttnn::subtract(input_a, other, std::nullopt, output_memory_config, std::nullopt, to_two_to_the),
        1,
        std::nullopt,
        output_memory_config);
    Tensor grad_b =
        ttnn::multiply(grad_tensor, oppow, std::nullopt, output_memory_config, std::nullopt, {}, {}, reciprocal_it);
    grad.emplace_back(grad_b);
    operations::binary_backward::detail::reduce_grads_to_operand_shapes(grad, input_a, other, output_mem_config);
    return grad;
}

std::vector<Tensor> remainder_bw(
    const Tensor& grad_tensor,
    const Tensor& /*input_tensor*/,
    float /*scalar*/,
    const std::optional<MemoryConfig>& /*output_mem_config*/) {
    std::vector<Tensor> grad;
    grad.emplace_back(grad_tensor);
    return grad;
}

std::vector<Tensor> remainder_bw(
    const Tensor& grad_tensor,
    const Tensor& input_a,
    const Tensor& other,
    const std::optional<MemoryConfig>& output_mem_config) {
    std::vector<Tensor> grad;
    grad.emplace_back(grad_tensor);
    Tensor result_div = ttnn::div(input_a, other, false, "floor", std::nullopt, output_mem_config);
    Tensor grad_b = ttnn::multiply(ttnn::neg(grad_tensor), result_div, std::nullopt, output_mem_config);
    grad.emplace_back(grad_b);
    return grad;
}

std::vector<Tensor> fmod_bw(
    const Tensor& grad_tensor,
    const Tensor& /*input_tensor*/,
    float /*scalar*/,
    const std::optional<MemoryConfig>& /*output_mem_config*/) {
    std::vector<Tensor> grad;
    grad.emplace_back(grad_tensor);
    return grad;
}

std::vector<Tensor> fmod_bw(
    const Tensor& grad_tensor,
    const Tensor& input_a,
    const Tensor& other,
    const std::optional<MemoryConfig>& output_mem_config) {
    std::vector<Tensor> grad;
    grad.emplace_back(grad_tensor);
    Tensor result_div = ttnn::div(input_a, other, false, "trunc", std::nullopt, output_mem_config);
    Tensor grad_b = ttnn::multiply(ttnn::neg(grad_tensor), result_div, std::nullopt, output_mem_config);
    grad.emplace_back(grad_b);
    operations::binary_backward::detail::reduce_grads_to_operand_shapes(grad, input_a, other, output_mem_config);
    return grad;
}

std::vector<Tensor> squared_difference_bw(
    const Tensor& grad_tensor,
    const Tensor& input_a,
    const Tensor& other,
    const std::optional<MemoryConfig>& output_mem_config) {
    std::vector<Tensor> grad;
    Tensor difference = ttnn::subtract(input_a, other);
    Tensor grad_a = ttnn::multiply(
        ttnn::multiply(grad_tensor, difference, std::nullopt, output_mem_config), 2, std::nullopt, output_mem_config);
    grad.emplace_back(grad_a);
    Tensor grad_b = ttnn::multiply(grad_a, -1, std::nullopt, output_mem_config);
    grad.emplace_back(grad_b);
    return grad;
}

std::vector<std::optional<Tensor>> assign_bw(
    const Tensor& grad_tensor,
    const Tensor& /*input_tensor*/,
    const std::optional<MemoryConfig>& /*output_mem_config*/,
    std::optional<Tensor> input_grad) {
    std::vector<std::optional<ttnn::Tensor>> grad_tensor_res = {std::nullopt};
    // Passthrough gradient, see #53874: no eltwise backward op relocates it.
    // With no preallocated input_grad, grad is returned and keeps its own config.
    grad_tensor_res[0] = input_grad.has_value() ? ttnn::assign(grad_tensor, input_grad.value()) : grad_tensor;
    return grad_tensor_res;
}

std::vector<std::optional<Tensor>> assign_bw(
    const Tensor& grad_tensor,
    const Tensor& input_tensor,
    const Tensor& other_tensor,
    const std::vector<bool>& are_required_outputs,
    const std::optional<MemoryConfig>& output_mem_config,
    std::optional<Tensor> input_grad,
    std::optional<Tensor> other_grad) {
    std::vector<std::optional<ttnn::Tensor>> grad_tensor_res = {std::nullopt, std::nullopt};

    operations::binary_backward::detail::preallocated_tensors_check(
        input_grad,
        other_grad,
        input_tensor,
        other_tensor,
        {are_required_outputs[0], are_required_outputs[1]},
        output_mem_config);

    if (are_required_outputs[0]) {
        ttnn::assign(grad_tensor, input_grad.value());
        grad_tensor_res[0] = input_grad;
    }
    if (are_required_outputs[1]) {
        ttnn::assign(grad_tensor, other_grad.value());
        grad_tensor_res[1] = other_grad;
    }
    return grad_tensor_res;
}

std::vector<std::optional<Tensor>> concat_bw(
    const Tensor& grad_tensor_arg,
    const Tensor& input_tensor_a_arg,
    const Tensor& other,
    int dim,
    const std::vector<bool>& are_required_outputs,
    const std::optional<MemoryConfig>& memory_config,
    std::optional<Tensor> input_grad,
    std::optional<Tensor> other_grad) {
    std::vector<std::optional<Tensor>> grad_tensor = {std::nullopt, std::nullopt};

    TT_FATAL(
        grad_tensor_arg.logical_shape().rank() == 4 && input_tensor_a_arg.logical_shape().rank() == 4 &&
            other.logical_shape().rank() == 4,
        "concat_bw expects rank-4 tensors, got grad rank {}, input rank {}, other rank {}",
        grad_tensor_arg.logical_shape().rank(),
        input_tensor_a_arg.logical_shape().rank(),
        other.logical_shape().rank());
    // Accept negative dims like the forward concat does.
    dim = grad_tensor_arg.logical_shape().get_normalized_index(dim);

    // The first slice writes input_a_grad before the second slice validates input_b_grad, so both
    // caller-supplied grads are validated here, before any device op runs. Each grad must match the
    // region its slice writes: grad_tensor's shape cut down to input_tensor_a's extent along dim,
    // and the remainder for the second grad. Slice requires the destination's dtype and page layout
    // to match the spec it computes from grad_tensor, so both are checked.
    if (are_required_outputs[0]) {
        auto reason = operations::binary_backward::detail::preallocated_grad_reject_reason(
            "concat_bw",
            input_grad,
            input_tensor_a_arg.logical_shape(),
            grad_tensor_arg,
            "input_a_grad",
            /*check_layout=*/true,
            /*check_dtype=*/true);
        TT_FATAL(!reason.has_value(), "{}", reason.value_or(std::string{}));
    }
    if (are_required_outputs[1]) {
        ttsl::SmallVector<uint32_t> second_grad_shape(grad_tensor_arg.logical_shape().rank());
        for (uint32_t d = 0; d < grad_tensor_arg.logical_shape().rank(); ++d) {
            second_grad_shape[d] = grad_tensor_arg.logical_shape()[d];
        }
        second_grad_shape[dim] -= input_tensor_a_arg.logical_shape()[dim];
        auto reason = operations::binary_backward::detail::preallocated_grad_reject_reason(
            "concat_bw",
            other_grad,
            ttnn::Shape(second_grad_shape),
            grad_tensor_arg,
            "input_b_grad",
            /*check_layout=*/true,
            /*check_dtype=*/true);
        TT_FATAL(!reason.has_value(), "{}", reason.value_or(std::string{}));
    }

    operations::binary_backward::detail::preallocated_tensors_check(
        input_grad,
        other_grad,
        input_tensor_a_arg,
        other,
        {are_required_outputs[0], are_required_outputs[1]},
        memory_config);

    if (are_required_outputs[0]) {
        ttsl::SmallVector<uint32_t> start_index = {0, 0, 0, 0};
        ttsl::SmallVector<uint32_t> end_index = {
            input_tensor_a_arg.logical_shape()[0],
            input_tensor_a_arg.logical_shape()[1],
            input_tensor_a_arg.logical_shape()[2],
            input_tensor_a_arg.logical_shape()[3]};
        ttsl::SmallVector<uint32_t> step = {1, 1, 1, 1};
        // memory_config is inert: slice.cpp:123 prefers optional_output_tensor's config, and input_grad is always set
        // above.
        ttnn::slice(grad_tensor_arg, start_index, end_index, step, std::nullopt, input_grad);
        grad_tensor[0] = input_grad;
    }

    if (are_required_outputs[1]) {
        ttsl::SmallVector<uint32_t> start_index_2 = {0, 0, 0, 0};
        if (dim == 0) {
            start_index_2 = {input_tensor_a_arg.logical_shape()[0], 0, 0, 0};
        } else if (dim == 1) {
            start_index_2 = {0, input_tensor_a_arg.logical_shape()[1], 0, 0};
        } else if (dim == 2) {
            start_index_2 = {0, 0, input_tensor_a_arg.logical_shape()[2], 0};
        } else if (dim == 3) {
            start_index_2 = {0, 0, 0, input_tensor_a_arg.logical_shape()[3]};
        }
        ttsl::SmallVector<uint32_t> end_index_2 = {
            grad_tensor_arg.logical_shape()[0],
            grad_tensor_arg.logical_shape()[1],
            grad_tensor_arg.logical_shape()[2],
            grad_tensor_arg.logical_shape()[3]};
        ttsl::SmallVector<uint32_t> step_2 = {1, 1, 1, 1};
        ttnn::slice(grad_tensor_arg, start_index_2, end_index_2, step_2, std::nullopt, other_grad);
        grad_tensor[1] = other_grad;
    }

    return grad_tensor;
}

std::vector<std::optional<Tensor>> rsub_bw(
    const Tensor& grad_tensor_arg,
    const Tensor& input_tensor_arg,
    const Tensor& other_tensor_arg,
    const std::vector<bool>& are_required_outputs,
    const std::optional<MemoryConfig>& output_mem_config,
    std::optional<Tensor> input_grad,
    std::optional<Tensor> other_grad) {
    if (!are_required_outputs.at(0)) {
        input_grad.reset();
    }
    if (!are_required_outputs.at(1)) {
        other_grad.reset();
    }
    const auto hard = operations::binary_backward::BinaryBackwardDeviceOperation::hard_invariants_reason(
        operations::binary_backward::BinaryBackwardOpType::RSUB_BW,
        grad_tensor_arg,
        input_tensor_arg,
        other_tensor_arg,
        input_grad,
        other_grad);
    TT_FATAL(!hard.has_value(), "{}", hard.value_or(std::string{}));
    const auto soft = operations::binary_backward::BinaryBackwardDeviceOperation::soft_fallback_reason(
        operations::binary_backward::BinaryBackwardOpType::RSUB_BW,
        grad_tensor_arg,
        input_tensor_arg,
        other_tensor_arg,
        {output_mem_config.value_or(input_tensor_arg.memory_config()),
         output_mem_config.value_or(other_tensor_arg.memory_config())},
        {are_required_outputs.at(0), are_required_outputs.at(1)},
        input_grad,
        other_grad);
    if (!soft.has_value()) {
        auto outs = operations::binary_backward::launch_binary_backward(
            operations::binary_backward::BinaryBackwardOpType::RSUB_BW,
            grad_tensor_arg,
            input_tensor_arg,
            other_tensor_arg,
            tt::tt_metal::DataType::INVALID,
            {output_mem_config.value_or(input_tensor_arg.memory_config()),
             output_mem_config.value_or(other_tensor_arg.memory_config())},
            {are_required_outputs.at(0), are_required_outputs.at(1)},
            input_grad,
            other_grad);
        return {
            are_required_outputs.at(0) ? std::optional<Tensor>{outs[0]} : std::nullopt,
            are_required_outputs.at(1) ? std::optional<Tensor>{outs[1]} : std::nullopt};
    }

    std::vector<std::optional<Tensor>> result = {std::nullopt, std::nullopt};
    operations::binary_backward::detail::preallocated_tensors_check(
        input_grad,
        other_grad,
        input_tensor_arg,
        other_tensor_arg,
        {are_required_outputs[0], are_required_outputs[1]},
        output_mem_config);

    // rsub(a,b) = b - a  =>  d/da = -grad, d/db = grad. Mirror of sub_bw with swapped roles.
    const auto input_needs_reduce = operations::binary_backward::is_broadcasted_over(
        input_tensor_arg.logical_shape(), grad_tensor_arg.logical_shape());
    const auto other_needs_reduce = operations::binary_backward::is_broadcasted_over(
        other_tensor_arg.logical_shape(), grad_tensor_arg.logical_shape());

    if (are_required_outputs.at(0)) {
        if (input_needs_reduce) {
            Tensor grad_a = ttnn::neg(grad_tensor_arg, output_mem_config);
            grad_a = operations::binary_backward::detail::reduce_grad_to_operand_shape(
                grad_a, input_tensor_arg.logical_shape(), output_mem_config);
            ttnn::assign(grad_a, input_grad.value());
        } else {
            ttnn::neg(grad_tensor_arg, output_mem_config, input_grad);
        }
        result[0] = input_grad;
    }
    if (are_required_outputs.at(1)) {
        if (other_needs_reduce) {
            Tensor grad_b = operations::binary_backward::detail::reduce_grad_to_operand_shape(
                grad_tensor_arg, other_tensor_arg.logical_shape(), output_mem_config);
            ttnn::assign(grad_b, other_grad.value());
        } else {
            ttnn::assign(grad_tensor_arg, other_grad.value());
        }
        result[1] = other_grad;
    }
    return result;
}

std::vector<Tensor> bias_gelu_bw(
    const Tensor& grad_tensor,
    const Tensor& input_a,
    const Tensor& input_b,
    operations::unary::GeluVariant variant,
    const std::optional<MemoryConfig>& output_mem_config) {
    std::vector<Tensor> grad_tensor_res;
    Tensor input = ttnn::add(input_a, input_b);
    std::vector<std::optional<Tensor>> gelu_result = ttnn::gelu_bw(grad_tensor, input, variant, output_mem_config);
    if (gelu_result[0].has_value()) {
        grad_tensor_res.push_back(gelu_result[0].value());
        grad_tensor_res.push_back(gelu_result[0].value());
    }
    return grad_tensor_res;
}

std::vector<Tensor> bias_gelu_bw(
    const Tensor& grad_tensor,
    const Tensor& input_tensor,
    float bias,
    operations::unary::GeluVariant variant,
    const std::optional<MemoryConfig>& output_mem_config) {
    std::vector<Tensor> grad_tensor_res;
    Tensor input = ttnn::add(input_tensor, bias);
    std::vector<std::optional<Tensor>> gelu_result = ttnn::gelu_bw(grad_tensor, input, variant, output_mem_config);
    if (gelu_result[0].has_value()) {
        grad_tensor_res.push_back(gelu_result[0].value());
    }
    return grad_tensor_res;
}

std::vector<Tensor> bias_gelu_bw(
    const Tensor& grad_tensor,
    const Tensor& input_a,
    const Tensor& input_b,
    const std::string& approximate,
    const std::optional<MemoryConfig>& output_mem_config) {
    TT_FATAL(approximate == "none" || approximate == "tanh", "Incorrect approximation type (expected 'none', 'tanh')");
    const auto variant =
        approximate == "tanh" ? operations::unary::GeluVariant::TANH : operations::unary::GeluVariant::ACCURATE;
    return ttnn::bias_gelu_bw(grad_tensor, input_a, input_b, variant, output_mem_config);
}

std::vector<Tensor> bias_gelu_bw(
    const Tensor& grad_tensor,
    const Tensor& input_tensor,
    float bias,
    const std::string& approximate,
    const std::optional<MemoryConfig>& output_mem_config) {
    TT_FATAL(approximate == "none" || approximate == "tanh", "Incorrect approximation type (expected 'none', 'tanh')");
    const auto variant =
        approximate == "tanh" ? operations::unary::GeluVariant::TANH : operations::unary::GeluVariant::ACCURATE;
    return ttnn::bias_gelu_bw(grad_tensor, input_tensor, bias, variant, output_mem_config);
}

std::vector<Tensor> max_bw(
    const Tensor& grad_tensor,
    const Tensor& input_a,
    const Tensor& other,
    const std::optional<MemoryConfig>& output_mem_config) {
    return operations::binary_backward::_min_or_max_bw<true>(grad_tensor, input_a, other, output_mem_config);
}

std::vector<Tensor> min_bw(
    const Tensor& grad_tensor,
    const Tensor& input_a,
    const Tensor& other,
    const std::optional<MemoryConfig>& output_mem_config) {
    return operations::binary_backward::_min_or_max_bw<false>(grad_tensor, input_a, other, output_mem_config);
}

std::vector<std::optional<Tensor>> div_bw(
    const Tensor& grad_tensor,
    const Tensor& input_tensor,
    float scalar,
    const std::optional<std::string>& rounding_mode,
    const std::optional<MemoryConfig>& output_mem_config,
    std::optional<Tensor> input_grad) {
    TT_FATAL(
        (rounding_mode == std::nullopt || rounding_mode == "trunc" || rounding_mode == "floor"),
        "Incorrect rounding mode (expected None, 'trunc', or 'floor')");

    std::vector<std::optional<Tensor>> result;
    if (!input_grad.has_value()) {
        input_grad = ttnn::empty_like(input_tensor, std::nullopt, std::nullopt, std::nullopt, output_mem_config);
    }

    if (rounding_mode == std::nullopt) {
        float t_inf = std::numeric_limits<float>::infinity();
        if (scalar == 0.0f) {
            float t_nan = std::nanf("");
            where(
                ttnn::eqz(grad_tensor, output_mem_config),
                t_nan,
                ttnn::multiply(ttnn::sign(grad_tensor, output_mem_config), t_inf, std::nullopt, output_mem_config),
                output_mem_config,
                input_grad);
            result.push_back(input_grad);
        } else {
            float inv_scalar = 1.0f / scalar;
            ttnn::multiply(grad_tensor, inv_scalar, std::nullopt, output_mem_config, input_grad);
            result.push_back(input_grad);
        }
    } else {
        ttnn::zeros_like(
            grad_tensor, grad_tensor.dtype(), grad_tensor.layout(), std::nullopt, output_mem_config, input_grad);
        result.push_back(input_grad);
    }
    return result;
}

std::vector<std::optional<Tensor>> div_bw(
    const Tensor& grad_tensor_arg,
    const Tensor& input_tensor_arg,
    const Tensor& other_tensor_arg,
    const std::optional<std::string>& rounding_mode,
    const std::vector<bool>& are_required_outputs,
    const std::optional<MemoryConfig>& output_mem_config,
    std::optional<Tensor> input_grad,
    std::optional<Tensor> other_grad) {
    TT_FATAL(
        (rounding_mode == std::nullopt || rounding_mode == "trunc" || rounding_mode == "floor"),
        "Incorrect rounding mode (expected None, 'trunc', or 'floor')");

    // Only the None rounding-mode branch has non-zero gradients worth fusing. 'trunc'/'floor'
    // return zero grads (see below), so let them keep the trivial existing composite.
    if (rounding_mode == std::nullopt) {
        if (!are_required_outputs.at(0)) {
            input_grad.reset();
        }
        if (!are_required_outputs.at(1)) {
            other_grad.reset();
        }
        const auto hard = operations::binary_backward::BinaryBackwardDeviceOperation::hard_invariants_reason(
            operations::binary_backward::BinaryBackwardOpType::DIV_BW,
            grad_tensor_arg,
            input_tensor_arg,
            other_tensor_arg,
            input_grad,
            other_grad);
        TT_FATAL(!hard.has_value(), "{}", hard.value_or(std::string{}));
        const auto soft = operations::binary_backward::BinaryBackwardDeviceOperation::soft_fallback_reason(
            operations::binary_backward::BinaryBackwardOpType::DIV_BW,
            grad_tensor_arg,
            input_tensor_arg,
            other_tensor_arg,
            {output_mem_config.value_or(input_tensor_arg.memory_config()),
             output_mem_config.value_or(other_tensor_arg.memory_config())},
            {are_required_outputs.at(0), are_required_outputs.at(1)},
            input_grad,
            other_grad);
        if (!soft.has_value()) {
            auto outs = operations::binary_backward::launch_binary_backward(
                operations::binary_backward::BinaryBackwardOpType::DIV_BW,
                grad_tensor_arg,
                input_tensor_arg,
                other_tensor_arg,
                tt::tt_metal::DataType::INVALID,
                {output_mem_config.value_or(input_tensor_arg.memory_config()),
                 output_mem_config.value_or(other_tensor_arg.memory_config())},
                {are_required_outputs.at(0), are_required_outputs.at(1)},
                input_grad,
                other_grad);
            return {
                are_required_outputs.at(0) ? std::optional<Tensor>{outs[0]} : std::nullopt,
                are_required_outputs.at(1) ? std::optional<Tensor>{outs[1]} : std::nullopt};
        }
    }

    std::vector<std::optional<Tensor>> result = {std::nullopt, std::nullopt};
    operations::binary_backward::detail::preallocated_tensors_check(
        input_grad,
        other_grad,
        input_tensor_arg,
        other_tensor_arg,
        {are_required_outputs[0], are_required_outputs[1]},
        output_mem_config);

    if (rounding_mode == std::nullopt) {
        // d(a/b)/da = grad/b; d(a/b)/db = -grad*a/b². Compute at grad shape (broadcast(a,b))
        // then sum-reduce along axes where operand was expanded.
        const auto input_needs_reduce = operations::binary_backward::is_broadcasted_over(
            input_tensor_arg.logical_shape(), grad_tensor_arg.logical_shape());
        const auto other_needs_reduce = operations::binary_backward::is_broadcasted_over(
            other_tensor_arg.logical_shape(), grad_tensor_arg.logical_shape());

        if (are_required_outputs.at(0)) {
            Tensor grad_a = ttnn::multiply(
                grad_tensor_arg,
                ttnn::reciprocal(other_tensor_arg, output_mem_config),
                std::nullopt,
                output_mem_config);
            if (input_needs_reduce) {
                grad_a = operations::binary_backward::detail::reduce_grad_to_operand_shape(
                    grad_a, input_tensor_arg.logical_shape(), output_mem_config);
            }
            ttnn::assign(grad_a, input_grad.value());
            result[0] = input_grad;
        }
        if (are_required_outputs.at(1)) {
            // -grad * input_a / other^2, evaluated as -grad * ((input_a / other) / other).
            // Squaring loses the answer at both ends; see rdiv_bw.
            Tensor recip_other = ttnn::reciprocal(other_tensor_arg, output_mem_config);
            Tensor grad_b = ttnn::multiply(
                ttnn::neg(grad_tensor_arg, output_mem_config),
                ttnn::multiply(
                    ttnn::multiply(input_tensor_arg, recip_other, std::nullopt, output_mem_config),
                    recip_other,
                    std::nullopt,
                    output_mem_config),
                std::nullopt,
                output_mem_config);
            recip_other.deallocate();
            if (other_needs_reduce) {
                grad_b = operations::binary_backward::detail::reduce_grad_to_operand_shape(
                    grad_b, other_tensor_arg.logical_shape(), output_mem_config);
            }
            ttnn::assign(grad_b, other_grad.value());
            result[1] = other_grad;
        }
    } else {
        // rounding_mode 'trunc'/'floor': gradients are zero at every non-boundary point.
        if (are_required_outputs.at(0)) {
            // Zeros at the operand's own shape, so a broadcast operand gets a gradient shaped like itself.
            ttnn::zeros_like(
                input_tensor_arg,
                grad_tensor_arg.dtype(),
                grad_tensor_arg.layout(),
                std::nullopt,
                output_mem_config,
                input_grad);
            result[0] = input_grad;
        }
        if (are_required_outputs.at(1)) {
            ttnn::zeros_like(
                other_tensor_arg,
                grad_tensor_arg.dtype(),
                grad_tensor_arg.layout(),
                std::nullopt,
                output_mem_config,
                other_grad);
            result[1] = other_grad;
        }
    }
    return result;
}

std::vector<ComplexTensor> div_bw(
    const ComplexTensor& grad_tensor,
    const ComplexTensor& input_a,
    const ComplexTensor& other,
    const MemoryConfig& output_mem_config) {
    std::vector<ComplexTensor> grad_tensor_res;
    using ttnn::operations::unary::EltwiseUnaryWithParam;
    using ttnn::operations::unary::UnaryOpType;
    // Both zero tests run as operand activations of the logical_and, one dispatch instead of three.
    const std::array is_zero = {EltwiseUnaryWithParam{UnaryOpType::EQZ}};
    Tensor condition_nan = ttnn::logical_and(
        other.real(), other.imag(), std::nullopt, output_mem_config, std::nullopt, {}, is_zero, is_zero);
    // Complex divide is multiply-by-reciprocal, and all three divisions below divide by
    // `other`. The reciprocal of a conjugate is the conjugate of the reciprocal -- the
    // denominator a*a + b*b is the same either way -- so one reciprocal serves all three.
    const ComplexTensor recip_other = ttnn::reciprocal(other, output_mem_config);
    ComplexTensor grad_a = ttnn::operations::complex_binary::multiply(
        grad_tensor, ttnn::conj(recip_other, output_mem_config), output_mem_config);
    Tensor grad_a_r = where(condition_nan, std::nanf(""), ttnn::real(grad_a, output_mem_config), output_mem_config);
    Tensor grad_a_i = where(condition_nan, std::nanf(""), ttnn::imag(grad_a, output_mem_config), output_mem_config);
    grad_a = ComplexTensor({grad_a_r, grad_a_i});
    grad_a_r.deallocate();
    grad_a_i.deallocate();
    grad_tensor_res.emplace_back(grad_a);
    ComplexTensor neg_grad = ComplexTensor(
        {ttnn::neg(grad_tensor.real(), output_mem_config), ttnn::neg(grad_tensor.imag(), output_mem_config)});
    ComplexTensor grad_b = ttnn::operations::complex_binary::multiply(
        neg_grad,
        ttnn::conj(
            ttnn::operations::complex_binary::multiply(
                ttnn::operations::complex_binary::multiply(input_a, recip_other, output_mem_config),
                recip_other,
                output_mem_config),
            output_mem_config),
        output_mem_config);
    neg_grad.deallocate();
    Tensor grad_b_r = where(condition_nan, std::nanf(""), ttnn::real(grad_b, output_mem_config), output_mem_config);
    Tensor grad_b_i = where(condition_nan, std::nanf(""), ttnn::imag(grad_b, output_mem_config), output_mem_config);
    grad_b = ComplexTensor({grad_b_r, grad_b_i});
    grad_b_r.deallocate();
    grad_b_i.deallocate();
    condition_nan.deallocate();
    grad_tensor_res.emplace_back(grad_b);
    return grad_tensor_res;
}

std::vector<std::optional<Tensor>> mul_bw(
    const Tensor& grad_tensor_arg,
    const Tensor& input_tensor_arg,
    float scalar,
    const std::optional<MemoryConfig>& output_mem_config,
    std::optional<Tensor> input_grad) {
    // Reject int/uint here so the composite ttnn::multiply below can't silently coerce them.
    const auto is_float = [](tt::tt_metal::DataType d) {
        return d == tt::tt_metal::DataType::BFLOAT16 || d == tt::tt_metal::DataType::FLOAT32 ||
               d == tt::tt_metal::DataType::BFLOAT8_B || d == tt::tt_metal::DataType::BFLOAT4_B;
    };
    TT_FATAL(
        is_float(grad_tensor_arg.dtype()),
        "mul_bw requires floating-point grad_output; got dtype {}. int/uint operands are not supported by "
        "binary_backward.",
        grad_tensor_arg.dtype());
    TT_FATAL(
        is_float(input_tensor_arg.dtype()),
        "mul_bw requires floating-point input; got dtype {}. int/uint operands are not supported by "
        "binary_backward.",
        input_tensor_arg.dtype());

    std::vector<std::optional<Tensor>> result;
    // Allocate from input, not grad: empty_like(grad, ...) leaks grad's dtype/mem_config vs the fused path.
    if (!input_grad.has_value()) {
        input_grad = ttnn::empty_like(input_tensor_arg, std::nullopt, std::nullopt, std::nullopt, output_mem_config);
    }
    ttnn::multiply(grad_tensor_arg, scalar, input_tensor_arg.dtype(), output_mem_config, input_grad);
    result.push_back(input_grad);
    return result;
}

std::vector<std::optional<Tensor>> mul_bw(
    const Tensor& grad_tensor_arg,
    const Tensor& input_tensor_arg,
    const Tensor& other_tensor_arg,
    const std::vector<bool>& are_required_outputs,
    const std::optional<MemoryConfig>& output_mem_config,
    std::optional<Tensor> input_grad,
    std::optional<Tensor> other_grad) {
    if (!are_required_outputs.at(0)) {
        input_grad.reset();
    }
    if (!are_required_outputs.at(1)) {
        other_grad.reset();
    }
    // Hard invariants raise (caller errors); soft reasons drop to composite.
    const auto hard = operations::binary_backward::BinaryBackwardDeviceOperation::hard_invariants_reason(
        operations::binary_backward::BinaryBackwardOpType::MUL_BW,
        grad_tensor_arg,
        input_tensor_arg,
        other_tensor_arg,
        input_grad,
        other_grad);
    TT_FATAL(!hard.has_value(), "{}", hard.value_or(std::string{}));
    const auto soft = operations::binary_backward::BinaryBackwardDeviceOperation::soft_fallback_reason(
        operations::binary_backward::BinaryBackwardOpType::MUL_BW,
        grad_tensor_arg,
        input_tensor_arg,
        other_tensor_arg,
        {output_mem_config.value_or(input_tensor_arg.memory_config()),
         output_mem_config.value_or(other_tensor_arg.memory_config())},
        {are_required_outputs.at(0), are_required_outputs.at(1)},
        input_grad,
        other_grad);
    if (!soft.has_value()) {
        auto outs = operations::binary_backward::launch_binary_backward(
            operations::binary_backward::BinaryBackwardOpType::MUL_BW,
            grad_tensor_arg,
            input_tensor_arg,
            other_tensor_arg,
            tt::tt_metal::DataType::INVALID,
            {output_mem_config.value_or(input_tensor_arg.memory_config()),
             output_mem_config.value_or(other_tensor_arg.memory_config())},
            {are_required_outputs.at(0), are_required_outputs.at(1)},
            input_grad,
            other_grad);
        return {
            are_required_outputs.at(0) ? std::optional<Tensor>{outs[0]} : std::nullopt,
            are_required_outputs.at(1) ? std::optional<Tensor>{outs[1]} : std::nullopt};
    }

    std::vector<std::optional<Tensor>> result = {std::nullopt, std::nullopt};
    const bool input_grad_preallocated = input_grad.has_value();
    const bool other_grad_preallocated = other_grad.has_value();
    // Skip auto empty_like(input): ROW_MAJOR preallocation + ttnn::multiply's TILE write reads back as garbled tiles.
    if (input_grad_preallocated || other_grad_preallocated) {
        operations::binary_backward::detail::preallocated_tensors_check(
            input_grad,
            other_grad,
            input_tensor_arg,
            other_tensor_arg,
            {input_grad_preallocated && are_required_outputs[0], other_grad_preallocated && are_required_outputs[1]},
            output_mem_config);
    }

    // Broadcasted forward → grad at grad_out.shape; reduce back to operand shape before writing the preallocated
    // buffer.
    const auto input_needs_reduce = operations::binary_backward::is_broadcasted_over(
        input_tensor_arg.logical_shape(), grad_tensor_arg.logical_shape());
    const auto other_needs_reduce = operations::binary_backward::is_broadcasted_over(
        other_tensor_arg.logical_shape(), grad_tensor_arg.logical_shape());

    // Pin memory_config to operand's — else ttnn::multiply/sum inherit grad's and leak L1 into the returned grad.
    const auto mc_a = output_mem_config.value_or(input_tensor_arg.memory_config());
    const auto mc_b = output_mem_config.value_or(other_tensor_arg.memory_config());

    if (are_required_outputs.at(0)) {
        if (input_needs_reduce) {
            // Pin dtype to input's — else ttnn::multiply picks grad's dtype and diverges from fused/empty_like.
            Tensor grad_a = ttnn::multiply(grad_tensor_arg, other_tensor_arg, input_tensor_arg.dtype(), mc_a);
            grad_a = operations::binary_backward::detail::reduce_grad_to_operand_shape(
                grad_a, input_tensor_arg.logical_shape(), mc_a);
            if (input_grad_preallocated) {
                ttnn::assign(grad_a, input_grad.value());
                result[0] = input_grad;
            } else {
                result[0] = grad_a;
            }
        } else {
            // Capture return: input_grad is a const& optional, so nullopt would leak when not preallocated.
            Tensor out = ttnn::multiply(grad_tensor_arg, other_tensor_arg, input_tensor_arg.dtype(), mc_a, input_grad);
            result[0] = input_grad_preallocated ? input_grad : std::optional<Tensor>{out};
        }
    }
    if (are_required_outputs.at(1)) {
        if (other_needs_reduce) {
            Tensor grad_b = ttnn::multiply(grad_tensor_arg, input_tensor_arg, other_tensor_arg.dtype(), mc_b);
            grad_b = operations::binary_backward::detail::reduce_grad_to_operand_shape(
                grad_b, other_tensor_arg.logical_shape(), mc_b);
            if (other_grad_preallocated) {
                ttnn::assign(grad_b, other_grad.value());
                result[1] = other_grad;
            } else {
                result[1] = grad_b;
            }
        } else {
            Tensor out = ttnn::multiply(grad_tensor_arg, input_tensor_arg, other_tensor_arg.dtype(), mc_b, other_grad);
            result[1] = other_grad_preallocated ? other_grad : std::optional<Tensor>{out};
        }
    }
    return result;
}

std::vector<ComplexTensor> mul_bw(
    const ComplexTensor& grad_tensor,
    const ComplexTensor& input_a,
    const ComplexTensor& other,
    const MemoryConfig& output_mem_config) {
    std::vector<ComplexTensor> grad_tensor_res;
    ComplexTensor grad_a = ttnn::operations::complex_binary::multiply(
        grad_tensor, ttnn::conj(other, output_mem_config), output_mem_config);
    grad_tensor_res.emplace_back(grad_a);
    ComplexTensor grad_b = ttnn::operations::complex_binary::multiply(
        grad_tensor, ttnn::conj(input_a, output_mem_config), output_mem_config);
    grad_tensor_res.emplace_back(grad_b);
    return grad_tensor_res;
}

}  // namespace ttnn

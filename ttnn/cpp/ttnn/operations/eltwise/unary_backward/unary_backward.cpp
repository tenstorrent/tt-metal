// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <bit>
#include <array>
#include <cmath>
#include <numbers>
#include <utility>
#include "ttnn/operations/eltwise/unary_backward/unary_backward.hpp"
#include "ttnn/operations/data_movement/bcast/bcast.hpp"
#include <tt-metalium/data_formats/tile_constants.hpp>
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/operations/eltwise/unary/unary.hpp"
#include "ttnn/operations/eltwise/unary/common/unary_op_utils.hpp"
#include "ttnn/operations/eltwise/binary/binary.hpp"
#include "ttnn/operations/copy/typecast/typecast.hpp"
#include "ttnn/operations/data_movement/permute/permute.hpp"
#include "ttnn/operations/data_movement/pad/pad.hpp"
#include "ttnn/operations/data_movement/slice/slice.hpp"
#include "ttnn/operations/data_movement/tilize_with_val_padding/tilize_with_val_padding.hpp"
#include "ttnn/operations/data_movement/untilize/untilize.hpp"
#include "ttnn/operations/reduction/prod/prod.hpp"
#include "ttnn/operations/eltwise/ternary/ternary.hpp"
#include "ttnn/operations/eltwise/unary/unary_composite.hpp"
#include "ttnn/operations/creation/creation.hpp"
#include "ttnn/operations/eltwise/complex/complex.hpp"
#include "device/unary_backward_device_operation.hpp"
#include "ttnn/operations/eltwise/complex_unary/complex_unary.hpp"
#include "ttnn/operations/eltwise/complex_binary/device/complex_binary_op.hpp"
#include "ttnn/operations/reduction/generic/generic_reductions.hpp"
#include "ttnn/operations/eltwise/binary/binary_composite.hpp"
#include "tools/profiler/op_profiler.hpp"
#include "ttnn/tensor/tensor_utils.hpp"
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <cstdint>

namespace ttnn {

namespace {

// Whether one UnaryBackwardDeviceOperation program with a generated BF16 kernel serves this call. The
// kernels exist for Blackhole and Wormhole and read 32x32 tiles of BF16 operands in untransposed 16x16
// faces, with one shape, interleaved or sharded in L1 or DRAM: the device operation binds each operand's
// shard in place or addresses its pages. Every other call, including a broadcast gradient or a host
// operand, keeps the path the program replaces. It is defined once for every generated route, so a tree
// may hold it before any route calls it. input_grad, when given, overrides output_mem_config.
[[maybe_unused]] bool generated_bf16_kernel_applies(
    const Tensor& grad,
    const Tensor& input,
    const std::optional<MemoryConfig>& output_mem_config,
    const std::optional<Tensor>& input_grad = std::nullopt) {
    const auto* device = input.device();
    if (device == nullptr || (device->arch() != tt::ARCH::BLACKHOLE && device->arch() != tt::ARCH::WORMHOLE_B0)) {
        return false;
    }
    const auto bf16_tiles = [&](const Tensor& tensor) {
        const auto tile = tensor.tensor_spec().tile();
        return tensor.device() == device && tensor.dtype() == DataType::BFLOAT16 && tensor.layout() == Layout::TILE &&
               tile.get_height() == tt::constants::TILE_HEIGHT && tile.get_width() == tt::constants::TILE_WIDTH &&
               tile.get_face_shape() ==
                   tt::tt_metal::Tile::FaceShape{tt::constants::FACE_HEIGHT, tt::constants::FACE_WIDTH} &&
               !tile.get_transpose_within_face() && !tile.get_transpose_of_faces() &&
               tensor.logical_shape() == input.logical_shape() && tensor.padded_shape() == input.padded_shape();
    };
    if (!bf16_tiles(grad) || !bf16_tiles(input)) {
        return false;
    }
    if (input_grad.has_value()) {
        return bf16_tiles(*input_grad);
    }
    // A sharded output config without a shard spec leaves the replaced path to derive one from its
    // operands, which the program does not do.
    if (output_mem_config.has_value()) {
        return !output_mem_config->is_sharded() || output_mem_config->shard_spec().has_value() ||
               output_mem_config->nd_shard_spec().has_value();
    }
    // Several replaced ops default to their operands' placement, which agrees with the program's only when
    // both operands share one.
    return grad.memory_config() == input.memory_config();
}

}  // namespace

std::vector<Tensor> clamp_bw(
    const Tensor& grad,
    const Tensor& input,
    std::optional<float> min,
    std::optional<float> max,
    const std::optional<MemoryConfig>& output_mem_config) {
    std::vector<Tensor> grad_tensor;
    TT_FATAL((max.has_value() || min.has_value()), "Only one of 'min' or 'max' can be None. Please provide one value");
    if (!max.has_value()) {
        Tensor minT = ttnn::ge(input, min.value(), std::nullopt, output_mem_config);
        Tensor result = ttnn::where(minT, grad, 0.0f, output_mem_config);
        grad_tensor.emplace_back(result);
        return grad_tensor;
    }
    if (!min.has_value()) {
        Tensor maxT = ttnn::le(input, max.value(), std::nullopt, output_mem_config);
        Tensor result = ttnn::where(maxT, grad, 0.0f, output_mem_config);
        grad_tensor.emplace_back(result);
        return grad_tensor;
    }
    Tensor minT = ttnn::ge(input, min.value(), std::nullopt, output_mem_config);
    Tensor maxT = ttnn::le(input, max.value(), std::nullopt, output_mem_config);
    Tensor result = ttnn::logical_and(minT, maxT, std::nullopt, output_mem_config);
    result = ttnn::where(result, grad, 0.0f, output_mem_config);
    grad_tensor.emplace_back(result);
    return grad_tensor;
}

std::vector<Tensor> clamp_bw(
    const Tensor& grad,
    const Tensor& input,
    std::optional<Tensor> min,
    std::optional<Tensor> max,
    const std::optional<MemoryConfig>& output_mem_config) {
    std::vector<Tensor> grad_tensor;
    TT_FATAL((max.has_value() || min.has_value()), "Only one of 'min' or 'max' can be None. Please provide one value");
    if (!max.has_value()) {
        Tensor minT = ttnn::ge(input, min.value(), std::nullopt, output_mem_config);
        Tensor in_grad = ttnn::where(minT, grad, 0.0f, output_mem_config);
        grad_tensor.emplace_back(in_grad);
        return grad_tensor;
    }
    if (!min.has_value()) {
        Tensor maxT = ttnn::le(input, max.value(), std::nullopt, output_mem_config);
        Tensor in_grad = ttnn::where(maxT, grad, 0.0f, output_mem_config);
        grad_tensor.emplace_back(in_grad);
        return grad_tensor;
    }
    Tensor minT = ttnn::ge(input, min.value(), std::nullopt, output_mem_config);
    Tensor maxT = ttnn::le(input, max.value(), std::nullopt, output_mem_config);
    Tensor result = ttnn::logical_and(minT, maxT, std::nullopt, output_mem_config);
    result = ttnn::where(result, grad, 0.0f, output_mem_config);
    grad_tensor.emplace_back(result);
    return grad_tensor;
}

std::vector<Tensor> clip_bw(
    const Tensor& grad,
    const Tensor& input,
    std::optional<float> min,
    std::optional<float> max,
    const std::optional<MemoryConfig>& output_mem_config) {
    return clamp_bw(grad, input, min, max, output_mem_config);
}

std::vector<Tensor> clip_bw(
    const Tensor& grad,
    const Tensor& input,
    std::optional<Tensor> min,
    std::optional<Tensor> max,
    const std::optional<MemoryConfig>& output_mem_config) {
    return clamp_bw(grad, input, std::move(min), std::move(max), output_mem_config);
}

// Hardtanh
// result: torch.where((input <= min) | (input >= max), 0.0, grad)
std::vector<Tensor> hardtanh_bw(
    const Tensor& grad,
    const Tensor& input,
    float min,
    float max,
    const std::optional<MemoryConfig>& output_mem_config) {
    // One program whose gradient is the generated SFPU kernel, for the calls it serves at the
    // fitted scalar values; every other call keeps the composite below.
    if (generated_bf16_kernel_applies(grad, input, output_mem_config) && std::bit_cast<uint32_t>(min) == 0xbf800000u &&
        std::bit_cast<uint32_t>(max) == 0x3f800000u) {
        return {ttnn::operations::unary_backward::launch_unary_backward(
            ttnn::operations::unary_backward::UnaryBackwardOpType::HARDTANH_BW,
            grad,
            input,
            input.dtype(),
            output_mem_config.value_or(input.memory_config()))};
    }

    std::vector<Tensor> grad_tensor;
    Tensor grad_result = ttnn::where(
        ttnn::le(input, min, std::nullopt, output_mem_config),
        0.f,
        ttnn::where(ttnn::ge(input, max, std::nullopt, output_mem_config), 0.f, grad),
        output_mem_config);
    grad_tensor.emplace_back(grad_result);
    return grad_tensor;
}

// threshold
// if input <= threshold = 0 else grad
std::vector<Tensor> threshold_bw(
    const Tensor& grad,
    const Tensor& input,
    float threshold,
    float /*value*/,
    const std::optional<MemoryConfig>& output_mem_config) {
    std::vector<Tensor> grad_tensor;
    Tensor result = ttnn::where(
        ttnn::gtz(ttnn::add(input, -threshold, std::nullopt, output_mem_config), output_mem_config),
        grad,
        0.f,
        output_mem_config);
    grad_tensor.emplace_back(result);
    return grad_tensor;
}

// Softplus
// d/dx of (1/beta) * log1p(exp(beta * x)) is exp(beta * x) / (1 + exp(beta * x)), which is
// sigmoid(beta * x). Evaluating it as sigmoid keeps the tail finite, where the explicit
// exp form overflows for beta * x above about 88 and loses the gradient entirely.
std::vector<Tensor> softplus_bw(
    const Tensor& grad,
    const Tensor& input,
    float beta,
    float threshold,
    const std::optional<MemoryConfig>& output_mem_config) {
    // One program whose gradient is the generated SFPU kernel, for the calls it serves at the
    // fitted scalar values; every other call keeps the composite below.
    if (generated_bf16_kernel_applies(grad, input, output_mem_config) && std::bit_cast<uint32_t>(beta) == 0x3f800000u &&
        std::bit_cast<uint32_t>(threshold) == 0x41a00000u) {
        return {ttnn::operations::unary_backward::launch_unary_backward(
            ttnn::operations::unary_backward::UnaryBackwardOpType::SOFTPLUS_BW,
            grad,
            input,
            input.dtype(),
            output_mem_config.value_or(input.memory_config()))};
    }

    std::vector<Tensor> grad_tensor;
    grad_tensor.reserve(1);
    Tensor mul_input_beta = ttnn::multiply(input, beta, std::nullopt, output_mem_config);
    Tensor sigmoid_beta_self = ttnn::sigmoid(
        mul_input_beta,
        (int)ttnn::operations::unary::VecMode::RC,
        ttnn::operations::unary::SigmoidMode::ACCURATE,
        output_mem_config);
    Tensor temp = ttnn::multiply(grad, sigmoid_beta_self, std::nullopt, output_mem_config);
    sigmoid_beta_self.deallocate();
    grad_tensor.emplace_back(ttnn::where(
        ttnn::gt(mul_input_beta, threshold, std::nullopt, output_mem_config), grad, temp, output_mem_config));
    mul_input_beta.deallocate();
    temp.deallocate();
    return grad_tensor;
}

std::vector<Tensor> rdiv_bw(
    const Tensor& grad,
    const Tensor& input,
    float scalar,
    const std::optional<std::string>& rounding_mode,
    const std::optional<MemoryConfig>& output_mem_config) {
    std::vector<Tensor> grad_tensor;
    TT_FATAL(
        (rounding_mode == std::nullopt || rounding_mode == "trunc" || rounding_mode == "floor"),
        "Incorrect rounding mode (expected None, 'trunc', or 'floor')");
    float t_nan = std::nanf("");
    float t_inf = std::numeric_limits<float>::infinity();
    if (rounding_mode == std::nullopt) {
        // -grad * scalar / input^2, evaluated as -grad * ((scalar / input) / input).
        //
        // Forming input^2 first loses the answer at both ends of the range. Below
        // |input| = 1.0842e-19 the square falls under the smallest normal and flushes to zero,
        // so the reciprocal returns infinity. Above |input| = 2^63 it is the reciprocal of the
        // square that falls under the smallest normal, so the gradient comes back as zero --
        // and that starts a full octave before the square itself overflows at 2^64, because in
        // between the square is still perfectly representable. The exact gradient is an
        // ordinary float32 throughout.
        //
        // Taking the reciprocal first, with the scalar folded in between the two multiplies,
        // keeps every intermediate in range for the same op count -- one reciprocal and two
        // multiplies either way.
        Tensor recip_input = ttnn::reciprocal(input, output_mem_config);
        Tensor result = ttnn::where(
            ttnn::nez(input),
            ttnn::multiply(
                ttnn::neg(grad, output_mem_config),
                (ttnn::multiply(
                    ttnn::multiply(recip_input, scalar, std::nullopt, output_mem_config),
                    recip_input,
                    std::nullopt,
                    output_mem_config)),
                std::nullopt,
                output_mem_config),
            t_nan,
            output_mem_config);
        recip_input.deallocate();
        if (scalar > 0) {
            result = ttnn::where(
                ttnn::logical_and(
                    ttnn::eqz(input, output_mem_config),
                    ttnn::ltz(grad, output_mem_config),
                    std::nullopt,
                    output_mem_config),
                t_inf,
                result,
                output_mem_config);
            result = ttnn::where(
                ttnn::logical_and(
                    ttnn::eqz(input, output_mem_config),
                    ttnn::gtz(grad, output_mem_config),
                    std::nullopt,
                    output_mem_config),
                -t_inf,
                result,
                output_mem_config);
        } else if (scalar < 0) {
            result = ttnn::where(
                ttnn::logical_and(
                    ttnn::eqz(input, output_mem_config),
                    ttnn::ltz(grad, output_mem_config),
                    std::nullopt,
                    output_mem_config),
                -t_inf,
                result,
                output_mem_config);
            result = ttnn::where(
                ttnn::logical_and(
                    ttnn::eqz(input, output_mem_config),
                    ttnn::gtz(grad, output_mem_config),
                    std::nullopt,
                    output_mem_config),
                t_inf,
                result,
                output_mem_config);
        }
        grad_tensor.emplace_back(result);
    } else {
        Tensor result = ttnn::zeros_like(grad, grad.dtype(), grad.layout(), std::nullopt, output_mem_config);
        grad_tensor.emplace_back(result);
    }
    return grad_tensor;
}

// unary_pow:
// grad_input = grad * exponent * torch.pow(input, exponent - 1)
std::vector<std::optional<Tensor>> pow_bw(
    const Tensor& grad,
    const Tensor& input,
    float exponent,
    const std::optional<MemoryConfig>& output_mem_config,
    std::optional<Tensor> input_grad) {
    std::vector<std::optional<Tensor>> grad_tensor;
    TT_FATAL(exponent >= 0.0, "negative exponents are not supported; use recip(pow(input,abs(exponent)))");
    // Not value_or: its argument is evaluated even when input_grad already holds a
    // tensor, which would allocate and immediately discard a device tensor.
    if (!input_grad.has_value()) {
        input_grad = ttnn::empty_like(input, std::nullopt, std::nullopt, std::nullopt, output_mem_config);
    }
    const float ZERO_THRESHOLD = std::numeric_limits<float>::epsilon() * 10.0f;
    if (std::abs(exponent) < ZERO_THRESHOLD) {
        // Write through input_grad so a caller-supplied tensor is filled, matching the
        // non-zero-exponent path below and fill_bw.
        input_grad = ttnn::zeros_like(input, std::nullopt, std::nullopt, std::nullopt, output_mem_config, input_grad);
        grad_tensor.emplace_back(input_grad);
        return grad_tensor;
    }

    // d/dx x^n = n * x^(n-1), computed as one binary program: grad * x with the
    // power applied to x as an rhs activation and the scale by n as a post
    // activation. The power op is picked the way ttnn::pow(Tensor, float) picks
    // it (POWER_ITERATIVE for an integral exponent up to 3, POWER otherwise);
    // both are sign-correct for a negative base with an integral exponent and
    // NaN for a non-integral one, so no sign fix-up is needed. The old
    // where(lez, +inf) was overwriting those values, and x == 0, with +inf.
    using ttnn::operations::unary::EltwiseUnaryWithParam;
    using ttnn::operations::unary::UnaryOpType;
    const float power_exponent = std::fabs(exponent - 1.0f);
    std::vector<EltwiseUnaryWithParam> power_ops;
    if (ttnn::operations::unary::utils::is_int32_integer(power_exponent)) {
        const auto int_exponent = static_cast<std::int32_t>(power_exponent);
        if (int_exponent <= 3) {
            power_ops.emplace_back(UnaryOpType::POWER_ITERATIVE, static_cast<std::uint32_t>(int_exponent));
        } else {
            power_ops.emplace_back(UnaryOpType::POWER, int_exponent);
        }
    } else {
        power_ops.emplace_back(UnaryOpType::POWER, power_exponent);
    }
    if (exponent < 1.0f) {
        power_ops.emplace_back(UnaryOpType::RECIP);
    }
    const bool nan_below_zero = exponent < 1.0f && std::nearbyint(exponent) != exponent;
    // The SFPU reciprocal maps NaN to 0, so the non-integral n < 1 case alone
    // needs the NaN restored at x < 0.
    const std::vector<EltwiseUnaryWithParam> scale_by_n = {
        EltwiseUnaryWithParam{UnaryOpType::MUL_UNARY_SFPU, exponent}};
    if (nan_below_zero) {
        Tensor final_result = ttnn::multiply(
            grad,
            input,
            std::nullopt,
            output_mem_config,
            std::nullopt,
            /*post_activations=*/scale_by_n,
            /*lhs_activations=*/{},
            /*rhs_activations=*/power_ops);
        where(ttnn::ltz(input), std::nanf(""), final_result, output_mem_config, input_grad);
    } else {
        ttnn::multiply(
            grad,
            input,
            std::nullopt,
            output_mem_config,
            input_grad,
            /*post_activations=*/scale_by_n,
            /*lhs_activations=*/{},
            /*rhs_activations=*/power_ops);
    }
    grad_tensor.emplace_back(input_grad);
    return grad_tensor;
}

std::vector<std::optional<Tensor>> exp_bw(
    const Tensor& grad,
    const Tensor& input,
    const std::optional<MemoryConfig>& output_mem_config,
    std::optional<Tensor> input_grad) {
    // One program whose gradient is the generated SFPU kernel, for the calls it serves; every
    // other call keeps the composite below.
    if (generated_bf16_kernel_applies(grad, input, output_mem_config, input_grad)) {
        return {ttnn::operations::unary_backward::launch_unary_backward(
            ttnn::operations::unary_backward::UnaryBackwardOpType::EXPM1_BW,
            grad,
            input,
            input.dtype(),
            output_mem_config.value_or(input.memory_config()),
            input_grad)};
    }

    std::vector<std::optional<Tensor>> grad_tensor;

    input_grad =
        input_grad.value_or(ttnn::empty_like(input, std::nullopt, std::nullopt, std::nullopt, output_mem_config));
    Tensor exp_result = ttnn::exp(input, false, output_mem_config);
    Tensor result = ttnn::multiply(grad, exp_result, std::nullopt, output_mem_config, input_grad);
    grad_tensor.emplace_back(input_grad);
    return grad_tensor;
}

std::vector<std::optional<Tensor>> tanh_bw(
    const Tensor& grad,
    const Tensor& input,
    const std::optional<MemoryConfig>& output_mem_config,
    const std::optional<Tensor>& input_grad) {
    // One program whose gradient is the generated SFPU kernel, for the calls it serves; every
    // other call keeps main's single program below.
    if (generated_bf16_kernel_applies(grad, input, output_mem_config.value_or(input.memory_config()), input_grad)) {
        return {ttnn::operations::unary_backward::launch_unary_backward(
            ttnn::operations::unary_backward::UnaryBackwardOpType::TANH_BW_BF16,
            grad,
            input,
            input.dtype(),
            output_mem_config.value_or(input.memory_config()),
            input_grad)};
    }

    std::vector<std::optional<Tensor>> grad_tensor;

    DataType output_dtype = input.dtype();
    auto output_memory_config = output_mem_config.value_or(input.memory_config());
    auto result_tensor = ttnn::operations::unary_backward::launch_unary_backward(
        ttnn::operations::unary_backward::UnaryBackwardOpType::TANH_BW,
        grad,
        input,
        output_dtype,
        output_memory_config,
        input_grad);
    grad_tensor.emplace_back(result_tensor);
    return grad_tensor;
}

std::vector<std::optional<Tensor>> sqrt_bw(
    const Tensor& grad,
    const Tensor& input,
    const std::optional<MemoryConfig>& output_mem_config,
    std::optional<Tensor> input_grad) {
    // One program whose gradient is the generated SFPU kernel, for the calls it serves; every
    // other call keeps the composite below.
    if (generated_bf16_kernel_applies(grad, input, output_mem_config, input_grad)) {
        return {ttnn::operations::unary_backward::launch_unary_backward(
            ttnn::operations::unary_backward::UnaryBackwardOpType::SQRT_BW,
            grad,
            input,
            input.dtype(),
            output_mem_config.value_or(input.memory_config()),
            input_grad)};
    }

    std::vector<std::optional<Tensor>> grad_tensor;

    float t_nan = std::nanf("");
    float t_inf = std::numeric_limits<float>::infinity();

    input_grad =
        input_grad.value_or(ttnn::empty_like(input, std::nullopt, std::nullopt, std::nullopt, output_mem_config));
    ttnn::sqrt(input, false, output_mem_config, input_grad);
    ttnn::multiply(
        grad,
        ttnn::reciprocal(ttnn::multiply(input_grad.value(), 2.0f, std::nullopt, output_mem_config), output_mem_config),
        std::nullopt,
        output_mem_config,
        input_grad);
    where(ttnn::lez(input, output_mem_config), t_nan, input_grad.value(), output_mem_config, input_grad);
    where(
        ttnn::logical_and(
            ttnn::eqz(input, output_mem_config), ttnn::ltz(grad, output_mem_config), std::nullopt, output_mem_config),
        -t_inf,
        input_grad.value(),
        output_mem_config,
        input_grad);
    where(
        ttnn::logical_and(
            ttnn::eqz(input, output_mem_config), ttnn::gtz(grad, output_mem_config), std::nullopt, output_mem_config),
        t_inf,
        input_grad.value(),
        output_mem_config,
        input_grad);
    grad_tensor.emplace_back(input_grad);
    return grad_tensor;
}

namespace {

Tensor digamma_with_reflection(const Tensor& x, const std::optional<MemoryConfig>& output_mem_config) {
    Tensor floor_x = ttnn::floor(x, output_mem_config);
    Tensor frac = ttnn::subtract(x, floor_x, std::nullopt, output_mem_config);
    Tensor pi_frac = ttnn::multiply(frac, std::numbers::pi_v<float>, std::nullopt, output_mem_config);
    Tensor cot_pi_x = ttnn::multiply(
        ttnn::cos(pi_frac, output_mem_config),
        ttnn::reciprocal(ttnn::sin(pi_frac, output_mem_config), output_mem_config),
        std::nullopt,
        output_mem_config);
    Tensor psi_reflected = ttnn::subtract(
        ttnn::digamma(ttnn::rsub(x, 1.0f, std::nullopt, output_mem_config), output_mem_config),
        ttnn::multiply(cot_pi_x, std::numbers::pi_v<float>, std::nullopt, output_mem_config),
        std::nullopt,
        output_mem_config);
    return ttnn::where(
        ttnn::lt(x, 0.5f, std::nullopt, output_mem_config),
        psi_reflected,
        ttnn::digamma(x, output_mem_config),
        output_mem_config);
}

Tensor lgamma_grad_single(
    const Tensor& grad, const Tensor& x, const std::optional<MemoryConfig>& output_mem_config) {
    float t_inf = std::numeric_limits<float>::infinity();
    float t_nan = std::nanf("");
    Tensor grad_x =
        ttnn::multiply(grad, digamma_with_reflection(x, output_mem_config), std::nullopt, output_mem_config);
    Tensor is_zero = ttnn::eqz(x, output_mem_config);
    grad_x = where(
        ttnn::logical_and(is_zero, ttnn::eqz(grad, output_mem_config), std::nullopt, output_mem_config),
        t_nan,
        grad_x,
        output_mem_config);
    grad_x = where(
        ttnn::logical_and(is_zero, ttnn::gtz(grad, output_mem_config), std::nullopt, output_mem_config),
        -t_inf,
        grad_x,
        output_mem_config);
    grad_x = where(
        ttnn::logical_and(is_zero, ttnn::ltz(grad, output_mem_config), std::nullopt, output_mem_config),
        t_inf,
        grad_x,
        output_mem_config);
    Tensor is_neg_int_pole = ttnn::logical_and(
        ttnn::ltz(x, output_mem_config),
        ttnn::eq(x, ttnn::floor(x, output_mem_config), std::nullopt, output_mem_config),
        std::nullopt,
        output_mem_config);
    grad_x = where(is_neg_int_pole, t_nan, grad_x, output_mem_config);
    return grad_x;
}

}  // namespace

std::vector<Tensor> multigammaln_bw(
    const Tensor& grad, const Tensor& input, const std::optional<MemoryConfig>& output_mem_config) {
    // One program whose gradient is the generated SFPU kernel, for the calls it serves; every
    // other call keeps the composite below.
    if (generated_bf16_kernel_applies(grad, input, output_mem_config)) {
        return {ttnn::operations::unary_backward::launch_unary_backward(
            ttnn::operations::unary_backward::UnaryBackwardOpType::MULTIGAMMALN_BW,
            grad,
            input,
            input.dtype(),
            output_mem_config.value_or(input.memory_config()))};
    }

    std::vector<Tensor> grad_tensor;
    Tensor digamma_result = lgamma_grad_single(grad, input, output_mem_config);
    Tensor digamma_result_2 = lgamma_grad_single(
        grad, ttnn::add(input, -0.5f, std::nullopt, output_mem_config), output_mem_config);

    Tensor grad_result = ttnn::add(digamma_result, digamma_result_2, std::nullopt, output_mem_config);

    digamma_result = lgamma_grad_single(
        grad, ttnn::add(input, -1.0f, std::nullopt, output_mem_config), output_mem_config);
    grad_result = ttnn::add(grad_result, digamma_result, std::nullopt, output_mem_config);

    digamma_result = lgamma_grad_single(
        grad, ttnn::add(input, -1.5f, std::nullopt, output_mem_config), output_mem_config);
    grad_result = ttnn::add(grad_result, digamma_result, std::nullopt, output_mem_config);

    grad_tensor.emplace_back(grad_result);
    return grad_tensor;
}

std::vector<Tensor> lgamma_bw(
    const Tensor& grad, const Tensor& input, const std::optional<MemoryConfig>& output_mem_config) {
    std::vector<Tensor> grad_tensor;
    Tensor grad_result = lgamma_grad_single(grad, input, output_mem_config);
    grad_tensor.emplace_back(grad_result);
    return grad_tensor;
}

std::vector<Tensor> frac_bw(
    const Tensor& grad, const Tensor& /*input*/, const std::optional<MemoryConfig>& /*output_mem_config*/) {
    std::vector<Tensor> grad_tensor;
    // Passthrough gradient, see #53874: no eltwise backward op relocates it.
    // grad is returned as-is and keeps its own config; honouring the request here would
    // mean materialising a copy where none is needed.
    grad_tensor.emplace_back(grad);
    return grad_tensor;
}

std::vector<Tensor> trunc_bw(
    const Tensor& grad, const Tensor& /*input*/, const std::optional<MemoryConfig>& output_mem_config) {
    std::vector<Tensor> grad_tensor;
    Tensor grad_result = ttnn::zeros_like(grad, grad.dtype(), grad.layout(), std::nullopt, output_mem_config);
    grad_tensor.emplace_back(grad_result);
    return grad_tensor;
}

// return: grad_output * (max_deriv - sign * (z / (1 + z)))
// z = exp(-abs(input))
std::vector<Tensor> log_sigmoid_bw(
    const Tensor& grad, const Tensor& input, const std::optional<MemoryConfig>& output_mem_config) {
    // One program whose gradient is the generated SFPU kernel, for the calls it serves; every
    // other call keeps the composite below.
    if (generated_bf16_kernel_applies(grad, input, output_mem_config)) {
        return {ttnn::operations::unary_backward::launch_unary_backward(
            ttnn::operations::unary_backward::UnaryBackwardOpType::LOG_SIGMOID_BW,
            grad,
            input,
            input.dtype(),
            output_mem_config.value_or(input.memory_config()))};
    }

    std::vector<Tensor> grad_tensor;
    Tensor max_deriv = ttnn::where(ttnn::ltz(input, output_mem_config), 1.f, 0.f, output_mem_config);
    Tensor in_sign = ttnn::where(ttnn::ltz(input, output_mem_config), 1.f, -1.f, output_mem_config);
    Tensor in_abs = ttnn::abs(input, output_mem_config);
    Tensor z = ttnn::exp(ttnn::neg(in_abs, output_mem_config), false, output_mem_config);

    Tensor mul_z = ttnn::multiply(
        z,
        ttnn::reciprocal((ttnn::add(z, 1.0f, std::nullopt, output_mem_config)), output_mem_config),
        std::nullopt,
        output_mem_config);

    Tensor mul_sign = ttnn::multiply(in_sign, mul_z, std::nullopt, output_mem_config);
    Tensor sub_max = ttnn::subtract(max_deriv, mul_sign, std::nullopt, output_mem_config);

    Tensor grad_result = ttnn::multiply(grad, sub_max, std::nullopt, output_mem_config);
    grad_tensor.emplace_back(grad_result);
    return grad_tensor;
}

std::vector<Tensor> fill_zero_bw(
    const Tensor& grad, const Tensor& /*input*/, const std::optional<MemoryConfig>& output_mem_config) {
    std::vector<Tensor> grad_tensor;
    Tensor result = ttnn::zeros_like(grad, grad.dtype(), grad.layout(), std::nullopt, output_mem_config);
    grad_tensor.emplace_back(result);
    return grad_tensor;
}

//   name: i0(Tensor self) -> Tensor
//   self: grad * at::special_i1(self)
//   result: auto_element_wise
std::vector<Tensor> i0_bw(
    const Tensor& grad, const Tensor& input, const std::optional<MemoryConfig>& output_mem_config) {
    std::vector<Tensor> grad_tensor;
    Tensor i1_input = ttnn::i1(input, output_mem_config);
    Tensor result = ttnn::multiply(grad, i1_input, std::nullopt, output_mem_config);
    grad_tensor.emplace_back(result);
    return grad_tensor;
}

std::vector<Tensor> tan_bw(
    const Tensor& grad, const Tensor& input, const std::optional<MemoryConfig>& output_mem_config) {
    std::vector<Tensor> grad_tensor;
    Tensor tan_result = ttnn::tan(input, output_mem_config);
    Tensor result = ttnn::multiply(
        grad,
        ttnn::add(ttnn::square(tan_result, output_mem_config), 1.0f, std::nullopt, output_mem_config),
        std::nullopt,
        output_mem_config);
    grad_tensor.emplace_back(result);
    return grad_tensor;
}

// grad(sigmoid) = grad*(1 - sigmoid(x))*sigmoid(x)
std::vector<Tensor> sigmoid_bw(
    const Tensor& grad, const Tensor& input, const std::optional<MemoryConfig>& output_mem_config) {
    // One program whose gradient is the generated SFPU kernel, for the calls it serves; every
    // other call keeps main's single program below.
    if (generated_bf16_kernel_applies(grad, input, output_mem_config.value_or(input.memory_config()))) {
        return {ttnn::operations::unary_backward::launch_unary_backward(
            ttnn::operations::unary_backward::UnaryBackwardOpType::SIGMOID_BW_BF16,
            grad,
            input,
            input.dtype(),
            output_mem_config.value_or(input.memory_config()))};
    }

    std::vector<Tensor> grad_tensor;
    grad_tensor.reserve(1);

    // Sharded configurations run on the fused device operation too: it either borrows the shards
    // as its dataflow buffers (when every operand and the output are L1-sharded on the
    // same grid and shape) or addresses every operand by logical page through TensorAccessor,
    // which is transparent to sharding. See the factory for the rule.
    const auto& output_memory_config = output_mem_config.value_or(input.memory_config());

    grad_tensor.emplace_back(ttnn::operations::unary_backward::launch_unary_backward(
        ttnn::operations::unary_backward::UnaryBackwardOpType::SIGMOID_BW,
        grad,
        input,
        input.dtype(),
        output_memory_config));
    return grad_tensor;
}

std::vector<std::optional<ttnn::Tensor>> rsqrt_bw(
    const Tensor& grad,
    const Tensor& input,
    const std::optional<MemoryConfig>& output_mem_config,
    std::optional<Tensor> input_grad) {
    // One program whose gradient is the generated SFPU kernel, for the calls it serves; every
    // other call keeps the composite below.
    if (generated_bf16_kernel_applies(grad, input, output_mem_config, input_grad)) {
        return {ttnn::operations::unary_backward::launch_unary_backward(
            ttnn::operations::unary_backward::UnaryBackwardOpType::RSQRT_BW,
            grad,
            input,
            input.dtype(),
            output_mem_config.value_or(input.memory_config()),
            input_grad)};
    }

    std::vector<std::optional<Tensor>> result;
    if (!input_grad.has_value()) {
        input_grad = ttnn::empty_like(grad, std::nullopt, std::nullopt, std::nullopt, output_mem_config);
    }
    float t_nan = std::nanf("");

    ttnn::rsqrt(input, false, output_mem_config, input_grad);
    ttnn::power(input_grad.value(), 3, output_mem_config, input_grad);
    ttnn::multiply(
        ttnn::multiply(grad, input_grad.value(), std::nullopt, output_mem_config),
        -0.5f,
        std::nullopt,
        output_mem_config,
        input_grad);
    // d/dx rsqrt(x) is -0.5 * x^-3/2, so at zero the answer is -inf for a positive gradient
    // and +inf for a negative one -- which is what the arithmetic above already produces,
    // since rsqrt(0) is inf and the -0.5f carries the sign. Writing +inf unconditionally
    // inverted it for every positive gradient.
    where(ttnn::ltz(input, output_mem_config), t_nan, input_grad.value(), output_mem_config, input_grad);
    where(
        ttnn::logical_and(
            ttnn::eqz(input, output_mem_config), ttnn::eqz(grad, output_mem_config), std::nullopt, output_mem_config),
        t_nan,
        input_grad.value(),
        output_mem_config,
        input_grad);

    result.emplace_back(input_grad);
    return result;
}

std::vector<std::optional<Tensor>> neg_bw(
    const Tensor& grad,
    const Tensor& input,
    const std::optional<MemoryConfig>& output_mem_config,
    std::optional<Tensor> input_grad) {
    std::vector<std::optional<Tensor>> result = {std::nullopt};
    input_grad =
        input_grad.value_or(ttnn::empty_like(input, std::nullopt, std::nullopt, std::nullopt, output_mem_config));
    result[0] = ttnn::neg(grad, output_mem_config, input_grad);
    return result;
}

std::vector<Tensor> relu_bw(
    const Tensor& grad, const Tensor& input, const std::optional<MemoryConfig>& output_mem_config) {
    // One program whose gradient is the generated SFPU kernel, for the calls it serves; every
    // other call keeps the composite below.
    if (generated_bf16_kernel_applies(grad, input, output_mem_config)) {
        return {ttnn::operations::unary_backward::launch_unary_backward(
            ttnn::operations::unary_backward::UnaryBackwardOpType::RELU_BW,
            grad,
            input,
            input.dtype(),
            output_mem_config.value_or(input.memory_config()))};
    }

    std::vector<Tensor> grad_tensor;
    Tensor result = ttnn::where(ttnn::gtz(input, output_mem_config), grad, 0.0f, output_mem_config);
    grad_tensor.emplace_back(result);
    return grad_tensor;
}

// fill_bw:
// name: fill.Scalar(Tensor self, Scalar value) -> Tensor
// self: zeros_like(grad)
// result: at::fill(self_t, 0)
std::vector<std::optional<Tensor>> fill_bw(
    const Tensor& grad,
    const Tensor& /*input*/,
    const std::optional<MemoryConfig>& output_mem_config,
    const std::optional<Tensor>& input_grad) {
    // The gradient of fill does not depend on the input value, only its shape, which grad
    // already has. Pass output_mem_config rather than value_or(input.memory_config()): the
    // tensor is created from grad, so an unset config must keep inheriting grad's placement.
    std::vector<std::optional<Tensor>> result = {std::nullopt};
    result[0] = input_grad.has_value()
                    ? ttnn::zeros_like(grad, std::nullopt, std::nullopt, std::nullopt, output_mem_config, input_grad)
                    : ttnn::zeros_like(grad, std::nullopt, std::nullopt, std::nullopt, output_mem_config);
    return result;
}

std::vector<Tensor> hardsigmoid_bw(
    const Tensor& grad, const Tensor& input, const std::optional<MemoryConfig>& output_mem_config) {
    // One program whose gradient is the generated SFPU kernel, for the calls it serves; every
    // other call keeps the composite below.
    if (generated_bf16_kernel_applies(grad, input, output_mem_config)) {
        return {ttnn::operations::unary_backward::launch_unary_backward(
            ttnn::operations::unary_backward::UnaryBackwardOpType::HARDSIGMOID_BW,
            grad,
            input,
            input.dtype(),
            output_mem_config.value_or(input.memory_config()))};
    }

    std::vector<Tensor> grad_tensor;
    Tensor grad_a = ttnn::where(
        ttnn::logical_or(
            ttnn::le(input, -3.0f, std::nullopt, output_mem_config),
            ttnn::ge(input, 3.0f, std::nullopt, output_mem_config),
            std::nullopt,
            output_mem_config),
        0.f,
        ttnn::multiply(grad, 1.0f / 6.0f, std::nullopt, output_mem_config),
        output_mem_config);
    grad_tensor.emplace_back(grad_a);
    return grad_tensor;
}

// name: cos(Tensor self) -> Tensor
// self: grad * -self.sin()
std::vector<Tensor> cos_bw(
    const Tensor& grad, const Tensor& input_tensor, const std::optional<MemoryConfig>& output_mem_config) {
    std::vector<Tensor> grad_tensor;
    Tensor result = ttnn::multiply(
        grad,
        (ttnn::neg(ttnn::sin(input_tensor, output_mem_config), output_mem_config)),
        std::nullopt,
        output_mem_config);
    grad_tensor.emplace_back(result);
    return grad_tensor;
}

std::vector<Tensor> acosh_bw(
    const Tensor& grad, const Tensor& input, const std::optional<MemoryConfig>& output_mem_config) {
    std::vector<Tensor> grad_tensor;
    Tensor in_sq = ttnn::square(input, output_mem_config);
    Tensor in_rsqrt =
        ttnn::rsqrt(ttnn::subtract(in_sq, 1.0f, std::nullopt, output_mem_config), false, output_mem_config);
    Tensor grad_a = ttnn::multiply(grad, in_rsqrt, std::nullopt, output_mem_config);
    const auto props = tt::tt_metal::experimental::get_device_properties(*input.device());
    float t_nan = props.sfpu_nan();
    float t_inf = props.sfpu_inf();

    Tensor is_pole = ttnn::eq(in_sq, 1.0f, std::nullopt, output_mem_config);
    Tensor is_nan = ttnn::logical_or(
        ttnn::lt(in_sq, 1.0f, std::nullopt, output_mem_config),
        ttnn::logical_and(is_pole, ttnn::eqz(grad, output_mem_config), std::nullopt, output_mem_config),
        std::nullopt,
        output_mem_config);

    Tensor check_condition =
        ttnn::multiply(ttnn::signbit(grad, output_mem_config), -1.0f, std::nullopt, output_mem_config);

    grad_a = ttnn::where(
        is_nan,
        t_nan,
        ttnn::where(
            is_pole,
            ttnn::multiply(
                ttnn::add(
                    check_condition, ttnn::eqz(check_condition, output_mem_config), std::nullopt, output_mem_config),
                t_inf,
                std::nullopt,
                output_mem_config),
            grad_a,
            output_mem_config),
        output_mem_config);
    grad_tensor.emplace_back(grad_a);
    return grad_tensor;
}

// # - name: acos(Tensor self) -> Tensor
// #   self: grad * -((-self * self + 1).rsqrt())
std::vector<Tensor> acos_bw(
    const Tensor& grad, const Tensor& input, const std::optional<MemoryConfig>& output_mem_config) {
    // One program whose gradient is the generated SFPU kernel, for the calls it serves; every
    // other call keeps the composite below.
    if (generated_bf16_kernel_applies(grad, input, output_mem_config)) {
        return {ttnn::operations::unary_backward::launch_unary_backward(
            ttnn::operations::unary_backward::UnaryBackwardOpType::ACOS_BW,
            grad,
            input,
            input.dtype(),
            output_mem_config.value_or(input.memory_config()))};
    }

    std::vector<Tensor> grad_tensor;
    Tensor neg_in = ttnn::neg(input, output_mem_config);
    Tensor in_rsqrt = ttnn::rsqrt(
        ttnn::add(
            ttnn::multiply(neg_in, input, std::nullopt, output_mem_config), 1.0f, std::nullopt, output_mem_config),
        false,
        output_mem_config);
    in_rsqrt = ttnn::neg(in_rsqrt, output_mem_config);
    Tensor grad_a = ttnn::multiply(grad, in_rsqrt, std::nullopt, output_mem_config);
    Tensor t_inf = ttnn::multiply(
        ttnn::sign(grad, output_mem_config), -std::numeric_limits<float>::infinity(), std::nullopt, output_mem_config);
    grad_a = where(
        ttnn::logical_or(
            ttnn::lt(input, -1.0f, std::nullopt, output_mem_config),
            ttnn::gt(input, 1.0f, std::nullopt, output_mem_config),
            std::nullopt,
            output_mem_config),
        std::nanf(" "),
        grad_a,
        output_mem_config);
    grad_a = where(
        ttnn::eq(input, -1.0f, std::nullopt, output_mem_config),
        t_inf,
        where(ttnn::eq(input, 1.0f, std::nullopt, output_mem_config), t_inf, grad_a, output_mem_config),
        output_mem_config);
    grad_tensor.emplace_back(grad_a);
    return grad_tensor;
}

std::vector<Tensor> atan_bw(
    const Tensor& grad, const Tensor& input, const std::optional<MemoryConfig>& output_mem_config) {
    std::vector<Tensor> grad_tensor;
    using ttnn::operations::unary::EltwiseUnaryWithParam;
    using ttnn::operations::unary::UnaryOpType;
    std::vector<EltwiseUnaryWithParam> ops_chain = {
        EltwiseUnaryWithParam{UnaryOpType::SQUARE},
        EltwiseUnaryWithParam{UnaryOpType::ADD_UNARY_SFPU, 1.0f},
        EltwiseUnaryWithParam{UnaryOpType::RECIP}};
    Tensor grad_a =
        ttnn::multiply(grad, ttnn::unary_chain(input, ops_chain, output_mem_config), std::nullopt, output_mem_config);
    grad_tensor.emplace_back(grad_a);
    return grad_tensor;
}

std::vector<Tensor> rad2deg_bw(
    const Tensor& grad, const Tensor& /*input*/, const std::optional<MemoryConfig>& output_mem_config) {
    std::vector<Tensor> grad_tensor;
    float M_180_PI = 180 / M_PI;
    Tensor grad_result = ttnn::multiply(grad, M_180_PI, std::nullopt, output_mem_config);
    grad_tensor.emplace_back(grad_result);
    return grad_tensor;
}

std::vector<Tensor> logit_bw(
    const Tensor& grad, const Tensor& input, const std::optional<MemoryConfig>& output_mem_config) {
    // One program whose gradient is the generated SFPU kernel, for the calls it serves; every
    // other call keeps the composite below.
    if (generated_bf16_kernel_applies(grad, input, output_mem_config)) {
        return {ttnn::operations::unary_backward::launch_unary_backward(
            ttnn::operations::unary_backward::UnaryBackwardOpType::LOGIT_BW,
            grad,
            input,
            input.dtype(),
            output_mem_config.value_or(input.memory_config()))};
    }

    std::vector<Tensor> grad_tensor;
    Tensor grad_result = ttnn::multiply(
        grad,
        ttnn::reciprocal(ttnn::multiply(
            input, ttnn::rsub(input, 1.0f, std::nullopt, output_mem_config), std::nullopt, output_mem_config)),
        std::nullopt,
        output_mem_config);
    Tensor status = ttnn::logical_and(
        ttnn::ge(input, 0.0f, std::nullopt, output_mem_config),
        ttnn::le(input, 1.0f, std::nullopt, output_mem_config),
        std::nullopt,
        output_mem_config);
    grad_result = where(status, grad_result, std::nanf(""));
    grad_result = where(
        ttnn::logical_or(
            ttnn::eq(input, 0.0f, std::nullopt, output_mem_config),
            ttnn::eq(input, 1.0f, std::nullopt, output_mem_config),
            std::nullopt,
            output_mem_config),
        ttnn::multiply(
            ttnn::sign(grad, output_mem_config),
            std::numeric_limits<float>::infinity(),
            std::nullopt,
            output_mem_config),
        grad_result,
        output_mem_config);

    grad_tensor.emplace_back(grad_result);
    return grad_tensor;
}
// square
// result:  2 * input * grad_data
std::vector<Tensor> square_bw(
    const Tensor& grad, const Tensor& input, const std::optional<MemoryConfig>& output_mem_config) {
    // One program whose gradient is the generated SFPU kernel, for the calls it serves; every
    // other call keeps the composite below.
    if (generated_bf16_kernel_applies(grad, input, output_mem_config)) {
        return {ttnn::operations::unary_backward::launch_unary_backward(
            ttnn::operations::unary_backward::UnaryBackwardOpType::SQUARE_BW,
            grad,
            input,
            input.dtype(),
            output_mem_config.value_or(input.memory_config()))};
    }

    std::vector<Tensor> grad_tensor;
    Tensor grad_result = ttnn::multiply(
        ttnn::multiply(grad, 2.0f, std::nullopt, output_mem_config), input, std::nullopt, output_mem_config);
    grad_tensor.emplace_back(grad_result);
    return grad_tensor;
}

std::vector<Tensor> hardshrink_bw(
    const Tensor& grad, const Tensor& input_tensor, float lambd, const std::optional<MemoryConfig>& output_mem_config) {
    // One program whose gradient is the generated SFPU kernel, for the calls it serves at the
    // fitted scalar values; every other call keeps the composite below.
    if (generated_bf16_kernel_applies(grad, input_tensor, output_mem_config) &&
        std::bit_cast<uint32_t>(lambd) == 0x3f000000u) {
        return {ttnn::operations::unary_backward::launch_unary_backward(
            ttnn::operations::unary_backward::UnaryBackwardOpType::HARDSHRINK_BW,
            grad,
            input_tensor,
            input_tensor.dtype(),
            output_mem_config.value_or(input_tensor.memory_config()))};
    }

    std::vector<Tensor> grad_tensor;
    Tensor hardshrink_result = ttnn::hardshrink(input_tensor, lambd, output_mem_config);
    Tensor result = where(ttnn::eqz(hardshrink_result, output_mem_config), 0.0f, grad, output_mem_config);
    grad_tensor.emplace_back(result);
    return grad_tensor;
}

// softshrink
//  result: torch.where(self < -lambd, grad, torch.where(self > lambd, grad, torch.tensor(0.0)))
std::vector<Tensor> softshrink_bw(
    const Tensor& grad, const Tensor& input_tensor, float lambd, const std::optional<MemoryConfig>& output_mem_config) {
    // One program whose gradient is the generated SFPU kernel, for the calls it serves at the
    // fitted scalar values; every other call keeps the composite below.
    if (generated_bf16_kernel_applies(grad, input_tensor, output_mem_config) &&
        std::bit_cast<uint32_t>(lambd) == 0x3f000000u) {
        return {ttnn::operations::unary_backward::launch_unary_backward(
            ttnn::operations::unary_backward::UnaryBackwardOpType::SOFTSHRINK_BW,
            grad,
            input_tensor,
            input_tensor.dtype(),
            output_mem_config.value_or(input_tensor.memory_config()))};
    }

    std::vector<Tensor> grad_tensor;
    Tensor result = ttnn::where(
        ttnn::logical_or(
            ttnn::lt(input_tensor, -lambd, std::nullopt, output_mem_config),
            ttnn::gt(input_tensor, lambd, std::nullopt, output_mem_config),
            std::nullopt,
            output_mem_config),
        grad,
        0.f,
        output_mem_config);
    grad_tensor.emplace_back(result);
    return grad_tensor;
}

// Leaky_Relu
// result: torch.where(self > 0, grad_output, grad_output * negative_slope)
std::vector<Tensor> leaky_relu_bw(
    const Tensor& grad,
    const Tensor& input,
    float negative_slope,
    const std::optional<MemoryConfig>& output_mem_config) {
    // One program whose gradient is the generated SFPU kernel, for the calls it serves at the
    // fitted scalar values; every other call keeps the composite below.
    if (generated_bf16_kernel_applies(grad, input, output_mem_config) &&
        std::bit_cast<uint32_t>(negative_slope) == 0x3c23d70au) {
        return {ttnn::operations::unary_backward::launch_unary_backward(
            ttnn::operations::unary_backward::UnaryBackwardOpType::LEAKY_RELU_BW,
            grad,
            input,
            input.dtype(),
            output_mem_config.value_or(input.memory_config()))};
    }

    std::vector<Tensor> grad_tensor;
    Tensor grad_result = where(
        ttnn::gtz(input, output_mem_config),
        grad,
        ttnn::multiply(grad, negative_slope, std::nullopt, output_mem_config),
        output_mem_config);
    grad_tensor.emplace_back(grad_result);
    return grad_tensor;
}

// ELU
// result : grad * (torch.where(input > 0, 1, alpha * torch.exp(input)))
std::vector<Tensor> elu_bw(
    const Tensor& grad, const Tensor& input, float alpha, const std::optional<MemoryConfig>& output_mem_config) {
    // One program whose gradient is the generated SFPU kernel, for the calls it serves at the
    // fitted scalar values; every other call keeps the composite below.
    if (generated_bf16_kernel_applies(grad, input, output_mem_config) &&
        std::bit_cast<uint32_t>(alpha) == 0x3f800000u) {
        return {ttnn::operations::unary_backward::launch_unary_backward(
            ttnn::operations::unary_backward::UnaryBackwardOpType::ELU_BW,
            grad,
            input,
            input.dtype(),
            output_mem_config.value_or(input.memory_config()))};
    }

    std::vector<Tensor> grad_tensor;
    Tensor grad_result = where(
        ttnn::gtz(input, output_mem_config),
        grad,
        ttnn::multiply(
            grad,
            ttnn::multiply(ttnn::exp(input, false, output_mem_config), alpha, std::nullopt, output_mem_config),
            std::nullopt,
            output_mem_config),
        output_mem_config);
    grad_tensor.emplace_back(grad_result);
    return grad_tensor;
}

// Celu
// result: torch.where((input > 0), grad, grad * torch.exp(input / alpha))
std::vector<Tensor> celu_bw(
    const Tensor& grad, const Tensor& input, float alpha, const std::optional<MemoryConfig>& output_mem_config) {
    // One program whose gradient is the generated SFPU kernel, for the calls it serves at the
    // fitted scalar values; every other call keeps the composite below.
    if (generated_bf16_kernel_applies(grad, input, output_mem_config) &&
        std::bit_cast<uint32_t>(alpha) == 0x3f800000u) {
        return {ttnn::operations::unary_backward::launch_unary_backward(
            ttnn::operations::unary_backward::UnaryBackwardOpType::ELU_BW,
            grad,
            input,
            input.dtype(),
            output_mem_config.value_or(input.memory_config()))};
    }

    std::vector<Tensor> grad_tensor;
    float div_alpha = (1.0 / alpha);
    Tensor div_result = ttnn::multiply(input, div_alpha, std::nullopt, output_mem_config);
    Tensor exp_result = ttnn::exp(div_result, false, output_mem_config);
    Tensor grad_result = where(
        ttnn::gt(input, 0.0f, std::nullopt, output_mem_config),
        grad,
        ttnn::multiply(grad, exp_result, std::nullopt, output_mem_config),
        output_mem_config);

    grad_tensor.emplace_back(grad_result);
    return grad_tensor;
}

// rpow: y = exponent ** input, i.e. the float parameter is the base, not the exponent
// of input. See _golden_function_rpow in ttnn/ttnn/operations/unary.py and the kernel
// comment in ckernel_sfpu_rpow.h.
// bw (rpow) = grad * ln(exponent) * exponent ** input
// This mirrors exp2_bw below, which is the same derivative with the base fixed at 2.
std::vector<Tensor> rpow_bw(
    const Tensor& grad, const Tensor& input, float exponent, const std::optional<MemoryConfig>& output_mem_config) {
    std::vector<Tensor> grad_tensor;
    if (exponent < 0.0f) {
        // A negative base is only defined on integer inputs, so exponent ** input has no
        // derivative with respect to input: torch.pow(-2.0, x).backward() is NaN for every x.
        Tensor grad_result =
            ttnn::full_like(input, std::nanf(""), input.dtype(), input.layout(), std::nullopt, output_mem_config);
        grad_tensor.emplace_back(grad_result);
        return grad_tensor;
    }
    if (exponent == 0.0f) {
        // 0 ** input is 0 above zero and +inf below it, so the derivative is 0 above zero
        // and -inf below it. ltz is false for NaN, so a NaN input lands in the 0 arm; the
        // last where gives it NaN, as torch does. It runs after the multiply so the NaN
        // does not depend on the multiply propagating it.
        Tensor deriv = ttnn::where(
            ttnn::ltz(input, output_mem_config), -std::numeric_limits<float>::infinity(), 0.0f, output_mem_config);
        Tensor grad_result = ttnn::multiply(grad, deriv, std::nullopt, output_mem_config);
        grad_result = ttnn::where(ttnn::isnan(input, output_mem_config), std::nanf(""), grad_result, output_mem_config);
        grad_tensor.emplace_back(grad_result);
        return grad_tensor;
    }
    Tensor rpow_result = ttnn::rpow(input, exponent, output_mem_config);
    rpow_result = ttnn::multiply(rpow_result, std::log(exponent), std::nullopt, output_mem_config);
    Tensor grad_result = ttnn::multiply(grad, rpow_result, std::nullopt, output_mem_config);
    grad_tensor.emplace_back(grad_result);
    return grad_tensor;
}

std::vector<Tensor> floor_bw(
    const Tensor& grad, const Tensor& /*input*/, const std::optional<MemoryConfig>& output_mem_config) {
    std::vector<Tensor> grad_tensor;
    Tensor t_zero = ttnn::zeros_like(grad, std::nullopt, std::nullopt, std::nullopt, output_mem_config);
    grad_tensor.emplace_back(t_zero);
    return grad_tensor;
}

std::vector<Tensor> round_bw(
    const Tensor& grad, const Tensor& /*input*/, const std::optional<MemoryConfig>& output_mem_config) {
    std::vector<Tensor> grad_tensor;
    Tensor t_zero = ttnn::zeros_like(grad, std::nullopt, std::nullopt, std::nullopt, output_mem_config);
    grad_tensor.emplace_back(t_zero);
    return grad_tensor;
}

std::vector<Tensor> log_bw(
    const Tensor& grad, const Tensor& input, const std::optional<MemoryConfig>& output_mem_config) {
    // One program whose gradient is the generated SFPU kernel, for the calls it serves; every
    // other call keeps the composite below.
    if (generated_bf16_kernel_applies(grad, input, output_mem_config)) {
        return {ttnn::operations::unary_backward::launch_unary_backward(
            ttnn::operations::unary_backward::UnaryBackwardOpType::LOG_BW,
            grad,
            input,
            input.dtype(),
            output_mem_config.value_or(input.memory_config()))};
    }

    std::vector<Tensor> grad_tensor;
    Tensor grad_a = ttnn::multiply(grad, ttnn::reciprocal(input, output_mem_config), std::nullopt, output_mem_config);
    grad_tensor.emplace_back(where(
        ttnn::eqz(input, output_mem_config),
        where(
            ttnn::eqz(grad, output_mem_config),
            std::nanf(""),
            ttnn::multiply(
                ttnn::sign(grad, output_mem_config),
                std::numeric_limits<float>::infinity(),
                std::nullopt,
                output_mem_config),
            output_mem_config),
        grad_a,
        output_mem_config));
    return grad_tensor;
}

std::vector<Tensor> relu6_bw(
    const Tensor& grad, const Tensor& input, const std::optional<MemoryConfig>& output_mem_config) {
    // One program whose gradient is the generated SFPU kernel, for the calls it serves; every
    // other call keeps the composite below.
    if (generated_bf16_kernel_applies(grad, input, output_mem_config)) {
        return {ttnn::operations::unary_backward::launch_unary_backward(
            ttnn::operations::unary_backward::UnaryBackwardOpType::RELU6_BW,
            grad,
            input,
            input.dtype(),
            output_mem_config.value_or(input.memory_config()))};
    }

    std::vector<Tensor> grad_tensor;
    // grad where 0 < input < 6, zero elsewhere. Both comparisons are false for a NaN input, so the
    // false arm is also what NaN returns and has to stay zero, which is the gradient torch gives.
    Tensor grad_result = where(
        ttnn::logical_and(
            ttnn::gtz(input, output_mem_config),
            ttnn::lt(input, 6.0f, std::nullopt, output_mem_config),
            std::nullopt,
            output_mem_config),
        grad,
        0.0f,
        output_mem_config);

    grad_tensor.emplace_back(grad_result);
    return grad_tensor;
}

// Silu
// result:  grad * sigmoid_result * (1 + input * (1 - sigmoid_result))
std::vector<std::optional<Tensor>> silu_bw(
    const Tensor& grad,
    const Tensor& input,
    const std::optional<MemoryConfig>& output_mem_config,
    std::optional<Tensor> input_grad) {
    // One program whose gradient is the generated SFPU kernel, for the calls it serves; every
    // other call keeps the composite below.
    if (generated_bf16_kernel_applies(grad, input, output_mem_config, input_grad)) {
        return {ttnn::operations::unary_backward::launch_unary_backward(
            ttnn::operations::unary_backward::UnaryBackwardOpType::SILU_BW,
            grad,
            input,
            input.dtype(),
            output_mem_config.value_or(input.memory_config()),
            input_grad)};
    }

    std::vector<std::optional<Tensor>> result = {std::nullopt};

    input_grad =
        input_grad.value_or(ttnn::empty_like(input, std::nullopt, std::nullopt, std::nullopt, output_mem_config));
    Tensor sigmoid_res = ttnn::sigmoid(
        input,
        (int)ttnn::operations::unary::VecMode::RC,
        ttnn::operations::unary::SigmoidMode::ACCURATE,
        output_mem_config);
    Tensor grad_sigmoid = ttnn::multiply(grad, sigmoid_res, std::nullopt, output_mem_config);
    Tensor add_sub = ttnn::add(
        ttnn::multiply(
            ttnn::rsub(sigmoid_res, 1.0f, std::nullopt, output_mem_config), input, std::nullopt, output_mem_config),
        1.0f,
        std::nullopt,
        output_mem_config);
    ttnn::multiply(grad_sigmoid, add_sub, std::nullopt, output_mem_config, input_grad);

    result[0] = input_grad;
    return result;
}

// Selu
// result:  torch.where(input > 0, grad * lambd, grad * lambd * alpha * torch.exp(input))
std::vector<Tensor> selu_bw(
    const Tensor& grad, const Tensor& input, const std::optional<MemoryConfig>& output_mem_config) {
    // One program whose gradient is the generated SFPU kernel, for the calls it serves; every
    // other call keeps the composite below.
    if (generated_bf16_kernel_applies(grad, input, output_mem_config)) {
        return {ttnn::operations::unary_backward::launch_unary_backward(
            ttnn::operations::unary_backward::UnaryBackwardOpType::SELU_BW,
            grad,
            input,
            input.dtype(),
            output_mem_config.value_or(input.memory_config()))};
    }

    std::vector<Tensor> grad_tensor;
    Tensor grad_lambd = ttnn::multiply(grad, 1.0507f, std::nullopt, output_mem_config);
    Tensor grad_result = where(
        ttnn::gtz(input, output_mem_config),
        grad_lambd,
        ttnn::multiply(
            ttnn::multiply(grad_lambd, 1.673260f, std::nullopt, output_mem_config),
            ttnn::exp(input, false, output_mem_config),
            std::nullopt,
            output_mem_config),
        output_mem_config);
    grad_tensor.emplace_back(grad_result);
    return grad_tensor;
}

// Hardswish
// result: torch.where(input <= -3, 0.0, torch.where(input < 3, grad * ((input / 3) + 0.5), grad))
std::vector<Tensor> hardswish_bw(
    const Tensor& grad, const Tensor& input, const std::optional<MemoryConfig>& output_mem_config) {
    // One program whose gradient is the generated SFPU kernel, for the calls it serves; every
    // other call keeps the composite below.
    if (generated_bf16_kernel_applies(grad, input, output_mem_config)) {
        return {ttnn::operations::unary_backward::launch_unary_backward(
            ttnn::operations::unary_backward::UnaryBackwardOpType::HARDSWISH_BW,
            grad,
            input,
            input.dtype(),
            output_mem_config.value_or(input.memory_config()))};
    }

    std::vector<Tensor> grad_tensor;
    Tensor grad_result = where(
        ttnn::le(input, -3.0f, std::nullopt, output_mem_config),
        0.f,
        where(
            ttnn::lt(input, 3.0f, std::nullopt, output_mem_config),
            ttnn::multiply(
                grad,
                ttnn::add(
                    ttnn::multiply(input, 1.0f / 3.0f, std::nullopt, output_mem_config),
                    0.5f,
                    std::nullopt,
                    output_mem_config),
                std::nullopt,
                output_mem_config),
            grad),
        output_mem_config);

    grad_tensor.emplace_back(grad_result);
    return grad_tensor;
}

// tanhshrink
// result:  torch.square(torch.tanh(input)) * grad_data
std::vector<Tensor> tanhshrink_bw(
    const Tensor& grad, const Tensor& input, const std::optional<MemoryConfig>& output_mem_config) {
    std::vector<Tensor> grad_tensor;
    Tensor tanh_res = ttnn::square(ttnn::tanh(input, output_mem_config), output_mem_config);
    grad_tensor.emplace_back(ttnn::multiply(grad, tanh_res, std::nullopt, output_mem_config));
    return grad_tensor;
}

std::vector<Tensor> atanh_bw(
    const Tensor& grad, const Tensor& input, const std::optional<MemoryConfig>& output_mem_config) {
    // One program whose gradient is the generated SFPU kernel, for the calls it serves; every
    // other call keeps the composite below.
    if (generated_bf16_kernel_applies(grad, input, output_mem_config)) {
        return {ttnn::operations::unary_backward::launch_unary_backward(
            ttnn::operations::unary_backward::UnaryBackwardOpType::ATANH_BW,
            grad,
            input,
            input.dtype(),
            output_mem_config.value_or(input.memory_config()))};
    }

    std::vector<Tensor> grad_tensor;
    float t_nan = std::nanf("");
    float t_inf = std::numeric_limits<float>::infinity();
    using ttnn::operations::unary::EltwiseUnaryWithParam;
    using ttnn::operations::unary::UnaryOpType;
    std::vector<EltwiseUnaryWithParam> ops_chain = {
        EltwiseUnaryWithParam{UnaryOpType::SQUARE},
        EltwiseUnaryWithParam{UnaryOpType::SUB_UNARY_SFPU, 1.0f},
        EltwiseUnaryWithParam{UnaryOpType::NEG},
        EltwiseUnaryWithParam{UnaryOpType::RECIP}};

    Tensor grad_a =
        ttnn::multiply(grad, unary_chain(input, ops_chain, output_mem_config), std::nullopt, output_mem_config);
    // |input| == 1 is the only singular point. There, a zero gradient is the 0/0 indeterminate form
    // (NaN in torch); any other zero gradient is an ordinary 0.
    Tensor singular = ttnn::logical_or(
        ttnn::eq(input, 1, std::nullopt, output_mem_config),
        ttnn::eq(input, -1, std::nullopt, output_mem_config),
        std::nullopt,
        output_mem_config);
    grad_a = where(ttnn::logical_and(singular, ttnn::eqz(grad, output_mem_config)), t_nan, grad_a, output_mem_config);
    grad_a = where(ttnn::logical_and(singular, ttnn::nez(grad, output_mem_config)), t_inf, grad_a, output_mem_config);
    grad_a = where(
        ttnn::logical_and(ttnn::eq(grad_a, t_inf, std::nullopt, output_mem_config), ttnn::ltz(grad, output_mem_config)),
        -t_inf,
        grad_a,
        output_mem_config);
    grad_tensor.emplace_back(grad_a);
    return grad_tensor;
}

// Asin
// result: grad * (-self * self + 1).rsqrt()
std::vector<Tensor> asin_bw(
    const Tensor& grad, const Tensor& input, const std::optional<MemoryConfig>& output_mem_config) {
    // One program whose gradient is the generated SFPU kernel, for the calls it serves; every
    // other call keeps the composite below.
    if (generated_bf16_kernel_applies(grad, input, output_mem_config)) {
        return {ttnn::operations::unary_backward::launch_unary_backward(
            ttnn::operations::unary_backward::UnaryBackwardOpType::ASIN_BW,
            grad,
            input,
            input.dtype(),
            output_mem_config.value_or(input.memory_config()))};
    }

    std::vector<Tensor> grad_tensor;
    using ttnn::operations::unary::EltwiseUnaryWithParam;
    using ttnn::operations::unary::UnaryOpType;
    std::vector<EltwiseUnaryWithParam> ops_chain = {
        EltwiseUnaryWithParam{UnaryOpType::SQUARE},
        EltwiseUnaryWithParam{UnaryOpType::NEG},
        EltwiseUnaryWithParam{UnaryOpType::ADD_UNARY_SFPU, 1.0f},
        EltwiseUnaryWithParam{UnaryOpType::RSQRT}};

    Tensor grad_result =
        ttnn::multiply(grad, unary_chain(input, ops_chain, output_mem_config), std::nullopt, output_mem_config);
    float t_inf = std::numeric_limits<float>::infinity();
    float t_nan = std::nanf("");
    Tensor sub_one = ttnn::add(input, -1, std::nullopt, output_mem_config);
    Tensor sub_minus_one = ttnn::add(input, 1, std::nullopt, output_mem_config);
    Tensor result = where(
        ttnn::ltz(sub_minus_one, output_mem_config),
        t_nan,
        where(
            ttnn::gtz(sub_one, output_mem_config),
            t_nan,
            where(
                ttnn::eqz(sub_minus_one, output_mem_config),
                ttnn::multiply(ttnn::sign(grad, output_mem_config), t_inf, std::nullopt, output_mem_config),
                where(
                    ttnn::eqz(sub_one, output_mem_config),
                    ttnn::multiply(ttnn::sign(grad, output_mem_config), t_inf, std::nullopt, output_mem_config),
                    grad_result,
                    output_mem_config),
                output_mem_config),
            output_mem_config),
        output_mem_config);
    grad_tensor.emplace_back(result);
    return grad_tensor;
}

// Asinh
// result: grad * (self * self + 1).rsqrt()
std::vector<Tensor> asinh_bw(
    const Tensor& grad, const Tensor& input, const std::optional<MemoryConfig>& output_mem_config) {
    // One program whose gradient is the generated SFPU kernel, for the calls it serves; every
    // other call keeps the composite below.
    if (generated_bf16_kernel_applies(grad, input, output_mem_config)) {
        return {ttnn::operations::unary_backward::launch_unary_backward(
            ttnn::operations::unary_backward::UnaryBackwardOpType::ASINH_BW,
            grad,
            input,
            input.dtype(),
            output_mem_config.value_or(input.memory_config()))};
    }

    std::vector<Tensor> grad_tensor;
    using ttnn::operations::unary::EltwiseUnaryWithParam;
    using ttnn::operations::unary::UnaryOpType;
    std::vector<EltwiseUnaryWithParam> ops_chain = {
        EltwiseUnaryWithParam{UnaryOpType::SQUARE},
        EltwiseUnaryWithParam{UnaryOpType::ADD_UNARY_SFPU, 1.0f},
        EltwiseUnaryWithParam{UnaryOpType::RSQRT}};
    Tensor grad_result =
        ttnn::multiply(grad, ttnn::unary_chain(input, ops_chain, output_mem_config), std::nullopt, output_mem_config);
    grad_tensor.emplace_back(grad_result);
    return grad_tensor;
}

// name: sin(Tensor self) -> Tensor
// self: grad * self.cos()
std::vector<Tensor> sin_bw(
    const Tensor& grad, const Tensor& input_tensor, const std::optional<MemoryConfig>& output_mem_config) {
    std::vector<Tensor> grad_tensor;
    Tensor grad_input =
        ttnn::multiply(grad, ttnn::cos(input_tensor, output_mem_config), std::nullopt, output_mem_config);
    grad_tensor.emplace_back(grad_input);
    return grad_tensor;
}

// name: sinh(Tensor self) -> Tensor
// self: grad * self.cosh()
std::vector<Tensor> sinh_bw(
    const Tensor& grad, const Tensor& input, const std::optional<MemoryConfig>& output_mem_config) {
    // One program whose gradient is the generated SFPU kernel, for the calls it serves; every
    // other call keeps the composite below.
    if (generated_bf16_kernel_applies(grad, input, output_mem_config)) {
        return {ttnn::operations::unary_backward::launch_unary_backward(
            ttnn::operations::unary_backward::UnaryBackwardOpType::SINH_BW,
            grad,
            input,
            input.dtype(),
            output_mem_config.value_or(input.memory_config()))};
    }

    std::vector<Tensor> grad_tensor;
    // An input-domain guard used to sit here, returning +/-inf once |input| passed 88.5. That
    // bound is log(FLT_MAX), the point where exp saturates -- but cosh is (e^x + e^-x)/2 and does
    // not overflow until log(2*FLT_MAX) = 89.4159862. Over that window the guard discarded a
    // value the forward op computes correctly and finitely, and with grad = 0 it produced
    // sign(0) * inf = NaN where torch returns 0.
    //
    // It was also redundant. The magnitude clamp immediately below already returns inf exactly
    // when the result overflows and the finite value when it does not, which is the decision the
    // guard was trying to make, made on the right quantity. Removing it takes six element-wise
    // operations and one intermediate tensor off every call.
    Tensor grad_a = ttnn::multiply(grad, ttnn::cosh(input, output_mem_config), std::nullopt, output_mem_config);
    grad_a = where(
        ttnn::ge(grad_a, 3.4e+38f, std::nullopt, output_mem_config),
        std::numeric_limits<float>::infinity(),
        where(
            ttnn::le(grad_a, -3.4e+38f, std::nullopt, output_mem_config),
            -std::numeric_limits<float>::infinity(),
            grad_a,
            output_mem_config),
        output_mem_config);
    grad_tensor.emplace_back(grad_a);
    return grad_tensor;
}

// bw(log10(in)) = grad/(in * 2.30258509299404568402)
std::vector<Tensor> log10_bw(
    const Tensor& grad, const Tensor& input, const std::optional<MemoryConfig>& output_mem_config) {
    // One program whose gradient is the generated SFPU kernel, for the calls it serves; every
    // other call keeps the composite below.
    if (generated_bf16_kernel_applies(grad, input, output_mem_config)) {
        return {ttnn::operations::unary_backward::launch_unary_backward(
            ttnn::operations::unary_backward::UnaryBackwardOpType::LOG10_BW,
            grad,
            input,
            input.dtype(),
            output_mem_config.value_or(input.memory_config()))};
    }

    std::vector<Tensor> grad_tensor;
    Tensor t_inf = where(
        ttnn::ltz(grad, output_mem_config),
        -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::infinity(),
        output_mem_config);
    Tensor grad_a = ttnn::multiply(
        grad,
        ttnn::reciprocal(
            ttnn::multiply(input, std::numbers::ln10_v<float>, std::nullopt, output_mem_config), output_mem_config),
        std::nullopt,
        output_mem_config);
    grad_a = where(
        ttnn::logical_and(
            ttnn::eqz(input, output_mem_config), ttnn::eqz(grad, output_mem_config), std::nullopt, output_mem_config),
        std::nanf(" "),
        where(ttnn::eqz(input, output_mem_config), t_inf, grad_a, output_mem_config),
        output_mem_config);
    grad_tensor.emplace_back(grad_a);
    return grad_tensor;
}

// bw(log1p(in)) = grad/(in + 1)
// for -1 = inf
std::vector<Tensor> log1p_bw(
    const Tensor& grad, const Tensor& input, const std::optional<MemoryConfig>& output_mem_config) {
    // One program whose gradient is the generated SFPU kernel, for the calls it serves; every
    // other call keeps the composite below.
    if (generated_bf16_kernel_applies(grad, input, output_mem_config)) {
        return {ttnn::operations::unary_backward::launch_unary_backward(
            ttnn::operations::unary_backward::UnaryBackwardOpType::LOG1P_BW,
            grad,
            input,
            input.dtype(),
            output_mem_config.value_or(input.memory_config()))};
    }

    std::vector<Tensor> grad_tensor;
    Tensor t_inf = where(
        ttnn::ltz(grad, output_mem_config),
        -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::infinity(),
        output_mem_config);
    Tensor t_inp1 = ttnn::add(input, 1.0f, std::nullopt, output_mem_config);
    Tensor grad_a = ttnn::multiply(grad, ttnn::reciprocal(t_inp1, output_mem_config), std::nullopt, output_mem_config);
    grad_a = where(ttnn::eq(input, -1.0f, std::nullopt, output_mem_config), t_inf, grad_a, output_mem_config);
    grad_a = where(
        ttnn::logical_and(ttnn::eqz(t_inp1, output_mem_config), eqz(grad, output_mem_config)),
        std::nanf(" "),
        grad_a,
        output_mem_config);
    grad_tensor.emplace_back(grad_a);
    return grad_tensor;
}

std::vector<Tensor> erfc_bw(
    const Tensor& grad, const Tensor& input, const std::optional<MemoryConfig>& output_mem_config) {
    std::vector<Tensor> grad_tensor;
    Tensor result = ttnn::multiply(
        ttnn::multiply(
            ttnn::exp(ttnn::neg(ttnn::square(input, output_mem_config), output_mem_config), false, output_mem_config),
            grad,
            std::nullopt,
            output_mem_config),
        static_cast<float>(-M_2_SQRTPI),
        std::nullopt,
        output_mem_config);
    grad_tensor.emplace_back(result);
    return grad_tensor;
}

std::vector<Tensor> ceil_bw(
    const Tensor& grad, const Tensor& /*input*/, const std::optional<MemoryConfig>& output_mem_config) {
    std::vector<Tensor> grad_tensor;
    Tensor zero_grad = ttnn::zeros_like(grad, std::nullopt, std::nullopt, std::nullopt, output_mem_config);
    grad_tensor.emplace_back(zero_grad);
    return grad_tensor;
}

// softsign
// result = grad_data / torch.square(1 + torch.abs(input))
std::vector<Tensor> softsign_bw(
    const Tensor& grad, const Tensor& input, const std::optional<MemoryConfig>& output_mem_config) {
    std::vector<Tensor> grad_tensor;
    using ttnn::operations::unary::EltwiseUnaryWithParam;
    using ttnn::operations::unary::UnaryOpType;
    std::vector<EltwiseUnaryWithParam> ops_chain = {
        EltwiseUnaryWithParam{UnaryOpType::ABS},
        EltwiseUnaryWithParam{UnaryOpType::ADD_UNARY_SFPU, 1.0f},
        EltwiseUnaryWithParam{UnaryOpType::SQUARE},
        EltwiseUnaryWithParam{UnaryOpType::RECIP}};
    grad_tensor.emplace_back(
        ttnn::multiply(grad, ttnn::unary_chain(input, ops_chain, output_mem_config), std::nullopt, output_mem_config));
    return grad_tensor;
}

// name: cosh(Tensor self) -> Tensor
// self: grad * self.sinh()
std::vector<Tensor> cosh_bw(
    const Tensor& grad, const Tensor& input, const std::optional<MemoryConfig>& output_mem_config) {
    // One program whose gradient is the generated SFPU kernel, for the calls it serves; every
    // other call keeps the composite below.
    if (generated_bf16_kernel_applies(grad, input, output_mem_config)) {
        return {ttnn::operations::unary_backward::launch_unary_backward(
            ttnn::operations::unary_backward::UnaryBackwardOpType::COSH_BW,
            grad,
            input,
            input.dtype(),
            output_mem_config.value_or(input.memory_config()))};
    }

    std::vector<Tensor> grad_tensor;
    // The same stale guard as in sinh_bw, and eight element-wise operations here rather than six,
    // because the negative branch builds a second infinity tensor. sinh overflows at the same
    // log(2*FLT_MAX) = 89.4159862, so the window above the old bound was being thrown away, and
    // the magnitude clamp below already decides the genuine overflow correctly.
    Tensor grad_a = ttnn::multiply(grad, ttnn::sinh(input, output_mem_config), std::nullopt, output_mem_config);
    grad_a = where(
        ttnn::ge(grad_a, 3.4e+38f, std::nullopt, output_mem_config),
        std::numeric_limits<float>::infinity(),
        where(
            ttnn::le(grad_a, -3.4e+38f, std::nullopt, output_mem_config),
            -std::numeric_limits<float>::infinity(),
            grad_a,
            output_mem_config),
        output_mem_config);
    grad_tensor.emplace_back(grad_a);
    return grad_tensor;
}

// Torch reference
// # if eps is not None:
// #         lo = eps
// #         hi = 1.0 - lo
// #         return torch.where(
// #             torch.ttnn::logical_and(self >= lo, self <= hi),
// #             grad_output / (self * (1.0 - self)),
// #             0.0,
// #         )
// #     else:
// #         return torch.where(
// #             torch.ttnn::logical_and(self >= 0.0, self <= 1.0),
// #             grad_output / (self * (1.0 - self)),
// #             self.new_full((), float("nan")),
// #         )
std::vector<Tensor> logiteps_bw(
    const Tensor& grad, const Tensor& input, float eps, const std::optional<MemoryConfig>& output_mem_config) {
    // One program whose gradient is the generated SFPU kernel, for the calls it serves at the
    // fitted scalar values; every other call keeps the composite below.
    if (generated_bf16_kernel_applies(grad, input, output_mem_config) && std::bit_cast<uint32_t>(eps) == 0x00000000u) {
        return {ttnn::operations::unary_backward::launch_unary_backward(
            ttnn::operations::unary_backward::UnaryBackwardOpType::LOGITEPS_BW,
            grad,
            input,
            input.dtype(),
            output_mem_config.value_or(input.memory_config()))};
    }

    std::vector<Tensor> grad_tensor;
    const float low = eps < 0.0f ? 0.0f : eps;
    const float high = 1.0f - low;
    Tensor grad_result = ttnn::multiply(
        grad,
        ttnn::reciprocal(ttnn::multiply(
            input, ttnn::rsub(input, 1.0f, std::nullopt, output_mem_config), std::nullopt, output_mem_config)),
        std::nullopt,
        output_mem_config);
    Tensor ltl_gth = ttnn::logical_or(
        ttnn::lt(input, low, std::nullopt, output_mem_config),
        ttnn::gt(input, high, std::nullopt, output_mem_config),
        std::nullopt,
        output_mem_config);
    grad_result = where(
        ttnn::eq(ltl_gth, 1.0f, std::nullopt, output_mem_config),
        eps < 0.0f ? std::nanf("") : 0.0f,
        where(
            ttnn::logical_or(
                ttnn::eq(input, 0.0f, std::nullopt, output_mem_config),
                ttnn::eq(input, 1.0f, std::nullopt, output_mem_config),
                std::nullopt,
                output_mem_config),
            ttnn::multiply(
                ttnn::sign(grad, output_mem_config),
                std::numeric_limits<float>::infinity(),
                std::nullopt,
                output_mem_config),
            grad_result,
            output_mem_config),
        output_mem_config);
    grad_tensor.emplace_back(grad_result);
    return grad_tensor;
}

// bw(log2(in)) = grad/(in * 0.69314718055994530942)
std::vector<Tensor> log2_bw(
    const Tensor& grad, const Tensor& input, const std::optional<MemoryConfig>& output_mem_config) {
    // One program whose gradient is the generated SFPU kernel, for the calls it serves; every
    // other call keeps the composite below.
    if (generated_bf16_kernel_applies(grad, input, output_mem_config)) {
        return {ttnn::operations::unary_backward::launch_unary_backward(
            ttnn::operations::unary_backward::UnaryBackwardOpType::LOG2_BW,
            grad,
            input,
            input.dtype(),
            output_mem_config.value_or(input.memory_config()))};
    }

    std::vector<Tensor> grad_tensor;
    Tensor t_inf = where(
        ttnn::ltz(grad, output_mem_config),
        -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::infinity(),
        output_mem_config);
    Tensor grad_a = ttnn::multiply(
        grad,
        ttnn::reciprocal(
            ttnn::multiply(input, std::numbers::ln2_v<float>, std::nullopt, output_mem_config), output_mem_config),
        std::nullopt,
        output_mem_config);
    grad_a = where(
        ttnn::logical_and(
            ttnn::eqz(input, output_mem_config), ttnn::eqz(grad, output_mem_config), std::nullopt, output_mem_config),
        std::nanf(" "),
        where(ttnn::eqz(input, output_mem_config), t_inf, grad_a, output_mem_config),
        output_mem_config);
    grad_tensor.emplace_back(grad_a);
    return grad_tensor;
}

std::vector<Tensor> sign_bw(
    const Tensor& grad, const Tensor& /*input*/, const std::optional<MemoryConfig>& output_mem_config) {
    std::vector<Tensor> grad_tensor;
    Tensor zero_grad = ttnn::zeros_like(grad, grad.dtype(), grad.layout(), std::nullopt, output_mem_config);
    grad_tensor.emplace_back(zero_grad);
    return grad_tensor;
}

std::vector<Tensor> div_no_nan_bw(
    const Tensor& grad, const Tensor& input, float scalar, const std::optional<MemoryConfig>& output_mem_config) {
    std::vector<Tensor> grad_tensor;
    Tensor val = ttnn::full_like(input, scalar, input.dtype(), input.layout(), std::nullopt, output_mem_config);
    Tensor result = where(
        ttnn::eq(val, 0, std::nullopt, output_mem_config),
        0.f,
        ttnn::multiply(grad, 1 / scalar, std::nullopt, output_mem_config),
        output_mem_config);
    grad_tensor.emplace_back(result);
    return grad_tensor;
}

// #  bw (exp2) = grad * exp2(input) * M_LN2
// # M_LN2 = 0.693147180559945309417
std::vector<Tensor> exp2_bw(
    const Tensor& grad, const Tensor& input, const std::optional<MemoryConfig>& output_mem_config) {
    // One program whose gradient is the generated SFPU kernel, for the calls it serves; every
    // other call keeps the composite below.
    if (generated_bf16_kernel_applies(grad, input, output_mem_config)) {
        return {ttnn::operations::unary_backward::launch_unary_backward(
            ttnn::operations::unary_backward::UnaryBackwardOpType::EXP2_BW,
            grad,
            input,
            input.dtype(),
            output_mem_config.value_or(input.memory_config()))};
    }

    std::vector<Tensor> grad_tensor;
    Tensor exp_result = ttnn::exp2(input, output_mem_config);
    exp_result = ttnn::multiply(exp_result, std::numbers::ln2_v<float>, std::nullopt, output_mem_config);
    Tensor result = ttnn::multiply(grad, exp_result, std::nullopt, output_mem_config);
    grad_tensor.emplace_back(result);
    return grad_tensor;
}

// bw(expm1) = grad * exp(input)
std::vector<Tensor> expm1_bw(
    const Tensor& grad, const Tensor& input, const std::optional<MemoryConfig>& output_mem_config) {
    // One program whose gradient is the generated SFPU kernel, for the calls it serves; every
    // other call keeps the composite below.
    if (generated_bf16_kernel_applies(grad, input, output_mem_config)) {
        return {ttnn::operations::unary_backward::launch_unary_backward(
            ttnn::operations::unary_backward::UnaryBackwardOpType::EXPM1_BW,
            grad,
            input,
            input.dtype(),
            output_mem_config.value_or(input.memory_config()))};
    }

    std::vector<Tensor> grad_tensor;
    Tensor eresult = ttnn::exp(input, false, output_mem_config);
    Tensor result = ttnn::multiply(grad, eresult, std::nullopt, output_mem_config);
    grad_tensor.emplace_back(result);
    return grad_tensor;
}

std::vector<Tensor> reciprocal_bw(
    const Tensor& grad, const Tensor& input, const std::optional<MemoryConfig>& output_mem_config) {
    // One program whose gradient is the generated SFPU kernel, for the calls it serves; every
    // other call keeps the composite below.
    if (generated_bf16_kernel_applies(grad, input, output_mem_config)) {
        return {ttnn::operations::unary_backward::launch_unary_backward(
            ttnn::operations::unary_backward::UnaryBackwardOpType::RECIPROCAL_BW,
            grad,
            input,
            input.dtype(),
            output_mem_config.value_or(input.memory_config()))};
    }

    std::vector<Tensor> grad_tensor;
    using ttnn::operations::unary::EltwiseUnaryWithParam;
    using ttnn::operations::unary::UnaryOpType;
    float t_inf = std::numeric_limits<float>::infinity();
    float t_nan = std::nanf("");

    // -sign(grad) * inf is sign(grad) * -inf, and the square and reciprocal of
    // the input are one operand's activation, so seven of the dispatches were
    // unary steps feeding a multiply that applies a unary chain anyway.
    const std::array sign_of_it = {EltwiseUnaryWithParam{UnaryOpType::SIGN}};
    const std::array negate_it = {EltwiseUnaryWithParam{UnaryOpType::NEG}};
    const std::array square_then_reciprocal = {
        EltwiseUnaryWithParam{UnaryOpType::SQUARE}, EltwiseUnaryWithParam{UnaryOpType::RECIP}};

    grad_tensor.emplace_back(where(
        ttnn::eqz(input, output_mem_config),
        where(
            ttnn::eqz(grad, output_mem_config),
            t_nan,
            ttnn::multiply(grad, -t_inf, std::nullopt, output_mem_config, std::nullopt, {}, sign_of_it),
            output_mem_config),
        ttnn::multiply(
            grad, input, std::nullopt, output_mem_config, std::nullopt, {}, negate_it, square_then_reciprocal),
        output_mem_config));
    return grad_tensor;
}

std::vector<ComplexTensor> reciprocal_bw(
    const ComplexTensor& grad, const ComplexTensor& input, const MemoryConfig& output_mem_config) {
    std::vector<ComplexTensor> grad_tensor;
    Tensor condition_nan = ttnn::logical_and(
        ttnn::eqz(input.real(), output_mem_config),
        ttnn::eqz(input.imag(), output_mem_config),
        std::nullopt,
        output_mem_config);
    ComplexTensor neg_grad =
        ComplexTensor({ttnn::neg(grad.real(), output_mem_config), ttnn::neg(grad.imag(), output_mem_config)});
    ComplexTensor inp_recip = ttnn::reciprocal(input, output_mem_config);
    ComplexTensor grad_inp = ttnn::operations::complex_binary::multiply(
        neg_grad,
        ttnn::conj(
            ttnn::operations::complex_binary::multiply(inp_recip, inp_recip, output_mem_config), output_mem_config),
        output_mem_config);
    neg_grad.deallocate();
    inp_recip.deallocate();
    Tensor grad_inp_r = where(condition_nan, std::nanf(""), grad_inp.real(), output_mem_config);
    Tensor grad_inp_i = where(condition_nan, std::nanf(""), grad_inp.imag(), output_mem_config);
    condition_nan.deallocate();
    grad_inp = ComplexTensor({grad_inp_r, grad_inp_i});
    grad_inp_r.deallocate();
    grad_inp_i.deallocate();
    grad_tensor.emplace_back(grad_inp);
    return grad_tensor;
}

std::vector<Tensor> abs_bw(
    const Tensor& grad, const Tensor& input, const std::optional<MemoryConfig>& output_mem_config) {
    // One program whose gradient is the generated SFPU kernel, for the calls it serves; every
    // other call keeps the composite below.
    if (generated_bf16_kernel_applies(grad, input, output_mem_config)) {
        return {ttnn::operations::unary_backward::launch_unary_backward(
            ttnn::operations::unary_backward::UnaryBackwardOpType::ABS_BW,
            grad,
            input,
            input.dtype(),
            output_mem_config.value_or(input.memory_config()))};
    }

    std::vector<Tensor> grad_tensor;
    Tensor result = ttnn::multiply(grad, ttnn::sign(input, output_mem_config), std::nullopt, output_mem_config);
    grad_tensor.emplace_back(result);
    return grad_tensor;
}

std::vector<ComplexTensor> abs_bw(
    const Tensor& grad, const ComplexTensor& input, const MemoryConfig& output_mem_config) {
    std::vector<ComplexTensor> grad_tensor;
    Tensor result = ttnn::abs(input, output_mem_config);
    Tensor grad_inp_r = where(
        ttnn::eqz(result, output_mem_config),
        0.f,
        ttnn::multiply(
            grad,
            ttnn::multiply(input.real(), ttnn::reciprocal(result, output_mem_config), std::nullopt, output_mem_config),
            std::nullopt,
            output_mem_config),
        output_mem_config);
    Tensor grad_inp_i = where(
        ttnn::eqz(result, output_mem_config),
        0.f,
        ttnn::multiply(
            grad,
            ttnn::multiply(input.imag(), ttnn::reciprocal(result, output_mem_config), std::nullopt, output_mem_config),
            std::nullopt,
            output_mem_config),
        output_mem_config);
    ComplexTensor grad_inp = ComplexTensor({grad_inp_r, grad_inp_i});
    result.deallocate();
    grad_inp_r.deallocate();
    grad_inp_i.deallocate();
    grad_tensor.emplace_back(grad_inp);
    return grad_tensor;
}

std::vector<Tensor> digamma_bw(
    const Tensor& grad, const Tensor& input, const std::optional<MemoryConfig>& output_mem_config) {
    std::vector<Tensor> grad_tensor;
    auto output_memory_config = output_mem_config.value_or(input.memory_config());
    float t_inf = std::numeric_limits<float>::infinity();
    float t_nan = std::nanf("");
    Tensor grad_a = ttnn::multiply(grad, ttnn::polygamma(input, 1, output_mem_config), std::nullopt, output_mem_config);
    Tensor input_is_zero = ttnn::eqz(input, output_mem_config);
    grad_a = where(
        ttnn::logical_and(
            input_is_zero, ttnn::eqz(grad, output_mem_config), std::nullopt, output_mem_config),
        t_nan,
        grad_a,
        output_mem_config);
    grad_a = where(
        ttnn::logical_and(
            input_is_zero, ttnn::ltz(grad, output_mem_config), std::nullopt, output_mem_config),
        -t_inf,
        grad_a,
        output_mem_config);
    grad_a = where(
        ttnn::logical_and(
            input_is_zero, ttnn::gtz(grad, output_mem_config), std::nullopt, output_mem_config),
        t_inf,
        grad_a,
        output_mem_config);
    grad_tensor.emplace_back(grad_a);
    return grad_tensor;
}

std::vector<Tensor> polygamma_bw(
    const Tensor& grad, const Tensor& input, int n, const std::optional<MemoryConfig>& output_mem_config) {
    std::vector<Tensor> grad_tensor;
    auto output_memory_config = output_mem_config.value_or(input.memory_config());
    float t_nan = std::nanf("");
    float pos_neg = 1.0f;
    if (n == 2 || n == 4 || n == 6 || n == 8 || n == 10) {
        pos_neg = -1.0f;
    }
    Tensor grad_a =
        ttnn::multiply(grad, ttnn::polygamma(input, (n + 1), output_mem_config), std::nullopt, output_mem_config);
    grad_a = where(
        ttnn::logical_and(
            ttnn::le(input, 0.0f, std::nullopt, output_mem_config),
            ttnn::eqz(grad, output_mem_config),
            std::nullopt,
            output_mem_config),
        t_nan,
        grad_a,
        output_mem_config);
    Tensor input_is_zero = ttnn::eqz(input, output_mem_config);
    grad_a = where(
        ttnn::logical_and(
            input_is_zero, ttnn::gtz(grad, output_mem_config), std::nullopt, output_mem_config),
        (-std::numeric_limits<float>::infinity() * pos_neg),
        grad_a,
        output_mem_config);
    grad_a = where(
        ttnn::logical_and(
            input_is_zero, ttnn::ltz(grad, output_mem_config), std::nullopt, output_mem_config),
        (std::numeric_limits<float>::infinity() * pos_neg),
        grad_a,
        output_mem_config);
    grad_tensor.emplace_back(grad_a);
    return grad_tensor;
}

// erfinv
// self: 0.5 * sqrt(M_PI) * exp(self.erfinv().pow(2)) * grad
// for input -1 and 1: grad.sign() * inf, for input > 1 or < -1 : nan
std::vector<Tensor> erfinv_bw(
    const Tensor& grad, const Tensor& input, const std::optional<MemoryConfig>& output_mem_config) {
    // One program whose gradient is the generated SFPU kernel, for the calls it serves; every
    // other call keeps the composite below.
    if (generated_bf16_kernel_applies(grad, input, output_mem_config)) {
        return {ttnn::operations::unary_backward::launch_unary_backward(
            ttnn::operations::unary_backward::UnaryBackwardOpType::ERFINV_BW,
            grad,
            input,
            input.dtype(),
            output_mem_config.value_or(input.memory_config()))};
    }

    std::vector<Tensor> grad_tensor;
    using ttnn::operations::unary::EltwiseUnaryWithParam;
    using ttnn::operations::unary::UnaryOpType;
    float m_sqrtpi = 1.77245385090551602792981f;

    // erfinv, its square and the exp are one operand's activation on the
    // multiply by grad. The halving folds into the sqrt(pi): scaling by a power
    // of two is exact, so one multiply rounds where two did.
    const std::array to_exp_of_erfinv_squared = {
        EltwiseUnaryWithParam{UnaryOpType::ERFINV},
        EltwiseUnaryWithParam{UnaryOpType::SQUARE},
        EltwiseUnaryWithParam{UnaryOpType::EXP, 0.0f}};
    const std::array sign_of_it = {EltwiseUnaryWithParam{UnaryOpType::SIGN}};
    const std::array below_minus_one = {EltwiseUnaryWithParam{UnaryOpType::UNARY_LT, -1.0f}};
    const std::array above_one = {EltwiseUnaryWithParam{UnaryOpType::UNARY_GT, 1.0f}};
    // x == 1 or x == -1 is abs(x) == 1, and both wheres wrote the same value.
    const std::array abs_is_one = {
        EltwiseUnaryWithParam{UnaryOpType::ABS}, EltwiseUnaryWithParam{UnaryOpType::UNARY_EQ, 1.0f}};

    Tensor result = ttnn::multiply(
        ttnn::multiply(input, grad, std::nullopt, output_mem_config, std::nullopt, {}, to_exp_of_erfinv_squared),
        m_sqrtpi * 0.5f,
        std::nullopt,
        output_mem_config);
    Tensor t_inf = ttnn::multiply(
        grad, std::numeric_limits<float>::infinity(), std::nullopt, output_mem_config, std::nullopt, {}, sign_of_it);
    result = ttnn::where(
        ttnn::logical_or(input, input, std::nullopt, output_mem_config, std::nullopt, {}, below_minus_one, above_one),
        std::nanf(" "),
        result,
        output_mem_config);
    result = ttnn::where(
        ttnn::eq(input, 1.0f, std::nullopt, output_mem_config, std::nullopt, {}, abs_is_one),
        t_inf,
        result,
        output_mem_config);
    grad_tensor.emplace_back(result);
    return grad_tensor;
}

std::vector<Tensor> erf_bw(
    const Tensor& grad, const Tensor& input, const std::optional<MemoryConfig>& output_mem_config) {
    // One program whose gradient is the generated SFPU kernel, for the calls it serves; every
    // other call keeps the composite below.
    if (generated_bf16_kernel_applies(grad, input, output_mem_config)) {
        return {ttnn::operations::unary_backward::launch_unary_backward(
            ttnn::operations::unary_backward::UnaryBackwardOpType::ERF_BW,
            grad,
            input,
            input.dtype(),
            output_mem_config.value_or(input.memory_config()))};
    }

    std::vector<Tensor> grad_tensor;
    using ttnn::operations::unary::EltwiseUnaryWithParam;
    using ttnn::operations::unary::UnaryOpType;
    // The square, the negate and the exp are one operand's activation on the
    // multiply by grad.
    const std::array to_exp_of_minus_square = {
        EltwiseUnaryWithParam{UnaryOpType::SQUARE},
        EltwiseUnaryWithParam{UnaryOpType::NEG},
        EltwiseUnaryWithParam{UnaryOpType::EXP, 0.0f}};
    Tensor result = ttnn::multiply(
        ttnn::multiply(input, grad, std::nullopt, output_mem_config, std::nullopt, {}, to_exp_of_minus_square),
        2.0f * std::numbers::inv_sqrtpi_v<float>,
        std::nullopt,
        output_mem_config);
    grad_tensor.emplace_back(result);
    return grad_tensor;
}

std::vector<Tensor> deg2rad_bw(
    const Tensor& grad, const Tensor& /*input*/, const std::optional<MemoryConfig>& output_mem_config) {
    std::vector<Tensor> grad_tensor;
    float M_PI_180 = M_PI / 180;
    Tensor grad_result = ttnn::multiply(grad, M_PI_180, std::nullopt, output_mem_config);
    grad_tensor.emplace_back(grad_result);
    return grad_tensor;
}

std::vector<std::optional<ttnn::Tensor>> gelu_bw(
    const Tensor& grad,
    const Tensor& input,
    operations::unary::GeluVariant variant,
    const std::optional<MemoryConfig>& output_mem_config,
    std::optional<Tensor> input_grad) {
    TT_FATAL(
        variant != operations::unary::GeluVariant::FAST_LUT,
        "GELU_BW does not support GeluVariant::FAST_LUT because no matching backward kernel is available.");

    auto output_memory_config =
        input_grad.has_value() ? input_grad->memory_config() : output_mem_config.value_or(input.memory_config());

    const auto op_type = variant == operations::unary::GeluVariant::TANH
                             ? ttnn::operations::unary_backward::UnaryBackwardOpType::GELU_TANH_BW
                             : ttnn::operations::unary_backward::UnaryBackwardOpType::GELU_BW;
    return {ttnn::operations::unary_backward::launch_unary_backward(
        op_type, grad, input, input.dtype(), output_memory_config, input_grad)};
}

std::vector<Tensor> repeat_bw(
    const Tensor& grad,
    const Tensor& input,
    const ttnn::Shape& shape,
    const std::optional<MemoryConfig>& output_mem_config) {
    std::vector<Tensor> grad_tensor;

    const auto& input_shape = input.logical_shape();
    TT_FATAL(input_shape[0] == 1, "Input shape[0] must be 1 but got {}", input_shape[0]);
    // With no memory config the result follows the input's; the grad's config may not fit the reduced result.
    const auto out_mem_config = output_mem_config.value_or(input.memory_config());
    // A 0 in the repeat shape yields zeros of the input's shape.
    if (shape[0] == 0 || shape[1] == 0 || shape[2] == 0 || shape[3] == 0) {
        Tensor zero_tensor = ttnn::zeros_like(input, input.dtype(), input.layout(), std::nullopt, output_mem_config);
        grad_tensor.emplace_back(zero_tensor);
        return grad_tensor;
    }
    // repeat tiles the axis into shape[dim] blocks of the input's extent; the gradient sums those blocks.
    const auto block_sum = [&](int dim) {
        const uint32_t repeats = shape[dim];
        const uint32_t extent = input_shape[dim];
        const auto& grad_shape = grad.logical_shape();
        Tensor result;
        if (extent == 1) {
            // extent 1: the block sum is the whole-axis reduction (one higher-precision op).
            result = ttnn::sum(grad, dim, /*keepdim=*/true, out_mem_config);
        } else if (dim == 1) {
            // Batch-dim repeat: splitting the axis into [repeats, extent] is a view, so reduce it in one op.
            const ttnn::Shape split({repeats, extent, grad_shape[2], grad_shape[3]});
            result = ttnn::sum(ttnn::reshape(grad, split), 0, /*keepdim=*/true, out_mem_config);
        } else {
            // Tile-dim repeat: sum the result-sized blocks, casting each to fp32 so the running sum does not drift.
            const auto step = ttsl::SmallVector<std::uint32_t>({1, 1, 1, 1});
            for (uint32_t block = 0; block < repeats; ++block) {
                ttsl::SmallVector<std::uint32_t> start = {0, 0, 0, 0};
                ttsl::SmallVector<std::uint32_t> end = {grad_shape[0], grad_shape[1], grad_shape[2], grad_shape[3]};
                start[dim] = block * extent;
                end[dim] = (block + 1) * extent;
                Tensor slice = ttnn::typecast(
                    ttnn::slice(grad, start, end, step, out_mem_config), DataType::FLOAT32, out_mem_config);
                result = block == 0 ? slice : ttnn::add(result, slice, std::nullopt, out_mem_config);
            }
        }
        return result.dtype() == input.dtype() ? result : ttnn::typecast(result, input.dtype(), out_mem_config);
    };
    if (shape[0] > 1) {
        TT_FATAL(shape[1] == 1 && shape[2] == 1 && shape[3] == 1, "repeat[1], [2], [3] should be 1");
        grad_tensor.emplace_back(block_sum(0));
        return grad_tensor;
    }
    if (shape[1] > 1) {
        TT_FATAL(shape[0] == 1 && shape[2] == 1 && shape[3] == 1, "repeat[0], [2], [3] should be 1");
        grad_tensor.emplace_back(block_sum(1));
        return grad_tensor;
    }
    if (shape[2] > 1) {
        TT_FATAL(shape[0] == 1 && shape[1] == 1 && shape[3] == 1, "repeat[0], [1], [3] should be 1");
        grad_tensor.emplace_back(block_sum(2));
        return grad_tensor;
    }
    if (shape[3] > 1) {
        TT_FATAL(shape[0] == 1 && shape[1] == 1 && shape[2] == 1, "repeat[0], [1], [2] should be 1");
        grad_tensor.emplace_back(block_sum(3));
        return grad_tensor;
    }
    // No repeat: the gradient already has the input's shape; honor the requested memory config and dtype.
    Tensor result = grad.memory_config() == out_mem_config ? grad : ttnn::to_memory_config(grad, out_mem_config);
    grad_tensor.emplace_back(
        result.dtype() == input.dtype() ? result : ttnn::typecast(result, input.dtype(), out_mem_config));
    return grad_tensor;
}

}  // namespace ttnn

namespace ttnn::operations::unary_backward {
// Autoformat support
Tensor change_layout_to_tile(const Tensor& input_tensor) {
    auto formatted_input_tensor = input_tensor;
    if (input_tensor.layout() == Layout::ROW_MAJOR) {
        auto a_pad_shape = ttnn::operations::data_movement::pad_to_tile_shape(input_tensor.padded_shape());
        formatted_input_tensor =
            ttnn::tilize_with_val_padding(input_tensor, a_pad_shape, PadValue(1.0f), input_tensor.memory_config());
    }
    return formatted_input_tensor;
}

}  // namespace ttnn::operations::unary_backward

namespace ttnn {

// prod(input) / input is undefined at zero. Reduce with zeros replaced by one, then select:
//   0 zeros  -> 1 / input
//   1 zero   -> 1 at the zero, 0 elsewhere
//   2+ zeros -> 0
std::vector<Tensor> prod_bw(
    const Tensor& grad,
    const Tensor& input,
    const std::optional<std::int64_t> dim,
    const std::optional<MemoryConfig>& output_mem_config) {
    std::vector<Tensor> grad_tensor;

    const bool all_dimensions = !dim.has_value();
    const bool keepdim = !all_dimensions;
    Tensor is_zero = ttnn::eqz(input, output_mem_config);
    Tensor safe_input = ttnn::add(input, is_zero, std::nullopt, output_mem_config);
    Tensor prod_result = ttnn::prod(safe_input, dim, keepdim, output_mem_config);

    if (prod_result.layout() == Layout::ROW_MAJOR && prod_result.storage_type() == StorageType::DEVICE) {
        prod_result = ttnn::operations::unary_backward::change_layout_to_tile(prod_result);
    }

    // Keep the count broadcastable with the input.
    const std::optional<std::variant<int, int64_t, ttsl::SmallVector<int>>> reduce_dim = dim;
    Tensor zero_count = ttnn::sum(is_zero, reduce_dim, /*keepdim=*/true, output_mem_config);
    if (zero_count.layout() == Layout::ROW_MAJOR && zero_count.storage_type() == StorageType::DEVICE) {
        zero_count = ttnn::operations::unary_backward::change_layout_to_tile(zero_count);
    }
    // A non-zero element survives only where the count is 0, a zero only where it is the only one.
    Tensor survives = ttnn::eq(is_zero, zero_count, std::nullopt, output_mem_config);
    zero_count.deallocate();
    is_zero.deallocate();
    const std::array<ttnn::operations::unary::EltwiseUnaryWithParam, 1> recip{
        ttnn::operations::unary::EltwiseUnaryWithParam(ttnn::operations::unary::UnaryOpType::RECIP)};
    Tensor per_element = ttnn::multiply(
        survives,
        safe_input,
        /*output_dtype=*/std::nullopt,
        output_mem_config,
        /*output=*/std::nullopt,
        /*post_activations=*/{},
        /*lhs_activations=*/{},
        /*rhs_activations=*/recip);
    survives.deallocate();
    safe_input.deallocate();

    if (all_dimensions) {
        // Reducing over every dimension yields a scalar, so the gradient is prod(x) * grad[0] / x_i,
        // with x_i's zeros handled by per_element.
        // Both prod(x) and grad[0] are single values the device already holds. Forming the full-volume
        // product first and then broadcasting its first element sent the whole tensor to the host and
        // back to move one number, which is what made this scale with host work rather than data.
        const auto rank = grad.logical_shape().rank();
        ttsl::SmallVector<uint32_t> first_start(rank, 0);
        ttsl::SmallVector<uint32_t> first_end(rank, 1);
        ttsl::SmallVector<uint32_t> first_step(rank, 1);
        Tensor grad_first = ttnn::slice(grad, first_start, first_end, first_step, std::nullopt);
        Tensor scale = ttnn::multiply(prod_result, grad_first, std::nullopt, output_mem_config);
        grad_first.deallocate();
        // The slice keeps the grad's memory config and scale follows it. A sharded grad keeps the result in
        // shards. If no memory config is requested, result is placed like input.
        Tensor all_dimension_result =
            ttnn::multiply(per_element, scale, std::nullopt, output_mem_config.value_or(input.memory_config()));
        grad_tensor.emplace_back(std::move(all_dimension_result));
        return grad_tensor;
    }

    // all_dimensions = False
    // Default to grad so a keepdim-shaped grad that skips the block below multiplies in the incoming
    // gradient instead of prod_result (which would square it and drop the gradient).
    Tensor updated_grad = grad;
    auto step = ttsl::SmallVector<std::uint32_t>({1, 1, 1, 1});
    if (prod_result.logical_shape() != grad.logical_shape()) {
        if (*dim == 3 || *dim == -1) {
            ttsl::SmallVector<std::int64_t> after_permute_dims = {0, 3, 1, 2};
            Tensor required = ttnn::permute(grad, after_permute_dims, output_mem_config);
            ttsl::SmallVector<std::uint32_t> start_index = {0, 0, 0, 0};
            ttsl::SmallVector<std::uint32_t> end_index = {
                grad.logical_shape()[0], 1, grad.logical_shape()[1], grad.logical_shape()[2]};
            Tensor new_slice_tensor = ttnn::slice(required, start_index, end_index, step, std::nullopt);
            after_permute_dims = {0, 2, 3, 1};
            updated_grad = ttnn::permute(new_slice_tensor, after_permute_dims, output_mem_config);
            if (updated_grad.storage_type() != StorageType::DEVICE) {
                Tensor pad_updated_grad = updated_grad.pad_to_tile(1.0f);
                pad_updated_grad = pad_updated_grad.to_layout(Layout::TILE);
                updated_grad = pad_updated_grad.to_device(input.device());
            }
        } else if (*dim == 2 || *dim == -2) {
            ttsl::SmallVector<std::int64_t> after_permute_dims = {0, 2, 1, 3};
            Tensor required = ttnn::permute(grad, after_permute_dims, output_mem_config);
            ttsl::SmallVector<std::uint32_t> start_index = {0, 0, 0, 0};
            ttsl::SmallVector<std::uint32_t> end_index = {
                grad.logical_shape()[0], 1, grad.logical_shape()[1], grad.logical_shape()[3]};
            Tensor new_slice_tensor = ttnn::slice(required, start_index, end_index, step, std::nullopt);
            updated_grad = ttnn::permute(new_slice_tensor, after_permute_dims, output_mem_config);
            if (updated_grad.layout() == Layout::ROW_MAJOR) {
                updated_grad = ttnn::operations::unary_backward::change_layout_to_tile(updated_grad);
            }
        }
    }
    Tensor temp = ttnn::multiply(
        prod_result,
        (*dim == 1 || *dim == 0 || *dim == -4 || *dim == -3) ? grad : updated_grad,
        std::nullopt,
        output_mem_config);
    if (temp.layout() == Layout::ROW_MAJOR) {
        temp = ttnn::operations::unary_backward::change_layout_to_tile(temp);
    }
    if (*dim == 3 || *dim == -1) {
        Tensor grad_result =
            ttnn::bcast(per_element, temp, ttnn::BcastOpMath::MUL, ttnn::BcastOpDim::W, output_mem_config);
        grad_tensor.emplace_back(grad_result);
        return grad_tensor;
    }
    if (*dim == 2 || *dim == -2) {
        Tensor grad_result =
            ttnn::bcast(per_element, temp, ttnn::BcastOpMath::MUL, ttnn::BcastOpDim::H, output_mem_config);
        grad_tensor.emplace_back(grad_result);
        return grad_tensor;
    }
    if (*dim == 1 || *dim == -3) {
        Tensor tensor_1_temp = per_element;
        if (per_element.padded_shape()[1] % 32 != 0) {
            ttsl::SmallVector<std::array<std::uint32_t, 2>> padding = {
                {0, 0}, {0, 32 - (per_element.padded_shape()[1] % 32)}, {0, 0}, {0, 0}};
            tensor_1_temp = ttnn::pad(per_element, padding, 0, true, std::nullopt);
        }
        ttsl::SmallVector<std::int64_t> after_permute_dims = {0, 2, 3, 1};
        Tensor tensor_1 = ttnn::permute(tensor_1_temp, after_permute_dims, output_mem_config);
        Tensor tensor_2 = ttnn::permute(temp, after_permute_dims, output_mem_config);

        // put the tensor back on device because permute throws it off device
        // See: Remove auto format within permute_op.cpp #9404
        auto padded_shape = ttnn::operations::data_movement::pad_to_tile_shape(tensor_1.padded_shape());
        // tensor_2 is always TILE layout (from permute of TILE temp)
        // Only need to convert if tensor_1 is ROW_MAJOR
        tensor_2 = tensor_2.to_device(tensor_1.device());
        if (tensor_1.layout() == Layout::ROW_MAJOR) {
            // Need to untilize tensor_2 to match tensor_1's ROW_MAJOR layout.
            // untilize may drop tile padding (returning padded_shape == logical_shape), so decide whether
            // padding is required from the tensor *after* untilize rather than before.
            tensor_2 = ttnn::untilize(tensor_2, tensor_1.memory_config());
            if (tensor_2.padded_shape() != padded_shape) {
                tensor_2 = ttnn::pad(
                    tensor_2,
                    padded_shape.to_array_4D(),
                    ttnn::Array4D({0, 0, 0, 0}),
                    0.0f,
                    false,
                    tensor_1.memory_config());
            }
        }
        // If tensor_1 is TILE, tensor_2 is already correct (both TILE, shapes match by assumption)

        after_permute_dims = {0, 3, 1, 2};
        Tensor result = permute(
            ttnn::bcast(tensor_1, tensor_2, ttnn::BcastOpMath::MUL, ttnn::BcastOpDim::W, output_mem_config),
            after_permute_dims,
            output_mem_config);
        Tensor grad_result = result;
        if (per_element.padded_shape()[1] % 32 != 0) {
            ttsl::SmallVector<std::uint32_t> start_index = {0, 0, 0, 0};
            ttsl::SmallVector<std::uint32_t> end_index = {
                input.logical_shape()[0], input.logical_shape()[1], input.logical_shape()[2], input.logical_shape()[3]};
            auto step = ttsl::SmallVector<std::uint32_t>({1, 1, 1, 1});
            grad_result = ttnn::slice(result, start_index, end_index, step, std::nullopt);
        }
        grad_tensor.emplace_back(grad_result);
        return grad_tensor;
    }
    // dim 0
    Tensor tensor_1_temp = per_element;
    if (per_element.padded_shape()[0] % 32 != 0) {
        ttsl::SmallVector<std::array<std::uint32_t, 2>> padding = {
            {0, (32 - (per_element.padded_shape()[0] % 32))}, {0, 0}, {0, 0}, {0, 0}};
        tensor_1_temp = ttnn::pad(per_element, padding, 0, false, std::nullopt);
    }
    ttsl::SmallVector<std::int64_t> after_permute_dims = {3, 1, 2, 0};
    Tensor tensor_1 = ttnn::permute(tensor_1_temp, after_permute_dims, output_mem_config);
    Tensor tensor_2 = ttnn::permute(temp, after_permute_dims, output_mem_config);

    // put the tensor back on device because permute throws it off device
    // See: Remove auto format within permute_op.cpp #9404
    auto padded_shape = ttnn::operations::data_movement::pad_to_tile_shape(tensor_2.padded_shape());
    // tensor_2 is always TILE layout (from permute of TILE temp)
    // Only need to convert if tensor_1 is ROW_MAJOR
    tensor_2 = tensor_2.to_device(tensor_1.device());
    if (tensor_1.layout() == Layout::ROW_MAJOR) {
        // Need to untilize tensor_2 to match tensor_1's ROW_MAJOR layout.
        // untilize may drop tile padding (returning padded_shape == logical_shape), so decide whether
        // padding is required from the tensor *after* untilize rather than before.
        tensor_2 = ttnn::untilize(tensor_2, tensor_1.memory_config());
        if (tensor_2.padded_shape() != padded_shape) {
            tensor_2 = ttnn::pad(
                tensor_2,
                padded_shape.to_array_4D(),
                ttnn::Array4D({0, 0, 0, 0}),
                0.0f,
                false,
                tensor_1.memory_config());
        }
    }
    // If tensor_1 is TILE, tensor_2 is already correct (both TILE, shapes match by assumption)

    Tensor result = ttnn::permute(
        ttnn::bcast(tensor_1, tensor_2, ttnn::BcastOpMath::MUL, ttnn::BcastOpDim::W, output_mem_config),
        after_permute_dims,
        output_mem_config);
    Tensor grad_result = result;
    if (per_element.padded_shape()[0] % 32 != 0) {
        ttsl::SmallVector<std::uint32_t> start_index = {0, 0, 0, 0};
        ttsl::SmallVector<std::uint32_t> end_index = {
            input.logical_shape()[0], input.logical_shape()[1], input.logical_shape()[2], input.logical_shape()[3]};
        grad_result = ttnn::slice(result, start_index, end_index, step, std::nullopt);
    }
    grad_tensor.emplace_back(grad_result);
    return grad_tensor;
}

}  // namespace ttnn

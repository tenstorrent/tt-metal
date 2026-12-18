// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// A program config's fused_activation and the activation argument of ttnn.matmul / ttnn.linear (#35060).
// Shared by ttnn/operations/matmul and its Quasar copy in ttnn/operations/experimental/quasar/matmul.

#include <cstdint>
#include <optional>
#include <string>
#include <variant>

#include <fmt/format.h>
#include <tt-logger/tt-logger.hpp>
#include <tt_stl/assert.hpp>

#include "ttnn/operations/eltwise/unary/common/unary_op_types.hpp"
#include "ttnn/operations/matmul/device/utilities/matmul_utilities.hpp"

namespace ttnn::operations::matmul::utilities {

// Whether two activations compute the same function. A parameter left out counts as equal to the
// default the matmul kernel fills in for it, so GELU and GELU(0) are the same activation.
inline bool is_same_activation(
    const ttnn::operations::unary::UnaryWithParam& lhs, const ttnn::operations::unary::UnaryWithParam& rhs) {
    using ttnn::operations::unary::UnaryOpType;
    using ttnn::operations::unary::UnaryWithParam;
    if (lhs.op_type != rhs.op_type) {
        return false;
    }
    const auto lhs_filled = with_fused_activation_defaults(lhs);
    const auto rhs_filled = with_fused_activation_defaults(rhs);
    if (lhs_filled.params == rhs_filled.params) {
        return true;
    }
    // The activations the kernel takes parameters for: compare what the kernel would be given. GELU_TANH is
    // compared as the unary op runs it (Quasar's unified config fuses it that way): a missing or 0 first
    // parameter is the accurate version, any other value the fast one.
    switch (lhs.op_type) {
        case UnaryOpType::GELU:
        case UnaryOpType::GELU_TANH:
        case UnaryOpType::TANH:
        case UnaryOpType::SILU:
        case UnaryOpType::RELU6:
        case UnaryOpType::SIGMOID:
        case UnaryOpType::HARDSIGMOID:
        case UnaryOpType::HARDTANH:
        case UnaryOpType::SELU:
        case UnaryOpType::SOFTPLUS: {
            const auto kernel_params = [](const UnaryWithParam& activation) {
                auto params = get_activation_params(activation);
                // The kernel runs every sigmoid vector mode other than R and C as RC, including the 0 of a
                // sigmoid given without parameters.
                using ttnn::operations::unary::VecMode;
                if (activation.op_type == UnaryOpType::SIGMOID && params.param0 != static_cast<uint32_t>(VecMode::R) &&
                    params.param0 != static_cast<uint32_t>(VecMode::C)) {
                    params.param0 = static_cast<uint32_t>(VecMode::RC);
                }
                return params;
            };
            const auto lhs_kernel = kernel_params(lhs);
            const auto rhs_kernel = kernel_params(rhs);
            return lhs_kernel.type == rhs_kernel.type && lhs_kernel.param0 == rhs_kernel.param0 &&
                   lhs_kernel.param1 == rhs_kernel.param1 && lhs_kernel.param2 == rhs_kernel.param2;
        }
        default: return false;
    }
}

// An activation as its type and parameters, such as "GELU(1)", for error messages.
inline std::string activation_to_string(const ttnn::operations::unary::UnaryWithParam& activation) {
    std::string params;
    for (const float param : activation.params) {
        params += params.empty() ? fmt::format("{}", param) : fmt::format(", {}", param);
    }
    return fmt::format("{}({})", activation.op_type, params);
}

// A program config's fused_activation and the activation argument each ask for an activation. When both are
// given, the program config's fused_activation is the one that runs: the same activation in the activation
// argument is dropped with a warning, and a different one is an error rather than running both.
// Params is the matmul's parameters (ttnn::prim::MatmulParams or its Quasar copy): it has a program_config, an
// optional variant of program configs, and a user_fused_activation, the activation argument.
template <typename Params>
void resolve_activation_conflict(Params& parameters) {
    using ttnn::operations::unary::UnaryWithParam;
    if (!parameters.user_fused_activation.has_value() || !parameters.program_config.has_value()) {
        return;
    }
    const std::optional<UnaryWithParam> config_activation = std::visit(
        [](const auto& config) -> std::optional<UnaryWithParam> {
            if constexpr (requires { config.fused_activation; }) {
                return config.fused_activation;
            } else {
                return std::nullopt;
            }
        },
        parameters.program_config.value());
    if (!config_activation.has_value()) {
        return;
    }
    const UnaryWithParam& user_activation = parameters.user_fused_activation.value();
    TT_FATAL(
        is_same_activation(config_activation.value(), user_activation),
        "ttnn.matmul / ttnn.linear: the program config's fused_activation {} and the activation argument {} are "
        "different activations. Give the activation in one of them only.",
        activation_to_string(config_activation.value()),
        activation_to_string(user_activation));
    log_warning(
        tt::LogOp,
        "ttnn.matmul / ttnn.linear: the activation argument ({}) repeats the program config's fused_activation; it "
        "is applied once. Give the activation in one of them only.",
        user_activation.op_type);
    parameters.user_fused_activation = std::nullopt;
}

}  // namespace ttnn::operations::matmul::utilities

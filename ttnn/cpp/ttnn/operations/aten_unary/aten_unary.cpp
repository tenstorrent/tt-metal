// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_unary.hpp"

#include "device/aten_unary_device_operation.hpp"

namespace ttnn {

Tensor aten_unary(
    const Tensor& x,
    const std::string& op,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output_tensor) {
    using namespace operations::aten_unary;
    const std::optional<AtenUnaryOp> parsed = parse_aten_unary_op(op);
    if (!parsed.has_value()) {
        throw std::invalid_argument(fmt::format(
            "aten_unary: op='{}' is not one of [neg, abs, relu, square, rsqrt, sqrt, reciprocal, exp, log, sigmoid, "
            "silu, tanh, gelu, gelu_tanh, erf, cos, sin]",
            op));
    }
    const AtenUnaryParams params{
        .op = *parsed,
        .output_memory_config = memory_config.has_value() ? *memory_config : ttnn::DRAM_MEMORY_CONFIG,
    };
    // The framework allocates the output before it validates: refuse here, before anything is allocated.
    check_support(params, memory_config.has_value(), {.input = x, .output_tensor = output_tensor});
    return ttnn::prim::aten_unary(x, output_tensor, params);
}

}  // namespace ttnn

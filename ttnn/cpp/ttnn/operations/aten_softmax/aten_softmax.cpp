// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_softmax.hpp"

#include <stdexcept>

#include <fmt/format.h>

#include "device/aten_softmax_device_operation.hpp"

namespace ttnn {

namespace {

using operations::aten_softmax::AtenSoftmaxParams;
using operations::aten_softmax::SoftmaxMode;

SoftmaxMode parse_mode(const std::string& mode) {
    if (mode == "softmax") {
        return SoftmaxMode::SOFTMAX;
    }
    if (mode == "safe_softmax") {
        return SoftmaxMode::SAFE_SOFTMAX;
    }
    if (mode == "log_softmax") {
        return SoftmaxMode::LOG_SOFTMAX;
    }
    throw std::invalid_argument(
        fmt::format("aten_softmax: mode must be one of ('softmax', 'safe_softmax', 'log_softmax'), got '{}'", mode));
}

}  // namespace

Tensor aten_softmax(
    const Tensor& x,
    int64_t dim,
    const std::string& mode,
    bool half_to_float,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output_tensor) {
    // _check_contract, in its order (ValueError).
    const SoftmaxMode resolved_mode = parse_mode(mode);
    if (half_to_float) {
        throw std::invalid_argument(
            "aten_softmax: half_to_float=True needs a float16 input (CUDA only in torch); not valid here");
    }
    const auto rank = static_cast<int64_t>(x.logical_shape().rank());
    if (rank == 0) {
        throw std::invalid_argument("aten_softmax: x must have rank >= 1 (pass a 0-dim tensor as shape (1,))");
    }
    if (dim < -rank || dim >= rank) {
        throw std::invalid_argument(fmt::format("aten_softmax: dim {} out of range for a rank-{} x", dim, rank));
    }
    if (x.memory_config().is_sharded()) {
        throw std::invalid_argument("aten_softmax: a sharded x is not valid (interleaved DRAM or L1 only)");
    }
    if (memory_config.has_value() && memory_config->is_sharded()) {
        throw std::invalid_argument(
            "aten_softmax: a sharded output memory_config is not valid (interleaved DRAM or L1 only)");
    }
    const auto canonical_dim = static_cast<uint32_t>(((dim % rank) + rank) % rank);

    const AtenSoftmaxParams params{
        .dim = canonical_dim,
        .mode = resolved_mode,
        .output_memory_config = memory_config.has_value() ? *memory_config : ttnn::DRAM_MEMORY_CONFIG,
    };
    // SUPPORTED (UnsupportedAxisValue), before the framework allocates the output.
    operations::aten_softmax::check_support(params, {.input = x, .output = output_tensor});
    return ttnn::prim::aten_softmax(x, output_tensor, params);
}

}  // namespace ttnn

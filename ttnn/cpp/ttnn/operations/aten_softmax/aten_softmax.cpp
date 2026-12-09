// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_softmax.hpp"

#include <stdexcept>

#include <fmt/format.h>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/math.hpp>

#include "device/aten_softmax_device_operation.hpp"

namespace ttnn {

namespace {

using operations::aten_softmax::AtenSoftmaxParams;
using operations::aten_softmax::Regime;
using operations::aten_softmax::SoftmaxMode;

// A row longer than this many tiles is "long" (aten_softmax.py LONG_ROW_TILES).
constexpr uint32_t kLongRowTiles = 128;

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

// _select_regime's override legality (an assert in the Python).
void check_regime_override(const Shape& shape, uint32_t dim, Regime regime) {
    const uint32_t rank = shape.rank();
    const auto n = static_cast<uint32_t>(shape[dim]);
    if (dim == rank - 1) {
        const bool long_row = tt::div_up(n, tt::constants::TILE_WIDTH) > kLongRowTiles;
        const bool legal = long_row ? (regime == Regime::LAST_SPLIT_ROW || regime == Regime::LAST_STREAMING)
                                    : (regime == Regime::LAST_RESIDENT || regime == Regime::LAST_SPLIT_ROW);
        TT_FATAL(legal, "aten_softmax: regime override {} is not legal for this cell", static_cast<uint32_t>(regime));
        return;
    }
    const bool second_last = dim == rank - 2;
    const uint32_t tiles = second_last ? tt::div_up(n, tt::constants::TILE_HEIGHT) : n;
    const bool long_row = tiles > kLongRowTiles;
    const Regime resident = second_last ? Regime::SECOND_LAST_RESIDENT : Regime::OUTER_RESIDENT;
    const Regime streaming = second_last ? Regime::SECOND_LAST_STREAMING : Regime::OUTER_STREAMING;
    const Regime natural = long_row ? streaming : resident;
    TT_FATAL(
        regime == natural || regime == streaming,
        "aten_softmax: regime override {} is not legal for this cell",
        static_cast<uint32_t>(regime));
}

}  // namespace

Tensor aten_softmax_with_knobs(
    const Tensor& x,
    int64_t dim,
    const std::string& mode,
    bool half_to_float,
    const std::optional<MemoryConfig>& memory_config,
    const AtenSoftmaxKnobs& knobs,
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
        .regime = knobs.regime,
        .group_size = knobs.group_size,
        .chunk_tiles = knobs.chunk_tiles,
        .block_lines = knobs.block_lines,
        .rows_per_group = knobs.rows_per_group,
        .block_tile_rows = knobs.block_tile_rows,
        .x_depth = knobs.x_depth,
    };
    // SUPPORTED (UnsupportedAxisValue), before the framework allocates the output.
    operations::aten_softmax::check_support(params, {.input = x, .output = output_tensor});
    if (knobs.regime.has_value()) {
        check_regime_override(x.logical_shape(), canonical_dim, *knobs.regime);
    }
    return ttnn::prim::aten_softmax(x, output_tensor, params);
}

Tensor aten_softmax(
    const Tensor& x,
    int64_t dim,
    const std::string& mode,
    bool half_to_float,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output_tensor) {
    return aten_softmax_with_knobs(x, dim, mode, half_to_float, memory_config, AtenSoftmaxKnobs{}, output_tensor);
}

}  // namespace ttnn

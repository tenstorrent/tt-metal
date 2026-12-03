// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ops/concat_slice_op.hpp"

#include <fmt/core.h>

#include <array>
#include <optional>
#include <stdexcept>
#include <string_view>

#include "autograd/graph_utils.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/creation/creation.hpp"
#include "ttnn/operations/data_movement/concat/concat.hpp"
#include "ttnn/operations/data_movement/pad/pad.hpp"
#include "ttnn/operations/data_movement/slice/slice.hpp"
#include "ttnn/operations/eltwise/unary/unary.hpp"

namespace ttml::ops {

namespace {

uint32_t normalize_dim(int32_t dim, uint32_t rank, std::string_view op) {
    if (rank == 0U) {
        throw std::invalid_argument(fmt::format("{}: expects tensors of rank >= 1, got rank 0", op));
    }
    const int32_t signed_rank = static_cast<int32_t>(rank);
    const int32_t d = dim < 0 ? dim + signed_rank : dim;
    if (d < 0 || d >= signed_rank) {
        throw std::invalid_argument(fmt::format("{}: dim {} is out of range for a rank-{} tensor", op, dim, rank));
    }
    return static_cast<uint32_t>(d);
}

ttnn::Tensor slice_dim(const ttnn::Tensor& t, uint32_t dim, uint32_t start, uint32_t end) {
    const auto shape = t.logical_shape();
    ttsl::SmallVector<uint32_t> begins(shape.rank(), 0U);
    ttsl::SmallVector<uint32_t> ends(shape.cbegin(), shape.cend());
    ttsl::SmallVector<uint32_t> step(shape.rank(), 1U);
    begins[dim] = start;
    ends[dim] = end;
    return ttnn::slice(t, begins, ends, step);
}

// Zeros of `shape` laid out like `like` (dtype, layout, memory config, mesh placement), allocated and filled on its
// device. Used only for TILE front padding (`start > 0`), which `ttnn::pad` does not support on device.
ttnn::Tensor zeros_like_layout(const ttnn::Tensor& like, const ttnn::Shape& shape) {
    const auto& memory_config = like.memory_config();
    auto zeros = ttnn::empty(shape, like.dtype(), like.layout(), like.device(), memory_config);
    zeros = ttnn::fill(zeros, 0.0F, memory_config, zeros);
    zeros.update_tensor_topology(like.tensor_topology());
    return zeros;
}

}  // namespace

autograd::TensorPtr concat(const std::vector<autograd::TensorPtr>& tensors, int32_t dim) {
    if (tensors.empty()) {
        throw std::invalid_argument("concat: expects at least one tensor");
    }
    const auto first = tensors.front()->get_value().logical_shape();
    const uint32_t rank = first.rank();
    const uint32_t d = normalize_dim(dim, rank, "concat");
    std::vector<ttnn::Tensor> values;
    std::vector<uint32_t> offsets;  // start of each input along d
    values.reserve(tensors.size());
    offsets.reserve(tensors.size() + 1U);
    uint32_t offset = 0U;
    for (const auto& t : tensors) {
        const auto shape = t->get_value().logical_shape();
        if (shape.rank() != rank) {
            throw std::invalid_argument(
                fmt::format("concat: inputs must have the same rank, got shapes {} and {}", first, shape));
        }
        for (uint32_t i = 0; i < rank; ++i) {
            if (i != d && shape[i] != first[i]) {
                throw std::invalid_argument(
                    fmt::format("concat: shapes {} and {} differ outside the concatenated dim {}", first, shape, d));
            }
        }
        values.push_back(t->get_value());
        offsets.push_back(offset);
        offset += shape[d];
    }
    offsets.push_back(offset);

    auto out = autograd::create_tensor(ttnn::concat(values, static_cast<int>(d)));

    autograd::GradFunction grad = [tensors, offsets, d, out]() {
        const auto& g = out->get_grad();
        const uint32_t g_rank = g.logical_shape().rank();

        // For TILE, ttnn::slice on a 1D tensor or an unaligned start offset along one of the last two dims untilizes
        // the whole tensor. When two or more grad-requiring inputs hit that path, untilize `g` once up front and
        // re-tilize each small slice instead of paying one full untilize per input.
        std::optional<ttnn::Tensor> g_rm;
        uint32_t tile_extent = 0U;
        auto needs_rm_slice = [&](uint32_t begin) -> bool {
            if (g_rank == 1U) {
                return true;
            }
            return tile_extent != 0U && (begin % tile_extent != 0U);
        };
        if (g.layout() == ttnn::Layout::TILE && !g.is_sharded()) {
            if (g_rank >= 2U && (d == g_rank - 2U || d == g_rank - 1U)) {
                const auto tile = g.tensor_spec().tile();
                tile_extent = (d == g_rank - 1U) ? tile.get_width() : tile.get_height();
            }
            if (g_rank == 1U || tile_extent != 0U) {
                size_t rm_slices = 0U;
                for (size_t i = 0; i < tensors.size(); ++i) {
                    if (tensors[i]->get_requires_grad() && needs_rm_slice(offsets[i])) {
                        ++rm_slices;
                    }
                }
                if (rm_slices >= 2U) {
                    g_rm = ttnn::to_layout(g, ttnn::Layout::ROW_MAJOR, std::nullopt, g.memory_config());
                }
            }
        }

        for (size_t i = 0; i < tensors.size(); ++i) {
            if (!tensors[i]->get_requires_grad()) {
                continue;
            }
            if (g_rm.has_value() && needs_rm_slice(offsets[i])) {
                auto piece = slice_dim(*g_rm, d, offsets[i], offsets[i + 1]);
                tensors[i]->add_grad(ttnn::to_layout(piece, ttnn::Layout::TILE, std::nullopt, g.memory_config()));
            } else {
                tensors[i]->add_grad(slice_dim(g, d, offsets[i], offsets[i + 1]));
            }
        }
    };
    out->set_node(autograd::add_backward_node(std::move(grad), out, tensors));
    return out;
}

autograd::TensorPtr slice(const autograd::TensorPtr& tensor, int32_t dim, int32_t start, int32_t end) {
    const auto shape = tensor->get_value().logical_shape();
    const uint32_t d = normalize_dim(dim, shape.rank(), "slice");
    if (start < 0 || end < 0) {
        throw std::invalid_argument(fmt::format("slice: negative start/end ({}, {}) are not supported", start, end));
    }
    const auto start_u = static_cast<uint32_t>(start);
    const auto end_u = static_cast<uint32_t>(end);
    if (start_u >= end_u || end_u > shape[d]) {
        throw std::invalid_argument(
            fmt::format("slice: [{}, {}) is empty or out of range for dim {} of shape {}", start, end, d, shape));
    }

    auto out = autograd::create_tensor(slice_dim(tensor->get_value(), d, start_u, end_u));

    autograd::GradFunction grad = [tensor, out, shape, d, start_u, end_u]() {
        if (!tensor->get_requires_grad()) {
            return;
        }
        const auto& g = out->get_grad();
        if (start_u == 0U && end_u == shape[d]) {
            // The slice covered the whole dim: no padding, so the gradient passes through untouched.
            tensor->add_grad(g);
            return;
        }
        // A sharded memory config is shape-specific, so it is not reused for the padded result or the
        // differently-shaped zeros below: fall back to DRAM interleaved, same as ttnn::concat's default.
        const bool sharded = g.memory_config().is_sharded();
        const auto memory_config = sharded ? ttnn::DRAM_MEMORY_CONFIG : g.memory_config();
        const ttnn::Tensor g_value = sharded ? ttnn::to_memory_config(g, memory_config) : g;

        // `ttnn::pad` handles every case except front padding on a TILE tensor (`invoke_tile` refuses before > 0).
        // When trailing TILE padding stays within the last tile (e.g. vocab-width slices), `ttnn::pad` runs a single
        // FillPad and returns a view of `g_value`.
        if (start_u == 0U || g_value.layout() == ttnn::Layout::ROW_MAJOR) {
            ttsl::SmallVector<std::array<uint32_t, 2>> padding(shape.rank(), {0U, 0U});
            padding[d] = {start_u, shape[d] - end_u};
            tensor->add_grad(ttnn::pad(g_value, padding, 0.0F, /*use_multicore=*/true, memory_config));
            return;
        }

        // TILE with start > 0: [zeros before | grad | zeros after] along d, in the gradient's layout and placement.
        std::vector<ttnn::Tensor> parts;
        auto zeros_of = [&](uint32_t len) {
            ttsl::SmallVector<uint32_t> dims(shape.cbegin(), shape.cend());
            dims[d] = len;
            return zeros_like_layout(g_value, ttnn::Shape(dims));
        };
        parts.push_back(zeros_of(start_u));
        parts.push_back(g_value);
        if (end_u < shape[d]) {
            parts.push_back(zeros_of(shape[d] - end_u));
        }
        tensor->add_grad(ttnn::concat(parts, static_cast<int>(d), memory_config));
    };
    out->set_node(autograd::add_backward_node(std::move(grad), out, tensor));
    return out;
}

}  // namespace ttml::ops

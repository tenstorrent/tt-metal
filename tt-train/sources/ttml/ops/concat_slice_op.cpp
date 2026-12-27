// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ops/concat_slice_op.hpp"

#include <fmt/core.h>
#include <fmt/ranges.h>

#include <array>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "autograd/graph_utils.hpp"
#include "ttnn/operations/copy/typecast/typecast.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/creation/creation.hpp"
#include "ttnn/operations/data_movement/concat/concat.hpp"
#include "ttnn/operations/data_movement/pad/pad.hpp"
#include "ttnn/operations/data_movement/slice/slice.hpp"
#include "ttnn/operations/data_movement/split/split.hpp"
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

// Zeros of `shape` laid out like `like` (layout, mesh placement) in `dtype` and `memory_config` (default: `like`'s),
// allocated and filled on its device. Only `like`'s metadata is read, not its data. Used for TILE front padding in
// slice backward (`start > 0`, which `ttnn::pad` does not support on device) and for the chunks without a gradient in
// split backward.
ttnn::Tensor zeros_like_layout(
    const ttnn::Tensor& like,
    const ttnn::Shape& shape,
    std::optional<ttnn::DataType> dtype = std::nullopt,
    const std::optional<ttnn::MemoryConfig>& memory_config_override = std::nullopt) {
    const auto memory_config = memory_config_override.value_or(like.memory_config());
    auto zeros = ttnn::empty(shape, dtype.value_or(like.dtype()), like.layout(), like.device(), memory_config);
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

std::vector<autograd::TensorPtr> split(
    const autograd::TensorPtr& tensor, const std::vector<int32_t>& sizes, int32_t dim) {
    const auto shape = tensor->get_value().logical_shape();
    const uint32_t d = normalize_dim(dim, shape.rank(), "split");
    if (sizes.empty()) {
        throw std::invalid_argument("split: sizes must not be empty");
    }

    ttsl::SmallVector<int64_t> split_sizes;
    split_sizes.reserve(sizes.size());
    uint32_t remaining = shape[d];
    for (const int32_t s : sizes) {
        if (s <= 0) {
            throw std::invalid_argument(
                fmt::format("split: every size must be positive, got sizes [{}]", fmt::join(sizes, ", ")));
        }
        const auto s_u = static_cast<uint32_t>(s);
        if (s_u > remaining) {
            throw std::invalid_argument(fmt::format(
                "split: sizes [{}] exceed extent {} of dim {} for shape {}",
                fmt::join(sizes, ", "),
                shape[d],
                d,
                shape));
        }
        remaining -= s_u;
        split_sizes.push_back(static_cast<int64_t>(s_u));
    }
    if (remaining != 0U) {
        throw std::invalid_argument(fmt::format(
            "split: sizes [{}] must sum to extent {} of dim {} for shape {} (short by {})",
            fmt::join(sizes, ", "),
            shape[d],
            d,
            shape,
            remaining));
    }

    std::vector<autograd::TensorPtr> outs;
    outs.reserve(sizes.size());
    if (sizes.size() == 1U) {
        outs.push_back(autograd::create_tensor(tensor->get_value()));
    } else {
        auto chunks = ttnn::split(tensor->get_value(), split_sizes, static_cast<int64_t>(d));
        for (auto& chunk : chunks) {
            outs.push_back(autograd::create_tensor(std::move(chunk)));
        }
    }

    autograd::GradFunction grad = [tensor, outs, shape, split_sizes, d]() {
        if (!tensor->get_requires_grad()) {
            return;
        }
        if (outs.size() == 1U) {
            if (outs[0]->is_grad_initialized()) {
                tensor->add_grad(outs[0]->get_grad());
            }
            return;
        }

        const ttnn::Tensor* ref_grad = nullptr;
        bool any_sharded = false;
        bool any_fp32 = false;
        for (size_t i = 0; i < outs.size(); ++i) {
            if (outs[i]->is_grad_initialized()) {
                const auto& g = outs[i]->get_grad();
                if (ref_grad == nullptr) {
                    ref_grad = &g;
                }
                if (g.memory_config().is_sharded()) {
                    any_sharded = true;
                }
                if (g.dtype() == ttnn::DataType::FLOAT32) {
                    any_fp32 = true;
                } else if (g.dtype() != ttnn::DataType::BFLOAT16) {
                    throw std::invalid_argument(fmt::format(
                        "split: backward concatenates BFLOAT16 or FLOAT32 chunk gradients, got {} for chunk {}",
                        g.dtype(),
                        i));
                }
            }
        }
        if (ref_grad == nullptr) {
            return;
        }

        // A sharded memory config is sized for one chunk, not the concatenated full shape: fall back to DRAM
        // interleaved if any chunk's gradient is sharded. Promote mixed BF16/FP32 chunk grads to FP32 so concat sees
        // one uniform dtype without losing precision.
        const auto memory_config = any_sharded ? ttnn::DRAM_MEMORY_CONFIG : ref_grad->memory_config();
        const auto target_dtype = any_fp32 ? ttnn::DataType::FLOAT32 : ttnn::DataType::BFLOAT16;
        const auto target_layout = ref_grad->layout();

        std::vector<ttnn::Tensor> parts;
        parts.reserve(outs.size());
        for (size_t i = 0; i < outs.size(); ++i) {
            if (outs[i]->is_grad_initialized()) {
                ttnn::Tensor g = outs[i]->get_grad();
                if (g.memory_config() != memory_config) {
                    g = ttnn::to_memory_config(g, memory_config);
                }
                if (g.layout() != target_layout) {
                    g = ttnn::to_layout(g, target_layout);
                }
                if (g.dtype() != target_dtype) {
                    g = ttnn::typecast(g, target_dtype);
                }
                parts.push_back(std::move(g));
            } else {
                ttsl::SmallVector<uint32_t> dims(shape.cbegin(), shape.cend());
                dims[d] = static_cast<uint32_t>(split_sizes[i]);
                parts.push_back(zeros_like_layout(*ref_grad, ttnn::Shape(dims), target_dtype, memory_config));
            }
        }
        tensor->add_grad(ttnn::concat(parts, static_cast<int>(d), memory_config));
    };

    auto primary_node = autograd::add_backward_node(std::move(grad), outs[0], tensor);
    if (primary_node.has_value()) {
        outs[0]->set_node(primary_node);
        // Sync nodes on outs[1..] ensure every chunk's gradient is populated before outs[0]'s grad lambda runs, and
        // keep outs[0]'s backward reachable even when only a subset of chunks contributes to the loss.
        for (size_t i = 1; i < outs.size(); ++i) {
            outs[i]->set_node(autograd::add_backward_node_always([]() {}, outs[i], tensor, outs[0]));
        }
    } else {
        // Under GradMode::DISABLED, add_backward_node returns nullopt while leaving outs[0] with the input's
        // requires_grad flag; mirror outs[0] so every chunk agrees.
        const bool sibling_requires_grad = outs[0]->get_requires_grad();
        for (size_t i = 1; i < outs.size(); ++i) {
            outs[i]->set_requires_grad(sibling_requires_grad);
        }
    }

    return outs;
}

}  // namespace ttml::ops

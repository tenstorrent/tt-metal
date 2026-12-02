// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ops/concat_slice_op.hpp"

#include <fmt/core.h>

#include <stdexcept>

#include "autograd/graph_utils.hpp"
#include "ttnn/operations/creation/creation.hpp"
#include "ttnn/operations/data_movement/concat/concat.hpp"
#include "ttnn/operations/data_movement/slice/slice.hpp"
#include "ttnn/operations/eltwise/unary/unary.hpp"

namespace ttml::ops {

namespace {

constexpr uint32_t kRank = 4U;

uint32_t normalize_dim(int32_t dim, std::string_view op) {
    const int32_t d = dim < 0 ? dim + static_cast<int32_t>(kRank) : dim;
    if (d < 0 || d >= static_cast<int32_t>(kRank)) {
        throw std::invalid_argument(fmt::format("{}: dim {} is out of range for a rank-4 tensor", op, dim));
    }
    return static_cast<uint32_t>(d);
}

void check_rank(const autograd::TensorPtr& t, std::string_view op) {
    if (t->get_value().logical_shape().rank() != kRank) {
        throw std::invalid_argument(
            fmt::format("{}: expects rank-4 tensors, got shape {}", op, t->get_value().logical_shape()));
    }
}

ttnn::Tensor slice_dim(const ttnn::Tensor& t, uint32_t dim, uint32_t start, uint32_t end) {
    const auto shape = t.logical_shape();
    ttsl::SmallVector<uint32_t> begins = {0U, 0U, 0U, 0U};
    ttsl::SmallVector<uint32_t> ends = {shape[0], shape[1], shape[2], shape[3]};
    ttsl::SmallVector<uint32_t> step = {1U, 1U, 1U, 1U};
    begins[dim] = start;
    ends[dim] = end;
    return ttnn::slice(t, begins, ends, step);
}

// Zeros of `shape` laid out like `like` (dtype, layout, memory config, mesh placement), allocated and filled on its
// device. ttnn::pad would keep all of that too, but it cannot pad the front of a TILE tensor.
ttnn::Tensor zeros_like_layout(const ttnn::Tensor& like, const ttnn::Shape& shape) {
    auto zeros = ttnn::empty(shape, like.dtype(), like.layout(), like.device(), like.memory_config());
    zeros = ttnn::fill(zeros, 0.0F, like.memory_config(), zeros);
    zeros.update_tensor_topology(like.tensor_topology());
    return zeros;
}

}  // namespace

autograd::TensorPtr concat(const std::vector<autograd::TensorPtr>& tensors, int32_t dim) {
    if (tensors.empty()) {
        throw std::invalid_argument("concat: expects at least one tensor");
    }
    const uint32_t d = normalize_dim(dim, "concat");
    std::vector<ttnn::Tensor> values;
    std::vector<uint32_t> offsets;  // start of each input along d
    values.reserve(tensors.size());
    offsets.reserve(tensors.size() + 1U);
    uint32_t offset = 0U;
    const auto first = tensors.front()->get_value().logical_shape();
    for (const auto& t : tensors) {
        check_rank(t, "concat");
        const auto shape = t->get_value().logical_shape();
        for (uint32_t i = 0; i < kRank; ++i) {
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
        for (size_t i = 0; i < tensors.size(); ++i) {
            if (tensors[i]->get_requires_grad()) {
                tensors[i]->add_grad(slice_dim(g, d, offsets[i], offsets[i + 1]));
            }
        }
    };
    out->set_node(autograd::add_backward_node(std::move(grad), out, tensors));
    return out;
}

autograd::TensorPtr slice(const autograd::TensorPtr& tensor, int32_t dim, uint32_t start, uint32_t end) {
    check_rank(tensor, "slice");
    const uint32_t d = normalize_dim(dim, "slice");
    const auto shape = tensor->get_value().logical_shape();
    if (start >= end || end > shape[d]) {
        throw std::invalid_argument(
            fmt::format("slice: [{}, {}) is empty or out of range for dim {} of shape {}", start, end, d, shape));
    }

    auto out = autograd::create_tensor(slice_dim(tensor->get_value(), d, start, end));

    autograd::GradFunction grad = [tensor, out, shape, d, start, end]() {
        if (!tensor->get_requires_grad()) {
            return;
        }
        // [zeros before | grad | zeros after] along d, the input's shape, in the gradient's layout and placement.
        const auto& g = out->get_grad();
        std::vector<ttnn::Tensor> parts;
        auto zeros_of = [&](uint32_t len) {
            ttsl::SmallVector<uint32_t> dims = {shape[0], shape[1], shape[2], shape[3]};
            dims[d] = len;
            return zeros_like_layout(g, ttnn::Shape(dims));
        };
        if (start > 0U) {
            parts.push_back(zeros_of(start));
        }
        parts.push_back(g);
        if (end < shape[d]) {
            parts.push_back(zeros_of(shape[d] - end));
        }
        tensor->add_grad(parts.size() == 1U ? g : ttnn::concat(parts, static_cast<int>(d)));
    };
    out->set_node(autograd::add_backward_node(std::move(grad), out, tensor));
    return out;
}

}  // namespace ttml::ops

// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ops/split_op.hpp"

#include <fmt/core.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "autograd/graph_utils.hpp"
#include "ttnn/operations/copy/typecast/typecast.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/creation/creation.hpp"
#include "ttnn/operations/data_movement/concat/concat.hpp"
#include "ttnn/operations/data_movement/split/split.hpp"
#include "ttnn/operations/eltwise/unary/unary.hpp"

namespace ttml::ops {

namespace {

uint32_t normalize_dim(int32_t dim, uint32_t rank) {
    if (rank == 0U) {
        throw std::invalid_argument("split: expects a tensor of rank >= 1, got rank 0");
    }
    const int32_t signed_rank = static_cast<int32_t>(rank);
    const int32_t d = dim < 0 ? dim + signed_rank : dim;
    if (d < 0 || d >= signed_rank) {
        throw std::invalid_argument(fmt::format("split: dim {} is out of range for a rank-{} tensor", dim, rank));
    }
    return static_cast<uint32_t>(d);
}

ttnn::Tensor zeros_like_layout(const ttnn::Tensor& like, ttnn::DataType dtype, const ttnn::Shape& shape) {
    const auto& memory_config = like.memory_config();
    auto zeros = ttnn::empty(shape, dtype, like.layout(), like.device(), memory_config);
    zeros = ttnn::fill(zeros, 0.0F, memory_config, zeros);
    zeros.update_tensor_topology(like.tensor_topology());
    return zeros;
}

}  // namespace

std::vector<autograd::TensorPtr> split(
    const autograd::TensorPtr& tensor, const std::vector<int32_t>& sizes, int32_t dim) {
    const auto shape = tensor->get_value().logical_shape();
    const uint32_t d = normalize_dim(dim, shape.rank());
    if (sizes.empty()) {
        throw std::invalid_argument("split: sizes must not be empty");
    }

    ttsl::SmallVector<int64_t> split_sizes;
    split_sizes.reserve(sizes.size());
    std::vector<uint32_t> chunk_extents;
    chunk_extents.reserve(sizes.size());
    uint32_t remaining = shape[d];
    for (const int32_t s : sizes) {
        if (s <= 0) {
            throw std::invalid_argument(fmt::format("split: every size must be positive, got {}", s));
        }
        const auto s_u = static_cast<uint32_t>(s);
        if (s_u > remaining) {
            throw std::invalid_argument(
                fmt::format("split: sizes exceed extent {} of dim {} for shape {}", shape[d], d, shape));
        }
        remaining -= s_u;
        split_sizes.push_back(static_cast<int64_t>(s_u));
        chunk_extents.push_back(s_u);
    }
    if (remaining != 0U) {
        throw std::invalid_argument(fmt::format(
            "split: sizes must sum to extent {} of dim {} for shape {} (short by {})", shape[d], d, shape, remaining));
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

    autograd::GradFunction grad = [tensor, outs, shape, chunk_extents, d]() {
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
        for (const auto& out : outs) {
            if (out->is_grad_initialized()) {
                const auto& g = out->get_grad();
                if (ref_grad == nullptr) {
                    ref_grad = &g;
                }
                if (g.memory_config().is_sharded()) {
                    any_sharded = true;
                }
                if (g.dtype() == ttnn::DataType::FLOAT32) {
                    any_fp32 = true;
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
        const auto target_dtype = any_fp32 ? ttnn::DataType::FLOAT32 : ref_grad->dtype();
        const ttnn::Tensor ref_value =
            ref_grad->memory_config() != memory_config ? ttnn::to_memory_config(*ref_grad, memory_config) : *ref_grad;

        std::vector<ttnn::Tensor> parts;
        parts.reserve(outs.size());
        for (size_t i = 0; i < outs.size(); ++i) {
            if (outs[i]->is_grad_initialized()) {
                ttnn::Tensor g = outs[i]->get_grad();
                if (g.memory_config() != memory_config) {
                    g = ttnn::to_memory_config(g, memory_config);
                }
                if (g.layout() != ref_value.layout()) {
                    g = ttnn::to_layout(g, ref_value.layout());
                }
                if (g.dtype() != target_dtype) {
                    g = ttnn::typecast(g, target_dtype);
                }
                parts.push_back(std::move(g));
            } else {
                ttsl::SmallVector<uint32_t> dims(shape.cbegin(), shape.cend());
                dims[d] = chunk_extents[i];
                parts.push_back(zeros_like_layout(ref_value, target_dtype, ttnn::Shape(dims)));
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

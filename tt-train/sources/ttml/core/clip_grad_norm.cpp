// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "core/clip_grad_norm.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/distributed/distributed.hpp"
#include "core/tt_tensor_utils.hpp"
#include "metal/ops/clip_grad_norm/clip_grad_norm.hpp"
#include "serialization/serializable.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn_fixed/distributed/ttnn_ops.hpp"

namespace ttml::core {

namespace {

// Gradients keyed by the mesh axes (of size > 1) their parameter is sharded on, and by dtype. Along those axes the
// devices hold disjoint pieces of the gradient; along the others they hold copies.
using GradGroups = std::map<std::pair<std::vector<uint32_t>, ttnn::DataType>, std::vector<ttnn::Tensor>>;

// The kernels read every gradient with one set of accessor args, so all must share one memory config. Named, since a
// model has hundreds of gradients.
void validate_grad(
    const std::string& name,
    const ttnn::Tensor& grad,
    const std::string& reference_name,
    const ttnn::Tensor& reference) {
    if (grad.logical_shape().rank() == 0U) {
        throw std::logic_error(
            fmt::format("clip_grad_norm: gradients must have rank 1 or more, but the gradient of {} has rank 0", name));
    }
    if (grad.dtype() != ttnn::DataType::BFLOAT16 && grad.dtype() != ttnn::DataType::FLOAT32) {
        throw std::logic_error(fmt::format(
            "clip_grad_norm: gradients must be BFLOAT16 or FLOAT32, but the gradient of {} is {}", name, grad.dtype()));
    }
    if (grad.memory_config() != reference.memory_config()) {
        throw std::logic_error(fmt::format(
            "clip_grad_norm: all gradients must share one memory config, but the gradient of {} has {} and that of {} "
            "has {}",
            name,
            grad.memory_config(),
            reference_name,
            reference.memory_config()));
    }
}

GradGroups group_by_sharding(const serialization::NamedParameters& parameters) {
    GradGroups groups;
    const std::string* reference_name = nullptr;
    const ttnn::Tensor* reference = nullptr;
    for (const auto& [name, tensor] : parameters) {
        if (!tensor->get_requires_grad() || !tensor->is_grad_initialized()) {
            continue;
        }
        const auto& grad = tensor->get_grad();
        if (reference == nullptr) {
            reference_name = &name;
            reference = &grad;
        }
        validate_grad(name, grad, *reference_name, *reference);

        const auto& value = tensor->get_value();
        const auto mesh_shape = value.device()->shape();
        std::vector<uint32_t> sharded_axes;
        for (uint32_t axis = 0; axis < mesh_shape.dims(); ++axis) {
            if (mesh_shape[static_cast<int32_t>(axis)] > 1U && distributed::is_sharded_on_axis(value, axis)) {
                sharded_axes.push_back(axis);
            }
        }
        groups[{std::move(sharded_axes), grad.dtype()}].push_back(grad);
    }
    return groups;
}

}  // namespace

autograd::TensorPtr clip_grad_norm(
    const serialization::NamedParameters& parameters, float max_norm, float p_norm_type, bool error_if_nonfinite) {
    if (!std::isfinite(p_norm_type) || p_norm_type <= 0.0F) {
        throw std::logic_error("clip_grad_norm: p_norm_type must be finite and positive");
    }
    // A negative max_norm would flip the gradients' signs, and a NaN one would make them NaN.
    if (!std::isfinite(max_norm) || max_norm < 0.0F) {
        throw std::logic_error(
            fmt::format("clip_grad_norm: max_norm must be finite and non-negative, got {}", max_norm));
    }
    const auto groups = group_by_sharding(parameters);
    if (groups.empty()) {
        throw std::logic_error("clip_grad_norm: no gradients to clip");
    }
    // A replicated gradient needs no gather: every device sums its own copy, so data parallelism across hosts still
    // gives every device the norm of the whole model. The gathers of sharded gradients have only run within one host's
    // mesh, so on a mesh with devices on other hosts a sharded gradient is refused rather than risk a norm that misses
    // pieces.
    const auto* mesh = groups.begin()->second.front().device();
    const bool any_sharded =
        std::any_of(groups.begin(), groups.end(), [](const auto& group) { return !group.first.first.empty(); });
    if (any_sharded && distributed::spans_several_hosts(mesh->shape(), mesh->get_view().get_local_mesh_coord_range())) {
        throw std::logic_error(
            "clip_grad_norm: a gradient is sharded on a mesh with devices on other hosts, which clipping does not "
            "support yet; replicated gradients (data parallelism across hosts) are supported");
    }

    // Each group's Sum[|g|^p] per device, gathered over the axes its gradients are sharded on: the gathered pieces add
    // up to the group's sum, while along the other axes each device holds a copy that is counted once. clip_grads adds
    // all of them in fp32, the same values in the same order on every device, so all devices get the same norm.
    //
    // Two parameters can share one gradient buffer: the backward of a + b hands the same gradient to both. Like
    // torch, the norm counts it once per parameter, but it must be scaled only once, so each buffer goes to
    // clip_grads once.
    std::vector<ttnn::Tensor> pow_sums;
    std::map<ttnn::DataType, std::vector<ttnn::Tensor>> grads_by_dtype;
    std::unordered_set<uint32_t> scaled_addresses;
    for (const auto& [key, grads] : groups) {
        const auto& [sharded_axes, dtype] = key;
        auto pow_sum = metal::grad_pow_sum(grads, p_norm_type);
        for (const auto axis : sharded_axes) {
            pow_sum = ttnn_fixed::distributed::all_gather(pow_sum, /* dim */ 0, axis);
        }
        pow_sums.push_back(std::move(pow_sum));
        auto& same_dtype = grads_by_dtype[dtype];
        for (const auto& grad : grads) {
            if (scaled_addresses.insert(grad.buffer()->address()).second) {
                same_dtype.push_back(grad);
            }
        }
    }

    if (error_if_nonfinite) {
        // The norm alone (clip_grads without gradients), checked on every device before anything is scaled. On a mesh
        // over several hosts, reading it back gathers the other hosts' norms on the host, so every process must call
        // clip_grad_norm, as data-parallel training does.
        const auto norms =
            core::to_xtensor(metal::clip_grads({}, pow_sums, max_norm, p_norm_type), core::IdentityComposer{});
        for (size_t device = 0; device < norms.size(); ++device) {
            if (!std::isfinite(norms[device](0))) {
                throw std::runtime_error(fmt::format(
                    "clip_grad_norm: the total norm of order {} of the gradients is non-finite on device {}, so they "
                    "cannot be clipped. Pass error_if_nonfinite=false to skip this check and get the non-finite norm "
                    "back; the clipped gradients are then unspecified.",
                    p_norm_type,
                    device));
            }
        }
    }

    // One clip_grads per dtype (its kernels take one data format); each derives the same norm from the same sums.
    std::optional<ttnn::Tensor> total_norm;
    for (const auto& [dtype, grads] : grads_by_dtype) {
        total_norm = metal::clip_grads(grads, pow_sums, max_norm, p_norm_type);
    }
    return autograd::create_tensor(*total_norm);
}

}  // namespace ttml::core

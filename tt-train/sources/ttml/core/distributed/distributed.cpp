// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "core/distributed/distributed.hpp"

#include <algorithm>
#include <core/ttnn_all_includes.hpp>
#include <optional>
#include <stdexcept>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <variant>

#include "autograd/auto_context.hpp"
#include "core/tt_tensor_utils.hpp"
#include "ttnn/operations/ccl/all_reduce/all_reduce.hpp"
#include "ttnn/operations/ccl/common/host/ccl_topology_utils.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn_fixed/distributed/ttnn_ops.hpp"

namespace ttml::core::distributed {

namespace {

using Placements = ttsl::SmallVector<tt::tt_metal::distributed::MeshMapperConfig::Placement>;

// fp32 sums of at least this many elements per device (1 MiB of bf16) go through a reduce-scatter in fp32 and an
// all-gather in bf16; smaller ones through one fp32 all-reduce. Measured on a Blackhole LoudBox (8x p150b) in 2026-10:
// below about 1 MiB a call costs host dispatch, and the reduce-scatter route issues more ops; above it, the route moves
// a quarter fewer bytes because the all-gather carries the bf16 result.
constexpr uint64_t kFp32ReduceScatterMinElements = 1ULL << 19U;

// Whether one of `placements` (one per mesh axis) splits tensor dim `dim` across the devices of its axis (a
// tensor-parallel weight's gradient, say).
bool is_split_by_a_mesh_axis(
    const ttnn::operations::ccl::common::TopologyPlacements& placements,
    const tt::tt_metal::distributed::MeshShape& mesh_shape,
    const ttnn::Shape& shape,
    uint32_t dim) {
    for (size_t axis = 0; axis < placements.size(); ++axis) {
        const auto* shard = std::get_if<tt::tt_metal::distributed::MeshMapperConfig::Shard>(&placements[axis]);
        if (shard != nullptr && mesh_shape[axis] > 1U && shape.get_normalized_index(shard->dim) == dim) {
            return true;
        }
    }
    return false;
}

// The innermost dim that a reduce-scatter can split into `num_devices` whole-tile slices, if any. A dim that a mesh
// axis already splits, the reduced one included, is skipped: scattering it again leaves no topology label that
// describes the result. So is every dim of a tensor whose label can't be read per mesh axis, which then takes the
// all-reduce. ttnn's all_reduce over a cluster axis scatters the innermost dim that splits evenly by that axis's size,
// the same dim, so both routes add the same values in the same order and give the same bits (checked on 8 devices).
// Only for a dim another mesh axis splits do they differ: all_reduce still scatters it, so the last bit can differ.
std::optional<int> whole_tile_scatter_dim(const ttnn::Tensor& tensor, uint32_t num_devices) {
    const auto& shape = tensor.logical_shape();
    const int rank = static_cast<int>(shape.rank());
    if (tensor.layout() != ttnn::Layout::TILE || rank < 2) {
        return std::nullopt;
    }
    const auto& tile = tensor.tensor_spec().tile();
    const uint32_t tile_height = tile.get_height();
    const uint32_t tile_width = tile.get_width();
    // Padded tiles would end up in some devices' slices.
    if (shape[-1] % tile_width != 0 || shape[-2] % tile_height != 0) {
        return std::nullopt;
    }
    const auto mesh_shape = tensor.device()->shape();
    const auto placements = ttnn::operations::ccl::common::uncollapse_placements(tensor.tensor_topology(), mesh_shape);
    if (!placements.has_value()) {
        return std::nullopt;
    }
    if (shape[-1] % (tile_width * num_devices) == 0 &&
        !is_split_by_a_mesh_axis(*placements, mesh_shape, shape, static_cast<uint32_t>(rank - 1))) {
        return rank - 1;
    }
    if (shape[-2] % (tile_height * num_devices) == 0 &&
        !is_split_by_a_mesh_axis(*placements, mesh_shape, shape, static_cast<uint32_t>(rank - 2))) {
        return rank - 2;
    }
    return std::nullopt;
}

}  // namespace

Placements placements_per_axis(const ttnn::Tensor& value) {
    const auto* device = value.device();
    TT_FATAL(
        device != nullptr,
        "cannot read the placement per mesh axis of a tensor that is not allocated on a device mesh (a host tensor, "
        "or a deallocated one): its label is read against the mesh it is on");
    std::string reason;
    auto placements =
        ttnn::operations::ccl::common::uncollapse_placements(value.tensor_topology(), device->shape(), &reason);
    TT_FATAL(placements.has_value(), "cannot read the tensor's placement per mesh axis: {}", reason);
    return std::move(*placements);
}

bool is_sharded_on_axis(const ttnn::Tensor& value, uint32_t axis) {
    const auto placements = placements_per_axis(value);
    TT_FATAL(
        axis < placements.size(),
        "is_sharded_on_axis: mesh axis {} is out of range for a {}-axis device mesh",
        axis,
        placements.size());
    return std::holds_alternative<tt::tt_metal::distributed::MeshMapperConfig::Shard>(placements[axis]);
}

bool spans_several_hosts(
    const tt::tt_metal::distributed::MeshShape& shape,
    const tt::tt_metal::distributed::MeshCoordinateRange& local_devices) {
    return local_devices != tt::tt_metal::distributed::MeshCoordinateRange(shape);
}

std::optional<int> shard_dim(const tt::tt_metal::distributed::MeshMapperConfig::Placement& placement, int rank) {
    const auto* shard = std::get_if<tt::tt_metal::distributed::MeshMapperConfig::Shard>(&placement);
    if (shard == nullptr) {
        return std::nullopt;
    }
    return shard->dim < 0 ? shard->dim + rank : shard->dim;
}

void check_sharded_on_axis(
    const ttnn::Tensor& value,
    const std::optional<uint32_t> cluster_axis,
    const int32_t dim,
    const std::string_view op_name,
    const std::string_view tensor_name) {
    const auto placements = placements_per_axis(value);
    uint32_t axis = 0U;
    if (cluster_axis.has_value()) {
        axis = *cluster_axis;
    } else {
        const auto& mesh_shape = value.device()->shape();
        TT_FATAL(
            mesh_shape.is_line_topology(),
            "{}: cluster_axis must be specified for non-line mesh {}",
            op_name,
            mesh_shape);
        for (size_t i = 0; i < mesh_shape.dims(); ++i) {
            if (mesh_shape[i] > 1U) {
                axis = static_cast<uint32_t>(i);
            }
        }
    }
    TT_FATAL(
        axis < placements.size(),
        "{}: cluster_axis {} is out of range for a {}-axis mesh",
        op_name,
        axis,
        placements.size());
    const int rank = static_cast<int>(value.logical_shape().rank());
    const int expected_dim = dim < 0 ? rank + dim : dim;
    const auto actual_dim = shard_dim(placements[axis], rank);
    TT_FATAL(
        actual_dim.has_value() && *actual_dim == expected_dim,
        "{}: {} must be sharded along dim {} on mesh axis {}, got placement {}",
        op_name,
        tensor_name,
        expected_dim,
        axis,
        actual_dim.has_value() ? fmt::format("Shard({})", *actual_dim) : "Replicate");
}

void set_placements_per_axis(
    ttnn::Tensor& value, const ttsl::SmallVector<tt::tt_metal::distributed::MeshMapperConfig::Placement>& placements) {
    const auto* device = value.device();
    TT_FATAL(
        device != nullptr,
        "set_placements_per_axis: the tensor is not allocated on a device mesh (a host or deallocated tensor)");
    const auto mesh_shape = device->shape();
    TT_FATAL(
        placements.size() == mesh_shape.dims(),
        "set_placements_per_axis: {} placements for the {} device mesh",
        placements.size(),
        mesh_shape);
    value.update_tensor_topology(
        tt::tt_metal::TensorTopology(mesh_shape, placements, value.tensor_topology().mesh_coords()));
}

void label_grad_like_parameter_shards(const ttnn::Tensor& parameter, ttnn::Tensor& grad) {
    if (parameter.device() == nullptr || parameter.device()->shape().mesh_size() == 1U) {
        return;
    }
    const auto parameter_placements = placements_per_axis(parameter);
    std::optional<Placements> placements;
    for (size_t axis = 0; axis < parameter_placements.size(); ++axis) {
        if (std::holds_alternative<tt::tt_metal::distributed::MeshMapperConfig::Shard>(parameter_placements[axis])) {
            if (!placements) {
                placements = placements_per_axis(grad);
            }
            (*placements)[axis] = parameter_placements[axis];
        }
    }
    if (placements) {
        set_placements_per_axis(grad, *placements);
    }
}

void relabel_output_shard_dim(const ttnn::Tensor& input, int input_dim, ttnn::Tensor& output, int output_dim) {
    if (input.device() == nullptr || input.device()->shape().mesh_size() == 1U) {
        return;
    }
    const auto input_placements = placements_per_axis(input);
    const int input_rank = static_cast<int>(input.logical_shape().rank());
    std::optional<Placements> placements;
    for (size_t axis = 0; axis < input_placements.size(); ++axis) {
        if (shard_dim(input_placements[axis], input_rank) == input_rank + input_dim) {
            if (!placements) {
                placements = placements_per_axis(output);
            }
            (*placements)[axis] = tt::tt_metal::distributed::MeshMapperConfig::Shard{
                static_cast<int>(output.logical_shape().rank()) + output_dim};
        }
    }
    if (placements) {
        set_placements_per_axis(output, *placements);
    }
}

void check_reduce_dtype(std::optional<ttnn::DataType> reduce_dtype) {
    if (reduce_dtype.has_value() && *reduce_dtype != ttnn::DataType::BFLOAT16 &&
        *reduce_dtype != ttnn::DataType::FLOAT32) {
        throw std::invalid_argument(
            fmt::format("reduce_dtype must be BFLOAT16, FLOAT32 or unset, got {}", *reduce_dtype));
    }
}

std::optional<ttnn::DataType> resolve_reduce_dtype(std::optional<ttnn::DataType> reduce_dtype) {
    check_reduce_dtype(reduce_dtype);
    return reduce_dtype.has_value() ? reduce_dtype : autograd::ctx().get_gradient_reduce_dtype();
}

std::optional<int> reduce_scatter_route_dim(
    const ttnn::Tensor& tensor,
    const ttsl::SmallVector<uint32_t>& cluster_axes,
    std::optional<ttnn::DataType> reduce_dtype) {
    check_reduce_dtype(reduce_dtype);
    TT_FATAL(
        tensor.device() != nullptr,
        "reduce_scatter_route_dim: the tensor is not allocated on a device mesh (a host tensor, or a deallocated one); "
        "the route is chosen for the mesh it is on");
    // The route pays off only for a sum in fp32 of a narrower tensor, whose all-gather then carries the narrower dtype.
    // It is taken for a sum over one axis, the DDP case it was measured for; a sum over several axes (DDP with CP)
    // keeps one all-reduce per axis.
    if (reduce_dtype != ttnn::DataType::FLOAT32 || tensor.dtype() == ttnn::DataType::FLOAT32 ||
        cluster_axes.size() != 1U || tensor.logical_volume() < kFp32ReduceScatterMinElements) {
        return std::nullopt;
    }
    const auto& mesh_shape = autograd::ctx().get_device().shape();
    TT_FATAL(cluster_axes[0] < mesh_shape.dims(), "Cluster axis must be within mesh shape");
    const uint32_t num_devices = mesh_shape[cluster_axes[0]];
    return num_devices > 1U ? whole_tile_scatter_dim(tensor, num_devices) : std::nullopt;
}

ttnn::Tensor synchronize_tensor(
    const ttnn::Tensor& tensor,
    const ttsl::SmallVector<uint32_t>& cluster_axes,
    std::optional<ttnn::DataType> reduce_dtype) {
    check_reduce_dtype(reduce_dtype);
    auto* device = &autograd::ctx().get_device();
    if (cluster_axes.size() == 0) {
        return tensor;
    }
    uint32_t scaler = 1U;
    for (const auto& cluster_axis : cluster_axes) {
        TT_FATAL(cluster_axis < device->shape().dims(), "Cluster axis must be within mesh shape");
        scaler *= device->shape()[cluster_axis];
    }
    if (scaler == 1U) {
        return tensor;
    }
    const auto dtype = tensor.dtype();
    const float inv_scaler = 1.0F / static_cast<float>(scaler);
    // FLOAT32 sums a narrower tensor in fp32. Dividing by the device count writes the tensor's dtype directly, which
    // gives the same bits as a multiply and then a typecast. Each reassignment of `result` frees the previous
    // intermediate.
    const bool sum_in_fp32 = reduce_dtype == ttnn::DataType::FLOAT32 && dtype != ttnn::DataType::FLOAT32;
    ttnn::Tensor result = sum_in_fp32 ? ttnn::typecast(tensor, ttnn::DataType::FLOAT32) : tensor;
    const auto scatter_dim = reduce_scatter_route_dim(tensor, cluster_axes, reduce_dtype);
    if (scatter_dim.has_value()) {
        result = ttml::ttnn_fixed::distributed::reduce_scatter(result, *scatter_dim, cluster_axes[0]);
        result = ttnn::multiply(result, inv_scaler, dtype);
        return ttml::ttnn_fixed::distributed::all_gather(result, *scatter_dim, cluster_axes[0]);
    }
    for (const auto& cluster_axis : cluster_axes) {
        result = ttml::ttnn_fixed::distributed::all_reduce(result, cluster_axis);
    }
    return ttnn::multiply(result, inv_scaler, dtype);
}

namespace {

// Averages each gradient along the axes in `cluster_axes` that its parameter is not sharded on, in the reduce dtype
// the call passes, else the training config's default.
void synchronize_gradients_along(
    const serialization::NamedParameters& parameters,
    const ttsl::SmallVector<uint32_t>& cluster_axes,
    std::optional<ttnn::DataType> reduce_dtype) {
    reduce_dtype = resolve_reduce_dtype(reduce_dtype);
    for (auto& [name, tensor] : parameters) {
        if (!tensor->is_grad_initialized()) {
            continue;
        }
        ttsl::SmallVector<uint32_t> axes_for_param;
        // The label is read off the stored tensor: the default bf16 view of an fp32 parameter would be cast for it.
        const auto& value = tensor->get_value(autograd::PreferredPrecision::NATIVE);
        for (uint32_t axis : cluster_axes) {
            if (!is_sharded_on_axis(value, axis)) {
                axes_for_param.push_back(axis);
            }
        }
        if (axes_for_param.empty()) {
            continue;
        }
        // The collective that finishes the sum, all_reduce or the reduce-scatter route's all_gather, labels the result.
        tensor->set_grad(synchronize_tensor(tensor->get_grad(), axes_for_param, reduce_dtype));
    }
}

}  // namespace

void synchronize_gradients(
    const serialization::NamedParameters& parameters, std::optional<ttnn::DataType> reduce_dtype) {
    if (!autograd::ctx().is_parallelism_context_initialized()) {
        return;
    }
    const auto& pctx = autograd::ctx().get_parallelism_context();
    ttsl::SmallVector<uint32_t> cluster_axes;
    if (pctx.is_cp_enabled()) {
        cluster_axes.push_back(pctx.get_cp_axis().value());
    }
    if (pctx.is_ddp_enabled()) {
        cluster_axes.push_back(pctx.get_ddp_axis().value());
    }
    synchronize_gradients_along(parameters, cluster_axes, reduce_dtype);
}

void synchronize_gradients(
    const serialization::NamedParameters& parameters,
    const std::vector<uint32_t>& cluster_axes,
    std::optional<ttnn::DataType> reduce_dtype) {
    synchronize_gradients_along(
        parameters, ttsl::SmallVector<uint32_t>(cluster_axes.begin(), cluster_axes.end()), reduce_dtype);
}

}  // namespace ttml::core::distributed

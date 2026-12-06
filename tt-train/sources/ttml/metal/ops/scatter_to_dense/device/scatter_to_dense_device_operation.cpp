// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "scatter_to_dense_device_operation.hpp"

#include <limits>
#include <tt-metalium/data_formats/tile.hpp>
#include <tt-metalium/experimental/distributed_tensor/topology/tensor_topology.hpp>

#include "metal/common/tensor_validation.hpp"
#include "scatter_to_dense_program_factory.hpp"
#include "ttnn/device_operation.hpp"

namespace ttml::metal::ops::scatter_to_dense::device {

namespace {

// (N, S): rows of the output, from the ids' leading dim and volume.
std::pair<uint32_t, uint32_t> rows_of(const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    TT_FATAL(
        args.k >= 1U && args.k <= tt::constants::TILE_WIDTH, "ScatterToDense: k must be in [1, 32], got {}", args.k);
    const auto& shape = tensor_args.ids.logical_shape();
    TT_FATAL(shape.rank() >= 1U, "ScatterToDense: ids must have rank >= 1");
    const uint32_t n = shape[0];
    const uint64_t volume = shape.volume();
    TT_FATAL(
        n > 0U && volume % (static_cast<uint64_t>(n) * args.k) == 0U,
        "ScatterToDense: ids {} do not split into {} batches of rows of k = {}",
        shape,
        n,
        args.k);
    return {n, static_cast<uint32_t>(volume / (static_cast<uint64_t>(n) * args.k))};
}

}  // namespace

void ScatterToDenseDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& ids = tensor_args.ids;
    check_device_tensor(
        ids,
        "ScatterToDense",
        "ids",
        {.dtypes = {tt::tt_metal::DataType::UINT32},
         .layout = tt::tt_metal::Layout::ROW_MAJOR,
         .buffer_type = ttnn::BufferType::DRAM});
    TT_FATAL(
        args.k >= 1U && args.k <= tt::constants::TILE_WIDTH, "ScatterToDense: k must be in [1, 32], got {}", args.k);
    TT_FATAL(
        args.local_V > 0U && args.local_V % tt::constants::TILE_WIDTH == 0U,
        "ScatterToDense: local_V must be a positive multiple of 32, got {}",
        args.local_V);
    const auto& shape = ids.logical_shape();
    TT_FATAL(
        ids.padded_shape() == shape,
        "ScatterToDense: ids must not have padding; got logical={}, padded={}",
        shape,
        ids.padded_shape());
    const uint64_t volume = shape.volume();
    const uint32_t n = shape[0];
    TT_FATAL(
        n > 0U && volume % (static_cast<uint64_t>(n) * args.k) == 0U,
        "ScatterToDense: ids {} do not split into {} batches of rows of k = {}",
        shape,
        n,
        args.k);
    const auto [rows_n, rows_s] = rows_of(args, tensor_args);
    TT_FATAL(
        rows_s % tt::constants::TILE_HEIGHT == 0U,
        "ScatterToDense: rows per batch ({}) must be a multiple of 32",
        rows_s);
    // The kernel reads each 32-row block's 32 * k ids from one page: pages must hold whole blocks.
    const uint32_t page_bytes = shape[-1] * sizeof(uint32_t);
    const uint32_t block_bytes = tt::constants::TILE_HEIGHT * args.k * sizeof(uint32_t);
    TT_FATAL(
        page_bytes > 0U && page_bytes % block_bytes == 0U,
        "ScatterToDense: an ids page ({} bytes) must hold whole 32-row blocks ({} bytes)",
        page_bytes,
        block_bytes);
    if (tensor_args.values.has_value()) {
        const auto& values = *tensor_args.values;
        check_device_tensor(values, "ScatterToDense", "values", {.buffer_type = ttnn::BufferType::DRAM});
        check_same_device(values, ids, "ScatterToDense", "values", "ids");
        const auto& vs = values.logical_shape();
        TT_FATAL(
            vs.rank() == 4U && vs[0] == rows_n && vs[1] == 1U && vs[2] == rows_s && vs[3] == args.k,
            "ScatterToDense: values must be [{}, 1, {}, {}], got {}",
            rows_n,
            rows_s,
            args.k,
            vs);
        check_tile_padding(values, "ScatterToDense", "values");
        TT_FATAL(
            values.tensor_spec().tile() == tt::tt_metal::Tile(),
            "ScatterToDense: values must use standard 32x32 tiles");
    }
    uint32_t tp_size = 1U;
    if (args.cluster_axis.has_value()) {
        const auto mesh_shape = ids.device()->shape();
        TT_FATAL(
            *args.cluster_axis < mesh_shape.dims(),
            "ScatterToDense: cluster_axis ({}) is out of range for mesh shape with {} dim(s)",
            *args.cluster_axis,
            mesh_shape.dims());
        tp_size = mesh_shape[*args.cluster_axis];
    }
    TT_FATAL(
        static_cast<uint64_t>(args.first_v) + static_cast<uint64_t>(tp_size) * args.local_V <=
            std::numeric_limits<uint32_t>::max(),
        "ScatterToDense: vocabulary window end (first_v={} + tp_size={} * local_V={}) overflows uint32_t",
        args.first_v,
        tp_size,
        args.local_V);
}

ScatterToDenseDeviceOperation::spec_return_value_t ScatterToDenseDeviceOperation::compute_output_specs(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto [n, s] = rows_of(args, tensor_args);
    return tt::tt_metal::TensorSpec(
        ttnn::Shape({n, 1U, s, args.local_V}),
        tt::tt_metal::TensorLayout(
            tt::tt_metal::DataType::BFLOAT16,
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
            ttnn::DRAM_MEMORY_CONFIG));
}

ScatterToDenseDeviceOperation::tensor_return_value_t ScatterToDenseDeviceOperation::create_output_tensors(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    return ttnn::create_device_tensor(compute_output_specs(args, tensor_args), tensor_args.ids.device());
}

std::vector<tt::tt_metal::TensorTopology> ScatterToDenseDeviceOperation::compute_output_topologies(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& ids = tensor_args.ids;
    auto* mesh_device = ids.device();
    if (mesh_device == nullptr) {
        return {};
    }
    const auto mesh_shape = mesh_device->shape();
    if (args.cluster_axis.has_value() && *args.cluster_axis >= mesh_shape.dims()) {
        return {};
    }
    using Placement = tt::tt_metal::distributed::MeshMapperConfig::Placement;
    using Replicate = tt::tt_metal::distributed::MeshMapperConfig::Replicate;
    using Shard = tt::tt_metal::distributed::MeshMapperConfig::Shard;

    // Identify a unique non-trivial mesh axis for expanding collapsed 1D topologies (e.g. from
    // shard_tensor_to_mesh_mapper without cluster_axis).
    std::optional<size_t> unique_nontrivial_axis;
    bool multiple_nontrivial = false;
    for (size_t m = 0; m < mesh_shape.dims(); ++m) {
        if (mesh_shape[m] > 1U) {
            if (unique_nontrivial_axis.has_value()) {
                multiple_nontrivial = true;
            } else {
                unique_nontrivial_axis = m;
            }
        }
    }

    auto normalize_dim = [](int dim, uint32_t rank) -> std::optional<uint32_t> {
        const int norm = dim < 0 ? dim + static_cast<int>(rank) : dim;
        if (norm < 0 || static_cast<uint32_t>(norm) >= rank) {
            return std::nullopt;
        }
        return static_cast<uint32_t>(norm);
    };

    auto map_ids_shard = [&](const Shard& s) -> std::optional<Shard> {
        const uint32_t rank = ids.logical_shape().rank();
        const auto norm = normalize_dim(s.dim, rank);
        if (!norm.has_value()) {
            return std::nullopt;
        }
        if (*norm == 0U) {
            return Shard{0};
        }
        // Rank-2 ids [N, S * k] sharded on dim 1 (or -1) correspond to output sequence dim 2 in [N, 1, S, local_V].
        if (rank == 2U && *norm == 1U) {
            return Shard{2};
        }
        return std::nullopt;
    };

    auto map_values_shard = [&](const Shard& s) -> std::optional<Shard> {
        const uint32_t rank = tensor_args.values->logical_shape().rank();
        const auto norm = normalize_dim(s.dim, rank);
        if (!norm.has_value()) {
            return std::nullopt;
        }
        if (*norm == 0U) {
            return Shard{0};
        }
        if (*norm == 2U) {
            return Shard{2};
        }
        return std::nullopt;
    };

    ttsl::SmallVector<Placement> placements(mesh_shape.dims(), Replicate{});
    auto merge_from_topology = [&](const tt::tt_metal::TensorTopology& topo, auto&& mapper) {
        auto apply_axis = [&](size_t m, const Placement& p) {
            if (args.cluster_axis.has_value() && m == *args.cluster_axis) {
                return;
            }
            const auto* s = std::get_if<Shard>(&p);
            if (s == nullptr) {
                return;
            }
            const auto mapped = mapper(*s);
            if (!mapped.has_value()) {
                return;
            }
            if (const auto* existing = std::get_if<Shard>(&placements[m]); existing != nullptr) {
                TT_FATAL(
                    existing->dim == mapped->dim,
                    "ScatterToDense: conflicting sharding on mesh axis {} (Shard({}) vs Shard({}))",
                    m,
                    existing->dim,
                    mapped->dim);
            } else {
                placements[m] = *mapped;
            }
        };

        if (topo.distribution_shape() == mesh_shape && topo.placements().size() == mesh_shape.dims()) {
            for (size_t m = 0; m < mesh_shape.dims(); ++m) {
                apply_axis(m, topo.placements()[m]);
            }
        } else if (
            topo.placements().size() == 1U && topo.distribution_shape().mesh_size() == mesh_shape.mesh_size() &&
            !multiple_nontrivial && unique_nontrivial_axis.has_value()) {
            apply_axis(*unique_nontrivial_axis, topo.placements()[0]);
        }
    };

    merge_from_topology(ids.tensor_topology(), map_ids_shard);
    if (tensor_args.values.has_value()) {
        merge_from_topology(tensor_args.values->tensor_topology(), map_values_shard);
    }
    if (args.cluster_axis.has_value()) {
        placements[*args.cluster_axis] = Shard{3};
    }

    const auto& ref_topo =
        tensor_args.values.has_value() ? tensor_args.values->tensor_topology() : ids.tensor_topology();
    const auto storage_coords = ids.device_storage().get_coords();
    std::vector<tt::tt_metal::distributed::MeshCoordinate> coords =
        ref_topo.mesh_coords().size() == mesh_shape.mesh_size()
            ? ref_topo.mesh_coords()
            : std::vector<tt::tt_metal::distributed::MeshCoordinate>(storage_coords.begin(), storage_coords.end());
    return {tt::tt_metal::TensorTopology(mesh_shape, std::move(placements), std::move(coords))};
}

ttsl::hash::hash_t ScatterToDenseDeviceOperation::compute_program_hash(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    // first_v only moves the windows, but it is baked into each program's runtime args at creation; hash it with the
    // rest. value_or keeps a missing cluster_axis distinct from axis 0.
    return tt::tt_metal::operation::hash_operation<ScatterToDenseDeviceOperation>(
        args.k,
        args.local_V,
        args.first_v,
        args.cluster_axis.value_or(std::numeric_limits<uint32_t>::max()),
        tensor_args.values.has_value(),
        tensor_args.ids.logical_shape());
}

}  // namespace ttml::metal::ops::scatter_to_dense::device

namespace ttnn::prim {

ttml::metal::ops::scatter_to_dense::device::ScatterToDenseDeviceOperation::tensor_return_value_t ttml_scatter_to_dense(
    const ttnn::Tensor& ids,
    const std::optional<ttnn::Tensor>& values,
    uint32_t k,
    uint32_t local_V,
    std::optional<uint32_t> cluster_axis,
    uint32_t first_v) {
    using OperationType = ttml::metal::ops::scatter_to_dense::device::ScatterToDenseDeviceOperation;
    auto operation_attributes = OperationType::operation_attributes_t{
        .k = k, .local_V = local_V, .cluster_axis = cluster_axis, .first_v = first_v};
    auto tensor_args = OperationType::tensor_args_t{.ids = ids, .values = values};
    return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
}

}  // namespace ttnn::prim

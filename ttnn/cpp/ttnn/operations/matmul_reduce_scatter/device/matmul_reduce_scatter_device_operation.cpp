// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "matmul_reduce_scatter_device_operation.hpp"

#include <algorithm>
#include <initializer_list>
#include <stdexcept>
#include <string_view>

#include <fmt/format.h>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>

#include "ttnn/operations/ccl/common/host/ccl_topology_utils.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/up_front_compile.hpp"

namespace ttnn::operations::matmul_reduce_scatter {

using namespace tt::tt_metal;

namespace {

bool is_one_of(DataType dtype, std::initializer_list<DataType> allowed) {
    return std::find(allowed.begin(), allowed.end(), dtype) != allowed.end();
}

bool fabric_wraps_axis(tt::tt_fabric::FabricConfig cfg, int32_t cluster_axis) {
    using tt::tt_fabric::FabricConfig;
    if (cfg == FabricConfig::FABRIC_2D_TORUS_XY || cfg == FabricConfig::FABRIC_1D_RING) {
        return true;
    }
    if (cfg == FabricConfig::FABRIC_2D_TORUS_X) {
        return cluster_axis == 1;
    }
    if (cfg == FabricConfig::FABRIC_2D_TORUS_Y) {
        return cluster_axis == 0;
    }
    return false;
}

void check_on_full_mesh(const Tensor& t, const distributed::MeshDevice* mesh, std::string_view what) {
    TT_FATAL(t.device() == mesh, "matmul_reduce_scatter: {} must be on the input_tensor's mesh", what);
    TT_FATAL(
        t.device_storage().get_coords().size() == mesh->num_devices(),
        "matmul_reduce_scatter: {} must be stored on every device of the mesh ({} of {})",
        what,
        t.device_storage().get_coords().size(),
        mesh->num_devices());
}

bool shares_memory(const Tensor& a, const Tensor& b) {
    if (ttnn::up_front_compile::ProgramCollector::active() != nullptr) {
        return false;
    }
    const auto& x = a.mesh_buffer();
    const auto& y = b.mesh_buffer();
    return x.device_local_config().buffer_type == y.device_local_config().buffer_type &&
           x.address() < y.address() + y.aligned_size_per_bank() &&
           y.address() < x.address() + x.aligned_size_per_bank();
}

void check_default_tile(const Tensor& t, std::string_view what) {
    static const Tile kDefaultTile{};
    const Tile& tile = t.tensor_spec().tile();
    TT_FATAL(
        tile == kDefaultTile && !tile.get_transpose_within_face() && !tile.get_transpose_of_faces(),
        "matmul_reduce_scatter: {} must use the default 32x32 tile (no transpose), got {}",
        what,
        tile);
}

void check_output_tensor(const MatmulReduceScatterParams& attrs, const MatmulReduceScatterInputs& tensor_args) {
    if (!tensor_args.output_tensor.has_value()) {
        return;
    }
    const Tensor& output = *tensor_args.output_tensor;
    const auto* mesh = tensor_args.input_tensor.device();
    TT_FATAL(output.device() == mesh, "matmul_reduce_scatter: output_tensor must be on input_tensor's mesh");
    TT_FATAL(
        output.device_storage().get_coords().size() == mesh->num_devices(),
        "matmul_reduce_scatter: output_tensor must be stored on every device of the mesh ({} of {})",
        output.device_storage().get_coords().size(),
        mesh->num_devices());
    const uint32_t group = mesh->shape()[attrs.cluster_axis];
    const auto& a_shape = tensor_args.input_tensor.logical_shape();
    const auto& o_shape = output.logical_shape();
    const uint32_t n = tensor_args.weight.logical_shape()[-1];
    const uint32_t exp_m = attrs.scatter_dim == -2 ? (a_shape[-2] / group) : a_shape[-2];
    const uint32_t exp_n = attrs.scatter_dim == -1 ? (n / group) : n;
    bool shape_ok = o_shape.rank() == a_shape.rank() && o_shape[-2] == exp_m && o_shape[-1] == exp_n;
    for (int32_t i = 0; shape_ok && i + 2 < static_cast<int32_t>(a_shape.rank()); ++i) {
        shape_ok = o_shape[i] == a_shape[i];
    }
    TT_FATAL(shape_ok, "matmul_reduce_scatter: output_tensor shape {} does not match expected", o_shape);
    TT_FATAL(
        output.dtype() == DataType::BFLOAT16,
        "matmul_reduce_scatter: output_tensor dtype {} does not match DataType::BFLOAT16",
        output.dtype());
    TT_FATAL(
        output.layout() == Layout::TILE,
        "matmul_reduce_scatter: output_tensor layout {} does not match Layout::TILE",
        output.layout());
    TT_FATAL(
        output.memory_config() == attrs.output_memory_config,
        "matmul_reduce_scatter: output_tensor memory_config {} does not match {}",
        output.memory_config(),
        attrs.output_memory_config);
    check_default_tile(output, "output_tensor");
    TT_FATAL(
        !shares_memory(output, tensor_args.input_tensor) && !shares_memory(output, tensor_args.weight),
        "matmul_reduce_scatter: output_tensor must not share a buffer with input_tensor or weight (in place is "
        "refused)");
}

}  // namespace

CallerCheckResult check_caller_inputs(
    const Tensor& input_tensor,
    const Tensor& weight,
    int32_t cluster_axis,
    int32_t scatter_dim,
    ttnn::ccl::Topology topology,
    const std::optional<MemoryConfig>& memory_config,
    std::optional<tt::tt_fabric::FabricConfig> cached_fabric_config) {
    auto* mesh = input_tensor.device();
    TT_FATAL(mesh != nullptr, "matmul_reduce_scatter: input_tensor must be on a mesh device");
    TT_FATAL(weight.device() != nullptr, "matmul_reduce_scatter: weight must be on a mesh device");
    check_on_full_mesh(input_tensor, mesh, "input_tensor");
    check_on_full_mesh(weight, mesh, "weight");

    const auto& mesh_shape = mesh->shape();
    if (mesh_shape.dims() != 2) {
        throw std::invalid_argument(fmt::format("matmul_reduce_scatter: mesh must be 2D, got {}", mesh_shape));
    }
    if (cluster_axis != 0 && cluster_axis != 1) {
        throw std::invalid_argument(
            fmt::format("matmul_reduce_scatter: cluster_axis must be 0 or 1, got {}", cluster_axis));
    }
    const uint32_t G = mesh_shape[cluster_axis];
    if (G < 2) {
        throw std::invalid_argument(
            fmt::format("matmul_reduce_scatter: cluster_axis={} has {} device(s); nothing to reduce", cluster_axis, G));
    }
    const auto& a_shape = input_tensor.logical_shape();
    const auto& w_shape = weight.logical_shape();
    bool leading_ones = true;
    for (int32_t i = 0; i + 2 < static_cast<int32_t>(a_shape.rank()); ++i) {
        if (a_shape[i] != 1) {
            leading_ones = false;
            break;
        }
    }
    if (a_shape.rank() < 2 || a_shape.rank() > 4 || !leading_ones) {
        throw std::invalid_argument(
            fmt::format("matmul_reduce_scatter: A must be (..., M, K) with leading dims 1, got {}", a_shape));
    }
    if (w_shape.rank() != 2 || w_shape[0] != a_shape[-1]) {
        throw std::invalid_argument(
            fmt::format("matmul_reduce_scatter: W must be (K, N) with K = A's K, got A {} W {}", a_shape, w_shape));
    }
    const auto rank = static_cast<int32_t>(a_shape.rank());
    const int32_t sd = scatter_dim >= 0 ? scatter_dim - rank : scatter_dim;
    if (sd != -2 && sd != -1) {
        throw std::invalid_argument(
            fmt::format("matmul_reduce_scatter: scatter_dim must be -2 or -1, got {}", scatter_dim));
    }
    const uint32_t extent = sd == -2 ? a_shape[-2] : w_shape[-1];
    const uint32_t extent_tile = sd == -2 ? tt::constants::TILE_HEIGHT : tt::constants::TILE_WIDTH;
    if (extent % (extent_tile * G) != 0) {
        throw std::invalid_argument(fmt::format(
            "matmul_reduce_scatter: scattered extent {} does not split into {} tile-aligned blocks", extent, G));
    }
    const MemoryConfig& a_mc = input_tensor.memory_config();
    if (a_mc.buffer_type() != BufferType::DRAM || a_mc.memory_layout() != TensorMemoryLayout::INTERLEAVED) {
        throw std::invalid_argument("matmul_reduce_scatter: input_tensor must be DRAM interleaved");
    }
    const MemoryConfig& w_mc = weight.memory_config();
    if (w_mc.buffer_type() != BufferType::DRAM || w_mc.memory_layout() != TensorMemoryLayout::INTERLEAVED) {
        throw std::invalid_argument("matmul_reduce_scatter: weight must be DRAM interleaved");
    }
    if (memory_config.has_value() && memory_config->memory_layout() != TensorMemoryLayout::INTERLEAVED) {
        throw std::invalid_argument(
            "matmul_reduce_scatter: memory_config must be interleaved (sharded output is not supported)");
    }
    if (topology == ttnn::ccl::Topology::Ring && G >= 3) {
        const auto cfg =
            cached_fabric_config.has_value() ? *cached_fabric_config : tt::tt_fabric::GetFabricConfig(*mesh);
        if (!fabric_wraps_axis(cfg, cluster_axis)) {
            throw std::invalid_argument(fmt::format(
                "matmul_reduce_scatter: topology=Ring needs a fabric config that wraps cluster_axis={} (active: {})",
                cluster_axis,
                static_cast<uint32_t>(cfg)));
        }
    }
    return CallerCheckResult{.scatter_dim = sd, .group_size = G};
}

void check_support_contract(
    const Tensor& input_tensor,
    const Tensor& weight,
    int32_t cluster_axis,
    int32_t scatter_dim,
    ttnn::ccl::Topology topology,
    uint32_t num_links) {
    if (!is_one_of(input_tensor.dtype(), {DataType::BFLOAT16, DataType::BFLOAT8_B})) {
        throw UnsupportedAxisValue(fmt::format(
            "matmul_reduce_scatter: dtype={} not in SUPPORTED [bfloat16, bfloat8_b]", input_tensor.dtype()));
    }
    if (!is_one_of(weight.dtype(), {DataType::BFLOAT16, DataType::BFLOAT8_B, DataType::BFLOAT4_B})) {
        throw UnsupportedAxisValue(fmt::format(
            "matmul_reduce_scatter: weight_dtype={} not in SUPPORTED [bfloat16, bfloat8_b, bfloat4_b]",
            weight.dtype()));
    }
    const Layout layout = input_tensor.layout() != Layout::TILE ? input_tensor.layout() : weight.layout();
    if (layout != Layout::TILE) {
        throw UnsupportedAxisValue(
            fmt::format("matmul_reduce_scatter: layout={} not in SUPPORTED [TILE_LAYOUT]", layout));
    }
    check_default_tile(input_tensor, "input_tensor");
    check_default_tile(weight, "weight");
    const auto& a_shape = input_tensor.logical_shape();
    const auto& w_shape = weight.logical_shape();
    const bool aligned = a_shape[-2] % tt::constants::TILE_HEIGHT == 0 &&
                         a_shape[-1] % tt::constants::TILE_WIDTH == 0 && w_shape[-1] % tt::constants::TILE_WIDTH == 0;
    if (!aligned) {
        throw UnsupportedAxisValue("matmul_reduce_scatter: alignment='non_aligned' not in SUPPORTED ['tile_aligned']");
    }
    if (cluster_axis != 0 && cluster_axis != 1) {
        throw UnsupportedAxisValue(
            fmt::format("matmul_reduce_scatter: cluster_axis={} not in SUPPORTED [0, 1]", cluster_axis));
    }
    if (scatter_dim != -2 && scatter_dim != -1) {
        throw UnsupportedAxisValue(
            fmt::format("matmul_reduce_scatter: scatter_dim={} not in SUPPORTED [-2, -1]", scatter_dim));
    }
    if (topology != ttnn::ccl::Topology::Linear && topology != ttnn::ccl::Topology::Ring) {
        throw UnsupportedAxisValue(fmt::format(
            "matmul_reduce_scatter: topology={} not in SUPPORTED [Linear, Ring]", static_cast<int>(topology)));
    }
    if (num_links != 1 && num_links != 2) {
        throw UnsupportedAxisValue(
            fmt::format("matmul_reduce_scatter: num_links={} not in SUPPORTED [1, 2]", num_links));
    }
}

MatmulReduceScatterDeviceOperation::program_factory_t MatmulReduceScatterDeviceOperation::select_program_factory(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& /*tensor_args*/) {
    return MatmulReduceScatterMeshWorkloadFactory{};
}

void MatmulReduceScatterDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
    check_caller_inputs(
        tensor_args.input_tensor,
        tensor_args.weight,
        static_cast<int32_t>(attrs.cluster_axis),
        attrs.scatter_dim,
        attrs.topology,
        attrs.output_memory_config);
    check_support_contract(
        tensor_args.input_tensor,
        tensor_args.weight,
        static_cast<int32_t>(attrs.cluster_axis),
        attrs.scatter_dim,
        attrs.topology,
        attrs.num_links);
    check_output_tensor(attrs, tensor_args);
}

void MatmulReduceScatterDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
    // Cache key already fixes input specs, attributes, and plan; validate mesh ownership and output_tensor.
    const auto* mesh = tensor_args.input_tensor.device();
    TT_FATAL(mesh != nullptr, "matmul_reduce_scatter: input_tensor must be on a mesh device");
    TT_FATAL(tensor_args.weight.device() == mesh, "matmul_reduce_scatter: weight must be on input_tensor's mesh");
    check_output_tensor(attrs, tensor_args);
}

MatmulReduceScatterDeviceOperation::spec_return_value_t MatmulReduceScatterDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
    const uint32_t group = tensor_args.input_tensor.device()->shape()[attrs.cluster_axis];
    TT_FATAL(group > 0, "matmul_reduce_scatter: cluster_axis {} has no devices", attrs.cluster_axis);
    ttnn::Shape out_shape = tensor_args.input_tensor.logical_shape();
    const uint32_t n = tensor_args.weight.logical_shape()[-1];
    out_shape[-1] = n;
    if (attrs.scatter_dim == -2) {
        out_shape[-2] = out_shape[-2] / group;
    } else {
        out_shape[-1] = n / group;
    }
    return TensorSpec(
        out_shape, TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), attrs.output_memory_config));
}

std::vector<TensorTopology> MatmulReduceScatterDeviceOperation::compute_output_topologies(
    const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
    namespace common = ttnn::operations::ccl::common;
    const TensorTopology& input_topology = tensor_args.input_tensor.tensor_topology();
    TensorTopology mm_topology = common::union_topology(
        {std::cref(input_topology), std::cref(tensor_args.weight.tensor_topology())}, input_topology.mesh_coords());
    std::optional<TensorTopology> output_topology = common::reduce_scatter_output_topology(
        mm_topology,
        attrs.cluster_axis,
        tensor_args.input_tensor.device()->shape(),
        static_cast<uint32_t>(tensor_args.input_tensor.logical_shape().rank()),
        attrs.scatter_dim);
    return {std::move(output_topology).value_or(std::move(mm_topology))};
}

MatmulReduceScatterDeviceOperation::tensor_return_value_t MatmulReduceScatterDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
    if (tensor_args.output_tensor.has_value()) {
        return *tensor_args.output_tensor;
    }
    return create_device_tensor(compute_output_specs(attrs, tensor_args), tensor_args.input_tensor.device());
}

}  // namespace ttnn::operations::matmul_reduce_scatter

namespace ttnn::prim {

Tensor matmul_reduce_scatter(
    const Tensor& input_tensor,
    const Tensor& weight,
    const std::optional<Tensor>& output_tensor,
    const ttnn::operations::matmul_reduce_scatter::MatmulReduceScatterParams& params) {
    using OperationType = ttnn::operations::matmul_reduce_scatter::MatmulReduceScatterDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        params,
        OperationType::tensor_args_t{.input_tensor = input_tensor, .weight = weight, .output_tensor = output_tensor});
}

}  // namespace ttnn::prim

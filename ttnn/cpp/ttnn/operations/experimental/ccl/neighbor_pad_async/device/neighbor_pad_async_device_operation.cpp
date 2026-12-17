// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "neighbor_pad_async_device_operation.hpp"
#include "ttnn/operations/common/hash_without_rows.hpp"

#include <algorithm>

#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"

#include "ttnn/tensor/tensor_utils.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/ccl_host_datastructures.hpp"

using namespace tt::tt_metal;

namespace ttnn::experimental::prim {
void NeighborPadAsyncDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto input_rank = tensor_args.input_tensor.padded_shape().size();
    TT_FATAL(
        args.dim < input_rank - 1,
        "Error, neighbor pad only supports padding non-last dim, provided dim={} for rank-{} tensor",
        args.dim,
        input_rank);

    TT_FATAL(
        tensor_args.input_tensor.layout() == Layout::ROW_MAJOR,
        "Unsupported input tensor layout {}.",
        tensor_args.input_tensor.layout());

    TT_FATAL(!tensor_args.input_tensor.is_sharded(), "Neighbor pad does not support sharded input tensors.");

    TT_FATAL(
        args.padding_mode == "zeros" || args.padding_mode == "replicate",
        "Unsupported padding mode {}.",
        args.padding_mode);

    const auto& input_tensor_shape = tensor_args.input_tensor.padded_shape();
    TT_FATAL(
        args.padding_left <= input_tensor_shape[args.dim] && args.padding_right <= input_tensor_shape[args.dim],
        "One of the padding values {} or {} exceeds the shape of the input tensor in that dim {}.",
        args.padding_left,
        args.padding_right,
        input_tensor_shape[args.dim]);

    TT_FATAL(args.cluster_axis == 0 || args.cluster_axis == 1, "Unsupported cluster axis {}.", args.cluster_axis);

    TT_FATAL(args.num_links > 0, "Error, num_links should be more than 0 but has {}", args.num_links);
    if (args.dim > 0) {
        uint32_t outer_dim_size = 1;
        for (uint32_t d = 0; d < args.dim; d++) {
            outer_dim_size *= input_tensor_shape[d];
        }
        TT_FATAL(outer_dim_size >= args.num_links, "Not enough work to split among links, reduce num links");
    } else {
        uint32_t num_sticks_per_halo_dim = 1;
        for (uint32_t d = args.dim + 1; d < input_tensor_shape.size() - 1; d++) {
            num_sticks_per_halo_dim *= input_tensor_shape[d];
        }
        TT_FATAL(num_sticks_per_halo_dim >= args.num_links, "Not enough work to split among links, reduce num links");
    }

    if (args.t_front_pad > 0) {
        TT_FATAL(args.dim >= 1, "t_front_pad requires dim >= 1 (T dim is dim-1), got dim={}", args.dim);
        TT_FATAL(input_tensor_shape[0] == 1, "t_front_pad only supports B=1 tensors, got B={}", input_tensor_shape[0]);
    }

    // Validate secondary padding dimension (2D padding)
    if (args.pad_dim2.has_value()) {
        uint32_t dim2 = args.pad_dim2.value();
        TT_FATAL(
            dim2 < input_rank - 1,
            "Secondary pad dim must be a non-last dim, provided dim2={} for rank-{} tensor",
            dim2,
            input_rank);
        TT_FATAL(dim2 != args.dim, "Secondary pad dim {} must differ from primary pad dim {}", dim2, args.dim);
        TT_FATAL(dim2 > args.dim, "Secondary pad dim {} must be greater than primary pad dim {}", dim2, args.dim);
        TT_FATAL(
            args.pad2_left <= input_tensor_shape[dim2] && args.pad2_right <= input_tensor_shape[dim2],
            "Secondary padding values {} or {} exceed input tensor dim {} size {}.",
            args.pad2_left,
            args.pad2_right,
            dim2,
            input_tensor_shape[dim2]);
        TT_FATAL(args.pad2_cluster_axis.has_value(), "pad2_cluster_axis required when pad_dim2 is set");
        TT_FATAL(args.pad2_num_links > 0, "pad2_num_links must be > 0 when pad_dim2 is set");
    }

    // The kernels index a row's sticks by the secondary dim, so it has to be the only dim
    // between the primary one and the last.
    if (args.logical_w > 0) {
        TT_FATAL(
            args.pad_dim2.has_value() && args.dim + 1 == *args.pad_dim2 && *args.pad_dim2 + 2 == input_rank,
            "logical_w needs a secondary pad dim right after the primary one and before the last, got dim={}, "
            "pad_dim2={} for a rank-{} tensor",
            args.dim,
            args.pad_dim2,
            input_rank);
    }

    // Validate preallocated output buffer if provided
    if (tensor_args.preallocated_output.has_value()) {
        const auto& output_tensor = tensor_args.preallocated_output.value();
        TT_FATAL(output_tensor.storage_type() == StorageType::DEVICE, "Preallocated output tensor must be on device.");
        TT_FATAL(
            output_tensor.layout() == tensor_args.input_tensor.layout(),
            "Preallocated output tensor layout {} must match input tensor layout {}.",
            output_tensor.layout(),
            tensor_args.input_tensor.layout());
        TT_FATAL(
            output_tensor.dtype() == tensor_args.input_tensor.dtype(),
            "Preallocated output tensor dtype {} must match input tensor dtype {}.",
            output_tensor.dtype(),
            tensor_args.input_tensor.dtype());
        TT_FATAL(
            output_tensor.tensor_spec().page_config() == tensor_args.input_tensor.tensor_spec().page_config(),
            "Preallocated output tensor page config must match input tensor page config.");
        TT_FATAL(
            output_tensor.memory_config() == args.output_mem_config,
            "Preallocated output tensor memory config must match output_mem_config.");

        auto expected_shape = tensor_args.input_tensor.logical_shape();
        expected_shape[args.dim] += (args.padding_left + args.padding_right);
        if (args.pad_dim2.has_value()) {
            expected_shape[args.pad_dim2.value()] += (args.pad2_left + args.pad2_right);
        }
        if (args.t_front_pad > 0) {
            expected_shape[args.dim - 1] += args.t_front_pad;
        }
        TT_FATAL(
            output_tensor.logical_shape() == expected_shape,
            "Preallocated output tensor shape {} must match expected output shape {}.",
            output_tensor.logical_shape(),
            expected_shape);
    }
}

tt::tt_metal::TensorSpec NeighborPadAsyncDeviceOperation::compute_output_specs(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args.input_tensor;
    auto shape = input_tensor.logical_shape();
    shape[args.dim] += (args.padding_left + args.padding_right);
    if (args.pad_dim2.has_value()) {
        shape[args.pad_dim2.value()] += (args.pad2_left + args.pad2_right);
    }
    if (args.t_front_pad > 0) {
        shape[args.dim - 1] += args.t_front_pad;
    }
    return tt::tt_metal::TensorSpec(
        shape, TensorLayout(input_tensor.dtype(), input_tensor.tensor_spec().page_config(), args.output_mem_config));
}

Tensor NeighborPadAsyncDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    if (tensor_args.preallocated_output.has_value()) {
        return tensor_args.preallocated_output.value();
    }
    return create_device_tensor(
        compute_output_specs(operation_attributes, tensor_args), tensor_args.input_tensor.device());
}

ttsl::hash::hash_t NeighborPadAsyncDeviceOperation::compute_program_hash(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    // runtime_shape is not among the hashed attributes, so this is the default
    // hash.
    if (!neighbor_pad_async_is_shape_free(args, tensor_args)) {
        return ttsl::hash::hash_objects_with_default_seed(
            ttsl::hash::type_hash<NeighborPadAsyncDeviceOperation>, args, tensor_args);
    }
    // The sizes of the padded dims, of the dims between them and of the dims
    // before them only reach the kernels as runtime args, and the row width sets
    // the page size, so only the row width stays in. The dims before the padded
    // one decide how many fabric links get work, which sets the fabric cores, so
    // the hash keeps their product only up to the link count.
    // logical_h and logical_w are also runtime args, and the kernels decide at run
    // time whether to mask, so the hash leaves them out. A caller whose logical_h or
    // logical_w changes with the size, or is 0 at some sizes, then shares one program.
    const auto& input = tensor_args.input_tensor;
    NeighborPadAsyncParams key_args = args;
    key_args.logical_h = 0;
    key_args.logical_w = 0;
    const auto& shape = input.padded_shape();
    uint32_t outer_dim_size = 1;
    for (uint32_t d = 0; d < args.dim; d++) {
        outer_dim_size *= shape[d];
    }
    // The 2D receive buffer holds the corner sticks of each row, at most the
    // row's stick count.
    uint32_t corner_sticks_per_row = 0;
    if (args.pad_dim2.has_value()) {
        uint32_t num_sticks_per_halo_dim = 1;
        for (size_t d = args.dim + 1; d < shape.size() - 1; d++) {
            num_sticks_per_halo_dim *= shape[d];
        }
        corner_sticks_per_row = std::min(args.pad2_left + args.pad2_right, num_sticks_per_halo_dim);
    }
    // Every link gets work once outer_dim_size reaches the link count. The builder
    // can only lower the link count from num_links, so capping at num_links keeps
    // every value that changes the fabric cores.
    return tt::tt_metal::operation::hash_operation<NeighborPadAsyncDeviceOperation>(
        key_args,
        std::min(outer_dim_size, args.num_links),
        corner_sticks_per_row,
        tensor_args.preallocated_output.has_value(),
        ttnn::operations::common::hash_spec_row_width(input));
}

}  // namespace ttnn::experimental::prim

namespace ttnn::prim {

Tensor neighbor_pad_async(
    const Tensor& input_tensor,
    int32_t dim,
    uint32_t padding_left,
    uint32_t padding_right,
    const std::string& padding_mode,
    uint32_t cluster_axis,
    const GlobalSemaphore& h_neighbor_semaphore,
    const GlobalSemaphore& w_neighbor_semaphore,
    const GlobalSemaphore& barrier_semaphore,
    std::optional<size_t> num_preferred_links,
    const std::optional<MemoryConfig>& memory_config,
    std::optional<ttnn::ccl::Topology> topology,
    std::optional<uint32_t> pad_dim2,
    uint32_t pad2_left,
    uint32_t pad2_right,
    std::optional<uint32_t> pad2_cluster_axis,
    std::optional<size_t> pad2_num_links,
    const std::optional<Tensor>& persistent_output_buffer,
    uint32_t logical_h,
    uint32_t t_front_pad,
    uint32_t logical_w,
    bool runtime_shape) {
    using OperationType = ttnn::experimental::prim::NeighborPadAsyncDeviceOperation;

    auto* mesh_device = input_tensor.device();
    const auto& mesh_view = mesh_device->get_view();
    uint32_t num_devices = (cluster_axis == 0) ? mesh_view.num_rows() : mesh_view.num_cols();

    TT_FATAL(num_devices > 1, "neighbor_pad_async op will only work for num_devices > 1, but has {}", num_devices);

    tt::tt_fabric::Topology topology_ = ::ttnn::ccl::get_usable_topology(input_tensor, topology, cluster_axis);

    auto operation_attributes = OperationType::operation_attributes_t(
        dim,
        padding_left,
        padding_right,
        padding_mode,
        cluster_axis,
        h_neighbor_semaphore,
        w_neighbor_semaphore,
        barrier_semaphore,
        num_preferred_links.value_or(1),
        memory_config.value_or(input_tensor.memory_config()),
        topology_,
        num_devices,
        pad_dim2,
        pad2_left,
        pad2_right,
        pad2_cluster_axis,
        pad2_num_links.value_or(0),
        persistent_output_buffer.has_value(),
        logical_h,
        t_front_pad,
        logical_w,
        runtime_shape);

    auto tensor_args =
        OperationType::tensor_args_t{.input_tensor = input_tensor, .preallocated_output = persistent_output_buffer};

    return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
}

}  // namespace ttnn::prim

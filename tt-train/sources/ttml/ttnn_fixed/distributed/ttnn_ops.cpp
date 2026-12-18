// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn_ops.hpp"

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/fabric/fabric_types.hpp>
#include <tt-metalium/experimental/fabric/mesh_graph.hpp>
#include <tt-umd-workload/cluster.hpp>

#include "autograd/auto_context.hpp"
#include "core/compute_kernel_config.hpp"
#include "core/distributed/socket_manager.hpp"
#include "core/tt_tensor_utils.hpp"
#include "metal/ops/all_gather_minimal_matmul_outer_dim_async/all_gather_minimal_matmul_outer_dim_async.hpp"
#include "metal/ops/minimal_matmul_row_reduce_scatter_async/minimal_matmul_row_reduce_scatter_async.hpp"
#include "tt-metalium/experimental/fabric/fabric.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/operations/ccl/common/host/moe_utils.hpp"
#include "ttnn/operations/ccl/mesh_partition/mesh_partition.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/creation/creation.hpp"
#include "ttnn/operations/experimental/ccl/all_gather_async/all_gather_async.hpp"
#include "ttnn/operations/experimental/ccl/all_gather_minimal_matmul_async/all_gather_minimal_matmul_async.hpp"
#include "ttnn/operations/experimental/ccl/all_reduce_async/all_reduce_async.hpp"
#include "ttnn/operations/experimental/ccl/reduce_scatter_minimal_async/reduce_scatter_minimal_async.hpp"
#include "ttnn/operations/reduction/generic/generic_reductions.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttml::ttnn_fixed::distributed {

namespace {

// Convert FabricConfig to FabricType (local implementation to avoid internal header dependency)
tt::tt_fabric::FabricType get_fabric_type_from_config(tt::tt_fabric::FabricConfig fabric_config) {
    switch (fabric_config) {
        case tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_X: return tt::tt_fabric::FabricType::TORUS_X;
        case tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_Y: return tt::tt_fabric::FabricType::TORUS_Y;
        case tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_XY: return tt::tt_fabric::FabricType::TORUS_XY;
        default: return tt::tt_fabric::FabricType::MESH;
    }
}

// Helper function to determine if a cluster axis is a ring (has wraparound connections)
// cluster_axis: 0 = Y axis (rows, N-S direction), 1 = X axis (columns, E-W direction)
bool is_cluster_axis_ring(const ttnn::distributed::MeshDevice& mesh_device, uint32_t cluster_axis) {
    auto fabric_config = tt::tt_fabric::GetFabricConfig(mesh_device);
    auto fabric_type = get_fabric_type_from_config(fabric_config);

    if (cluster_axis == 0) {
        // Y axis (rows) - check for TORUS_Y
        return tt::tt_fabric::has_flag(fabric_type, tt::tt_fabric::FabricType::TORUS_Y);
    } else if (cluster_axis == 1) {
        // X axis (columns) - check for TORUS_X
        return tt::tt_fabric::has_flag(fabric_type, tt::tt_fabric::FabricType::TORUS_X);
    }
    return false;
}

// Get the appropriate CCL topology based on cluster axis ring status
// The options are Linear, Ring, based on where the fabric was initialized with
// wrap around connections along the axis.
ttnn::ccl::Topology get_topology(const std::optional<uint32_t>& cluster_axis) {
    const auto& mesh_device = ttml::autograd::ctx().get_device();
    if (!cluster_axis.has_value()) {
        const auto& mesh_shape = mesh_device.shape();

        TT_FATAL(
            mesh_shape.is_line_topology(),
            "cluster_axis must be specified for non-line mesh topologies. "
            "Mesh shape {} has multiple non-trivial dimensions.",
            mesh_shape);

        // Find the only non-trivial axis (dimension > 1)
        for (size_t i = 0; i < mesh_shape.dims(); ++i) {
            if (mesh_shape[i] > 1) {
                return is_cluster_axis_ring(mesh_device, i) ? ttnn::ccl::Topology::Ring : ttnn::ccl::Topology::Linear;
            }
        }
        // All dimensions are 1 (single device case) - use Linear
        return ttnn::ccl::Topology::Linear;
    }

    // cluster_axis is specified - check if that axis has ring connectivity
    return is_cluster_axis_ring(mesh_device, cluster_axis.value()) ? ttnn::ccl::Topology::Ring
                                                                   : ttnn::ccl::Topology::Linear;
}

// The given axis, or the only axis of a line mesh with more than one device.
std::optional<uint32_t> axis_or_the_only_one(const std::optional<uint32_t> cluster_axis) {
    if (cluster_axis.has_value()) {
        return cluster_axis;
    }
    const auto& mesh_shape = ttml::autograd::ctx().get_device().shape();
    TT_FATAL(
        mesh_shape.is_line_topology(),
        "cluster_axis must be specified for non-line mesh topologies. Mesh shape {} has multiple non-trivial "
        "dimensions.",
        mesh_shape);
    std::optional<uint32_t> axis;
    for (size_t i = 0; i < mesh_shape.dims(); ++i) {
        if (mesh_shape[i] > 1) {
            axis = static_cast<uint32_t>(i);
        }
    }
    return axis;
}

// all_gather_minimal_matmul_outer_dim_async on `axis`, with the axis' links, topology and semaphores and the matmul
// kernel config. `buffer` is the gather buffer of this call.
ttnn::Tensor outer_dim_gather_matmul(
    const ttnn::Tensor& input,
    const ttnn::Tensor& gathered,
    const ttnn::Tensor& buffer,
    const uint32_t axis,
    const bool transpose_b,
    const bool gather_in0 = false,
    const bool copy_local_stripe = false) {
    auto* mesh_device = &ttml::autograd::ctx().get_device();
    const uint32_t num_links = ttnn::operations::ccl::common::get_num_links(*mesh_device, /* cluster_axis */ axis);
    // A ring of 2 has the same neighbour in both directions, which the op only takes as a line.
    const auto topology = mesh_device->shape()[axis] > 2U ? get_topology(axis) : ttnn::ccl::Topology::Linear;
    return ttml::metal::all_gather_minimal_matmul_outer_dim_async(
        input,
        gathered,
        buffer,
        ttml::autograd::ctx().get_ccl_resources(axis).get_all_gather_matmul_semaphores(axis),
        axis,
        topology,
        /* config */ std::nullopt,
        /* memory_config */ std::nullopt,
        /* dtype */ std::nullopt,
        /* compute_kernel_config */ core::ComputeKernelConfig::matmul(),
        num_links,
        transpose_b,
        gather_in0,
        copy_local_stripe);
}

}  // namespace

ttnn::Tensor all_gather(const ttnn::Tensor& tensor, const int dim, const std::optional<uint32_t> cluster_axis) {
    auto* mesh_device = &ttml::autograd::ctx().get_device();
    auto num_devices = mesh_device->num_devices();
    if (num_devices == 1U) {
        throw std::logic_error("All gather should not be called for a single device case");
    }
    auto& ccl_resources = ttml::autograd::ctx().get_ccl_resources(cluster_axis);
    uint32_t num_links = ttnn::operations::ccl::common::get_num_links(*mesh_device, /* cluster_axis */ cluster_axis);

    // Determine topology based on cluster axis configuration (Ring if torus, Linear otherwise)
    auto topology = get_topology(cluster_axis);

    // Use cluster_axis overload for 2D mesh
    // Note: Pass topology (not hardcoded Ring) - Ring only works with proper TORUS fabric config
    return ttnn::experimental::all_gather_async(
        tensor,
        /* persistent_output_buffer */ std::nullopt,
        dim,
        ccl_resources.get_all_gather_semaphore(),
        num_links,
        /* memory_config */ std::nullopt,
        topology,
        /* subdevice_id */ std::nullopt,
        cluster_axis,
        /* use_optimal_ccl_for_llama */ false,
        /* barrier_semaphore */ ccl_resources.get_barrier_semaphore());
}

ttnn::Tensor all_gather_matmul(
    const ttnn::Tensor& input,
    const ttnn::Tensor& gathered,
    const std::optional<uint32_t> cluster_axis,
    const int32_t dim,
    const bool transpose_b) {
    TT_FATAL(
        dim == -2 || dim == -1, "All gather matmul gathers along dim -2 or -1 of the gathered tensor, got {}", dim);
    auto* mesh_device = &ttml::autograd::ctx().get_device();
    const auto axis = axis_or_the_only_one(cluster_axis);
    if (!axis.has_value()) {
        throw std::logic_error("All gather matmul should not be called for a single device case");
    }
    const uint32_t ring_size = mesh_device->shape()[axis.value()];

    auto& ccl_resources = ttml::autograd::ctx().get_ccl_resources(axis);

    const auto& stripe_shape = gathered.logical_shape();
    TT_FATAL(stripe_shape.rank() >= 2U, "All gather matmul needs a gathered tensor of rank >= 2");
    ttnn::Shape gathered_shape(stripe_shape);
    gathered_shape[dim] *= ring_size;

    // The stripes run along the dim the product contracts when `gathered` is held as its transpose and sharded along
    // its last dim, or held as it is and sharded along dim -2. Otherwise they run along the result's last dim.
    const bool contracted = transpose_b ? dim == -1 : dim == -2;
    if (contracted) {
        // ttnn's fused op gathers such stripes when it is told to gather its second operand (gather_in1). That mode
        // runs the untransposed core grid only: the matmul leaves the grid's last column to the fabric muxes. Its K
        // blocks have to divide the stripe. Its gather buffer is laid out as the transpose of the second operand,
        // however `gathered` holds it. Sub-blocks of 2 x 2 fit the rows a core gets for any even count: a taller one
        // wastes work when it does not divide them.
        const uint32_t num_links = ttnn::operations::ccl::common::get_num_links(*mesh_device, /* cluster_axis */ axis);
        // A ring of 2 has the same neighbour in both directions, which the op only takes as a line.
        const auto topology = ring_size > 2U ? get_topology(axis) : ttnn::ccl::Topology::Linear;
        const uint32_t stripe_width = stripe_shape[dim];
        TT_FATAL(
            stripe_width > 0U && stripe_width % tt::constants::TILE_WIDTH == 0U,
            "All gather matmul needs stripes of whole tiles along dim {}, got {} elements",
            dim,
            stripe_width);
        ttnn::Shape buffer_shape(gathered_shape);
        if (!transpose_b) {
            std::swap(buffer_shape[-2], buffer_shape[-1]);
        }
        const uint32_t stripe_tiles = stripe_width / tt::constants::TILE_WIDTH;
        uint32_t k_block_tiles = std::min<uint32_t>(8U, stripe_tiles);
        while (stripe_tiles % k_block_tiles != 0U) {
            --k_block_tiles;
        }
        const auto grid = mesh_device->compute_with_storage_grid_size();
        const ttnn::experimental::prim::MinimalMatmulConfig config{
            /* M_block_size */ 8U,
            k_block_tiles,
            /* N_block_size */ 8U,
            /* subblock_h */ 2U,
            /* subblock_w */ 2U,
            tt::tt_metal::CoreCoord(grid.x - 1U, grid.y)};
        return ttnn::all_gather_minimal_matmul_async(
                   input,
                   gathered,
                   /* bias_tensor */ std::nullopt,
                   /* scalar */ std::nullopt,
                   /* addcmul_input_tensor1 */ std::nullopt,
                   /* addcmul_input_tensor2 */ std::nullopt,
                   /* fused_activation */ std::nullopt,
                   config,
                   ccl_resources.get_all_gather_semaphore(),
                   topology,
                   /* memory_config */ std::nullopt,
                   /* dtype */ std::nullopt,
                   core::ComputeKernelConfig::matmul(),
                   ccl_resources.get_all_gather_matmul_buffer(buffer_shape, axis.value()),
                   num_links,
                   axis,
                   /* barrier_semaphore */ ccl_resources.get_barrier_semaphore(),
                   /* force_transpose */ false,
                   /* num_workers_per_link */ std::max<uint32_t>(1U, static_cast<uint32_t>(grid.y) / num_links),
                   /* num_buffers_per_channel */ 24U,
                   /* chunks */ 1,
                   /* dim */ -1,
                   /* fsdp_cluster_axis */ std::nullopt,
                   /* fsdp_multi_device_global_semaphore */ {},
                   /* persistent_weight_buffer */ std::nullopt,
                   /* fsdp_topology */ std::nullopt,
                   /* fuse_swiglu */ false,
                   /* chunk_sizes */ {},
                   /* transpose_core_grid */ false,
                   /* use_mcast */ false,
                   /* gather_in1 */ true,
                   transpose_b)
            .at(0);
    }

    return outer_dim_gather_matmul(
        input,
        gathered,
        ccl_resources.get_all_gather_matmul_buffer(gathered_shape, axis.value()),
        axis.value(),
        transpose_b);
}

ttnn::Tensor all_reduce(const ttnn::Tensor& tensor, const std::optional<uint32_t> cluster_axis) {
    auto* mesh_device = &ttml::autograd::ctx().get_device();
    auto num_devices = mesh_device->num_devices();
    if (num_devices == 1U) {
        throw std::logic_error("All reduce should not be called for a single device case");
    }

    auto shape = tensor.logical_shape();
    if (shape.rank() != 4U) {
        throw std::logic_error("All reduce supports only 4D tensors");
    }

    auto& ccl_resources = ttml::autograd::ctx().get_ccl_resources(cluster_axis);
    auto all_reduce_barrier_semaphores = ccl_resources.get_all_reduce_barrier_semaphores();
    auto all_gather_semaphores = ccl_resources.get_all_gather_semaphore();
    auto reduce_scatter_semaphores = ccl_resources.get_reduce_scatter_semaphores();

    uint32_t num_links = ttnn::operations::ccl::common::get_num_links(*mesh_device, /* cluster_axis */ cluster_axis);

    // Determine topology based on cluster axis configuration (Ring if torus, Linear otherwise)
    auto topology = get_topology(cluster_axis);

    if (cluster_axis.has_value()) {
        // Use cluster_axis overload for 2D mesh
        // Note: Pass topology (not hardcoded Ring) - Ring only works with proper TORUS fabric config
        return ttnn::experimental::all_reduce_async(
            tensor,
            cluster_axis,
            *mesh_device,
            all_reduce_barrier_semaphores,
            reduce_scatter_semaphores,
            all_gather_semaphores,
            reduction_common::ReduceType::Sum,
            /* memory_config */ std::nullopt,
            topology,
            std::optional<size_t>(num_links),
            /* worker_subdevice_id_opt */ std::nullopt);
    } else {
        // Use original overload for 1D mesh
        return ttnn::experimental::all_reduce_async(
            tensor,
            num_devices,
            all_reduce_barrier_semaphores,
            reduce_scatter_semaphores,
            all_gather_semaphores,
            reduction_common::ReduceType::Sum,
            /* memory_config */ std::nullopt,
            topology,
            /* num_preferred_links */ num_links);
    }
}

ttnn::Tensor reduce_scatter(const ttnn::Tensor& tensor, const int dim, const std::optional<uint32_t> cluster_axis) {
    auto& ccl_resources = ttml::autograd::ctx().get_ccl_resources(cluster_axis);
    auto& mesh_device = ttml::autograd::ctx().get_device();
    uint32_t num_links = ttnn::operations::ccl::common::get_num_links(mesh_device, /* cluster_axis */ cluster_axis);

    // Determine topology based on cluster axis configuration (Ring if torus, Linear otherwise)
    auto topology = get_topology(cluster_axis);

    // Note: Pass topology (not hardcoded Ring) - Ring only works with proper TORUS fabric config
    return ttnn::experimental::reduce_scatter_minimal_async(
        tensor,
        /* persistent_output_buffers */ std::nullopt,
        dim,
        ccl_resources.get_reduce_scatter_semaphores(),
        ccl_resources.get_barrier_semaphore(),
        num_links,
        /* memory_config */ std::nullopt,
        /* intermediate_memory_config */ std::nullopt,
        topology,
        /* subdevice_id */ std::nullopt,
        /* cluster_axis */ cluster_axis);
}

uint32_t cluster_axis_size(const std::optional<uint32_t> cluster_axis) {
    const auto axis = axis_or_the_only_one(cluster_axis);
    return axis.has_value() ? ttml::autograd::ctx().get_device().shape()[axis.value()] : 0U;
}

bool supports_matmul_reduce_scatter(const uint32_t M, const uint32_t N, const std::optional<uint32_t> cluster_axis) {
    const auto axis = axis_or_the_only_one(cluster_axis);
    if (!axis.has_value()) {
        return false;
    }
    const auto& mesh_device = ttml::autograd::ctx().get_device();
    const uint32_t ring_size = mesh_device.shape()[axis.value()];
    // Two devices are each other's only neighbour; more have to be wired as a ring.
    const bool ring = ring_size == 2U || (ring_size > 2U && is_cluster_axis_ring(mesh_device, axis.value()));
    return ring && M % (ring_size * tt::constants::TILE_HEIGHT) == 0U && N % tt::constants::TILE_WIDTH == 0U;
}

ttnn::Tensor matmul_reduce_scatter(
    const ttnn::Tensor& input,
    const ttnn::Tensor& weight,
    const std::optional<uint32_t> cluster_axis,
    const bool transpose_a,
    const bool transpose_b) {
    const auto axis = axis_or_the_only_one(cluster_axis);
    TT_FATAL(axis.has_value(), "Matmul reduce scatter should not be called for a single device case");
    auto& ccl_resources = ttml::autograd::ctx().get_ccl_resources(axis);
    // The buffer holds the whole product: the rows of every batch entry of `input` (its dims before the last two).
    const uint32_t product_rows =
        transpose_a ? input.logical_shape()[-1] : input.logical_volume() / input.logical_shape()[-1];
    const ttnn::Shape product_shape({1U, 1U, product_rows, weight.logical_shape()[transpose_b ? -2 : -1]});
    return ttml::metal::minimal_matmul_row_reduce_scatter_async(
        input,
        weight,
        ccl_resources.get_matmul_reduce_scatter_buffer(product_shape, axis.value()),
        ccl_resources.get_matmul_reduce_scatter_semaphores(axis.value()),
        axis,
        /* num_links: every link of the axis the matmul grid has room for */ std::nullopt,
        /* config */ std::nullopt,
        /* memory_config */ std::nullopt,
        /* dtype */ std::nullopt,
        core::ComputeKernelConfig::matmul(),
        transpose_a,
        transpose_b);
}

ttnn::Tensor all_gather_rows_matmul(
    const ttnn::Tensor& gathered,
    const ttnn::Tensor& weight,
    const std::optional<uint32_t> cluster_axis,
    const bool transpose_b,
    std::shared_ptr<const ttnn::Tensor>* whole) {
    const auto axis = axis_or_the_only_one(cluster_axis);
    TT_FATAL(axis.has_value(), "All gather rows matmul should not be called for a single device case");

    ttnn::Shape whole_shape(gathered.logical_shape());
    whole_shape[-2] *= ttml::autograd::ctx().get_device().shape()[axis.value()];

    const auto buffer =
        ttml::autograd::ctx().get_ccl_resources(axis).lend_all_gather_rows_buffer(whole_shape, axis.value());
    if (whole != nullptr) {
        *whole = buffer;
    }
    return outer_dim_gather_matmul(
        /* input: the second operand */ weight,
        /* gathered: the first operand */ gathered,
        *buffer,
        axis.value(),
        transpose_b,
        /* gather_in0 */ true,
        /* copy_local_stripe */ whole != nullptr);
}

ttnn::Tensor mesh_partition(const ttnn::Tensor& tensor, const int dim, const std::optional<uint32_t> cluster_axis) {
    // Works around https://github.com/tenstorrent/tt-metal/issues/64626: ttnn::mesh_partition gives every device but
    // the first the wrong elements when a device's share of a TILE tensor ends inside a tile, so such shares are cut in
    // ROW_MAJOR. Remove this once the issue is fixed.
    const auto& shape = tensor.logical_shape();
    const int rank = static_cast<int>(shape.rank());
    const int normalized_dim = dim < 0 ? dim + rank : dim;
    TT_FATAL(
        tensor.device() != nullptr,
        "mesh_partition needs a tensor allocated on a device mesh (got a host or deallocated tensor)");
    const auto mesh_shape = tensor.device()->shape();
    const uint32_t parts = cluster_axis.has_value() ? mesh_shape[*cluster_axis] : mesh_shape.mesh_size();
    const bool in_tile_dims = normalized_dim >= rank - 2 && normalized_dim < rank;
    const uint32_t tile_extent = normalized_dim == rank - 1 ? tt::constants::TILE_WIDTH : tt::constants::TILE_HEIGHT;
    if (tensor.layout() != ttnn::Layout::TILE || parts == 1 || !in_tile_dims ||
        (shape[normalized_dim] / parts) % tile_extent == 0) {
        return ttnn::mesh_partition(tensor, dim, cluster_axis, /* memory_config */ std::nullopt);
    }
    // A block float would need a round trip through BFLOAT16, which can change its values.
    TT_FATAL(
        !tt::tt_metal::is_block_float(tensor.dtype()),
        "mesh_partition cuts a share that ends inside a tile in ROW_MAJOR, which cannot hold {}",
        tensor.dtype());
    return ttnn::to_layout(
        ttnn::mesh_partition(
            ttnn::to_layout(tensor, ttnn::Layout::ROW_MAJOR), dim, cluster_axis, /* memory_config */ std::nullopt),
        ttnn::Layout::TILE);
}

ttnn::Tensor ring_shift(
    const ttnn::Tensor& tensor, const std::optional<uint32_t> cluster_axis, const RingShiftDirection direction) {
    auto& ctx = ttml::autograd::ctx();
    auto& socket_manager = ctx.get_socket_manager();
    auto distributed_ctx = ctx.get_distributed_context();
    auto mesh_device_ptr = ctx.get_device_ptr();
    const auto mesh_shape = mesh_device_ptr->shape();

    TT_FATAL(
        (cluster_axis.has_value() && cluster_axis.value() < mesh_shape.dims() && cluster_axis.value() >= 0) ||
            (!cluster_axis.has_value() &&
             (tt::tt_fabric::GetFabricConfig(*mesh_device_ptr) == tt::tt_fabric::FabricConfig::FABRIC_1D ||
              tt::tt_fabric::GetFabricConfig(*mesh_device_ptr) == tt::tt_fabric::FabricConfig::FABRIC_1D_RING)),
        "cluster_axis must be either >= 0 and < {} for 2D mesh or nullopt for 1D mesh and linear topology",
        mesh_shape.dims());

    const uint32_t cluster_axis_value = cluster_axis.has_value() ? cluster_axis.value() : 0;
    const uint32_t ring_size = mesh_shape[cluster_axis_value];
    if (ring_size == 1U) {
        return tensor;
    }
    TT_FATAL(ring_size % 2 == 0, "ring_shift requires an even number of devices in the ring, got {}", ring_size);
    // ring_shift requires tensors of the same page size (see #64664).
    TT_FATAL(
        tensor.layout() == ttnn::Layout::TILE &&
            (tensor.dtype() == ttnn::DataType::BFLOAT16 || tensor.dtype() == ttnn::DataType::FLOAT32),
        "ring_shift requires TILE bf16/fp32 tensors");

    // Every device sends once per shift. A device without the tensor would not, and the neighbour receiving from it
    // would wait forever.
    TT_FATAL(tensor.device() == mesh_device_ptr.get(), "ring_shift requires a tensor on the context's mesh device");
    TT_FATAL(
        tensor.device_storage().is_uniform_storage(),
        "ring_shift requires a tensor on every device of the {} mesh, got one on {} devices",
        mesh_shape,
        tensor.device_storage().get_coords().size());

    // The direct sends below lay the data out as in `tensor`, so the output is allocated from its exact spec.
    auto output_tensor = ttnn::create_device_tensor(tensor.tensor_spec(), tensor.device(), tensor.tensor_topology());

    const uint32_t num_devices = mesh_shape.mesh_size();

    // Build connections for even->odd and odd->even transfers separately, so that in each phase a device either
    // sends or receives.
    const auto send_recv_core = tt::tt_metal::CoreCoord(0, 0);
    std::vector<tt::tt_metal::distributed::SocketConnection> even_to_odd_connections;
    std::vector<tt::tt_metal::distributed::SocketConnection> odd_to_even_connections;
    even_to_odd_connections.reserve(num_devices / 2);
    odd_to_even_connections.reserve(num_devices / 2);

    const bool forward = (direction == RingShiftDirection::Forward);
    for (const auto& sender_coord : ttnn::MeshCoordinateRange(mesh_shape)) {
        const uint32_t idx = sender_coord[cluster_axis_value];
        const uint32_t target_idx = forward ? (idx + 1) % ring_size : (idx + ring_size - 1) % ring_size;

        tt::tt_fabric::MeshCoordinate recv_coord = sender_coord;
        recv_coord[cluster_axis_value] = target_idx;

        auto& target_connections = (idx % 2U == 0U) ? even_to_odd_connections : odd_to_even_connections;
        target_connections.emplace_back(
            tt::tt_metal::distributed::MeshCoreCoord{sender_coord, send_recv_core},
            tt::tt_metal::distributed::MeshCoreCoord{recv_coord, send_recv_core});
    }

    // For intra-mesh, we use same distributed context and rank (same host)
    const core::distributed::InterHostParameters inter_host_params{distributed_ctx, distributed_ctx->rank()};
    using core::distributed::IntraMeshTransport;

    // Direct sockets: a send writes straight into its peer's output tensor.
    // No host sync needed: the two-phase exchange below is deadlock-free.
    // Phase 1: Even positions send, odd positions receive
    const core::distributed::IntraMeshParameters even_to_odd_params{
        even_to_odd_connections, IntraMeshTransport::Direct};
    socket_manager.send(tensor, inter_host_params, even_to_odd_params);
    output_tensor = socket_manager.recv(output_tensor, inter_host_params, even_to_odd_params);

    // Phase 2: Odd positions send, even positions receive
    const core::distributed::IntraMeshParameters odd_to_even_params{
        odd_to_even_connections, IntraMeshTransport::Direct};
    socket_manager.send(tensor, inter_host_params, odd_to_even_params);
    output_tensor = socket_manager.recv(output_tensor, inter_host_params, odd_to_even_params);

    return output_tensor;
}

}  // namespace ttml::ttnn_fixed::distributed

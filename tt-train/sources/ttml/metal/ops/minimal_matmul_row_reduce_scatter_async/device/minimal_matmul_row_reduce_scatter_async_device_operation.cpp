// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "minimal_matmul_row_reduce_scatter_async_device_operation.hpp"

#include <algorithm>
#include <string_view>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <utility>
#include <vector>

#include "metal/common/tensor_validation.hpp"
#include "ttnn/mesh_device_operation_utils.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/common/host/ccl_topology_utils.hpp"
#include "ttnn/operations/ccl/common/host/mesh_ring_plan.hpp"
#include "ttnn/operations/ccl/common/host/moe_utils.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

using namespace tt::constants;
using namespace tt::tt_metal;

namespace {
constexpr std::string_view kOp = "minimal_matmul_row_reduce_scatter_async";
}  // namespace

namespace ttml::metal::ops::minimal_matmul_row_reduce_scatter_async {
namespace {
void check_leading_dims_are_one(const ttnn::Shape& shape, std::string_view name) {
    for (int i = 0; i < static_cast<int>(shape.rank()) - 2; ++i) {
        TT_FATAL(
            shape[i] == 1,
            "{}: every dim of {} before the last two must be 1, but dim {} is {} (shape {}).",
            kOp,
            name,
            i,
            shape[i],
            shape);
    }
}

// The factory and the kernels count in 32x32 tiles of 2048 bytes.
void check_default_tile(const ttnn::Tensor& tensor, std::string_view name) {
    const auto& tile = tensor.tensor_spec().tile();
    TT_FATAL(
        tile.get_height() == TILE_HEIGHT && tile.get_width() == TILE_WIDTH,
        "{}: {} must use the default {}x{} tile, got {}x{}",
        kOp,
        name,
        TILE_HEIGHT,
        TILE_WIDTH,
        tile.get_height(),
        tile.get_width());
}

// A program runs on the devices the tensors are stored on, and a ring works only if each of its devices runs one: a
// device left out would keep its neighbours waiting. Devices of another host are that host's to check.
void check_programs_cover_their_rings(
    const MinimalMatmulRowReduceScatterAsyncInputs& tensor_args, uint32_t cluster_axis, uint32_t ring_size) {
    namespace utils = ttnn::device_operation::mesh_device_operation_utils;
    if (utils::all_tensors_have_uniform_storage(tensor_args)) {
        return;  // the programs run on the whole mesh
    }
    auto* device = tensor_args.input_tensor.device();
    const std::vector<ttnn::MeshCoordinate> coords = utils::extract_tensor_coordinates(tensor_args, device);
    const ttnn::MeshCoordinateRange local_devices = device->get_view().get_local_mesh_coord_range();
    const auto stored_on = [](const auto& stored, const ttnn::MeshCoordinate& coord) {
        return std::find(stored.begin(), stored.end(), coord) != stored.end();
    };
    for (const auto& coord : coords) {
        for (const ttnn::Tensor* tensor :
             {&tensor_args.input_tensor, &tensor_args.weight_tensor, &tensor_args.persistent_buffer}) {
            TT_FATAL(
                stored_on(tensor->device_storage().get_coords(), coord),
                "{}: input, weight and persistent_buffer must be on the same devices, but device {} lacks one of them",
                kOp,
                coord);
        }
        for (uint32_t ring_index = 0; ring_index < ring_size; ++ring_index) {
            ttnn::MeshCoordinate peer = coord;
            peer[cluster_axis] = ring_index;
            TT_FATAL(
                !local_devices.contains(peer) || stored_on(coords, peer),
                "{}: the tensors are on device {} but not on device {} of the same ring along mesh axis {}",
                kOp,
                coord,
                peer,
                cluster_axis);
        }
    }
}

void validate_config(
    const MinimalMatmulConfig& cfg, const ttnn::CoreCoord& device_grid, const ttnn::DeviceComputeKernelConfig& ckc) {
    TT_FATAL(
        cfg.M_block_size > 0 && cfg.K_block_size > 0 && cfg.N_block_size > 0,
        "Block sizes must be > 0, got M_block_size={}, K_block_size={}, N_block_size={}.",
        cfg.M_block_size,
        cfg.K_block_size,
        cfg.N_block_size);
    TT_FATAL(
        cfg.subblock_h > 0 && cfg.subblock_w > 0,
        "Subblock sizes must be > 0, got subblock_h={}, subblock_w={}.",
        cfg.subblock_h,
        cfg.subblock_w);
    TT_FATAL(
        cfg.M_block_size % cfg.subblock_h == 0,
        "M_block_size ({}) must be divisible by subblock_h ({}).",
        cfg.M_block_size,
        cfg.subblock_h);
    TT_FATAL(
        cfg.N_block_size % cfg.subblock_w == 0,
        "N_block_size ({}) must be divisible by subblock_w ({}).",
        cfg.N_block_size,
        cfg.subblock_w);
    TT_FATAL(
        cfg.compute_with_storage_grid_size.x >= 2 && cfg.compute_with_storage_grid_size.y >= 2,
        "compute_with_storage_grid_size must be at least 2x2, got {}x{}.",
        cfg.compute_with_storage_grid_size.x,
        cfg.compute_with_storage_grid_size.y);
    TT_FATAL(
        cfg.compute_with_storage_grid_size.x <= device_grid.x && cfg.compute_with_storage_grid_size.y <= device_grid.y,
        "compute_with_storage_grid_size ({}x{}) must fit in the device grid ({}x{}).",
        cfg.compute_with_storage_grid_size.x,
        cfg.compute_with_storage_grid_size.y,
        device_grid.x,
        device_grid.y);
    TT_FATAL(
        cfg.subblock_h * cfg.subblock_w <= get_dest_reg_count(ckc),
        "Subblock {}x{} needs {} destination registers, but this compute_kernel_config has {}. Use a smaller "
        "subblock_h or subblock_w.",
        cfg.subblock_h,
        cfg.subblock_w,
        cfg.subblock_h * cfg.subblock_w,
        get_dest_reg_count(ckc));
}

// A transposed operand's label, with its last two dims swapped.
TensorTopology swap_last_two_dims(const ttnn::Tensor& tensor) {
    using Shard = tt::tt_metal::distributed::MeshMapperConfig::Shard;
    const TensorTopology& label = tensor.tensor_topology();
    const auto rank = static_cast<uint32_t>(tensor.logical_shape().rank());
    auto placements = label.placements();
    for (auto& placement : placements) {
        if (ttnn::operations::ccl::common::placement_shards_tensor_dim(placement, rank - 1, rank)) {
            placement = Shard{static_cast<int>(rank) - 2};
        } else if (ttnn::operations::ccl::common::placement_shards_tensor_dim(placement, rank - 2, rank)) {
            placement = Shard{static_cast<int>(rank) - 1};
        }
    }
    return TensorTopology(label.distribution_shape(), std::move(placements), label.mesh_coords());
}
}  // namespace

MinimalMatmulRowReduceScatterAsyncDeviceOperation::program_factory_t
MinimalMatmulRowReduceScatterAsyncDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return MinimalMatmulRowReduceScatterAsyncProgramFactory{};
}

// What the program hash does not cover: where the tensors and the semaphores are.
void MinimalMatmulRowReduceScatterAsyncDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
    const auto& x = tensor_args.input_tensor;
    const auto& w = tensor_args.weight_tensor;
    const auto& buffer = tensor_args.persistent_buffer;
    const DeviceTensorRequirements req{
        .dtypes = {DataType::BFLOAT16}, .memory_layout = std::nullopt, .buffer_type = BufferType::DRAM};
    check_device_tensor(x, kOp, "input", req);
    check_device_tensor(w, kOp, "weight", req);
    check_device_tensor(
        buffer,
        kOp,
        "persistent_buffer",
        {.dtypes = {DataType::BFLOAT16},
         .memory_layout = TensorMemoryLayout::INTERLEAVED,
         .buffer_type = BufferType::DRAM});
    check_same_device(w, x, kOp, "weight", "input");
    check_same_device(buffer, x, kOp, "persistent_buffer", "input");
    TT_FATAL(
        buffer.mesh_buffer().address() != x.mesh_buffer().address() &&
            buffer.mesh_buffer().address() != w.mesh_buffer().address(),
        "{}: persistent_buffer must not share a buffer with input or weight",
        kOp);

    TT_FATAL(
        attrs.semaphores.size() == 2,
        "multi_device_global_semaphore must hold 2 semaphores (one per ring direction), got {}",
        attrs.semaphores.size());
    const ttnn::CoreCoord device_grid = x.device()->compute_with_storage_grid_size();
    const ttnn::CoreRange all_cores({0, 0}, {device_grid.x - 1, device_grid.y - 1});
    const auto check_semaphore = [&](const ttnn::GlobalSemaphore& sem, const char* name) {
        TT_FATAL(sem.device() == x.device(), "{}: {} must belong to the input's mesh device", kOp, name);
        TT_FATAL(
            std::get<0>(sem.attribute_values()).contains(all_cores),
            "{}: {} must be created on the whole compute grid {}",
            kOp,
            name,
            all_cores.str());
    };
    for (const auto& sem : attrs.semaphores) {
        check_semaphore(sem, "multi_device_global_semaphore");
    }
    // One counter per direction: the same semaphore twice would let one direction's sums satisfy the other's wait.
    TT_FATAL(
        attrs.semaphores[0].address() != attrs.semaphores[1].address(),
        "{}: multi_device_global_semaphore lists the same semaphore twice",
        kOp);
    if (attrs.barrier_semaphore.has_value()) {
        const auto& barrier = attrs.barrier_semaphore.value();
        check_semaphore(barrier, "barrier_semaphore");
        TT_FATAL(
            barrier.address() != attrs.semaphores[0].address() && barrier.address() != attrs.semaphores[1].address(),
            "{}: barrier_semaphore must not be one of multi_device_global_semaphore",
            kOp);
    }
    TT_FATAL(attrs.cluster_axis.has_value(), "cluster_axis must be set: it names the ring the rows are scattered over");
    check_programs_cover_their_rings(tensor_args, attrs.cluster_axis.value(), attrs.ring_size);
}

void MinimalMatmulRowReduceScatterAsyncDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
    validate_on_program_cache_hit(attrs, tensor_args);
    TT_FATAL(
        !attrs.barrier_semaphore.has_value() || attrs.num_directions == 2 || attrs.ring_size == 2,
        "{}: barrier_semaphore needs both ring directions on a ring of more than 2 devices",
        kOp);
    const auto& x = tensor_args.input_tensor;
    const auto& w = tensor_args.weight_tensor;
    const auto& buffer = tensor_args.persistent_buffer;
    check_default_tile(x, "input");
    check_default_tile(w, "weight");
    check_default_tile(buffer, "persistent_buffer");

    const auto& x_shape = x.logical_shape();
    const auto& w_shape = w.logical_shape();
    const auto& buffer_shape = buffer.logical_shape();
    TT_FATAL(
        x_shape.rank() >= 2 && w_shape.rank() >= 2 && buffer_shape.rank() >= 2,
        "Input, weight and persistent_buffer must have rank >= 2, got ranks {}, {} and {}.",
        x_shape.rank(),
        w_shape.rank(),
        buffer_shape.rank());
    // Leading dims before the last two stack along rows as stored: along M, or along K (transpose_a for input,
    // !transpose_b for weight). Per-entry K must be whole tiles unless both operands share the same K batch layout.
    auto batch_entries = [](const ttnn::Shape& shape) {
        uint32_t n = 1;
        for (int i = 0; i < static_cast<int>(shape.rank()) - 2; ++i) {
            n *= shape[i];
        }
        return n;
    };
    const uint32_t entries = batch_entries(x_shape);
    const uint32_t w_entries = batch_entries(w_shape);
    const bool matched_k_batches =
        attrs.transpose_a && !attrs.transpose_b && entries == w_entries && x_shape[-2] == w_shape[-2];
    if (!matched_k_batches) {
        TT_FATAL(
            !attrs.transpose_a || entries == 1 || x_shape[-2] % TILE_HEIGHT == 0,
            "{}: with transpose_a the input's batch entries stack along K, so K of one entry ({}) must be a multiple "
            "of {}",
            kOp,
            x_shape[-2],
            TILE_HEIGHT);
    }
    if (attrs.transpose_b) {
        check_leading_dims_are_one(w_shape, "weight");
    } else if (!matched_k_batches) {
        TT_FATAL(
            w_entries == 1 || w_shape[-2] % TILE_HEIGHT == 0,
            "{}: the weight's batch entries stack along K, so K of one entry ({}) must be a multiple of {}",
            kOp,
            w_shape[-2],
            TILE_HEIGHT);
    }
    check_leading_dims_are_one(buffer_shape, "persistent_buffer");
    // The factory takes the tile counts from the padded shapes.
    check_tile_padding(x, kOp, "input");
    check_tile_padding(w, kOp, "weight");
    check_tile_padding(buffer, kOp, "persistent_buffer");

    // The first operand is stored [M, K], or [K, M] with transpose_a; the second [K, N], or [N, K] with transpose_b.
    const int n_dim = attrs.transpose_b ? -2 : -1;
    const uint32_t M = x_shape[attrs.transpose_a ? -1 : -2];
    const uint32_t K = attrs.transpose_a ? entries * x_shape[-2] : x_shape[-1];
    const uint32_t K_w = attrs.transpose_b ? w_shape[-1] : w_entries * w_shape[-2];
    const uint32_t N = w_shape[n_dim];
    TT_FATAL(
        K == K_w,
        "inner dimensions must match: input K={} vs weight K={} (transpose_a={}, transpose_b={})",
        K,
        K_w,
        attrs.transpose_a,
        attrs.transpose_b);
    TT_FATAL(M > 0 && K > 0 && N > 0, "Matmul dims must be positive, got M={}, K={}, N={}.", M, K, N);

    TT_FATAL(
        attrs.ring_size >= 2,
        "The reduce-scatter needs a ring of at least 2 devices, got ring_size={}.",
        attrs.ring_size);
    TT_FATAL(
        M % (attrs.ring_size * TILE_HEIGHT) == 0,
        "M ({}) must be a multiple of ring_size * {} = {}, so every device keeps a tile-aligned stripe of rows",
        M,
        TILE_HEIGHT,
        attrs.ring_size * TILE_HEIGHT);
    TT_FATAL(N % TILE_WIDTH == 0, "N ({}) must be a multiple of {}", N, TILE_WIDTH);
    // The buffer holds the whole product, the rows of every batch entry: every stripe's running sum passes through
    // each device on its way.
    const uint32_t product_rows = x.logical_volume() / K;
    TT_FATAL(
        buffer_shape[-2] == product_rows && buffer_shape[-1] == N,
        "persistent_buffer must hold the full [M, N] = [{}, {}] product, got [{}, {}]",
        product_rows,
        N,
        buffer_shape[-2],
        buffer_shape[-1]);
    const DataType out_dtype = attrs.output_dtype.value_or(x.dtype());
    TT_FATAL(
        out_dtype == DataType::BFLOAT16 && buffer.dtype() == out_dtype,
        "The running sums travel in the output dtype, which must be BFLOAT16 like persistent_buffer; got output {} "
        "and persistent_buffer {}",
        out_dtype,
        buffer.dtype());
    if (attrs.output_mem_config.has_value()) {
        TT_FATAL(
            attrs.output_mem_config->buffer_type() == BufferType::DRAM,
            "{}: the output must be in DRAM. Got: {}",
            kOp,
            enchantum::to_string(attrs.output_mem_config->buffer_type()));
    }

    const ttnn::CoreCoord device_grid = x.device()->compute_with_storage_grid_size();
    TT_FATAL(attrs.num_links >= 1, "num_links must be >= 1, got {}.", attrs.num_links);
    // The senders run on the sink row's free data movers, one core each.
    const ttnn::CoreCoord matmul_grid =
        attrs.config.has_value() ? attrs.config->compute_with_storage_grid_size : device_grid;
    TT_FATAL(
        attrs.num_directions * attrs.num_links <= matmul_grid.x,
        "num_links={} needs {} fabric senders (one per link and direction) in one row of the matmul grid, which has "
        "{} cores",
        attrs.num_links,
        attrs.num_directions * attrs.num_links,
        matmul_grid.x);
    // Two devices are each other's neighbour both ways and need no wrap-around link.
    TT_FATAL(
        attrs.ring_size == 2 || ttnn::ccl::is_axis_wrap_wired(*x.device(), attrs.cluster_axis.value()),
        "The reduce-scatter runs on a ring, but mesh axis {} has no wrap-around link on this mesh",
        attrs.cluster_axis.value());
    const size_t available_links = ttnn::operations::ccl::common::get_num_links(*x.device(), attrs.cluster_axis);
    TT_FATAL(
        attrs.num_links <= available_links,
        "num_links={} exceeds the {} fabric links available on mesh axis {}",
        attrs.num_links,
        available_links,
        attrs.cluster_axis.value());

    if (attrs.config.has_value()) {
        validate_config(attrs.config.value(), device_grid, attrs.compute_kernel_config);
    }
}

MinimalMatmulRowReduceScatterAsyncDeviceOperation::spec_return_value_t
MinimalMatmulRowReduceScatterAsyncDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
    const auto& x = tensor_args.input_tensor;
    // [.., M / ring_size, N]: each device keeps its own stripe of the summed rows. With transpose_a the batch entries
    // are part of K, so the output has none.
    ttnn::Shape output_shape(x.logical_shape());
    if (attrs.transpose_a) {
        for (int i = 0; i < static_cast<int>(output_shape.rank()) - 2; ++i) {
            output_shape[i] = 1;
        }
    }
    output_shape[-2] = x.logical_shape()[attrs.transpose_a ? -1 : -2] / attrs.ring_size;
    output_shape[-1] = tensor_args.weight_tensor.logical_shape()[attrs.transpose_b ? -2 : -1];
    // Interleaved DRAM unless the caller asks for something else, whatever layout the input has.
    const auto memory_config =
        attrs.output_mem_config.value_or(MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM});
    const auto dtype = attrs.output_dtype.value_or(x.dtype());
    return TensorSpec(output_shape, TensorLayout(dtype, PageConfig(Layout::TILE), memory_config));
}

MinimalMatmulRowReduceScatterAsyncDeviceOperation::tensor_return_value_t
MinimalMatmulRowReduceScatterAsyncDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
    return ttnn::create_device_tensor(compute_output_specs(attrs, tensor_args), tensor_args.input_tensor.device());
}

// The product takes the operands' labels combined, as a plain matmul's output would, a transposed operand's with its
// last two dims swapped. The reduce-scatter sums it over cluster_axis and leaves each device of the ring its stripe of
// the rows.
std::vector<TensorTopology> MinimalMatmulRowReduceScatterAsyncDeviceOperation::compute_output_topologies(
    const operation_attributes_t& attrs, const tensor_args_t& tensor_args) {
    namespace common = ttnn::operations::ccl::common;
    const auto& x = tensor_args.input_tensor;
    const auto& w = tensor_args.weight_tensor;
    const TensorTopology input_label = attrs.transpose_a ? swap_last_two_dims(x) : x.tensor_topology();
    const TensorTopology weight_label = attrs.transpose_b ? swap_last_two_dims(w) : w.tensor_topology();
    TensorTopology product_label =
        common::union_topology({std::cref(input_label), std::cref(weight_label)}, input_label.mesh_coords());
    const auto rank = static_cast<uint32_t>(x.logical_shape().rank());
    std::optional<TensorTopology> output_label = common::reduce_scatter_output_topology(
        product_label, attrs.cluster_axis, x.device()->shape(), rank, static_cast<int32_t>(rank) - 2);
    return {std::move(output_label).value_or(std::move(product_label))};
}
}  // namespace ttml::metal::ops::minimal_matmul_row_reduce_scatter_async

namespace ttnn::prim {
ttnn::Tensor ttml_minimal_matmul_row_reduce_scatter_async(
    const ttnn::Tensor& input_tensor,
    const ttnn::Tensor& weight_tensor,
    const ttnn::Tensor& persistent_buffer,
    const std::vector<ttnn::GlobalSemaphore>& multi_device_global_semaphore,
    std::optional<uint32_t> cluster_axis,
    std::optional<uint32_t> num_links,
    const std::optional<const experimental::prim::MinimalMatmulConfig>& config,
    const std::optional<MemoryConfig>& memory_config,
    std::optional<const DataType> dtype,
    std::optional<ttnn::DeviceComputeKernelConfig> compute_kernel_config,
    bool transpose_a,
    bool transpose_b,
    bool bidirectional,
    const std::optional<ttnn::GlobalSemaphore>& barrier_semaphore) {
    using OperationType =
        ttml::metal::ops::minimal_matmul_row_reduce_scatter_async::MinimalMatmulRowReduceScatterAsyncDeviceOperation;
    // The ring size and the link count below come from the input's mesh and cluster_axis, before validation runs.
    TT_FATAL(
        input_tensor.storage_type() == StorageType::DEVICE && input_tensor.is_allocated(),
        "{}: input must be an allocated device tensor",
        kOp);
    TT_FATAL(cluster_axis.has_value(), "{}: cluster_axis must be set", kOp);
    auto* device = input_tensor.device();
    const uint32_t ring_size = ttnn::ccl::get_topological_dimension(input_tensor, cluster_axis);
    // Two devices have one neighbour each, so there both directions are the same one.
    const uint32_t num_directions = bidirectional && ring_size > 2 ? 2 : 1;
    // By default every link of the axis, as far as one row of the matmul grid has a core for each link's senders.
    uint32_t links = num_links.value_or(0);
    if (!num_links.has_value()) {
        const ttnn::CoreCoord grid =
            config.has_value() ? config->compute_with_storage_grid_size : device->compute_with_storage_grid_size();
        const auto available =
            static_cast<uint32_t>(ttnn::operations::ccl::common::get_num_links(*device, cluster_axis));
        links = std::max<uint32_t>(1, std::min<uint32_t>(available, grid.x / num_directions));
    }
    const auto arch = device->arch();
    auto kernel_config_val = init_device_compute_kernel_config(
        arch, compute_kernel_config, tt::tt_metal::MathFidelity::HiFi2, false, true, true);

    return ttnn::device_operation::launch<OperationType>(
        OperationType::operation_attributes_t{
            .config = config,
            .output_mem_config = memory_config,
            .output_dtype = dtype,
            .compute_kernel_config = kernel_config_val,
            .ring_size = ring_size,
            .cluster_axis = cluster_axis,
            .num_links = links,
            .num_directions = num_directions,
            .semaphores = multi_device_global_semaphore,
            .transpose_a = transpose_a,
            .transpose_b = transpose_b,
            .barrier_semaphore = barrier_semaphore},
        OperationType::tensor_args_t{
            .input_tensor = input_tensor, .weight_tensor = weight_tensor, .persistent_buffer = persistent_buffer});
}
}  // namespace ttnn::prim

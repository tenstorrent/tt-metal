// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "all_reduce_async_device_operation.hpp"
#include "all_reduce_async_device_operation_types.hpp"

#include "ttnn/operations/math.hpp"
#include "ttnn/global_semaphore.hpp"
#include "ttnn/tensor/tensor_utils.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/common/host/ccl_topology_utils.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"  // for roofline calculation

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>

namespace ttnn::experimental::prim {
void AllReduceAsyncDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args.input_tensor;
    const auto& buffer_tensor = tensor_args.buffer_tensor;
    const auto& page_size = input_tensor.mesh_buffer().page_size();

    TT_FATAL(
        (input_tensor.device()->arch() != tt::ARCH::BLACKHOLE) ||
            (input_tensor.memory_config().buffer_type() != BufferType::DRAM),
        "This kernel does not support blackhole dram as it does not use an accessor to get the noc address as needed "
        "by the fabric api");
    TT_FATAL(
        page_size % input_tensor.mesh_buffer().alignment() == 0, "AllReduceAsync currently requires aligned pages");
    TT_FATAL(
        args.ring_size % 2 == 0,
        "AllReduceAsync currently only supports even number of blocks in the reduction kernel.");

    TT_FATAL(input_tensor.storage_type() == StorageType::DEVICE, "Operands to all_reduce need to be on device!");
    TT_FATAL(input_tensor.is_allocated(), "Operands to all_reduce need to be allocated in buffers on device!");

    TT_FATAL(buffer_tensor.storage_type() == StorageType::DEVICE, "Operands to all_reduce need to be on device!");
    TT_FATAL(buffer_tensor.is_allocated(), "Operands to all_reduce need to be allocated in buffers on device!");

    TT_FATAL(
        input_tensor.layout() == Layout::TILE,
        "AllReduceAsync requires TILE layout for input tensor, got {}",
        input_tensor.layout());
    TT_FATAL(
        buffer_tensor.layout() == Layout::TILE,
        "AllReduceAsync requires TILE layout for buffer tensor, got {}",
        buffer_tensor.layout());

    TT_FATAL(args.num_links > 0, "Error, num_links should be more than 0 but has {}", args.num_links);
    TT_FATAL(
        args.num_links <= input_tensor.device()->compute_with_storage_grid_size().y,
        "Worker cores used by links are parallelized over rows");

    TT_FATAL(
        input_tensor.memory_config().memory_layout() == TensorMemoryLayout::WIDTH_SHARDED,
        "Unsupported memory layout for input tensor{}.",
        input_tensor.memory_config().memory_layout());

    TT_FATAL(
        buffer_tensor.memory_config().memory_layout() == TensorMemoryLayout::WIDTH_SHARDED,
        "Unsupported memory layout for buffer tensor {}.",
        buffer_tensor.memory_config().memory_layout());
    TT_FATAL(
        args.output_mem_config.memory_layout() == TensorMemoryLayout::WIDTH_SHARDED,
        "Unsupported memory layout for output tensor {}.",
        args.output_mem_config.memory_layout());

    TT_FATAL(
        buffer_tensor.memory_config().shard_spec()->grid.contains(args.output_mem_config.shard_spec()->grid),
        "The output tensor must reside on a subset of the cores of the buffer tensor");

    const uint32_t input_shard_shape_volume =
        input_tensor.memory_config().shard_spec()->shape[0] * input_tensor.memory_config().shard_spec()->shape[1];
    const uint32_t output_shard_shape_volume =
        args.output_mem_config.shard_spec()->shape[0] * args.output_mem_config.shard_spec()->shape[1];
    const uint32_t buffer_shard_shape_volume =
        buffer_tensor.memory_config().shard_spec()->shape[0] * buffer_tensor.memory_config().shard_spec()->shape[1];
    TT_FATAL(
        input_shard_shape_volume >= tt::constants::TILE_HW && output_shard_shape_volume >= tt::constants::TILE_HW &&
            input_shard_shape_volume % tt::constants::TILE_HW == 0 &&
            output_shard_shape_volume % tt::constants::TILE_HW == 0,
        "AllReduceAsync requires input and output shard volumes that are a non-zero multiple of one 32x32 tile ({}), "
        "got input {} and output {}",
        tt::constants::TILE_HW,
        input_shard_shape_volume,
        output_shard_shape_volume);
    TT_FATAL(
        output_shard_shape_volume * args.ring_size <= buffer_shard_shape_volume,
        "The shard size for the buffer must be large enough to hold the intermediate tensor. Require at least {} but "
        "has {}",
        output_shard_shape_volume * args.ring_size,
        buffer_shard_shape_volume);

    if (args.one_shot) {
        TT_FATAL(
            tt::tt_fabric::is_1d_fabric_config(tt::tt_fabric::GetFabricConfig(*input_tensor.device())),
            "all_reduce_async one_shot routes by hop count and needs a 1D (line or ring) fabric");
        TT_FATAL(args.ring_size >= 2, "all_reduce_async one_shot needs at least 2 devices, got {}", args.ring_size);
        TT_FATAL(!args.use_noc1_only, "all_reduce_async one_shot does not support use_noc1_only");
        const auto& in_spec = input_tensor.memory_config().shard_spec();
        const auto& out_spec = args.output_mem_config.shard_spec();
        TT_FATAL(
            in_spec.has_value() && out_spec.has_value() && in_spec->orientation == ShardOrientation::ROW_MAJOR &&
                out_spec->orientation == ShardOrientation::ROW_MAJOR,
            "all_reduce_async one_shot needs ROW_MAJOR input and output shard specs");
        TT_FATAL(
            in_spec->shape[0] == tt::constants::TILE_HEIGHT && out_spec->shape[0] == tt::constants::TILE_HEIGHT &&
                input_tensor.padded_shape().volume() / input_tensor.padded_shape()[-1] == tt::constants::TILE_HEIGHT,
            "all_reduce_async one_shot needs a single 32-row tile row (shard height {} / {}, padded shape {})",
            in_spec->shape[0],
            out_spec->shape[0],
            input_tensor.padded_shape());
        TT_FATAL(
            input_tensor.layout() == Layout::TILE &&
                input_tensor.tensor_spec().tile().get_height() == tt::constants::TILE_HEIGHT &&
                input_tensor.tensor_spec().tile().get_width() == tt::constants::TILE_WIDTH,
            "all_reduce_async one_shot needs a TILE input with 32x32 tiles, got {}x{}",
            input_tensor.tensor_spec().tile().get_height(),
            input_tensor.tensor_spec().tile().get_width());
        const uint32_t num_out_cores = out_spec->grid.num_cores();
        TT_FATAL(
            num_out_cores % args.ring_size == 0,
            "all_reduce_async one_shot splits the output cores into {} equal slices; {} output cores do not divide",
            args.ring_size,
            num_out_cores);
        TT_FATAL(
            num_out_cores * out_spec->shape[1] == input_tensor.padded_shape()[-1],
            "all_reduce_async one_shot needs every output core to hold data ({} cores x {} != width {})",
            num_out_cores,
            out_spec->shape[1],
            input_tensor.padded_shape()[-1]);
    }

    if (tensor_args.residual_tensor.has_value()) {
        const auto& residual = tensor_args.residual_tensor.value();
        TT_FATAL(residual.storage_type() == StorageType::DEVICE, "Fused residual of all_reduce needs to be on device!");
        TT_FATAL(residual.buffer() != nullptr, "Fused residual of all_reduce needs to be allocated on device!");
        TT_FATAL(
            residual.device() == input_tensor.device(),
            "Fused residual of all_reduce must be on the input tensor's mesh device");
        TT_FATAL(residual.layout() == Layout::TILE, "Fused residual of all_reduce must be in TILE layout");
        TT_FATAL(
            residual.tensor_spec().tile() == input_tensor.tensor_spec().tile(),
            "Fused residual tile {}x{} must match the input tile {}x{} (its CB pages are counted in input tiles)",
            residual.tensor_spec().tile().get_height(),
            residual.tensor_spec().tile().get_width(),
            input_tensor.tensor_spec().tile().get_height(),
            input_tensor.tensor_spec().tile().get_width());
        TT_FATAL(
            residual.dtype() == input_tensor.dtype() || residual.dtype() == args.dtype,
            "Fused residual dtype {} must match either the input dtype {} or output dtype {}",
            residual.dtype(),
            input_tensor.dtype(),
            args.dtype);
        TT_FATAL(
            residual.padded_shape() == input_tensor.padded_shape(),
            "Fused residual padded shape {} must match the input padded shape {}",
            residual.padded_shape(),
            input_tensor.padded_shape());
        TT_FATAL(
            residual.memory_config().memory_layout() == TensorMemoryLayout::WIDTH_SHARDED &&
                residual.memory_config().buffer_type() == BufferType::L1,
            "Fused residual must be L1 WIDTH_SHARDED, got {}",
            residual.memory_config());
        TT_FATAL(
            residual.memory_config().shard_spec() == args.output_mem_config.shard_spec(),
            "Fused residual memory config {} must have the output's shard spec {} (read in place on the output cores)",
            residual.memory_config(),
            args.output_mem_config);
    }
}

AllReduceAsyncDeviceOperation::spec_return_value_t AllReduceAsyncDeviceOperation::compute_output_specs(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args.input_tensor;
    const auto& shape = input_tensor.logical_shape();
    tt::tt_metal::TensorLayout output_tensor_layout =
        tt::tt_metal::TensorLayout(args.dtype, input_tensor.tensor_spec().page_config(), args.output_mem_config);

    return tt::tt_metal::TensorSpec(shape, output_tensor_layout);
}

AllReduceAsyncDeviceOperation::tensor_return_value_t AllReduceAsyncDeviceOperation::create_output_tensors(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    auto output_spec = compute_output_specs(args, tensor_args);
    return create_device_tensor(output_spec, tensor_args.input_tensor.device());
}

AllReduceAsyncDeviceOperation::topology_return_value_t AllReduceAsyncDeviceOperation::compute_output_topologies(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    // After all_reduce every device on `cluster_axis` holds the same bytes: Replicate on that axis, the other mesh
    // axes inherited from the input. The helper expands a collapsed 1-D label to one placement per mesh axis first,
    // so the edit lands on `cluster_axis` rather than index 0. No honest label (nullopt, already reported): the
    // output keeps the input's label. Returning {} would instead hand the framework the union over the input and
    // `buffer_tensor`.
    const auto& input_tensor = tensor_args.input_tensor;
    const auto output_topology = ttnn::operations::ccl::common::all_reduce_output_topology(
        input_tensor, std::optional<uint32_t>(args.cluster_axis));
    return {output_topology.value_or(input_tensor.tensor_topology())};
}

tt::tt_metal::operation::OpPerformanceModelGeneral<AllReduceAsyncDeviceOperation::tensor_return_value_t>
AllReduceAsyncDeviceOperation::create_op_performance_model(
    const operation_attributes_t& args, const tensor_args_t& tensor_args, tensor_return_value_t& output_tensors) {
    // =========================================================================
    // AllReduce Roofline Performance Model (First-Principles)
    //
    // AllReduce: N devices, each has S bytes. After the operation every
    // device holds the element-wise reduction of all inputs (output = S bytes).
    //
    // Decomposition: AllReduce = ReduceScatter + AllGather.
    // This is bandwidth-optimal and lets us reason about the minimum data
    // that must traverse each resource, independent of any algorithm.
    //
    // The two phases share the same physical links sequentially, so their
    // fabric data volumes are additive on the bottleneck link. DRAM and
    // compute are modeled at the AllReduce level (input→output), not by
    // summing RS and AG independently.
    //
    // Performance is the slowest single resource, not the sum: a pipelined
    // collective overlaps fill/drain with streaming, so the terms compete (max):
    //   ideal_cycles = max(fabric_bw, dram_bw, compute, pipeline_latency, fabric_fill)
    // =========================================================================

    const auto& input_tensor = tensor_args.input_tensor;

    // --- Architecture and clock ---
    tt::ARCH arch = tt::ARCH::WORMHOLE_B0;
    int clock_rate_mhz = 1000;
    auto fabric_config = tt::tt_fabric::FabricConfig::DISABLED;
    if (input_tensor.storage_type() == StorageType::DEVICE) {
        arch = input_tensor.device()->arch();
        clock_rate_mhz = input_tensor.device()->get_clock_rate_mhz();
        fabric_config = tt::tt_fabric::GetFabricConfig(*input_tensor.device());
    }

    // --- Data sizes ---
    const uint64_t S = static_cast<uint64_t>(input_tensor.physical_volume()) * input_tensor.element_size();
    const uint32_t N = args.ring_size;
    const uint32_t num_links = args.num_links;
    const uint64_t slice_size = S / N;  // S/N bytes — per-device reduced chunk

    // =========================================================================
    // 1. FABRIC TRANSFER (algorithm-agnostic lower bound)
    //
    // AllReduce = ReduceScatter + AllGather on the same physical links.
    // Both phases contribute bandwidth time and pipeline-fill latency,
    // so we call estimate_fabric_transfer_cycles separately and sum.
    //
    // RING topology (bisection argument):
    //   RS phase — bisection link carries (N-1)*S/(2N) bytes.
    //   AG phase — bisection link carries ceil((N-1)*S/(2N)) bytes.
    //   Hops per phase: ceil((N-1)/2) (ring diameter).
    //
    // LINEAR topology (edge-device bottleneck):
    //   RS phase — edge link carries (N-1)*S/N bytes.
    //   AG phase — edge link carries (N-1)*S/N bytes (gathers the S/N-byte RS output).
    //   Hops per phase: N-1 (linear diameter).
    // =========================================================================
    uint64_t rs_bottleneck_bytes = 0;  // reduce-scatter phase: bytes through the most-loaded link
    uint64_t ag_bottleneck_bytes = 0;  // all-gather phase: bytes through the most-loaded link
    uint32_t num_hops = 0;             // collective diameter (hops)
    if (N <= 1) {
        // Single device: no fabric communication
    } else if (tt::tt_fabric::is_ring_or_torus(args.topology)) {
        rs_bottleneck_bytes = tt::div_up((N - 1) * slice_size, 2);
        ag_bottleneck_bytes = tt::div_up((N - 1) * slice_size, 2);
        num_hops = tt::div_up(N - 1, 2u);
    } else {
        rs_bottleneck_bytes = (N - 1) * slice_size;
        ag_bottleneck_bytes = (N - 1) * slice_size;
        num_hops = N - 1;
    }
    // AllReduce = ReduceScatter + AllGather: two sequential fabric phases, so their
    // bandwidths sum and their fills sum (the totals compete in the final max() below).
    const auto [rs_bw_cycles, rs_fill_cycles] = ttnn::ccl::estimate_fabric_transfer_cycles(
        arch, fabric_config, clock_rate_mhz, rs_bottleneck_bytes, num_links, num_hops);
    const auto [ag_bw_cycles, ag_fill_cycles] = ttnn::ccl::estimate_fabric_transfer_cycles(
        arch, fabric_config, clock_rate_mhz, ag_bottleneck_bytes, num_links, num_hops);
    const int fabric_bw_cycles = rs_bw_cycles + ag_bw_cycles;
    const int fabric_fill_cycles = rs_fill_cycles + ag_fill_cycles;

    // =========================================================================
    // 2. LOCAL DATA MOVEMENT — first-principles minimum
    //
    // DRAM reads:  S bytes — input tensor read once.
    // DRAM writes: S bytes — output tensor (same shape as input, fully reduced).
    // The RS→AG intermediate (S/N bytes) stays in L1 in the optimal case;
    // roofline models the hardware ceiling.
    //
    // Read and write can overlap (different NOC channels), so we take
    // max(read_bw, write_bw) rather than summing.
    // =========================================================================
    const bool input_is_dram = input_tensor.memory_config().buffer_type() == BufferType::DRAM;
    const bool output_is_dram = output_tensors.memory_config().buffer_type() == BufferType::DRAM;
    const uint32_t read_page_size = input_tensor.mesh_buffer().page_size();
    const uint32_t write_page_size = output_tensors.mesh_buffer().page_size();
    const uint32_t device_rows = input_tensor.device()->compute_with_storage_grid_size().x;
    const uint32_t device_cols = input_tensor.device()->compute_with_storage_grid_size().y;
    const uint32_t num_cores = device_rows * device_cols;

    const uint32_t read_pages = tt::div_up(S, read_page_size);
    const uint32_t write_pages = tt::div_up(S, write_page_size);
    const uint32_t read_pages_per_core = tt::div_up(read_pages, num_cores);
    const uint32_t write_pages_per_core = tt::div_up(write_pages, num_cores);

    auto [read_bw_cycles, read_latency_cycles] = ttnn::operations::data_movement::get_cycles_for_transaction_size(
        read_page_size, input_is_dram, /*is_local=*/false, read_pages_per_core, arch, /*is_read=*/true);
    auto [write_bw_cycles, write_latency_cycles] = ttnn::operations::data_movement::get_cycles_for_transaction_size(
        write_page_size, output_is_dram, /*is_local=*/false, write_pages_per_core, arch, /*is_read=*/false);

    // =========================================================================
    // 3. COMPUTE (element-wise reduction) — algorithm-agnostic
    //
    // (N-1) element-wise reductions, each on two S/N-byte inputs.
    // Total unpack bytes: 2 * (N-1) * S/N.
    // Bottleneck is the unpacker (80 B/cycle joint SrcA+SrcB limit),
    // distributed across all compute cores.
    // =========================================================================
    constexpr uint32_t UNPACKER_BW_BYTES_PER_CYCLE = 80;
    const uint64_t total_unpack_bytes = 2ULL * (N - 1) * slice_size;
    const int compute_cycles =
        tt::div_up(total_unpack_bytes, static_cast<uint64_t>(num_cores) * UNPACKER_BW_BYTES_PER_CYCLE);

    // =========================================================================
    // 4. PIPELINED MODEL
    //
    // A pipelined collective overlaps fill/drain latency with steady-state streaming,
    // so every term — bandwidth AND fill/drain latency — competes:
    //   max( max(fabric_bw, dram_bw, compute), max(pipeline_latency, fabric_fill) )
    // pipeline_latency = read_latency (first DRAM read) + compute_latency
    //   (last chunk's reduction) + write_latency (last DRAM write).
    // fabric_bw / fabric_fill each already sum the RS + AG phases (sequential).
    // =========================================================================
    const int local_bw_cycles = static_cast<int>(std::max(read_bw_cycles, write_bw_cycles));
    const int compute_latency_cycles =
        static_cast<int>(2ULL * slice_size / (static_cast<uint64_t>(num_cores) * UNPACKER_BW_BYTES_PER_CYCLE));
    const int pipeline_latency_cycles =
        static_cast<int>(read_latency_cycles) + compute_latency_cycles + static_cast<int>(write_latency_cycles);
    const int throughput_cycles = std::max({local_bw_cycles, fabric_bw_cycles, compute_cycles});
    const int fill_cycles = std::max(pipeline_latency_cycles, fabric_fill_cycles);
    const int ideal_dev_clock_cycles = std::max(throughput_cycles, fill_cycles);

    tt::tt_metal::operation::OpPerformanceModelGeneral<tensor_return_value_t> result(
        {input_tensor}, {output_tensors}, ideal_dev_clock_cycles);
    return result;
}

}  // namespace ttnn::experimental::prim

namespace ttnn::prim {

ttnn::experimental::prim::AllReduceAsyncDeviceOperation::tensor_return_value_t all_reduce_async(
    const Tensor& input_tensor,
    Tensor& buffer_tensor,
    uint32_t cluster_axis,
    MeshDevice& mesh_device,
    ttnn::ccl::Topology topology,
    const GlobalSemaphore& multi_device_global_semaphore,
    std::optional<DataType> dtype,
    const std::optional<MemoryConfig>& memory_config,
    std::optional<size_t> num_preferred_links,
    std::optional<tt::tt_metal::SubDeviceId> subdevice_id,
    bool use_noc1_only,
    bool use_optimal_ccl_for_llama,
    bool fp32_dest_acc,
    const std::optional<Tensor>& residual_tensor,
    bool one_shot) {
    using OperationType = ttnn::experimental::prim::AllReduceAsyncDeviceOperation;
    const auto& mesh_view = mesh_device.get_view();
    TT_FATAL(
        mesh_view.is_mesh_2d(), "all-reduce invoked with cluster_axis API on >2D mesh, which is currently unsupported");
    std::size_t num_devices = (cluster_axis == 0) ? mesh_view.num_rows() : mesh_view.num_cols();

    auto operation_attributes = OperationType::operation_attributes_t(
        num_preferred_links.has_value() ? num_preferred_links.value() : 1,
        num_devices,
        dtype.value_or(input_tensor.dtype()),
        memory_config.value_or(input_tensor.memory_config()),
        topology,
        multi_device_global_semaphore,
        subdevice_id,
        use_noc1_only,
        use_optimal_ccl_for_llama,
        cluster_axis,
        &mesh_device,
        fp32_dest_acc,
        one_shot);
    auto tensor_args = OperationType::tensor_args_t{
        .input_tensor = input_tensor, .buffer_tensor = buffer_tensor, .residual_tensor = residual_tensor};

    return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
}

}  // namespace ttnn::prim

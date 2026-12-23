// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "reduce_scatter_ring_program_factory.hpp"

#include <algorithm>
#include <functional>
#include <string>
#include <utility>

#include <fmt/format.h>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/experimental/metal2_host_api/advanced_options.hpp>
#include <tt-metalium/experimental/metal2_host_api/fabric_connections_spec.hpp>
#include <tt-metalium/experimental/metal2_host_api/fabric_mux_spec.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/common/host/moe_utils.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/experimental/ccl/reduce_scatter_common/reduce_scatter_program_utils.hpp"

namespace ttnn::experimental::prim {

namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

using tt::tt_metal::GlobalSemaphoreParamName;
using tt::tt_metal::TensorParamName;

const TensorParamName INPUT{"input"};
const TensorParamName INTERM{"interm"};
const TensorParamName OUTPUT{"output"};
const TensorParamName PENULT_INTERM{"penult_interm"};
const GlobalSemaphoreParamName OUT_READY_BWD{"out_ready_bwd"};
const GlobalSemaphoreParamName OUT_READY_FWD{"out_ready_fwd"};
const GlobalSemaphoreParamName BATCH_READY{"batch_ready"};
const GlobalSemaphoreParamName BARRIER{"barrier"};

bool scatters_batches(const Tensor& input_tensor, uint32_t dim) {
    const auto& shape = input_tensor.padded_shape();
    const auto [normalized_dim, C, B] = shape.rank() == 2
                                            ? ttnn::experimental::ccl::reduce_scatter_map_2d_to_4d(dim)
                                            : ttnn::experimental::ccl::reduce_scatter_map_nd_to_4d(shape, dim);
    return normalized_dim == 0;
}

tt::tt_metal::ProgramRunArgs make_tensor_and_semaphore_args(
    const Tensor& input_tensor,
    const Tensor& intermediate_tensor,
    const Tensor* penult_intermediate_tensor,
    const Tensor& output_tensor,
    bool scatter_batches,
    ttsl::Span<const GlobalSemaphore> semaphores,
    const GlobalSemaphore* barrier_semaphore) {
    tt::tt_metal::ProgramRunArgs run_args;
    run_args.tensor_args = {
        {INPUT, input_tensor.mesh_tensor()},
        {INTERM, intermediate_tensor.mesh_tensor()},
        {OUTPUT, output_tensor.mesh_tensor()}};
    if (penult_intermediate_tensor != nullptr) {
        run_args.tensor_args.emplace(PENULT_INTERM, penult_intermediate_tensor->mesh_tensor());
    }
    run_args.global_semaphore_args.emplace(OUT_READY_BWD, std::cref(semaphores[0]));
    run_args.global_semaphore_args.emplace(OUT_READY_FWD, std::cref(semaphores[1]));
    if (scatter_batches) {
        run_args.global_semaphore_args.emplace(BATCH_READY, std::cref(semaphores[2]));
    }
    if (barrier_semaphore != nullptr) {
        run_args.global_semaphore_args.emplace(BARRIER, std::cref(*barrier_semaphore));
    }
    return run_args;
}

// compute_output_specs returns the penult intermediate as a third output exactly when the staging is chunk-paged.
const Tensor* penult_intermediate(const std::vector<Tensor>& tensor_return_value) {
    return tensor_return_value.size() > 2 ? &tensor_return_value[2] : nullptr;
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

ttnn::device_operation::MeshWorkloadArtifacts::PerCoordProgram build_ring_reduce_scatter_program(
    const Tensor& input_tensor,
    const Tensor& intermediate_tensor,
    const Tensor* penult_intermediate_tensor,
    const Tensor& output_tensor,
    const MeshCoordinate& sender_device_coord,
    const std::optional<MeshCoordinate>& forward_coord,
    const std::optional<MeshCoordinate>& backward_coord,
    const uint32_t dim,
    const uint32_t num_links,
    const uint32_t ring_size,
    const uint32_t ring_index,
    ttsl::Span<const GlobalSemaphore> semaphores,
    const GlobalSemaphore* barrier_semaphore,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id,
    std::optional<uint32_t> chunks_per_sync,
    std::optional<uint32_t> num_workers_per_direction_opt,
    std::optional<uint32_t> num_buffers_per_channel,
    const CoreCoord core_grid_offset,
    const std::optional<ttnn::DeviceComputeKernelConfig>& compute_kernel_config) {
    using namespace CMAKE_UNIQUE_NAMESPACE;
    using namespace tt::tt_metal;
    using namespace tt::tt_metal::experimental;

    TT_FATAL(input_tensor.is_allocated(), "reduce_scatter input buffer is null");
    TT_FATAL(intermediate_tensor.is_allocated(), "reduce_scatter intermediate buffer is null");
    TT_FATAL(output_tensor.is_allocated(), "reduce_scatter output buffer is null");
    TT_FATAL(ring_size % 2 == 0, "reduce_scatter_minimal_async ring implementation doesn't support odd ring size");
    TT_FATAL(
        forward_coord.has_value() && backward_coord.has_value(),
        "reduce_scatter ring: device {} of {} needs a neighbour in both directions",
        ring_index,
        ring_size);
    TT_FATAL(semaphores.size() >= 3, "reduce_scatter ring needs 3 semaphores, got {}", semaphores.size());

    constexpr auto topology = ttnn::ccl::Topology::Ring;
    auto* mesh_device = input_tensor.device();

    // op hyperparams
    // Get worker cores
    // 2 senders per direction (2: forward, backward) per link (num_links)
    // Each sender is reader + compute + writer
    constexpr uint32_t num_directions_per_link = 2;  // 0 = backward, 1 = forward
    const uint64_t input_data_size_bytes = input_tensor.mesh_buffer().device_local_size();
    const uint32_t num_workers_per_direction =
        num_workers_per_direction_opt.value_or(ttnn::experimental::ccl::reduce_scatter_default_workers(
            *mesh_device,
            sub_device_id,
            topology,
            input_data_size_bytes,
            num_links,
            ring_size,
            num_directions_per_link,
            /*num_mux_cores_per_direction_per_link=*/1,
            core_grid_offset));
    log_trace(tt::LogOp, "DEBUG: num_workers_per_direction: {}", num_workers_per_direction);
    // A single worker connects to the fabric directly.
    const bool use_mux = num_workers_per_direction != 1;
    const uint32_t num_mux_cores_per_direction_per_link = use_mux ? 1 : 0;

    const uint32_t num_cores_per_link = ttnn::experimental::ccl::reduce_scatter_core_count_per_link(
        num_workers_per_direction, num_directions_per_link, num_mux_cores_per_direction_per_link);
    // Per link and direction: the mux core if there is one, then the worker cores.
    const uint32_t num_cores_per_direction = num_mux_cores_per_direction_per_link + num_workers_per_direction;

    // Get OP Config, topology config
    const uint32_t page_size = input_tensor.mesh_buffer().page_size();
    const auto [unicast_forward_args, unicast_backward_args] =
        ttnn::ccl::get_forward_backward_line_unicast_configuration(
            sender_device_coord, forward_coord, backward_coord, mesh_device);

    const auto [all_core_range, all_cores] =
        ttnn::ccl::choose_worker_cores(num_links, num_cores_per_link, mesh_device, sub_device_id, core_grid_offset);

    // Tensor Info
    const auto& input_tensor_shape = input_tensor.padded_shape();
    TT_FATAL(
        !(input_tensor_shape[-2] % tt::constants::TILE_HEIGHT),
        "Input tensor height ({}) must be divisible by tile height ({}).",
        input_tensor_shape[-2],
        tt::constants::TILE_HEIGHT);
    TT_FATAL(
        !(input_tensor_shape[-1] % tt::constants::TILE_WIDTH),
        "Input tensor width ({}) must be divisible by tile width ({}).",
        input_tensor_shape[-1],
        tt::constants::TILE_WIDTH);

    const auto [normalized_dim, input_tensor_C, input_tensor_B] =
        (input_tensor_shape.rank() == 2)
            ? ttnn::experimental::ccl::reduce_scatter_map_2d_to_4d(dim)
            : ttnn::experimental::ccl::reduce_scatter_map_nd_to_4d(input_tensor_shape, dim);
    const uint32_t input_tensor_Wt = input_tensor_shape[-1] / tt::constants::TILE_WIDTH;

    uint32_t slice_B = input_tensor_B;
    uint32_t slice_C = input_tensor_C;
    uint32_t slice_Ht = input_tensor_shape[-2] / tt::constants::TILE_HEIGHT;
    uint32_t slice_Wt = input_tensor_Wt;
    if (normalized_dim == 0) {
        slice_B /= ring_size;
    } else if (normalized_dim == 1) {
        slice_C /= ring_size;
    } else if (normalized_dim == 2) {
        slice_Ht /= ring_size;
    } else if (normalized_dim == 3) {
        slice_Wt /= ring_size;
    } else {
        TT_FATAL(
            false, "reduce_scatter_minimal_async ring implementation only supports scattering on dim 0, 1, 2, or 3");
    }
    const bool scatter_batches = normalized_dim == 0;

    const uint32_t input_tensor_num_pages = input_tensor.mesh_buffer().num_pages();
    const uint32_t output_tensor_num_pages = input_tensor_num_pages / ring_size;
    const uint32_t input_batch_num_pages = input_tensor_num_pages / input_tensor_B;
    const uint32_t output_batch_num_pages = output_tensor_num_pages / slice_B;
    const uint32_t input_channel_num_pages = input_batch_num_pages / input_tensor_C;
    const uint32_t output_channel_num_pages = output_batch_num_pages / slice_C;

    // Extract compute kernel config parameters
    const bool fp32_dest_acc_en = ttnn::get_fp32_dest_acc_en(compute_kernel_config);
    const MathFidelity math_fidelity =
        compute_kernel_config.has_value() ? ttnn::get_math_fidelity(compute_kernel_config) : MathFidelity::HiFi4;
    // Hardware constraint: FP32 destination accumulator can only hold 4 tiles vs 8 for FP16
    const uint32_t max_dst_size = fp32_dest_acc_en ? 4 : 8;

    // scatter-write currently only supports 4 distinct noc addresses
    constexpr uint32_t max_target_noc_addresses_per_packet = 4;
    const uint32_t num_pages_per_packet = tt::tt_fabric::get_tt_fabric_max_payload_size_bytes() / page_size;
    const uint32_t num_tiles_to_write_per_packet = std::min(max_target_noc_addresses_per_packet, num_pages_per_packet);
    const uint32_t tile_granularity = std::min(4 * num_tiles_to_write_per_packet, max_dst_size);
    const uint32_t dfb_num_entries = 2 * tile_granularity;  // double buffering
    const tt::DataFormat df = datatype_to_dataformat_converter(input_tensor.dtype());

    // Contiguous fast path: the intermediate is a chunk-paged row-major staging tensor and the writer sends whole
    // chunks with fused-unicast writes instead of scatter. The sizing comes from the helper compute_output_specs
    // uses, and the layout is read off the intermediate actually in use.
    const auto staging = ttnn::experimental::ccl::reduce_scatter_ring_interm_staging_params(
        input_tensor, topology, dim, ring_size, fp32_dest_acc_en);
    const bool use_contiguous_interm = ttnn::experimental::ccl::reduce_scatter_use_contiguous_interm(
        input_tensor, intermediate_tensor, topology, dim, ring_size, fp32_dest_acc_en);
    TT_FATAL(
        use_contiguous_interm == (penult_intermediate_tensor != nullptr),
        "reduce_scatter ring: a penult intermediate staging tensor goes with the contiguous intermediate only "
        "(contiguous: {}, penult intermediate: {})",
        use_contiguous_interm,
        penult_intermediate_tensor != nullptr);
    if (use_contiguous_interm) {
        TT_FATAL(penult_intermediate_tensor->is_allocated(), "reduce_scatter penult intermediate buffer is null");
        TT_FATAL(
            staging.tile_granularity == tile_granularity,
            "contiguous-interm tile_granularity mismatch: {} vs {}",
            staging.tile_granularity,
            tile_granularity);
        const uint32_t dram_alignment = get_device_properties(*mesh_device).dram_alignment();
        TT_FATAL(
            staging.page_bytes % dram_alignment == 0,
            "contiguous-interm page bytes ({}) must be a multiple of DRAM alignment ({}); otherwise the "
            "device page stride (aligned_page_size) would not match chunk_id*page_bytes addressing",
            staging.page_bytes,
            dram_alignment);
    } else if (input_tensor_B > 1) {
        // Every batch stages into its own region at b * input_batch_num_pages.
        TT_FATAL(
            intermediate_tensor.mesh_buffer().num_pages() >= input_tensor_num_pages,
            "reduce_scatter_minimal_async: the tiled intermediate must hold the whole input ({} pages) so that "
            "each of the {} batches can stage into its own region; got {} pages. Allocate it with the input "
            "tensor's shape.",
            input_tensor_num_pages,
            input_tensor_B,
            intermediate_tensor.mesh_buffer().num_pages());
    }

    ////////////////////////////////////////////////////////////////
    // Resources
    ////////////////////////////////////////////////////////////////

    const KernelSpecName READER{"reader"};
    const KernelSpecName REDUCE{"reduce"};
    const DFBSpecName INPUT_DFB{"input"};                    // input_tensor from reader -> compute
    const DFBSpecName INTERM_DFB{"interm"};                  // intermediate_tensor from reader -> compute
    const DFBSpecName INTERM2_DFB{"interm2"};                // 3rd term of the last step from reader -> compute
    const DFBSpecName READER_OUTPUT_DFB{"reader_output"};    // input_tensor from reader -> writer
    const DFBSpecName COMPUTE_OUTPUT_DFB{"compute_output"};  // reduced tensor from compute -> writer

    ProgramSpec spec;
    spec.name = "reduce_scatter_ring";
    std::vector<DFBSpecName> dfbs = {INPUT_DFB, INTERM_DFB, READER_OUTPUT_DFB, COMPUTE_OUTPUT_DFB};
    if (!scatter_batches) {
        dfbs.push_back(INTERM2_DFB);
    }
    for (const auto& dfb : dfbs) {
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = dfb,
            .entry_size = page_size,
            .num_entries = dfb_num_entries,
            .data_format_metadata = df,
        });
    }
    spec.tensor_parameters = {
        {.unique_id = INPUT, .spec = input_tensor.mesh_tensor().tensor_spec()},
        {.unique_id = INTERM, .spec = intermediate_tensor.mesh_tensor().tensor_spec()},
        {.unique_id = OUTPUT, .spec = output_tensor.mesh_tensor().tensor_spec()},
    };
    if (use_contiguous_interm) {
        spec.tensor_parameters.push_back(TensorParameter{
            .unique_id = PENULT_INTERM, .spec = penult_intermediate_tensor->mesh_tensor().tensor_spec()});
    }
    spec.global_semaphore_parameters = {{.unique_id = OUT_READY_BWD}, {.unique_id = OUT_READY_FWD}};
    if (scatter_batches) {
        spec.global_semaphore_parameters.push_back(GlobalSemaphoreParameter{.unique_id = BATCH_READY});
    }
    if (barrier_semaphore != nullptr) {
        spec.global_semaphore_parameters.push_back(GlobalSemaphoreParameter{.unique_id = BARRIER});
    }

    ////////////////////////////////////////////////////////////////
    // Kernels
    ////////////////////////////////////////////////////////////////

    const std::string kernel_dir =
        "ttnn/cpp/ttnn/operations/experimental/ccl/reduce_scatter_minimal_async/device/kernels/";

    // Compile-time args the reader and the writer share.
    KernelSpec::CompileTimeArgs dataflow_compile_args = {
        {"my_chip_id", ring_index},
        {"ring_size", ring_size},
        {"tile_granularity", tile_granularity},
        {"page_size", page_size},
    };
    if (scatter_batches) {
        dataflow_compile_args.emplace("output_num_pages", output_tensor_num_pages);
        dataflow_compile_args.emplace("batch_num_pages", input_batch_num_pages);
        dataflow_compile_args.emplace("slice_B", slice_B);
    } else {
        dataflow_compile_args.emplace("input_batch_num_pages", input_batch_num_pages);
        dataflow_compile_args.emplace("output_batch_num_pages", output_batch_num_pages);
        dataflow_compile_args.emplace("input_channel_num_pages", input_channel_num_pages);
        dataflow_compile_args.emplace("output_channel_num_pages", output_channel_num_pages);
        dataflow_compile_args.emplace("input_tensor_Wt", input_tensor_Wt);
        dataflow_compile_args.emplace("slice_C", slice_C);
        dataflow_compile_args.emplace("slice_Ht", slice_Ht);
        dataflow_compile_args.emplace("slice_Wt", slice_Wt);
        dataflow_compile_args.emplace("dim", normalized_dim);
        dataflow_compile_args.emplace("contiguous_interm", use_contiguous_interm);
        dataflow_compile_args.emplace("chunks_per_channel", staging.chunks_per_channel);
    }

    // Reader
    KernelSpec reader{
        .unique_id = READER,
        .source = kernel_dir + (scatter_batches ? "dim_zero_ring_reduce_scatter_minimal_async_reader.cpp"
                                                : "ring_reduce_scatter_minimal_async_reader_metal2.cpp"),
        .dfb_bindings =
            {ProducerOf(INPUT_DFB, "input"),
             ProducerOf(INTERM_DFB, "interm"),
             ProducerOf(READER_OUTPUT_DFB, "reader_output")},
        .tensor_bindings =
            {{.tensor_parameter_name = INPUT, .accessor_name = "input"},
             {.tensor_parameter_name = INTERM, .accessor_name = "interm"}},
        .global_semaphore_bindings =
            {{.global_semaphore_parameter_name = OUT_READY_BWD, .accessor_name = "out_ready_bwd"},
             {.global_semaphore_parameter_name = OUT_READY_FWD, .accessor_name = "out_ready_fwd"}},
        .compile_time_args = dataflow_compile_args,
        .runtime_arg_schema =
            {.runtime_arg_names = {"direction", "chunks_per_sync", "start_tiles_read", "start_tiles_to_read"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    // Writer: completed below for each (link, direction).
    KernelSpec writer{
        .source = kernel_dir + (scatter_batches ? "dim_zero_ring_reduce_scatter_minimal_async_writer.cpp"
                                                : "ring_reduce_scatter_minimal_async_writer_metal2.cpp"),
        .dfb_bindings =
            {ConsumerOf(COMPUTE_OUTPUT_DFB, "compute_output"), ConsumerOf(READER_OUTPUT_DFB, "reader_output")},
        .tensor_bindings =
            {{.tensor_parameter_name = INTERM, .accessor_name = "interm"},
             {.tensor_parameter_name = OUTPUT, .accessor_name = "output"}},
        .compile_time_args = dataflow_compile_args,
        .runtime_arg_schema =
            {.runtime_arg_names =
                 {"this_core_x",
                  "this_core_y",
                  "opposite_core_x",
                  "opposite_core_y",
                  "chunks_per_sync",
                  "start_tiles_read",
                  "start_tiles_to_read"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };
    writer.compile_time_args.emplace("num_tiles_to_write_per_packet", num_tiles_to_write_per_packet);
    if (use_mux) {
        writer.compiler_options.defines.emplace("USE_WORKER_MUX", "1");
    }
    if (scatter_batches) {
        writer.global_semaphore_bindings.push_back(
            {.global_semaphore_parameter_name = BATCH_READY, .accessor_name = "batch_ready"});
    }
    if (barrier_semaphore != nullptr) {
        writer.compiler_options.defines.emplace("USE_BARRIER_SEM", "1");
        writer.global_semaphore_bindings.push_back(
            {.global_semaphore_parameter_name = BARRIER, .accessor_name = "barrier"});
    }

    // Reduce kernel
    ComputeHardwareConfig reduce_hw_config{
        .fpu_math_fidelity = math_fidelity,
        .enable_32_bit_dest = fp32_dest_acc_en,
    };
    if (fp32_dest_acc_en) {
        reduce_hw_config.unpack_modes[INPUT_DFB] = UnpackMode::UnpackToSrc;
        reduce_hw_config.unpack_modes[INTERM_DFB] = UnpackMode::UnpackToSrc;
        if (!scatter_batches) {
            reduce_hw_config.unpack_modes[INTERM2_DFB] = UnpackMode::UnpackToSrc;
        }
    }
    KernelSpec reduce{
        .unique_id = REDUCE,
        .source = kernel_dir + (scatter_batches ? "dim_zero_ring_reduction.cpp" : "ring_reduction_metal2.cpp"),
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {ConsumerOf(INPUT_DFB, "input"),
             ConsumerOf(INTERM_DFB, "interm"),
             ProducerOf(COMPUTE_OUTPUT_DFB, "compute_output")},
        .compile_time_args = {{"tile_granularity", tile_granularity}, {"ring_size", ring_size}},
        .runtime_arg_schema = {.runtime_arg_names = {"start_tiles_read", "start_tiles_to_read", "direction"}},
        .hw_config = std::move(reduce_hw_config),
    };

    if (scatter_batches) {
        reduce.compile_time_args.emplace("slice_B", slice_B);
    } else {
        writer.compile_time_args.emplace("interm_tiles_per_packet", staging.interm_tiles_per_packet);
        reader.dfb_bindings.push_back(ProducerOf(INTERM2_DFB, "interm2"));
        reduce.dfb_bindings.push_back(ConsumerOf(INTERM2_DFB, "interm2"));
        reader.tensor_bindings.push_back({.tensor_parameter_name = OUTPUT, .accessor_name = "output"});
        for (KernelSpec* kernel : {&reader, &writer}) {
            if (use_contiguous_interm) {
                kernel->tensor_bindings.push_back(
                    {.tensor_parameter_name = PENULT_INTERM, .accessor_name = "penult_interm"});
            }
            kernel->runtime_arg_schema.runtime_arg_names.push_back("start_pages_read_in_row");
            kernel->runtime_arg_schema.runtime_arg_names.push_back("start_row_offset");
        }
        for (KernelSpec* kernel : {&reader, &writer, &reduce}) {
            kernel->runtime_arg_schema.runtime_arg_names.push_back("unit_start");
            kernel->runtime_arg_schema.runtime_arg_names.push_back("unit_end");
        }
    }

    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs reduce_run_args{.kernel = REDUCE};
    ProgramRunArgs run_args = make_tensor_and_semaphore_args(
        input_tensor,
        intermediate_tensor,
        penult_intermediate_tensor,
        output_tensor,
        scatter_batches,
        semaphores,
        barrier_semaphore);

    const auto src_node_id = mesh_device->get_fabric_node_id(sender_device_coord);
    const uint32_t num_workers = num_links * num_workers_per_direction;
    for (uint32_t link = 0; link < num_links; link++) {
        for (uint32_t dir = 0; dir < num_directions_per_link; dir++) {
            const bool is_forward = dir;
            const uint32_t first_core_idx = (link * num_cores_per_link) + (dir * num_cores_per_direction);
            const uint32_t opposite_first_core_idx =
                (link * num_cores_per_link) + ((1 - dir) * num_cores_per_direction);
            const auto dst_node_id = mesh_device->get_fabric_node_id(is_forward ? *forward_coord : *backward_coord);

            // Each (link, direction) has its own mux or fabric connection, so its workers have their own writer.
            const KernelSpecName WRITER{fmt::format("writer_l{}_d{}", link, dir)};
            KernelSpec& direction_writer = spec.kernels.emplace_back(writer);
            direction_writer.unique_id = WRITER;
            const auto& route = is_forward ? unicast_forward_args : unicast_backward_args;
            direction_writer.compile_time_args.emplace("route_dst_mesh_id", route[0]);
            direction_writer.compile_time_args.emplace("route_dst_chip_id", route[1]);
            direction_writer.compile_time_args.emplace("direction", dir);
            direction_writer.global_semaphore_bindings.push_back(
                {.global_semaphore_parameter_name = is_forward ? OUT_READY_FWD : OUT_READY_BWD,
                 .accessor_name = "out_ready"});

            KernelRunArgs writer_run_args{.kernel = WRITER};
            Table<NodeCoord, uint32_t> links;
            std::vector<CoreRange> direction_cores;
            direction_cores.reserve(num_workers_per_direction);
            for (uint32_t worker = 0; worker < num_workers_per_direction; worker++) {
                const CoreCoord core = all_cores[first_core_idx + num_mux_cores_per_direction_per_link + worker];
                direction_cores.emplace_back(core);
                links.emplace(core, link);
                const CoreCoord virtual_core = mesh_device->worker_core_from_logical_core(core);

                // FWD core needs BWD core coordinate (and vice-versa) to send sem incrs in 2nd last iter
                const CoreCoord opposite_core_coord = mesh_device->worker_core_from_logical_core(
                    all_cores[opposite_first_core_idx + num_mux_cores_per_direction_per_link + worker]);

                const uint32_t worker_id = (link * num_workers_per_direction) + worker;
                const auto
                    [unit_start,
                     unit_end,
                     start_tiles_read,
                     start_tiles_to_read,
                     start_pages_read_in_row,
                     start_row_offset] =
                        ttnn::experimental::ccl::reduce_scatter_get_worker_split(
                            worker_id,
                            num_workers,
                            input_tensor_B,
                            slice_C,
                            /*allow_unit_major=*/true,
                            output_batch_num_pages,
                            output_channel_num_pages,
                            slice_Wt,
                            input_tensor_Wt,
                            normalized_dim);

                // for dim 0 scatters we process each slice in batches
                // for all other dims we process each slice in the (batch, channel) units this worker owns,
                // all of them inside every ring step
                const uint32_t tiles_per_worker_per_repeat = start_tiles_to_read - start_tiles_read;
                const uint32_t num_repeats = scatter_batches ? slice_B : (unit_end - unit_start);
                uint32_t chunks_per_sync_val =
                    chunks_per_sync.value_or(ttnn::experimental::ccl::reduce_scatter_default_chunks_per_sync(
                        topology, tiles_per_worker_per_repeat, num_repeats, tile_granularity));
                if (!chunks_per_sync.has_value() && !scatter_batches) {
                    // The dims 1-3 kernels carry the worker's whole share of the slice per step; see the
                    // constants' comments for why their default interval is capped, why a short step syncs
                    // on every chunk, and why dim 0 is exempt.
                    const uint32_t chunks_per_step = ttnn::experimental::ccl::reduce_scatter_chunks_per_step(
                        tiles_per_worker_per_repeat, num_repeats, tile_granularity);
                    chunks_per_sync_val =
                        chunks_per_step <= ttnn::experimental::ccl::RING_UNIT_STEP_SHORT_STEP_CHUNKS
                            ? 1
                            : std::min(
                                  chunks_per_sync_val, ttnn::experimental::ccl::RING_UNIT_STEP_MAX_CHUNKS_PER_SYNC);
                }
                log_trace(tt::LogOp, "DEBUG: chunks_per_sync_val: {}", chunks_per_sync_val);

                AddRuntimeArgsForNode(
                    reader_run_args.runtime_arg_values,
                    core,
                    {{"direction", dir},
                     {"chunks_per_sync", chunks_per_sync_val},
                     {"start_tiles_read", start_tiles_read},
                     {"start_tiles_to_read", start_tiles_to_read}});
                AddRuntimeArgsForNode(
                    writer_run_args.runtime_arg_values,
                    core,
                    {{"this_core_x", static_cast<uint32_t>(virtual_core.x)},
                     {"this_core_y", static_cast<uint32_t>(virtual_core.y)},
                     {"opposite_core_x", static_cast<uint32_t>(opposite_core_coord.x)},
                     {"opposite_core_y", static_cast<uint32_t>(opposite_core_coord.y)},
                     {"chunks_per_sync", chunks_per_sync_val},
                     {"start_tiles_read", start_tiles_read},
                     {"start_tiles_to_read", start_tiles_to_read}});
                AddRuntimeArgsForNode(
                    reduce_run_args.runtime_arg_values,
                    core,
                    {{"start_tiles_read", start_tiles_read},
                     {"start_tiles_to_read", start_tiles_to_read},
                     {"direction", dir}});
                if (!scatter_batches) {
                    for (KernelRunArgs* kernel_run_args : {&reader_run_args, &writer_run_args}) {
                        AddRuntimeArgsForNode(
                            kernel_run_args->runtime_arg_values,
                            core,
                            {{"start_pages_read_in_row", start_pages_read_in_row},
                             {"start_row_offset", start_row_offset}});
                    }
                    for (KernelRunArgs* kernel_run_args : {&reader_run_args, &writer_run_args, &reduce_run_args}) {
                        AddRuntimeArgsForNode(
                            kernel_run_args->runtime_arg_values,
                            core,
                            {{"unit_start", unit_start}, {"unit_end", unit_end}});
                    }
                }
            }

            if (use_mux) {
                const FabricMuxSpecName MUX{fmt::format("mux_l{}_d{}", link, dir)};
                spec.advanced_options.fabric_muxes.push_back(FabricMuxSpec{
                    .unique_id = MUX,
                    .node = all_cores[first_core_idx],
                    .target = ttnn::operations::ccl::common::get_fabric_target(*mesh_device, src_node_id, dst_node_id),
                    .link = link,
                    .num_buffers_per_client = static_cast<uint8_t>(num_buffers_per_channel.value_or(1)),
                    .version_specific_config = FabricMuxSpecV2Config{},
                });
                direction_writer.advanced_options.fabric_mux_bindings = {
                    FabricMuxBinding{.fabric_mux_spec_name = MUX, .accessor_name = "mux"}};
            } else {
                const FabricConnectionsSpecName CONNECTION{fmt::format("fabric_l{}_d{}", link, dir)};
                spec.advanced_options.fabric_connections.push_back(FabricConnectionsSpec{
                    .unique_id = CONNECTION,
                    .targets =
                        ttnn::operations::ccl::common::get_fabric_targets(*mesh_device, src_node_id, {dst_node_id}),
                    .links = std::move(links),
                });
                direction_writer.advanced_options.fabric_connection_bindings = {FabricConnectionBinding{
                    .fabric_connections_spec_name = CONNECTION, .accessor_name = is_forward ? "forward" : "backward"}};
            }

            spec.work_units.push_back(WorkUnitSpec{
                .name = fmt::format("reduce_scatter_ring_l{}_d{}", link, dir),
                .kernels = {READER, WRITER, REDUCE},
                .target_nodes = CoreRangeSet(direction_cores),
            });
            run_args.kernel_run_args.push_back(std::move(writer_run_args));
        }
    }
    spec.kernels.push_back(std::move(reader));
    spec.kernels.push_back(std::move(reduce));
    run_args.kernel_run_args.push_back(std::move(reader_run_args));
    run_args.kernel_run_args.push_back(std::move(reduce_run_args));

    return {
        .range = ttnn::MeshCoordinateRange(sender_device_coord),
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

ttnn::device_operation::MeshWorkloadArtifacts RingReduceScatterProgramFactory::create_mesh_workload_artifacts(
    const ReduceScatterMinimalAsyncParams& operation_attributes,
    const ReduceScatterMinimalAsyncInputs& tensor_args,
    std::vector<Tensor>& tensor_return_value,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    const auto& input_tensor = tensor_args.input_tensor;

    ttnn::device_operation::MeshWorkloadArtifacts artifacts;
    const auto coords = tensor_coords.coords();
    artifacts.programs.reserve(coords.size());
    for (const auto& coord : coords) {
        const auto forward_coord = ttnn::ccl::get_physical_neighbor_from_physical_coord(
            input_tensor, coord, 1, operation_attributes.topology, operation_attributes.cluster_axis);
        const auto backward_coord = ttnn::ccl::get_physical_neighbor_from_physical_coord(
            input_tensor, coord, -1, operation_attributes.topology, operation_attributes.cluster_axis);

        artifacts.programs.push_back(build_ring_reduce_scatter_program(
            input_tensor,
            tensor_return_value.at(0),
            CMAKE_UNIQUE_NAMESPACE::penult_intermediate(tensor_return_value),
            tensor_return_value.at(1),
            coord,
            forward_coord,
            backward_coord,
            operation_attributes.dim,
            operation_attributes.num_links,
            operation_attributes.ring_size,
            ttnn::ccl::get_linearized_index_from_physical_coord(input_tensor, coord, operation_attributes.cluster_axis),
            operation_attributes.semaphore,
            operation_attributes.startup_barrier_semaphore(),
            operation_attributes.sub_device_id,
            operation_attributes.chunks_per_sync,
            operation_attributes.num_workers_per_link,
            operation_attributes.num_buffers_per_channel,
            CoreCoord(0, 0),
            operation_attributes.compute_kernel_config));
    }
    return artifacts;
}

tt::tt_metal::ProgramRunArgs RingReduceScatterProgramFactory::override_runtime_arguments(
    const ReduceScatterMinimalAsyncParams& operation_attributes,
    const ReduceScatterMinimalAsyncInputs& tensor_args,
    std::vector<Tensor>& tensor_return_value,
    const ttnn::MeshCoordinateRange& /*range*/) {
    using namespace CMAKE_UNIQUE_NAMESPACE;
    return make_tensor_and_semaphore_args(
        tensor_args.input_tensor,
        tensor_return_value.at(0),
        penult_intermediate(tensor_return_value),
        tensor_return_value.at(1),
        scatters_batches(tensor_args.input_tensor, operation_attributes.dim),
        operation_attributes.semaphore,
        operation_attributes.startup_barrier_semaphore());
}

}  // namespace ttnn::experimental::prim

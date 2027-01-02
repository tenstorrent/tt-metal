// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "reduce_scatter_line_program_factory.hpp"

#include <algorithm>
#include <functional>
#include <string>
#include <utility>

#include <fmt/format.h>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/experimental/metal2_host_api/advanced_options.hpp>
#include <tt-metalium/experimental/metal2_host_api/fabric_mux_spec.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "reduce_scatter_minimal_async_op_device_operation.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/common/host/moe_utils.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/experimental/ccl/reduce_scatter_common/reduce_scatter_program_utils.hpp"

namespace ttnn::experimental::prim {

namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

using tt::tt_metal::DFBSpecName;
using tt::tt_metal::GlobalSemaphoreParamName;
using tt::tt_metal::KernelRunArgs;
using tt::tt_metal::KernelSpecName;
using tt::tt_metal::TensorParamName;

const KernelSpecName READER{"reader"};
const KernelSpecName REDUCE{"reduce"};
const TensorParamName INPUT{"input"};
const TensorParamName INTERMEDIATE{"intermediate"};
const TensorParamName OUTPUT{"output"};
const GlobalSemaphoreParamName OUT_READY{"out_ready"};
const GlobalSemaphoreParamName BARRIER{"barrier"};

constexpr uint32_t num_directions_per_link = 2;  // 0 = backward, 1 = forward

// Each (link, direction) has its own mux, so its workers have their own writer.
KernelSpecName writer_name(uint32_t link, uint32_t dir) {
    return KernelSpecName{fmt::format("writer_l{}_d{}", link, dir)};
}

uint32_t input_Ht(const Tensor& input) { return input.padded_shape()[-2] / tt::constants::TILE_HEIGHT; }

// The backward half of the intermediate starts here.
uint32_t intermediate_half_pages(const Tensor& intermediate) {
    return static_cast<uint32_t>(intermediate.mesh_buffer().num_pages() / 2);
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

ttnn::device_operation::MeshWorkloadArtifacts::PerCoordProgram build_line_reduce_scatter_program(
    const Tensor& input_tensor,
    const Tensor& intermediate_tensor,
    const Tensor& output_tensor,
    const MeshCoordinate& sender_device_coord,
    const std::optional<MeshCoordinate>& forward_coord,
    const std::optional<MeshCoordinate>& backward_coord,
    const uint32_t dim,
    const uint32_t num_links,
    const uint32_t ring_size,
    const uint32_t ring_index,
    const GlobalSemaphore& out_ready_semaphore,
    const GlobalSemaphore* barrier_semaphore,
    const std::optional<tt::tt_metal::SubDeviceId>& sub_device_id,
    std::optional<uint32_t> chunks_per_sync,
    std::optional<uint32_t> num_workers_per_direction_opt,
    std::optional<uint32_t> num_buffers_per_channel,
    const CoreCoord core_grid_offset,
    const std::optional<ttnn::DeviceComputeKernelConfig>& compute_kernel_config) {
    /**
     * Line Reduce Scatter
     *
     *   IN 0     IN 1     IN 2     IN 3            OUT 0    OUT 1    OUT 2    OUT 3
     *   C0       C1       C2       C3              C0       C1       C2       C3
     *  ┌────┐   ┌────┐   ┌────┐   ┌────┐          ┌────┐   ......   ......   ......
     *  │    │   │    │   │    │   │    │          │////│   .    .   .    .   .    .
     *  │    │   │    │   │    │   │    │          │////│   .    .   .    .   .    .
     *  │    │   │    │   │    │   │    │          │////│   .    .   .    .   .    .
     *  ├────┤   ├────┤   ├────┤   ├────┤          └────┘   ┌────┐   ......   ......
     *  │    │   │    │   │    │   │    │          .    .   │////│   .    .   .    .
     *  │    │   │    │   │    │   │    │          .    .   │////│   .    .   .    .
     *  │    │   │    │   │    │   │    │          .    .   │////│   .    .   .    .
     *  ├────┤   ├────┤   ├────┤   ├────┤  ────►   ......   └────┘   ┌────┐   ......
     *  │    │   │    │   │    │   │    │          .    .   .    .   │////│   .    .
     *  │    │   │    │   │    │   │    │          .    .   .    .   │////│   .    .
     *  │    │   │    │   │    │   │    │          .    .   .    .   │////│   .    .
     *  ├────┤   ├────┤   ├────┤   ├────┤          ......   ......   └────┘   ┌────┐
     *  │    │   │    │   │    │   │    │          .    .   .    .   .    .   │////│
     *  │    │   │    │   │    │   │    │          .    .   .    .   .    .   │////│
     *  │    │   │    │   │    │   │    │          .    .   .    .   .    .   │////│
     *  └────┘   └────┘   └────┘   └────┘          ......   ......   ......   └────┘
     *
     *
     * There are (ring_size - 1) algorithmic steps in Line Reduce Scatter.
     * Each device must send (num_forward_targets) partials forward and
     * (num_backward_targets) partials backward.
     *
     * On each step, a device will:
     * - if first device in a direction, send a slice in that direction
     * - otherwise, receive a slice, locally reduce it, and send the result in that direction
     *
     */
    using namespace CMAKE_UNIQUE_NAMESPACE;
    using namespace tt::tt_metal;
    using namespace tt::tt_metal::experimental;

    TT_FATAL(input_tensor.is_allocated(), "reduce_scatter input buffer is null");
    TT_FATAL(intermediate_tensor.is_allocated(), "reduce_scatter intermediate buffer is null");
    TT_FATAL(output_tensor.is_allocated(), "reduce_scatter output buffer is null");

    constexpr auto topology = ttnn::ccl::Topology::Linear;
    auto* mesh_device = input_tensor.device();
    const bool is_first_chip = ring_index == 0;
    const bool is_last_chip = ring_index == ring_size - 1;

    // op hyperparams
    // Get worker cores
    // 2 senders (reader + core + writer) per direction (forward, backward) per link
    constexpr uint32_t num_mux_cores_per_direction_per_link = 1;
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
            num_mux_cores_per_direction_per_link,
            core_grid_offset));
    log_trace(tt::LogOp, "DEBUG: num_workers_per_direction: {}", num_workers_per_direction);
    // A V1 mux takes its buffer count as uint8_t and reads 0 as its default of 8.
    const uint8_t requested_mux_buffers = static_cast<uint8_t>(num_buffers_per_channel.value_or(1));
    const uint8_t num_mux_buffers = requested_mux_buffers == 0 ? uint8_t{8} : requested_mux_buffers;

    log_trace(
        tt::LogOp,
        "DEBUG: device coord: {}, is_first_chip: {}, is_last_chip: {}",
        sender_device_coord,
        is_first_chip,
        is_last_chip);

    // Get OP Config, topology config
    const uint32_t page_size = input_tensor.mesh_buffer().page_size();
    const auto [unicast_forward_args, unicast_backward_args] =
        ttnn::ccl::get_forward_backward_line_unicast_configuration(
            sender_device_coord, forward_coord, backward_coord, mesh_device);
    const auto [num_targets_forward, num_targets_backward] =
        ttnn::ccl::get_forward_backward_line_mcast_distance(ring_size, ring_index, topology, true);

    const uint32_t num_cores_per_link = ttnn::experimental::ccl::reduce_scatter_core_count_per_link(
        num_workers_per_direction, num_directions_per_link, num_mux_cores_per_direction_per_link);
    // Per link and direction: the mux core, then the worker cores.
    const uint32_t num_cores_per_direction = num_mux_cores_per_direction_per_link + num_workers_per_direction;

    const auto [all_core_range, all_cores] =
        ttnn::ccl::choose_worker_cores(num_links, num_cores_per_link, mesh_device, sub_device_id, core_grid_offset);

    // Extract compute kernel config parameters
    const bool fp32_dest_acc_en = ttnn::get_fp32_dest_acc_en(compute_kernel_config);
    const MathFidelity math_fidelity =
        compute_kernel_config.has_value() ? ttnn::get_math_fidelity(compute_kernel_config) : MathFidelity::HiFi4;
    // Hardware constraint: FP32 destination accumulator can only hold 4 tiles vs 8 for FP16
    const uint32_t max_dst_size = fp32_dest_acc_en ? 4 : 8;

    const size_t packet_size_bytes = tt::tt_fabric::get_tt_fabric_channel_buffer_size_bytes(*mesh_device);
    const uint32_t num_pages_per_packet = packet_size_bytes / page_size;
    constexpr uint32_t max_scatter_write_pages = 2;
    const uint32_t tiles_to_write_per_packet = std::min(num_pages_per_packet, max_scatter_write_pages);
    const uint32_t tile_granularity = std::min(4 * num_pages_per_packet, max_dst_size);
    const uint32_t dfb_num_entries = 3 * tile_granularity;  // triple buffering
    const tt::DataFormat df = datatype_to_dataformat_converter(input_tensor.dtype());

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
    uint32_t slice_Ht = input_Ht(input_tensor);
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
            false, "reduce_scatter_minimal_async line implementation only supports scattering on dim 0, 1, 2, or 3");
    }
    const bool scatter_batches = normalized_dim == 0;

    const uint32_t input_tensor_num_pages = input_tensor.mesh_buffer().num_pages();
    const uint32_t output_tensor_num_pages = input_tensor_num_pages / ring_size;
    const uint32_t input_batch_num_pages = input_tensor_num_pages / input_tensor_B;
    const uint32_t output_batch_num_pages = output_tensor_num_pages / slice_B;
    const uint32_t input_channel_num_pages = input_batch_num_pages / input_tensor_C;
    const uint32_t output_channel_num_pages = output_batch_num_pages / slice_C;

    const bool runtime_rows = ttnn::experimental::ccl::reduce_scatter_line_runtime_rows(
        topology,
        normalized_dim,
        input_tensor_B,
        slice_C,
        input_tensor.layout() == Layout::TILE && !input_tensor.is_sharded() && !intermediate_tensor.is_sharded() &&
            !output_tensor.is_sharded(),
        chunks_per_sync,
        num_workers_per_direction_opt);

    const bool sync_with_other_direction = !(is_first_chip || is_last_chip);
    const uint32_t num_workers = num_links * num_workers_per_direction;

    ////////////////////////////////////////////////////////////////
    // Resources
    ////////////////////////////////////////////////////////////////

    const DFBSpecName INPUT_DFB{"input"};                    // input_tensor from reader -> compute
    const DFBSpecName INTERMEDIATE_DFB{"intermediate"};      // intermediate_tensor from reader -> compute
    const DFBSpecName READER_OUTPUT_DFB{"reader_output"};    // input_tensor from reader -> writer
    const DFBSpecName COMPUTE_OUTPUT_DFB{"compute_output"};  // reduced tensor from compute -> writer
    const SemaphoreSpecName FWD_BWD{"fwd_bwd"};  // forward writer -> backward reader: final reduction written

    ProgramSpec spec;
    spec.name = "reduce_scatter_line";
    for (const auto& dfb : {INPUT_DFB, INTERMEDIATE_DFB, READER_OUTPUT_DFB, COMPUTE_OUTPUT_DFB}) {
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = dfb,
            .entry_size = page_size,
            .num_entries = dfb_num_entries,
            .data_format_metadata = df,
        });
    }
    // With runtime_rows the program serves tensors of any row count: the cache key leaves the rows out.
    for (const auto& [name, tensor] :
         {std::pair{INPUT, &input_tensor},
          std::pair{INTERMEDIATE, &intermediate_tensor},
          std::pair{OUTPUT, &output_tensor}}) {
        spec.tensor_parameters.push_back(TensorParameter{
            .unique_id = name,
            .spec = tensor->mesh_tensor().tensor_spec(),
            .relaxations = {.dynamic_tensor_shape = runtime_rows},
        });
    }
    spec.global_semaphore_parameters.push_back(GlobalSemaphoreParameter{.unique_id = OUT_READY});
    if (barrier_semaphore != nullptr) {
        spec.global_semaphore_parameters.push_back(GlobalSemaphoreParameter{.unique_id = BARRIER});
    }

    ////////////////////////////////////////////////////////////////
    // Kernels
    ////////////////////////////////////////////////////////////////

    const std::string kernel_dir =
        "ttnn/cpp/ttnn/operations/experimental/ccl/reduce_scatter_minimal_async/device/kernels/";
    const std::string kernel_prefix = kernel_dir + (scatter_batches ? "dim_zero_line_" : "line_");

    // Compile-time args the reader and the writer share.
    KernelSpec::CompileTimeArgs dataflow_compile_args = {
        {"ring_size", ring_size},
        {"tile_granularity", tile_granularity},
        {"page_size", page_size},
        {"input_num_pages", input_tensor_num_pages},
        {"sync_with_other_direction", sync_with_other_direction},
    };
    if (scatter_batches) {
        dataflow_compile_args.emplace("output_num_pages", output_tensor_num_pages);
        dataflow_compile_args.emplace("batch_num_pages", input_batch_num_pages);
        dataflow_compile_args.emplace("slice_B", slice_B);
    } else {
        dataflow_compile_args.emplace("input_batch_num_pages", input_batch_num_pages);
        dataflow_compile_args.emplace("input_channel_num_pages", input_channel_num_pages);
        dataflow_compile_args.emplace("output_batch_num_pages", output_batch_num_pages);
        dataflow_compile_args.emplace("output_channel_num_pages", output_channel_num_pages);
        dataflow_compile_args.emplace("input_tensor_B", input_tensor_B);
        dataflow_compile_args.emplace("input_tensor_Wt", input_tensor_Wt);
        dataflow_compile_args.emplace("slice_C", slice_C);
        dataflow_compile_args.emplace("slice_Ht", slice_Ht);
        dataflow_compile_args.emplace("slice_Wt", slice_Wt);
        dataflow_compile_args.emplace("dim", normalized_dim);
        dataflow_compile_args.emplace("runtime_rows", runtime_rows);
        dataflow_compile_args.emplace("num_workers", num_workers);
    }

    // Reader
    KernelSpec reader{
        .unique_id = READER,
        .source = kernel_prefix + "reduce_scatter_minimal_async_reader.cpp",
        .dfb_bindings =
            {ProducerOf(INPUT_DFB, "input"),
             ProducerOf(INTERMEDIATE_DFB, "intermediate"),
             ProducerOf(READER_OUTPUT_DFB, "reader_output")},
        .semaphore_bindings = {{.semaphore_spec_name = FWD_BWD, .accessor_name = "fwd_bwd"}},
        .tensor_bindings =
            {{.tensor_parameter_name = INPUT, .accessor_name = "input"},
             {.tensor_parameter_name = INTERMEDIATE, .accessor_name = "intermediate"},
             {.tensor_parameter_name = OUTPUT, .accessor_name = "output"}},
        .global_semaphore_bindings = {{.global_semaphore_parameter_name = OUT_READY, .accessor_name = "out_ready"}},
        .compile_time_args = dataflow_compile_args,
        .runtime_arg_schema =
            {.runtime_arg_names =
                 {"is_forward",
                  "is_first_device_in_direction",
                  "num_targets_in_direction",
                  "do_final_reduction",
                  "chunks_per_sync",
                  "start_tiles_read",
                  "start_tiles_to_read"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };
    reader.compile_time_args.emplace("my_chip_id", ring_index);

    // Writer: completed below for each (link, direction).
    KernelSpec writer{
        .source = kernel_prefix + "reduce_scatter_minimal_async_writer.cpp",
        .dfb_bindings =
            {ConsumerOf(COMPUTE_OUTPUT_DFB, "compute_output"), ConsumerOf(READER_OUTPUT_DFB, "reader_output")},
        .semaphore_bindings = {{.semaphore_spec_name = FWD_BWD, .accessor_name = "fwd_bwd"}},
        .tensor_bindings =
            {{.tensor_parameter_name = INTERMEDIATE, .accessor_name = "intermediate"},
             {.tensor_parameter_name = OUTPUT, .accessor_name = "output"}},
        .global_semaphore_bindings = {{.global_semaphore_parameter_name = OUT_READY, .accessor_name = "out_ready"}},
        .compile_time_args = dataflow_compile_args,
        .runtime_arg_schema =
            {.runtime_arg_names =
                 {"out_ready_sem_noc0_x",
                  "out_ready_sem_noc0_y",
                  "opposite_core_sem_noc0_x",
                  "opposite_core_sem_noc0_y",
                  "chunks_per_sync",
                  "start_tiles_read",
                  "start_tiles_to_read"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };
    writer.compile_time_args.emplace("contig_pages_advanced", tiles_to_write_per_packet);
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
        reduce_hw_config.unpack_modes[INTERMEDIATE_DFB] = UnpackMode::UnpackToSrc;
    }
    KernelSpec reduce{
        .unique_id = REDUCE,
        .source = kernel_prefix + "reduction.cpp",
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {ConsumerOf(INPUT_DFB, "input"),
             ConsumerOf(INTERMEDIATE_DFB, "intermediate"),
             ProducerOf(COMPUTE_OUTPUT_DFB, "compute_output")},
        .compile_time_args = {{"tile_granularity", tile_granularity}},
        .runtime_arg_schema =
            {.runtime_arg_names = {"num_total_reduction_steps", "start_tiles_read", "start_tiles_to_read"}},
        .hw_config = std::move(reduce_hw_config),
    };
    if (scatter_batches) {
        reduce.compile_time_args.emplace("slice_B", slice_B);
    } else {
        reduce.compile_time_args.emplace("input_tensor_B", input_tensor_B);
        reduce.compile_time_args.emplace("slice_C", slice_C);
        reduce.compile_time_args.emplace("slice_Wt", slice_Wt);
        reduce.compile_time_args.emplace("runtime_rows", runtime_rows);
        reduce.compile_time_args.emplace("num_workers", num_workers);

        for (KernelSpec* kernel : {&reader, &writer}) {
            auto& schema = kernel->runtime_arg_schema;
            schema.runtime_arg_names.push_back("start_pages_read_in_row");
            schema.runtime_arg_names.push_back("start_row_offset");
            schema.runtime_arg_names.push_back("worker_id");
            schema.common_runtime_arg_names = {"input_Ht", "intermediate_half_pages"};
        }
        reduce.runtime_arg_schema.runtime_arg_names.push_back("worker_id");
        reduce.runtime_arg_schema.common_runtime_arg_names = {"input_Ht"};
    }

    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs reduce_run_args{.kernel = REDUCE};
    ProgramRunArgs run_args;
    if (!scatter_batches) {
        reader_run_args.common_runtime_arg_values = {
            {"input_Ht", input_Ht(input_tensor)},
            {"intermediate_half_pages", intermediate_half_pages(intermediate_tensor)}};
        reduce_run_args.common_runtime_arg_values = {{"input_Ht", input_Ht(input_tensor)}};
    }

    std::vector<CoreRange> all_worker_cores;
    all_worker_cores.reserve(num_links * num_directions_per_link * num_workers_per_direction);
    for (uint32_t link = 0; link < num_links; link++) {
        for (uint32_t dir = 0; dir < num_directions_per_link; dir++) {
            const bool is_forward = dir;
            const uint32_t mux_core_idx = (link * num_cores_per_link) + (dir * num_cores_per_direction);
            const uint32_t opposite_mux_core_idx = (link * num_cores_per_link) + ((1 - dir) * num_cores_per_direction);

            /**
             * Every chip has a final reduction step. On the ends, there is only one input to reduce.
             * In the middle, you must reduce from both input directions.
             * FWD/BWD readers need to synchronize in order to avoid race conditions.
             *
             * We'll say that FWD always leads, then signals BWD to follow.
             */
            const bool is_first_device_in_direction = is_forward ? is_first_chip : is_last_chip;
            const uint32_t num_targets_in_direction = is_forward ? num_targets_forward : num_targets_backward;
            // The number of reduction steps is 0 for chips on the ends, or num_targets_in_direction for chips in
            // the middle
            const uint32_t num_intermediate_reduction_steps =
                is_first_device_in_direction ? 0 : num_targets_in_direction;
            const bool do_final_reduction = !is_first_device_in_direction;
            const uint32_t num_total_reduction_steps = num_intermediate_reduction_steps + (do_final_reduction ? 1 : 0);

            const KernelSpecName WRITER = writer_name(link, dir);
            KernelSpec& direction_writer = spec.kernels.emplace_back(writer);
            direction_writer.unique_id = WRITER;
            const auto& route = is_forward ? unicast_forward_args : unicast_backward_args;
            direction_writer.compile_time_args.emplace("route_dst_mesh_id", route[0]);
            direction_writer.compile_time_args.emplace("route_dst_chip_id", route[1]);
            direction_writer.compile_time_args.emplace("is_forward", is_forward);
            direction_writer.compile_time_args.emplace("is_first_device_in_direction", is_first_device_in_direction);
            direction_writer.compile_time_args.emplace("num_targets_in_direction", num_targets_in_direction);
            direction_writer.compile_time_args.emplace("do_final_reduction", do_final_reduction);

            // A line end has no neighbour on one side, so that side's writer binds no mux.
            const auto& neighbor_coord = is_forward ? forward_coord : backward_coord;
            TT_FATAL(
                neighbor_coord.has_value() == (num_targets_in_direction != 0),
                "reduce_scatter line: device {} of {} has {} targets in direction {} but {} neighbour",
                ring_index,
                ring_size,
                num_targets_in_direction,
                dir,
                neighbor_coord.has_value() ? "a" : "no");
            if (neighbor_coord.has_value()) {
                const FabricMuxSpecName MUX{fmt::format("mux_l{}_d{}", link, dir)};
                spec.advanced_options.fabric_muxes.push_back(FabricMuxSpec{
                    .unique_id = MUX,
                    .node = all_cores[mux_core_idx],
                    .target = ttnn::operations::ccl::common::get_fabric_target(
                        *mesh_device,
                        mesh_device->get_fabric_node_id(sender_device_coord),
                        mesh_device->get_fabric_node_id(*neighbor_coord)),
                    .link = link,
                    .num_buffers_per_client = num_mux_buffers,
                    .version_specific_config =
                        FabricMuxSpecV1Config{
                            .noc = NOC::NOC_0,
                            .termination_master =
                                {.kernel = WRITER,
                                 .node = all_cores[mux_core_idx + num_mux_cores_per_direction_per_link]}},
                });
                direction_writer.advanced_options.fabric_mux_bindings = {
                    FabricMuxBinding{.fabric_mux_spec_name = MUX, .accessor_name = "mux"}};
            }

            KernelRunArgs writer_run_args{.kernel = WRITER};
            if (!scatter_batches) {
                writer_run_args.common_runtime_arg_values = reader_run_args.common_runtime_arg_values;
            }
            std::vector<CoreRange> direction_cores;
            direction_cores.reserve(num_workers_per_direction);
            for (uint32_t worker = 0; worker < num_workers_per_direction; worker++) {
                const CoreCoord core = all_cores[mux_core_idx + num_mux_cores_per_direction_per_link + worker];
                direction_cores.emplace_back(core);
                all_worker_cores.emplace_back(core);
                const CoreCoord virtual_core = mesh_device->worker_core_from_logical_core(core);

                // FWD core needs BWD core coordinate for fwd/bwd final reduction sync.
                // For final synchronization, each core needs to know the coordinate of the opposite direction's core.
                const CoreCoord opposite_core_coord = mesh_device->worker_core_from_logical_core(
                    all_cores[opposite_mux_core_idx + num_mux_cores_per_direction_per_link + worker]);

                const uint32_t worker_id = (link * num_workers_per_direction) + worker;
                const auto [start_tiles_read, start_tiles_to_read, start_pages_read_in_row, start_row_offset] =
                    ttnn::experimental::ccl::reduce_scatter_get_tile_offsets(
                        worker_id,
                        num_workers,
                        output_batch_num_pages,
                        output_channel_num_pages,
                        slice_Wt,
                        input_tensor_Wt,
                        normalized_dim);

                // for dim 0 scatters we process each slice in batches
                // for all other dims we process each slice in channels
                const uint32_t tiles_per_worker_per_repeat = start_tiles_to_read - start_tiles_read;
                const uint32_t num_repeats = scatter_batches ? slice_B : slice_C;
                const uint32_t chunks_per_sync_val =
                    chunks_per_sync.value_or(ttnn::experimental::ccl::reduce_scatter_default_chunks_per_sync(
                        topology, tiles_per_worker_per_repeat, num_repeats, tile_granularity));
                log_trace(tt::LogOp, "DEBUG: chunks_per_sync_val: {}", chunks_per_sync_val);

                AddRuntimeArgsForNode(
                    reader_run_args.runtime_arg_values,
                    core,
                    {{"is_forward", is_forward},
                     {"is_first_device_in_direction", is_first_device_in_direction},
                     {"num_targets_in_direction", num_targets_in_direction},
                     {"do_final_reduction", do_final_reduction},
                     {"chunks_per_sync", chunks_per_sync_val},
                     {"start_tiles_read", start_tiles_read},
                     {"start_tiles_to_read", start_tiles_to_read}});
                AddRuntimeArgsForNode(
                    writer_run_args.runtime_arg_values,
                    core,
                    {{"out_ready_sem_noc0_x", static_cast<uint32_t>(virtual_core.x)},
                     {"out_ready_sem_noc0_y", static_cast<uint32_t>(virtual_core.y)},
                     {"opposite_core_sem_noc0_x", static_cast<uint32_t>(opposite_core_coord.x)},
                     {"opposite_core_sem_noc0_y", static_cast<uint32_t>(opposite_core_coord.y)},
                     {"chunks_per_sync", chunks_per_sync_val},
                     {"start_tiles_read", start_tiles_read},
                     {"start_tiles_to_read", start_tiles_to_read}});
                AddRuntimeArgsForNode(
                    reduce_run_args.runtime_arg_values,
                    core,
                    {{"num_total_reduction_steps", num_total_reduction_steps},
                     {"start_tiles_read", start_tiles_read},
                     {"start_tiles_to_read", start_tiles_to_read}});
                if (!scatter_batches) {
                    for (KernelRunArgs* kernel_run_args : {&reader_run_args, &writer_run_args}) {
                        AddRuntimeArgsForNode(
                            kernel_run_args->runtime_arg_values,
                            core,
                            {{"start_pages_read_in_row", start_pages_read_in_row},
                             {"start_row_offset", start_row_offset},
                             {"worker_id", worker_id}});
                    }
                    AddRuntimeArgsForNode(reduce_run_args.runtime_arg_values, core, {{"worker_id", worker_id}});
                }
            }

            spec.work_units.push_back(WorkUnitSpec{
                .name = fmt::format("reduce_scatter_line_l{}_d{}", link, dir),
                .kernels = {READER, WRITER, REDUCE},
                .target_nodes = CoreRangeSet(direction_cores),
            });
            run_args.kernel_run_args.push_back(std::move(writer_run_args));
        }
    }
    spec.kernels.push_back(std::move(reader));
    spec.kernels.push_back(std::move(reduce));
    spec.semaphores.push_back(
        SemaphoreSpec{.unique_id = FWD_BWD, .target_nodes = CoreRangeSet(all_worker_cores).merge_ranges()});

    run_args.kernel_run_args.push_back(std::move(reader_run_args));
    run_args.kernel_run_args.push_back(std::move(reduce_run_args));
    run_args.tensor_args = {
        {INPUT, input_tensor.mesh_tensor()},
        {INTERMEDIATE, intermediate_tensor.mesh_tensor()},
        {OUTPUT, output_tensor.mesh_tensor()}};
    run_args.global_semaphore_args.emplace(OUT_READY, std::cref(out_ready_semaphore));
    if (barrier_semaphore != nullptr) {
        run_args.global_semaphore_args.emplace(BARRIER, std::cref(*barrier_semaphore));
    }

    return {
        .range = ttnn::MeshCoordinateRange(sender_device_coord),
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

ttnn::device_operation::MeshWorkloadArtifacts LineReduceScatterProgramFactory::create_mesh_workload_artifacts(
    const ReduceScatterMinimalAsyncParams& operation_attributes,
    const ReduceScatterMinimalAsyncInputs& tensor_args,
    std::vector<Tensor>& tensor_return_value,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    TT_FATAL(
        operation_attributes.topology == ttnn::ccl::Topology::Linear,
        "LineReduceScatterProgramFactory expects Linear topology");
    const auto& input_tensor = tensor_args.input_tensor;

    ttnn::device_operation::MeshWorkloadArtifacts artifacts;
    const auto coords = tensor_coords.coords();
    artifacts.programs.reserve(coords.size());
    for (const auto& coord : coords) {
        const auto forward_coord = ttnn::ccl::get_physical_neighbor_from_physical_coord(
            input_tensor, coord, 1, operation_attributes.topology, operation_attributes.cluster_axis);
        const auto backward_coord = ttnn::ccl::get_physical_neighbor_from_physical_coord(
            input_tensor, coord, -1, operation_attributes.topology, operation_attributes.cluster_axis);
        TT_FATAL(forward_coord.has_value() || backward_coord.has_value(), "forward_coord or backward_coord is null");

        artifacts.programs.push_back(build_line_reduce_scatter_program(
            input_tensor,
            tensor_return_value.at(0),
            tensor_return_value.at(1),
            coord,
            forward_coord,
            backward_coord,
            operation_attributes.dim,
            operation_attributes.num_links,
            operation_attributes.ring_size,
            ttnn::ccl::get_linearized_index_from_physical_coord(input_tensor, coord, operation_attributes.cluster_axis),
            operation_attributes.semaphore.at(0),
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

tt::tt_metal::ProgramRunArgs LineReduceScatterProgramFactory::override_runtime_arguments(
    const ReduceScatterMinimalAsyncParams& operation_attributes,
    const ReduceScatterMinimalAsyncInputs& tensor_args,
    std::vector<Tensor>& tensor_return_value,
    const ttnn::MeshCoordinateRange& /*range*/) {
    using namespace CMAKE_UNIQUE_NAMESPACE;
    const auto& input_tensor = tensor_args.input_tensor;
    const auto& intermediate_tensor = tensor_return_value.at(0);

    tt::tt_metal::ProgramRunArgs run_args;
    run_args.tensor_args = {
        {INPUT, input_tensor.mesh_tensor()},
        {INTERMEDIATE, intermediate_tensor.mesh_tensor()},
        {OUTPUT, tensor_return_value.at(1).mesh_tensor()}};
    run_args.global_semaphore_args.emplace(OUT_READY, std::cref(operation_attributes.semaphore.at(0)));
    if (const auto* barrier_semaphore = operation_attributes.startup_barrier_semaphore()) {
        run_args.global_semaphore_args.emplace(BARRIER, std::cref(*barrier_semaphore));
    }

    // Every other program has its row count in the cache key.
    if (ReduceScatterMinimalAsyncDeviceOperation::line_runtime_rows(operation_attributes, tensor_args)) {
        const uint32_t rows = input_Ht(input_tensor);
        const uint32_t half_pages = intermediate_half_pages(intermediate_tensor);
        run_args.kernel_run_args.push_back(KernelRunArgs{
            .kernel = READER,
            .common_runtime_arg_values = {{"input_Ht", rows}, {"intermediate_half_pages", half_pages}}});
        run_args.kernel_run_args.push_back(
            KernelRunArgs{.kernel = REDUCE, .common_runtime_arg_values = {{"input_Ht", rows}}});
        for (uint32_t link = 0; link < operation_attributes.num_links; link++) {
            for (uint32_t dir = 0; dir < num_directions_per_link; dir++) {
                run_args.kernel_run_args.push_back(KernelRunArgs{
                    .kernel = writer_name(link, dir),
                    .common_runtime_arg_values = {{"input_Ht", rows}, {"intermediate_half_pages", half_pages}}});
            }
        }
    }
    return run_args;
}

}  // namespace ttnn::experimental::prim

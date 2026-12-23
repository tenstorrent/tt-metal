// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/ccl/strided_all_gather_async/device/strided_all_gather_async_program.hpp"

#include <algorithm>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/experimental/metal2_host_api/fabric_mux_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/common/host/moe_utils.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::experimental::prim {

namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

using namespace tt::tt_metal;

const TensorParamName INPUT{"input"};
const TensorParamName OUTPUT{"output"};

GlobalSemaphoreParamName out_ready_param(uint32_t dir) {
    return GlobalSemaphoreParamName{dir ? "out_ready_forward" : "out_ready_backward"};
}

// The caller's tensors and GlobalSemaphores: bound at the cache miss and again on every cache hit.
void bind_caller_resources(
    ProgramRunArgs& run_args,
    const StridedAllGatherAsyncParams& attributes,
    const StridedAllGatherAsyncInputs& tensor_args,
    const Tensor& output_tensor) {
    run_args.tensor_args.emplace(INPUT, tensor_args.input_tensor.mesh_tensor());
    run_args.tensor_args.emplace(OUTPUT, output_tensor.mesh_tensor());
    for (uint32_t dir = 0; dir < detail::kStridedAllGatherDirectionsPerLink; dir++) {
        run_args.global_semaphore_args.emplace(out_ready_param(dir), std::cref(attributes.semaphore.at(dir)));
    }
}

ttnn::device_operation::MeshWorkloadArtifacts::PerCoordProgram build_program_at(
    const StridedAllGatherAsyncParams& attributes,
    const ttnn::MeshCoordinate& mesh_coordinate,
    const StridedAllGatherAsyncInputs& tensor_args,
    const Tensor& output_tensor) {
    const DFBSpecName OUTPUT_DFB{"output"};

    const auto& input_tensor = tensor_args.input_tensor;
    auto* mesh_device = input_tensor.device();
    const uint32_t num_links = attributes.num_links;
    const uint32_t ring_size = attributes.ring_size;

    const auto forward_coord = ttnn::ccl::get_physical_neighbor_from_physical_coord(
        input_tensor, mesh_coordinate, 1, attributes.topology, attributes.cluster_axis);
    const auto backward_coord = ttnn::ccl::get_physical_neighbor_from_physical_coord(
        input_tensor, mesh_coordinate, -1, attributes.topology, attributes.cluster_axis);
    TT_FATAL(
        forward_coord.has_value() || backward_coord.has_value(),
        "strided_all_gather_async: device {} has no neighbour",
        mesh_coordinate);
    const uint32_t ring_index =
        ttnn::ccl::get_linearized_index_from_physical_coord(input_tensor, mesh_coordinate, attributes.cluster_axis);
    const auto [num_targets_forward, num_targets_backward] =
        ttnn::ccl::get_forward_backward_line_mcast_distance(ring_size, ring_index, attributes.topology, false);
    const auto [unicast_forward_route, unicast_backward_route] =
        ttnn::ccl::get_forward_backward_line_unicast_configuration(
            mesh_coordinate, forward_coord, backward_coord, mesh_device);

    // Worker cores: per link and direction, one mux core, then the workers
    constexpr uint32_t num_directions_per_link = detail::kStridedAllGatherDirectionsPerLink;
    constexpr uint32_t num_mux_cores_per_direction = detail::kStridedAllGatherMuxCoresPerDirection;
    const uint32_t num_workers_per_direction = detail::strided_all_gather_num_workers_per_direction(
        *mesh_device,
        attributes.topology,
        output_tensor.buffer()->size(),
        num_links,
        ring_size,
        attributes.num_workers_per_link);
    const uint32_t num_cores =
        num_links * num_directions_per_link * (num_mux_cores_per_direction + num_workers_per_direction);
    const auto [all_core_range, all_cores] =
        ttnn::ccl::choose_worker_cores(1, num_cores, mesh_device, std::nullopt, CoreCoord(0, 0));

    // Tensor and matmul geometry
    const auto& input_shape = input_tensor.padded_shape();
    const auto& output_shape = output_tensor.padded_shape();
    TT_FATAL(!(input_shape[3] % tt::constants::TILE_WIDTH), "Input tensor width must be a multiple of TILE_WIDTH");
    TT_FATAL(!(output_shape[3] % tt::constants::TILE_WIDTH), "Output tensor width must be a multiple of TILE_WIDTH");
    const uint32_t input_tensor_Wt = input_shape[3] / tt::constants::TILE_WIDTH;
    const uint32_t input_tensor_Ht = input_shape[2] / tt::constants::TILE_HEIGHT;
    const uint32_t output_tensor_Wt = output_shape[3] / tt::constants::TILE_WIDTH;
    const uint32_t output_tensor_Ht = output_shape[2] / tt::constants::TILE_HEIGHT;
    const uint32_t num_batches = input_shape[0] * input_shape[1];

    const uint32_t mm_cores_y = attributes.mm_cores_y.value_or(0);
    const uint32_t mm_block_ht = attributes.mm_block_ht.value_or(0);
    const uint32_t mm_block_wt = attributes.mm_block_wt.value_or(0);
    TT_FATAL(
        mm_cores_y > 0 && mm_block_ht > 0 && mm_block_wt > 0,
        "strided_all_gather_async needs mm_cores_y, mm_block_ht and mm_block_wt, got {}, {} and {}",
        mm_cores_y,
        mm_block_ht,
        mm_block_wt);

    // Flattened for the kernels: device_max_chunks widths per device, unused ones 0
    const auto widths_per_device =
        detail::strided_all_gather_device_chunk_widths(input_tensor_Wt, output_tensor_Wt, mm_block_wt, ring_size);
    std::vector<uint32_t> device_k_block_counts;
    device_k_block_counts.reserve(ring_size);
    for (const auto& widths : widths_per_device) {
        device_k_block_counts.push_back(widths.size());
    }
    const uint32_t device_max_chunks = *std::max_element(device_k_block_counts.begin(), device_k_block_counts.end());
    std::vector<uint32_t> device_chunk_widths(ring_size * device_max_chunks, 0);
    for (uint32_t device = 0; device < ring_size; device++) {
        std::copy(
            widths_per_device[device].begin(),
            widths_per_device[device].end(),
            device_chunk_widths.begin() + (device * device_max_chunks));
    }

    // A scatter write takes up to 4 distinct noc addresses
    constexpr uint32_t max_target_noc_addresses_per_packet = 4;
    const uint32_t page_size = static_cast<uint32_t>(input_tensor.mesh_buffer().page_size());
    const uint32_t num_pages_per_packet =
        tt::tt_fabric::get_tt_fabric_channel_buffer_size_bytes(*mesh_device) / page_size;
    const uint32_t num_tiles_to_write_per_packet = std::min(max_target_noc_addresses_per_packet, num_pages_per_packet);

    const KernelSpec::CompileTimeArgs compile_time_args = {
        {"max_tiles_per_packet", num_tiles_to_write_per_packet},
        {"page_size", page_size},
        {"num_targets_forward_direction", static_cast<uint32_t>(num_targets_forward)},
        {"num_targets_backward_direction", static_cast<uint32_t>(num_targets_backward)},
        {"topology", static_cast<uint32_t>(attributes.topology)},
        {"ring_size", ring_size},
        {"ag_worker_cores", num_links * num_workers_per_direction},
    };

    ProgramSpec spec{
        .name = "strided_all_gather_async",
        .dataflow_buffers = {DataflowBufferSpec{
            .unique_id = OUTPUT_DFB,
            .entry_size = page_size,
            .num_entries = 3 * num_tiles_to_write_per_packet,  // triple buffering
            .data_format_metadata = datatype_to_dataformat_converter(input_tensor.dtype()),
        }},
        .tensor_parameters =
            {
                TensorParameter{.unique_id = INPUT, .spec = input_tensor.tensor_spec()},
                TensorParameter{.unique_id = OUTPUT, .spec = output_tensor.tensor_spec()},
            },
        .global_semaphore_parameters =
            {
                GlobalSemaphoreParameter{.unique_id = out_ready_param(0)},
                GlobalSemaphoreParameter{.unique_id = out_ready_param(1)},
            },
    };

    const auto set_common_run_args = [&](KernelRunArgs& kernel_run_args) {
        kernel_run_args.common_runtime_arg_values = {
            {"my_chip_id", ring_index},
            {"input_tensor_Wt", input_tensor_Wt},
            {"input_tensor_Ht", input_tensor_Ht},
            {"output_tensor_Wt", output_tensor_Wt},
            {"num_batches", num_batches},
            {"mm_block_ht", mm_block_ht},
            {"mm_cores_y", mm_cores_y},
            {"device_max_chunks", device_max_chunks},
        };
        kernel_run_args.common_runtime_array_arg_values = {
            {"device_k_block_counts", device_k_block_counts}, {"device_chunk_widths", device_chunk_widths}};
    };

    // One reader KernelSpec per direction, one writer KernelSpec per link and direction: each writer instance is a
    // client of the mux it binds.
    const auto reader_name = [](uint32_t dir) { return KernelSpecName{fmt::format("reader_d{}", dir)}; };
    std::vector<KernelRunArgs> reader_run_args;
    reader_run_args.reserve(num_directions_per_link);
    for (uint32_t dir = 0; dir < num_directions_per_link; dir++) {
        KernelSpec reader{
            .unique_id = reader_name(dir),
            .source =
                "ttnn/cpp/ttnn/operations/experimental/ccl/strided_all_gather_async/device/kernels/"
                "minimal_default_reader_metal2.cpp",
            .dfb_bindings = {ProducerOf(OUTPUT_DFB, "output")},
            .tensor_bindings =
                {
                    TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"},
                    TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"},
                },
            .global_semaphore_bindings = {GlobalSemaphoreBinding{
                .global_semaphore_parameter_name = out_ready_param(dir), .accessor_name = "out_ready"}},
            .compile_time_args = compile_time_args,
            .runtime_arg_schema =
                {.runtime_arg_names = {"ag_worker_id"},
                 .common_runtime_arg_names =
                     {"my_chip_id",
                      "input_tensor_Wt",
                      "input_tensor_Ht",
                      "output_tensor_Wt",
                      "num_batches",
                      "mm_block_ht",
                      "mm_cores_y",
                      "device_max_chunks"},
                 .common_runtime_array_args =
                     {{.name = "device_k_block_counts", .size = ring_size},
                      {.name = "device_chunk_widths", .size = ring_size * device_max_chunks}}},
            .hw_config = ttnn::create_reader_datamovement_config(),
        };
        reader.compile_time_args.emplace("direction", dir);
        spec.kernels.push_back(std::move(reader));
        set_common_run_args(reader_run_args.emplace_back(KernelRunArgs{.kernel = reader_name(dir)}));
    }

    ProgramRunArgs run_args;
    const auto src_node_id = mesh_device->get_fabric_node_id(mesh_coordinate);
    uint32_t core_id = 0;
    for (uint32_t link = 0; link < num_links; link++) {
        for (uint32_t dir = 0; dir < num_directions_per_link; dir++) {
            const std::string suffix = fmt::format("l{}_d{}", link, dir);
            const KernelSpecName WRITER{"writer_" + suffix};

            // Direction 1 passes slices on to the backward neighbour, direction 0 to the forward one
            const auto& target_coord = dir ? backward_coord : forward_coord;
            const auto& unicast_route = dir ? unicast_backward_route : unicast_forward_route;
            const CoreCoord mux_core = all_cores[core_id++];

            KernelSpec writer{
                .unique_id = WRITER,
                .source =
                    "ttnn/cpp/ttnn/operations/experimental/ccl/strided_all_gather_async/device/kernels/"
                    "minimal_default_writer_metal2.cpp",
                .dfb_bindings = {ConsumerOf(OUTPUT_DFB, "output")},
                .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"}},
                .global_semaphore_bindings = {GlobalSemaphoreBinding{
                    .global_semaphore_parameter_name = out_ready_param(dir), .accessor_name = "out_ready"}},
                .compile_time_args = compile_time_args,
                .compile_time_array_args =
                    {{"unicast_route", std::vector<uint32_t>(unicast_route.begin(), unicast_route.end())}},
                .runtime_arg_schema =
                    {.runtime_arg_names = {"ag_worker_id", "out_ready_sem_noc0_x", "out_ready_sem_noc0_y"},
                     .common_runtime_arg_names =
                         {"my_chip_id",
                          "input_tensor_Wt",
                          "input_tensor_Ht",
                          "output_tensor_Wt",
                          "output_tensor_Ht",
                          "num_batches",
                          "mm_block_ht",
                          "mm_cores_y",
                          "device_max_chunks"},
                     .common_runtime_array_args =
                         {{.name = "device_k_block_counts", .size = ring_size},
                          {.name = "device_chunk_widths", .size = ring_size * device_max_chunks}}},
                .hw_config = ttnn::create_writer_datamovement_config(),
            };
            writer.compile_time_args.emplace("direction", dir);
            // The end of a line has no neighbour in this direction: no mux, the writer only drains or writes locally.
            if (target_coord.has_value()) {
                const tt::tt_metal::experimental::FabricMuxSpecName MUX{"mux_" + suffix};
                spec.advanced_options.fabric_muxes.push_back(tt::tt_metal::experimental::FabricMuxSpec{
                    .unique_id = MUX,
                    .node = mux_core,
                    .target = ttnn::operations::ccl::common::get_fabric_target(
                        *mesh_device, src_node_id, mesh_device->get_fabric_node_id(target_coord.value())),
                    .link = link,
                    .num_buffers_per_client = static_cast<uint8_t>(attributes.num_buffers_per_channel.value_or(1)),
                    .version_specific_config =
                        tt::tt_metal::experimental::FabricMuxSpecV2Config{.forwarder_noc = NOC::RISCV_0_default},
                });
                writer.advanced_options.fabric_mux_bindings.push_back(
                    tt::tt_metal::experimental::FabricMuxBinding{.fabric_mux_spec_name = MUX, .accessor_name = "mux"});
            }
            spec.kernels.push_back(std::move(writer));

            KernelRunArgs writer_run_args{.kernel = WRITER};
            set_common_run_args(writer_run_args);
            writer_run_args.common_runtime_arg_values.emplace("output_tensor_Ht", output_tensor_Ht);
            std::vector<CoreRange> worker_cores;
            worker_cores.reserve(num_workers_per_direction);
            for (uint32_t worker = 0; worker < num_workers_per_direction; worker++) {
                const CoreCoord core = all_cores[core_id++];
                const CoreCoord virtual_core = mesh_device->worker_core_from_logical_core(core);
                const uint32_t ag_worker_id = (link * num_workers_per_direction) + worker;
                worker_cores.emplace_back(core);

                AddRuntimeArgsForNode(reader_run_args[dir].runtime_arg_values, core, {{"ag_worker_id", ag_worker_id}});
                AddRuntimeArgsForNode(
                    writer_run_args.runtime_arg_values,
                    core,
                    {{"ag_worker_id", ag_worker_id},
                     {"out_ready_sem_noc0_x", static_cast<uint32_t>(virtual_core.x)},
                     {"out_ready_sem_noc0_y", static_cast<uint32_t>(virtual_core.y)}});
            }
            run_args.kernel_run_args.push_back(std::move(writer_run_args));
            spec.work_units.push_back(WorkUnitSpec{
                .name = "workers_" + suffix,
                .kernels = {reader_name(dir), WRITER},
                .target_nodes = CoreRangeSet(worker_cores),
            });
        }
    }
    for (auto& kernel_run_args : reader_run_args) {
        run_args.kernel_run_args.push_back(std::move(kernel_run_args));
    }
    bind_caller_resources(run_args, attributes, tensor_args, output_tensor);

    return {
        .range = ttnn::MeshCoordinateRange(mesh_coordinate),
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

ttnn::device_operation::MeshWorkloadArtifacts StridedAllGatherAsyncProgramFactory::create_mesh_workload_artifacts(
    const StridedAllGatherAsyncParams& operation_attributes,
    const StridedAllGatherAsyncInputs& tensor_args,
    Tensor& output_tensor,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    ttnn::device_operation::MeshWorkloadArtifacts artifacts;
    const auto coords = tensor_coords.coords();
    artifacts.programs.reserve(coords.size());
    for (const auto& coord : coords) {
        artifacts.programs.push_back(
            CMAKE_UNIQUE_NAMESPACE::build_program_at(operation_attributes, coord, tensor_args, output_tensor));
    }
    return artifacts;
}

tt::tt_metal::ProgramRunArgs StridedAllGatherAsyncProgramFactory::override_runtime_arguments(
    const StridedAllGatherAsyncParams& operation_attributes,
    const StridedAllGatherAsyncInputs& tensor_args,
    Tensor& output_tensor,
    const ttnn::MeshCoordinateRange& /*range*/) {
    tt::tt_metal::ProgramRunArgs run_args;
    CMAKE_UNIQUE_NAMESPACE::bind_caller_resources(run_args, operation_attributes, tensor_args, output_tensor);
    return run_args;
}

}  // namespace ttnn::experimental::prim

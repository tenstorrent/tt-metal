// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/ccl/strided_reduce_scatter_async/device/strided_reduce_scatter_ring_program_factory.hpp"

#include <algorithm>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/experimental/metal2_host_api/fabric_mux_spec.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/common/host/moe_utils.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/experimental/ccl/reduce_scatter_common/reduce_scatter_program_utils.hpp"

namespace ttnn::operations::experimental::ccl::strided_reduce_scatter_async::detail {

namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

using namespace tt::tt_metal;

const TensorParamName INPUT{"input"};
const TensorParamName INTERMEDIATE{"intermediate"};
const TensorParamName OUTPUT{"output"};
const GlobalSemaphoreParamName OUT_READY_BACKWARD{"out_ready_backward"};
const GlobalSemaphoreParamName OUT_READY_FORWARD{"out_ready_forward"};
const GlobalSemaphoreParamName BATCH_READY{"batch_ready"};
const GlobalSemaphoreParamName BARRIER{"barrier"};

bool uses_barrier_semaphore(const operation_attributes_t& operation_attributes) {
    return operation_attributes.barrier_semaphore.has_value() && !operation_attributes.using_persistent_buffers;
}

// The caller's tensors and GlobalSemaphores: bound at the cache miss and again on every cache hit.
void bind_caller_resources(
    ProgramRunArgs& run_args,
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    const tensor_return_value_t& tensor_return_value) {
    run_args.tensor_args.emplace(INPUT, tensor_args.input_tensor.mesh_tensor());
    run_args.tensor_args.emplace(INTERMEDIATE, tensor_return_value.at(0).mesh_tensor());
    run_args.tensor_args.emplace(OUTPUT, tensor_return_value.at(1).mesh_tensor());
    run_args.global_semaphore_args.emplace(OUT_READY_BACKWARD, std::cref(operation_attributes.semaphore.at(0)));
    run_args.global_semaphore_args.emplace(OUT_READY_FORWARD, std::cref(operation_attributes.semaphore.at(1)));
    run_args.global_semaphore_args.emplace(BATCH_READY, std::cref(operation_attributes.semaphore.at(2)));
    if (uses_barrier_semaphore(operation_attributes)) {
        run_args.global_semaphore_args.emplace(BARRIER, std::cref(operation_attributes.barrier_semaphore.value()));
    }
}

// The algorithm is described above build_ring_strided_reduce_scatter_async_program_artifacts
// (strided_reduce_scatter_async_program.cpp), which the fused matmul op still uses.
ttnn::device_operation::MeshWorkloadArtifacts::PerCoordProgram build_program_at(
    const operation_attributes_t& operation_attributes,
    const ttnn::MeshCoordinate& mesh_coordinate,
    const tensor_args_t& tensor_args,
    const tensor_return_value_t& tensor_return_value) {
    const KernelSpecName READER{"reader"};
    const KernelSpecName REDUCE{"reduce"};
    const DFBSpecName INPUT_DFB{"input"};
    const DFBSpecName INTERMEDIATE_DFB{"intermediate"};
    const DFBSpecName READER_OUTPUT_DFB{"reader_output"};
    const DFBSpecName COMPUTE_OUTPUT_DFB{"compute_output"};

    const auto& input_tensor = tensor_args.input_tensor;
    const auto& intermediate_tensor = tensor_return_value.at(0);
    const auto& output_tensor = tensor_return_value.at(1);
    auto* mesh_device = input_tensor.device();
    const uint32_t num_links = operation_attributes.num_links;
    const uint32_t ring_size = operation_attributes.ring_size;

    auto forward_coord = ::ttnn::ccl::get_physical_neighbor_from_physical_coord(
        input_tensor, mesh_coordinate, 1, operation_attributes.topology, operation_attributes.cluster_axis);
    auto backward_coord = ::ttnn::ccl::get_physical_neighbor_from_physical_coord(
        input_tensor, mesh_coordinate, -1, operation_attributes.topology, operation_attributes.cluster_axis);
    const bool pair_shared_neighbour = ::ttnn::ring_pair_share_neighbour(ring_size, forward_coord, backward_coord);
    TT_FATAL(
        forward_coord.has_value() && backward_coord.has_value(),
        "strided_reduce_scatter_async needs a ring: device {} has no {} neighbour",
        mesh_coordinate,
        forward_coord.has_value() ? "backward" : "forward");
    const uint32_t ring_index = ::ttnn::ccl::get_linearized_index_from_physical_coord(
        input_tensor, mesh_coordinate, operation_attributes.cluster_axis);

    // Worker cores: per link and direction, one mux core, then the workers
    constexpr uint32_t num_directions_per_link = 2;
    constexpr uint32_t num_mux_cores_per_direction_per_link = 1;
    const uint32_t num_workers_per_direction =
        operation_attributes.num_workers_per_link.value_or(ttnn::experimental::ccl::reduce_scatter_default_workers(
            *mesh_device,
            operation_attributes.sub_device_id,
            operation_attributes.topology,
            input_tensor.mesh_buffer().device_local_size(),
            num_links,
            ring_size,
            num_directions_per_link,
            num_mux_cores_per_direction_per_link));
    const uint32_t num_workers = num_links * num_workers_per_direction;
    const uint32_t num_cores_per_link = ttnn::experimental::ccl::reduce_scatter_core_count_per_link(
        num_workers_per_direction, num_directions_per_link, num_mux_cores_per_direction_per_link);
    const auto [all_core_range, all_cores] = ::ttnn::ccl::choose_worker_cores(
        num_links, num_cores_per_link, mesh_device, operation_attributes.sub_device_id);

    // Tensor geometry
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
    const uint32_t input_tensor_B = input_tensor_shape[0];
    const uint32_t input_tensor_Wt = input_tensor_shape[-1] / tt::constants::TILE_WIDTH;
    const uint32_t slice_C = input_tensor_shape[1];
    const uint32_t slice_Ht = input_tensor_shape[-2] / tt::constants::TILE_HEIGHT;
    const uint32_t slice_Wt = input_tensor_Wt / ring_size;

    // MM blocking parameters
    const uint32_t mm_block_ht = operation_attributes.mm_block_ht;
    const uint32_t mm_block_wt = operation_attributes.mm_block_wt;
    const uint32_t mm_cores_y = operation_attributes.mm_cores_y.value_or(tt::div_up(slice_Ht, mm_block_ht));
    const uint32_t mm_N_full_block_wt = operation_attributes.mm_N_full_block_wt.value_or(slice_Wt);
    const uint32_t chunk_width_in_tiles =
        operation_attributes.chunk_width_in_mm_blocks.value_or(tt::div_up(mm_N_full_block_wt, mm_block_wt)) *
        mm_block_wt;
    TT_FATAL(
        chunk_width_in_tiles > 0 && mm_N_full_block_wt > 0 && mm_cores_y > 0,
        "strided_reduce_scatter_async: the chunk width, mm_N_full_block_wt and mm_cores_y must be > 0, got {}, "
        "{} and {}",
        chunk_width_in_tiles,
        mm_N_full_block_wt,
        mm_cores_y);
    const uint32_t chunks_per_mm_N_full_block = tt::div_up(mm_N_full_block_wt, chunk_width_in_tiles);

    // Packets and DFBs: a scatter write takes up to 4 distinct noc addresses
    constexpr uint32_t max_target_noc_addresses_per_packet = 4;
    const uint32_t page_size = static_cast<uint32_t>(input_tensor.mesh_buffer().page_size());
    const uint32_t num_pages_per_packet =
        tt::tt_fabric::get_tt_fabric_channel_buffer_size_bytes(*mesh_device) / page_size;
    const uint32_t num_tiles_to_write_per_packet = std::min(max_target_noc_addresses_per_packet, num_pages_per_packet);
    const uint32_t tile_granularity = num_tiles_to_write_per_packet < 4 ? 4 * num_tiles_to_write_per_packet : 8;
    const uint32_t dfb_num_entries = 3 * tile_granularity;  // triple buffering
    const tt::DataFormat data_format = datatype_to_dataformat_converter(input_tensor.dtype());

    const auto tile_dfb = [&](const DFBSpecName& name) {
        return DataflowBufferSpec{
            .unique_id = name,
            .entry_size = page_size,
            .num_entries = dfb_num_entries,
            .data_format_metadata = data_format,
        };
    };

    const KernelSpec::CompileTimeArgs reduce_compile_args = {
        {"tile_granularity", tile_granularity},
        {"ring_size", ring_size},
        {"num_workers", num_workers},
        {"input_tensor_B", input_tensor_B},
        {"slice_Wt", slice_Wt},
        {"mm_block_ht", mm_block_ht},
        {"mm_cores_y", mm_cores_y},
        {"mm_N_full_block_wt", mm_N_full_block_wt},
        {"chunk_width_in_tiles", chunk_width_in_tiles},
        {"chunks_per_mm_N_full_block", chunks_per_mm_N_full_block},
    };
    KernelSpec::CompileTimeArgs reader_compile_args = reduce_compile_args;
    reader_compile_args.emplace("page_size", page_size);
    reader_compile_args.emplace("input_tensor_Wt", input_tensor_Wt);
    reader_compile_args.emplace("slice_C", slice_C);
    KernelSpec::CompileTimeArgs writer_compile_args = reader_compile_args;
    writer_compile_args.emplace("num_tiles_to_write_per_packet", num_tiles_to_write_per_packet);

    ProgramSpec spec{
        .name = "strided_reduce_scatter_async_ring",
        .dataflow_buffers =
            {tile_dfb(INPUT_DFB),
             tile_dfb(INTERMEDIATE_DFB),
             tile_dfb(READER_OUTPUT_DFB),
             tile_dfb(COMPUTE_OUTPUT_DFB)},
        .tensor_parameters =
            {
                TensorParameter{.unique_id = INPUT, .spec = input_tensor.tensor_spec()},
                TensorParameter{.unique_id = INTERMEDIATE, .spec = intermediate_tensor.tensor_spec()},
                TensorParameter{.unique_id = OUTPUT, .spec = output_tensor.tensor_spec()},
            },
        .global_semaphore_parameters =
            {
                GlobalSemaphoreParameter{.unique_id = OUT_READY_BACKWARD},
                GlobalSemaphoreParameter{.unique_id = OUT_READY_FORWARD},
                GlobalSemaphoreParameter{.unique_id = BATCH_READY},
            },
    };
    const bool use_barrier_sem = uses_barrier_semaphore(operation_attributes);
    if (use_barrier_sem) {
        spec.global_semaphore_parameters.push_back(GlobalSemaphoreParameter{.unique_id = BARRIER});
    }

    spec.kernels.push_back(KernelSpec{
        .unique_id = READER,
        .source = "ttnn/cpp/ttnn/operations/experimental/ccl/strided_reduce_scatter_async/device/kernels/"
                  "minimal_ring_strided_reduce_scatter_async_reader_metal2.cpp",
        .dfb_bindings =
            {ProducerOf(INPUT_DFB, "input"),
             ProducerOf(INTERMEDIATE_DFB, "intermediate"),
             ProducerOf(READER_OUTPUT_DFB, "reader_output")},
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"},
                TensorBinding{.tensor_parameter_name = INTERMEDIATE, .accessor_name = "intermediate"},
            },
        .global_semaphore_bindings =
            {
                GlobalSemaphoreBinding{
                    .global_semaphore_parameter_name = OUT_READY_BACKWARD, .accessor_name = "out_ready_backward"},
                GlobalSemaphoreBinding{
                    .global_semaphore_parameter_name = OUT_READY_FORWARD, .accessor_name = "out_ready_forward"},
            },
        .compile_time_args = std::move(reader_compile_args),
        .runtime_arg_schema =
            {.runtime_arg_names = {"direction", "worker_id"}, .common_runtime_arg_names = {"slice_Ht", "my_chip_id"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    });
    spec.kernels.push_back(KernelSpec{
        .unique_id = REDUCE,
        .source = "ttnn/cpp/ttnn/operations/experimental/ccl/strided_reduce_scatter_async/device/kernels/"
                  "minimal_ring_reduction_metal2.cpp",
        .dfb_bindings =
            {ConsumerOf(INPUT_DFB, "input"),
             ConsumerOf(INTERMEDIATE_DFB, "intermediate"),
             ProducerOf(COMPUTE_OUTPUT_DFB, "compute_output")},
        .compile_time_args = reduce_compile_args,
        .runtime_arg_schema =
            {.runtime_arg_names = {"direction", "worker_id"}, .common_runtime_arg_names = {"slice_Ht", "my_chip_id"}},
        .hw_config = ComputeHardwareConfig{},
    });

    KernelRunArgs reader_run_args{.kernel = READER};
    reader_run_args.common_runtime_arg_values = {{"slice_Ht", slice_Ht}, {"my_chip_id", ring_index}};
    KernelRunArgs reduce_run_args{.kernel = REDUCE};
    reduce_run_args.common_runtime_arg_values = {{"slice_Ht", slice_Ht}, {"my_chip_id", ring_index}};

    const auto [unicast_forward_route, unicast_backward_route] =
        ::ttnn::ccl::get_forward_backward_line_unicast_configuration(
            mesh_coordinate, forward_coord, backward_coord, mesh_device);
    const auto [mcast_forward_route, mcast_backward_route] = ::ttnn::ccl::get_forward_backward_line_mcast_configuration(
        mesh_coordinate, forward_coord, backward_coord, ring_size - 1, ring_size - 1, mesh_device);
    const auto src_node_id = mesh_device->get_fabric_node_id(mesh_coordinate);
    // A 2-device pair splits the forwarding links between the two directions (ring_pair_mux_link).
    std::vector<uint32_t> pair_links;
    if (pair_shared_neighbour) {
        pair_links = tt::tt_fabric::get_forwarding_link_indices(
            *mesh_device, src_node_id, mesh_device->get_fabric_node_id(forward_coord.value()));
    }
    // FabricMuxConfig, which a V1 mux is built from, takes the count as uint8_t and turns 0 into 8.
    const auto requested_mux_buffers = static_cast<uint8_t>(operation_attributes.num_buffers_per_channel.value_or(1));
    const uint8_t num_mux_buffers = requested_mux_buffers == 0 ? uint8_t{8} : requested_mux_buffers;

    // One writer KernelSpec per link and direction: each instance is a client of the mux it binds.
    ProgramRunArgs run_args;
    uint32_t core_id = 0;
    for (uint32_t link = 0; link < num_links; link++) {
        for (uint32_t dir = 0; dir < num_directions_per_link; dir++) {
            const std::string suffix = fmt::format("l{}_d{}", link, dir);
            const KernelSpecName WRITER{"writer_" + suffix};
            const tt::tt_metal::experimental::FabricMuxSpecName MUX{"mux_" + suffix};

            const CoreCoord mux_core = all_cores[core_id++];
            const CoreCoord termination_master_core = all_cores[core_id];
            spec.advanced_options.fabric_muxes.push_back(tt::tt_metal::experimental::FabricMuxSpec{
                .unique_id = MUX,
                .node = mux_core,
                .target = ttnn::operations::ccl::common::get_fabric_target(
                    *mesh_device,
                    src_node_id,
                    mesh_device->get_fabric_node_id(dir ? forward_coord.value() : backward_coord.value())),
                .link =
                    pair_shared_neighbour ? ::ttnn::ring_pair_mux_link(pair_links, link, dir != 0, num_links) : link,
                .num_buffers_per_client = num_mux_buffers,
                .version_specific_config =
                    tt::tt_metal::experimental::FabricMuxSpecV1Config{
                        .noc = NOC::RISCV_0_default,
                        .termination_master = {.kernel = WRITER, .node = termination_master_core}},
            });

            const auto& unicast_route = dir ? unicast_forward_route : unicast_backward_route;
            const auto& mcast_route = dir ? mcast_forward_route : mcast_backward_route;
            KernelSpec writer{
                .unique_id = WRITER,
                .source =
                    "ttnn/cpp/ttnn/operations/experimental/ccl/strided_reduce_scatter_async/device/kernels/"
                    "minimal_ring_strided_reduce_scatter_async_writer_metal2.cpp",
                .dfb_bindings =
                    {ConsumerOf(READER_OUTPUT_DFB, "reader_output"), ConsumerOf(COMPUTE_OUTPUT_DFB, "compute_output")},
                .tensor_bindings =
                    {
                        TensorBinding{.tensor_parameter_name = INTERMEDIATE, .accessor_name = "intermediate"},
                        TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"},
                    },
                .global_semaphore_bindings =
                    {
                        GlobalSemaphoreBinding{
                            .global_semaphore_parameter_name = dir ? OUT_READY_FORWARD : OUT_READY_BACKWARD,
                            .accessor_name = "out_ready"},
                        GlobalSemaphoreBinding{
                            .global_semaphore_parameter_name = BATCH_READY, .accessor_name = "batch_ready"},
                    },
                .compile_time_args = writer_compile_args,
                .compile_time_array_args =
                    {{"unicast_route", std::vector<uint32_t>(unicast_route.begin(), unicast_route.end())},
                     {"mcast_route", std::vector<uint32_t>(mcast_route.begin(), mcast_route.end())}},
                .runtime_arg_schema =
                    {.runtime_arg_names = {"worker_id", "out_ready_sem_noc0_x", "out_ready_sem_noc0_y"},
                     .common_runtime_arg_names = {"slice_Ht", "my_chip_id"}},
                .hw_config = ttnn::create_writer_datamovement_config(),
            };
            writer.compile_time_args.emplace("direction", dir);
            if (use_barrier_sem) {
                writer.compiler_options.defines.emplace("USE_BARRIER_SEM", "1");
                writer.global_semaphore_bindings.push_back(
                    GlobalSemaphoreBinding{.global_semaphore_parameter_name = BARRIER, .accessor_name = "barrier"});
            }
            writer.advanced_options.fabric_mux_bindings.push_back(
                tt::tt_metal::experimental::FabricMuxBinding{.fabric_mux_spec_name = MUX, .accessor_name = "mux"});
            spec.kernels.push_back(std::move(writer));

            KernelRunArgs writer_run_args{.kernel = WRITER};
            writer_run_args.common_runtime_arg_values = {{"slice_Ht", slice_Ht}, {"my_chip_id", ring_index}};
            std::vector<CoreRange> worker_cores;
            worker_cores.reserve(num_workers_per_direction);
            for (uint32_t worker = 0; worker < num_workers_per_direction; worker++) {
                const CoreCoord core = all_cores[core_id++];
                const CoreCoord virtual_core = mesh_device->worker_core_from_logical_core(core);
                const uint32_t worker_id = (link * num_workers_per_direction) + worker;
                worker_cores.emplace_back(core);

                AddRuntimeArgsForNode(
                    reader_run_args.runtime_arg_values, core, {{"direction", dir}, {"worker_id", worker_id}});
                AddRuntimeArgsForNode(
                    reduce_run_args.runtime_arg_values, core, {{"direction", dir}, {"worker_id", worker_id}});
                AddRuntimeArgsForNode(
                    writer_run_args.runtime_arg_values,
                    core,
                    {{"worker_id", worker_id},
                     {"out_ready_sem_noc0_x", static_cast<uint32_t>(virtual_core.x)},
                     {"out_ready_sem_noc0_y", static_cast<uint32_t>(virtual_core.y)}});
            }
            run_args.kernel_run_args.push_back(std::move(writer_run_args));
            spec.work_units.push_back(WorkUnitSpec{
                .name = "workers_" + suffix,
                .kernels = {READER, REDUCE, WRITER},
                .target_nodes = CoreRangeSet(worker_cores),
            });
        }
    }
    run_args.kernel_run_args.push_back(std::move(reader_run_args));
    run_args.kernel_run_args.push_back(std::move(reduce_run_args));
    bind_caller_resources(run_args, operation_attributes, tensor_args, tensor_return_value);

    return {
        .range = ttnn::MeshCoordinateRange(mesh_coordinate),
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

ttnn::device_operation::MeshWorkloadArtifacts
RingStridedReduceScatterMeshWorkloadFactory::create_mesh_workload_artifacts(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    ttnn::device_operation::MeshWorkloadArtifacts artifacts;
    const auto coords = tensor_coords.coords();
    artifacts.programs.reserve(coords.size());
    for (const auto& coord : coords) {
        artifacts.programs.push_back(
            CMAKE_UNIQUE_NAMESPACE::build_program_at(operation_attributes, coord, tensor_args, tensor_return_value));
    }
    return artifacts;
}

tt::tt_metal::ProgramRunArgs RingStridedReduceScatterMeshWorkloadFactory::override_runtime_arguments(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value,
    const ttnn::MeshCoordinateRange& /*range*/) {
    tt::tt_metal::ProgramRunArgs run_args;
    CMAKE_UNIQUE_NAMESPACE::bind_caller_resources(run_args, operation_attributes, tensor_args, tensor_return_value);
    return run_args;
}

}  // namespace ttnn::operations::experimental::ccl::strided_reduce_scatter_async::detail

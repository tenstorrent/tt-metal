// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
///
#include "reduce_to_root_op.hpp"

#include "ttnn/global_semaphore.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/common/host/moe_utils.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/experimental/metal2_host_api/fabric_mux_spec.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include <array>
#include <bit>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace ttnn::operations::ccl {

namespace {
// ccl/ is a unity build, so this file's helpers live in a per-source namespace.
namespace CMAKE_UNIQUE_NAMESPACE {

using namespace tt::tt_metal;
namespace fabric_api = tt::tt_metal::experimental;

KernelSpec make_kernel(const std::string& name, const std::string& file, decltype(KernelSpec::hw_config) hw_config) {
    return KernelSpec{
        .unique_id = KernelSpecName{name},
        .source = "ttnn/cpp/ttnn/operations/ccl/reduce_to_root/device/kernels/" + file,
        .hw_config = std::move(hw_config),
    };
}

// The op runs on a line of 4 devices: sender - root - root2 - sender. In round 1 each sender sends its (l, s, m) tiles
// to its neighbour, which reduces them with its own. In round 2 root2 sends its result to the root, which reduces
// again. Every shard core exchanges with the same core of the neighbour, half of the cores over each link.
ttnn::device_operation::MeshWorkloadArtifacts::PerCoordProgram build_program_at(
    const ReduceToRootOp::operation_attributes_t& operation_attributes,
    const MeshCoordinate& mesh_coordinate,
    const ReduceToRootOp::tensor_args_t& tensor_args,
    const ReduceToRootOp::tensor_return_value_t& output_tensors,
    const std::vector<GlobalSemaphore>& round_semaphores) {
    constexpr uint32_t num_links = 2;

    const DFBSpecName PACKET{"packet"};
    const ScratchpadSpecName PACKET_STAGING{"packet_staging"};
    const TensorParamName INTERMEDIATE{"intermediate"};
    const std::array<GlobalSemaphoreParamName, 2> ROUND_SEM = {
        GlobalSemaphoreParamName{"round1"}, GlobalSemaphoreParamName{"round2"}};

    const auto& input_tensor_l = tensor_args.input_tensor_l;
    auto* mesh_device = input_tensor_l.device();

    // ---------------------------------------------------------------- Role of this device
    auto neighbor = [&](int offset) {
        return ttnn::ccl::get_physical_neighbor_from_physical_coord(
            input_tensor_l, mesh_coordinate, offset, tt::tt_fabric::Topology::Linear, std::nullopt);
    };
    const MeshCoordinate& root_coord = operation_attributes.root_coord;
    const auto forward_coord = neighbor(1);
    const auto backward_coord = neighbor(-1);
    const bool is_root = mesh_coordinate == root_coord;
    const bool is_root2 = !is_root && backward_coord == root_coord;
    const bool is_sender = !is_root && !is_root2 &&
                           ((!backward_coord.has_value() && forward_coord == root_coord) ||
                            (!forward_coord.has_value() && backward_coord.has_value()));
    TT_FATAL(
        is_sender || ((is_root || is_root2) && forward_coord.has_value() && backward_coord.has_value()),
        "ReduceToRoot runs on a line of 4 devices with the root second, but device {} has no role for root {}",
        mesh_coordinate,
        root_coord);

    // ---------------------------------------------------------------- Shapes
    const auto& shard_spec = input_tensor_l.shard_spec().value();
    const std::vector<CoreCoord> shard_cores = corerange_to_cores(shard_spec.grid);
    TT_FATAL(
        shard_cores.size() % num_links == 0,
        "Number of shard cores ({}) must be evenly divisible by number of links ({})",
        shard_cores.size(),
        num_links);
    const uint32_t cores_per_link = shard_cores.size() / num_links;

    const auto& tile = input_tensor_l.tensor_spec().tile();
    TT_FATAL(tile == Tile({8, 32}), "ReduceToRoot reduces 8x32 tiles, got {}x{}", tile.get_height(), tile.get_width());
    const uint32_t page_size = input_tensor_l.tensor_spec().compute_page_size_bytes();
    const uint32_t num_l_tiles = shard_spec.numel() / tile.get_tile_hw();

    // A packet is the l tiles of a core, then its s tile and its m tile.
    const uint32_t packet_size = (num_l_tiles + 2) * page_size;
    const uint32_t fabric_max_payload_size = tt::tt_fabric::get_tt_fabric_max_payload_size_bytes();
    TT_FATAL(
        packet_size <= fabric_max_payload_size,
        "ReduceToRoot needs to send {} B per shard core ({} l pages plus the s and m pages, {} B each), which exceeds "
        "the fabric maximum payload of {} B. Use a narrower l shard or a smaller page size, or raise "
        "max_packet_payload_size_bytes in FabricRouterConfig.",
        packet_size,
        num_l_tiles,
        page_size,
        fabric_max_payload_size);

    const std::vector<CoreCoord> mux_cores = operation_attributes.input_mux_cores.value_or(
        std::vector<CoreCoord>{CoreCoord(2, 0), CoreCoord(2, 1), CoreCoord(2, 2), CoreCoord(2, 3)});

    ProgramSpec spec{.name = "reduce_to_root"};
    ProgramRunArgs run_args;

    // ---------------------------------------------------------------- Resources
    const auto data_format = datatype_to_dataformat_converter(input_tensor_l.dtype());
    auto add_tensor = [&](const TensorParamName& name, const Tensor& tensor) {
        const MeshTensor& mesh_tensor = tensor.mesh_tensor();
        spec.tensor_parameters.push_back(TensorParameter{.unique_id = name, .spec = mesh_tensor.tensor_spec()});
        run_args.tensor_args.emplace(name, mesh_tensor);
    };
    auto add_semaphore = [&](uint32_t round) {
        spec.global_semaphore_parameters.push_back(GlobalSemaphoreParameter{.unique_id = ROUND_SEM[round]});
        run_args.global_semaphore_args.emplace(ROUND_SEM[round], round_semaphores[round]);
    };
    auto add_tiles_dfb = [&](const std::string& name, uint32_t num_tiles) {
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = DFBSpecName{name},
            .entry_size = page_size,
            .num_entries = num_tiles,
            .data_format_metadata = data_format,
            .tile_format_metadata = tile});
    };
    auto bind_tensors = [&](KernelSpec& kernel, const std::vector<std::string>& names) {
        for (const auto& name : names) {
            kernel.tensor_bindings.push_back(
                TensorBinding{.tensor_parameter_name = TensorParamName{name}, .accessor_name = name});
        }
    };
    auto semaphore_binding = [&](uint32_t round, const std::string& accessor) {
        return GlobalSemaphoreBinding{.global_semaphore_parameter_name = ROUND_SEM[round], .accessor_name = accessor};
    };
    const decltype(KernelSpec::compile_time_args) shape_args = {
        {"num_l_tiles", num_l_tiles}, {"page_bytes", page_size}};

    add_tensor(INTERMEDIATE, output_tensors[0][0]);
    add_tensor(TensorParamName{"input_l"}, tensor_args.input_tensor_l);
    add_tensor(TensorParamName{"input_s"}, tensor_args.input_tensor_s);
    add_tensor(TensorParamName{"input_m"}, tensor_args.input_tensor_m);
    add_semaphore(0);
    if (!is_sender) {
        add_semaphore(1);
    }

    // ---------------------------------------------------------------- Kernels that are the same on both links
    std::vector<KernelSpec> common_kernels;
    if (is_sender) {
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = PACKET, .entry_size = packet_size, .num_entries = 1, .data_format_metadata = data_format});
        KernelSpec reader =
            make_kernel("sender_reader", "sender_reader_kernel.cpp", ttnn::create_reader_datamovement_config());
        reader.dfb_bindings = {ProducerOf(PACKET, "packet")};
        reader.compile_time_args = shape_args;
        bind_tensors(reader, {"input_l", "input_s", "input_m"});
        common_kernels.push_back(std::move(reader));
    } else {
        // The reduction's first operand is the received data on the root and the local data on root2.
        const auto compute_config = ttnn::init_device_compute_kernel_config(
            mesh_device->arch(), std::nullopt, MathFidelity::HiFi4, true, false, false);
        const auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
            get_compute_kernel_config_args(mesh_device->arch(), compute_config);
        ComputeHardwareConfig compute_hw_config{
            .fpu_math_fidelity = math_fidelity,
            .sfpu_precision_mode = math_approx_mode ? Precision::Approximate : Precision::Precise,
            .enable_32_bit_dest = true};
        KernelSpec compute = make_kernel("compute", "compute_kernel.cpp", {});
        compute.compiler_options.opt_level = KernelBuildOptLevel::O3;
        compute.compile_time_args = {
            {"num_l_tiles", num_l_tiles}, {"scale_fp32", std::bit_cast<uint32_t>(operation_attributes.scale_fp32)}};

        auto consume = [&](const std::string& name) {
            compute.dfb_bindings.push_back(ConsumerOf(DFBSpecName{name}, name));
            if (data_format == tt::DataFormat::Float32) {
                compute_hw_config.unpack_modes.emplace(DFBSpecName{name}, UnpackMode::UnpackToSrc);
            }
        };
        auto produce = [&](const std::string& name) {
            compute.dfb_bindings.push_back(ProducerOf(DFBSpecName{name}, name));
        };
        for (const auto& [name, num_tiles] : std::vector<std::pair<std::string, uint32_t>>{
                 {"l1", num_l_tiles}, {"s1", 1}, {"m1", 1}, {"l2", num_l_tiles}, {"s2", 1}, {"m2", 1}}) {
            add_tiles_dfb(name, num_tiles);
            consume(name);
        }
        for (const auto& [name, num_tiles] :
             std::vector<std::pair<std::string, uint32_t>>{{"out_l", num_l_tiles}, {"out_s", 1}, {"out_m", 1}}) {
            add_tiles_dfb(name, num_tiles);
            produce(name);
        }
        std::vector<std::pair<std::string, uint32_t>> compute_only = {
            {"p1", 1},
            {"p2", 1},
            {"m_temp", 1},
            {"s1_temp", 1},
            {"s2_temp", 1},
            {"l1_temp", num_l_tiles},
            {"l2_temp", num_l_tiles}};
        if (is_root) {
            compute.compiler_options.defines.emplace("HAS_ROUND2", "1");
            compute_only.insert(
                compute_only.end(), {{"round1_l", num_l_tiles}, {"round1_s", 1}, {"round1_m", 1}, {"s_recip", 1}});
        }
        for (const auto& [name, num_tiles] : compute_only) {
            add_tiles_dfb(name, num_tiles);
            produce(name);
            consume(name);
        }
        compute.hw_config = std::move(compute_hw_config);
        common_kernels.push_back(std::move(compute));
    }
    if (is_root) {
        add_tensor(TensorParamName{"output_l"}, output_tensors[1][0]);
        add_tensor(TensorParamName{"output_s"}, output_tensors[1][1]);
        add_tensor(TensorParamName{"output_m"}, output_tensors[1][2]);
        KernelSpec writer =
            make_kernel("root_writer", "root_receive_writer_kernel.cpp", ttnn::create_writer_datamovement_config());
        writer.dfb_bindings = {
            ConsumerOf(DFBSpecName{"out_l"}, "out_l"),
            ConsumerOf(DFBSpecName{"out_s"}, "out_s"),
            ConsumerOf(DFBSpecName{"out_m"}, "out_m")};
        writer.compile_time_args = shape_args;
        bind_tensors(writer, {"output_l", "output_s", "output_m"});
        common_kernels.push_back(std::move(writer));
    }
    if (is_root2) {
        spec.scratchpads.push_back(ScratchpadSpec{.unique_id = PACKET_STAGING, .size_per_node = packet_size});
    }

    // ---------------------------------------------------------------- Kernels that use the fabric, one spec per link
    const auto src_fabric_node_id = mesh_device->get_fabric_node_id(mesh_coordinate);
    for (uint32_t link = 0; link < num_links; link++) {
        const std::vector<CoreCoord> link_cores(
            shard_cores.begin() + link * cores_per_link, shard_cores.begin() + (link + 1) * cores_per_link);
        std::vector<KernelSpecName> work_unit_kernels;
        work_unit_kernels.reserve(common_kernels.size() + 2);
        for (const auto& kernel : common_kernels) {
            work_unit_kernels.push_back(kernel.unique_id);
        }

        // Put a mux to `peer` on `mux_core` and make the link's cores its clients.
        auto bind_mux = [&](KernelSpec& kernel,
                            const std::string& accessor,
                            const CoreCoord& mux_core,
                            const MeshCoordinate& peer) {
            const fabric_api::FabricMuxSpecName mux_name{kernel.unique_id.get() + "_" + accessor};
            spec.advanced_options.fabric_muxes.push_back(fabric_api::FabricMuxSpec{
                .unique_id = mux_name,
                .node = mux_core,
                .target =
                    common::get_fabric_target(*mesh_device, src_fabric_node_id, mesh_device->get_fabric_node_id(peer)),
                .link = link,
                .num_buffers_per_client = 2,
                .version_specific_config = fabric_api::FabricMuxSpecV1Config{
                    .noc = NOC::NOC_0,
                    .termination_master = {.kernel = kernel.unique_id, .node = link_cores.front()}}});
            kernel.advanced_options.fabric_mux_bindings.push_back(
                fabric_api::FabricMuxBinding{.fabric_mux_spec_name = mux_name, .accessor_name = accessor});
        };
        auto add_fabric_kernel = [&](KernelSpec kernel) {
            kernel.compile_time_args = shape_args;
            kernel.runtime_arg_schema = {.runtime_arg_names = {"core_noc_x", "core_noc_y"}};
            KernelRunArgs kernel_run_args{.kernel = kernel.unique_id};
            for (const auto& core : link_cores) {
                const auto virtual_core = mesh_device->worker_core_from_logical_core(core);
                AddRuntimeArgsForNode(
                    kernel_run_args.runtime_arg_values,
                    core,
                    {{"core_noc_x", virtual_core.x}, {"core_noc_y", virtual_core.y}});
            }
            run_args.kernel_run_args.push_back(std::move(kernel_run_args));
            work_unit_kernels.push_back(kernel.unique_id);
            spec.kernels.push_back(std::move(kernel));
        };

        const CoreCoord& first_mux_core = mux_cores[2 * link];
        const CoreCoord& second_mux_core = mux_cores[2 * link + 1];
        const std::string link_suffix = fmt::format("_l{}", link);
        if (is_sender) {
            KernelSpec writer = make_kernel(
                "sender_writer" + link_suffix, "sender_writer_kernel.cpp", ttnn::create_writer_datamovement_config());
            writer.dfb_bindings = {ConsumerOf(PACKET, "packet")};
            writer.global_semaphore_bindings = {semaphore_binding(0, "round_sem")};
            bind_tensors(writer, {"intermediate"});
            bind_mux(writer, "mux", first_mux_core, forward_coord.has_value() ? *forward_coord : *backward_coord);
            add_fabric_kernel(std::move(writer));
        } else {
            KernelSpec reader = make_kernel(
                "receive_reader" + link_suffix, "receive_reader_kernel.cpp", ttnn::create_reader_datamovement_config());
            const std::string local = is_root ? "2" : "1";
            const std::string received = is_root ? "1" : "2";
            for (const std::string tensor : {"l", "s", "m"}) {
                reader.dfb_bindings.push_back(ProducerOf(DFBSpecName{tensor + local}, "local_" + tensor));
                reader.dfb_bindings.push_back(ProducerOf(DFBSpecName{tensor + received}, "received_" + tensor));
            }
            reader.global_semaphore_bindings = {semaphore_binding(0, "round1_sem")};
            bind_tensors(reader, {"input_l", "input_s", "input_m", "intermediate"});
            bind_mux(reader, "round1_mux", first_mux_core, is_root ? *backward_coord : *forward_coord);
            if (is_root) {
                reader.compiler_options.defines.emplace("HAS_ROUND2", "1");
                reader.global_semaphore_bindings.push_back(semaphore_binding(1, "round2_sem"));
                bind_mux(reader, "round2_mux", second_mux_core, *forward_coord);
            }
            add_fabric_kernel(std::move(reader));
        }
        if (is_root2) {
            KernelSpec writer = make_kernel(
                "root2_writer" + link_suffix, "root2_writer_kernel.cpp", ttnn::create_writer_datamovement_config());
            writer.dfb_bindings = {
                ConsumerOf(DFBSpecName{"out_l"}, "out_l"),
                ConsumerOf(DFBSpecName{"out_s"}, "out_s"),
                ConsumerOf(DFBSpecName{"out_m"}, "out_m")};
            writer.scratchpad_bindings = {
                ScratchpadBinding{.scratchpad_spec_name = PACKET_STAGING, .accessor_name = "packet"}};
            writer.global_semaphore_bindings = {semaphore_binding(1, "round_sem")};
            bind_tensors(writer, {"intermediate"});
            bind_mux(writer, "mux", second_mux_core, *backward_coord);
            add_fabric_kernel(std::move(writer));
        }

        spec.work_units.push_back(WorkUnitSpec{
            .name = "link" + link_suffix,
            .kernels = std::move(work_unit_kernels),
            .target_nodes = CoreRangeSet(link_cores)});
    }
    for (auto& kernel : common_kernels) {
        spec.kernels.push_back(std::move(kernel));
    }

    return {
        .range = ttnn::MeshCoordinateRange(mesh_coordinate),
        .spec = std::move(spec),
        .run_params = std::move(run_args)};
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

ttnn::device_operation::MeshWorkloadArtifacts ReduceToRootOp::ReduceToRoot::create_mesh_workload_artifacts(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    auto* mesh_device = tensor_args.input_tensor_l.device();
    const auto sub_device_id = mesh_device->get_sub_device_ids().at(0);
    const auto available_cores =
        mesh_device->worker_cores(tt::tt_metal::HalProgrammableCoreType::TENSIX, sub_device_id);

    ttnn::device_operation::MeshWorkloadArtifacts artifacts;
    // One semaphore per round
    for (uint32_t round = 0; round < 2; ++round) {
        artifacts.global_semaphores.push_back(
            ttnn::global_semaphore::create_global_semaphore(mesh_device, available_cores, 0));
    }
    tt::tt_metal::distributed::Synchronize(*mesh_device, std::nullopt, {});

    for (const auto& coord : tensor_coords.coords()) {
        artifacts.programs.push_back(CMAKE_UNIQUE_NAMESPACE::build_program_at(
            operation_attributes, coord, tensor_args, tensor_return_value, artifacts.global_semaphores));
    }
    return artifacts;
}

}  // namespace ttnn::operations::ccl

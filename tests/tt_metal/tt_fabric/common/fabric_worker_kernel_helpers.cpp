// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "fabric_worker_kernel_helpers.hpp"
#include "fabric_fixture.hpp"
#include "fabric_command_interface.hpp"
#include "impl/context/metal_context.hpp"
#include "tt_metal/fabric/control_plane.hpp"
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <llrt/tt_cluster.hpp>

namespace tt::tt_fabric::test_utils {

// Import FabricNodeId into this namespace
using FabricNodeId = tt::tt_fabric::FabricNodeId;

// Default packet payload size for traffic generation
constexpr uint32_t PACKET_PAYLOAD_SIZE_DEFAULT = 256;

// Memory region sizes
constexpr uint32_t SOURCE_BUFFER_SIZE = 0x1000;  // 4KB for source buffer

WorkerMemoryLayout allocate_worker_memory() {

    const auto& hal = tt::tt_metal::MetalContext::instance().hal();

    // Get the unreserved L1 base address for Tensix cores from HAL
    uint32_t l1_unreserved_base = hal.get_dev_addr(
        tt::tt_metal::HalProgrammableCoreType::TENSIX, tt::tt_metal::HalL1MemAddrType::DEFAULT_UNRESERVED);

    // Get L1 alignment requirement
    size_t l1_alignment = hal.get_alignment(tt::tt_metal::HalMemType::L1);

    // Calculate addresses before struct initialization to avoid using uninitialized values
    uint32_t source_buffer_addr = tt::align(l1_unreserved_base, l1_alignment);
    uint32_t teardown_signal_addr = tt::align(source_buffer_addr + SOURCE_BUFFER_SIZE, l1_alignment);

    WorkerMemoryLayout layout = {
        .source_buffer_address = source_buffer_addr,
        .teardown_signal_address = teardown_signal_addr,
        .packet_payload_size_bytes = PACKET_PAYLOAD_SIZE_DEFAULT};

    return layout;
}

std::shared_ptr<tt_metal::Program> create_traffic_generator_program(
    const std::shared_ptr<tt_metal::distributed::MeshDevice>& device,
    const tt::tt_metal::CoreCoord& logical_core,
    const FabricNodeId& dest_fabric_node,
    const WorkerMemoryLayout& mem_layout) {
    using namespace tt::tt_metal;
    using tt::tt_metal::experimental::Fabric1DTargets;
    using tt::tt_metal::experimental::FabricConnectionBinding;
    using tt::tt_metal::experimental::FabricConnectionsSpec;
    using tt::tt_metal::experimental::FabricConnectionsSpecName;

    // Get source fabric node ID from logical first device
    auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    const auto device_id = device->get_device_ids()[0];
    FabricNodeId src_fabric_node = control_plane.get_fabric_node_id_from_physical_chip_id(device_id);
    // Target core on remote chip for traffic destination
    tt::tt_metal::CoreCoord remote_logical_core(0, 0);

    // Get remote buffer address from HAL (use unreserved L1 space on remote core)
    const auto& hal = tt::tt_metal::MetalContext::instance().hal();
    uint32_t remote_buffer_addr = hal.get_dev_addr(
        tt::tt_metal::HalProgrammableCoreType::TENSIX, tt::tt_metal::HalL1MemAddrType::DEFAULT_UNRESERVED);

    // Get the physical NOC coords for the remote core
    auto physical_core = device->worker_core_from_logical_core(remote_logical_core);

    // The destination is the neighbour of the source chip: the fabric connection targets its direction.
    const auto direction = control_plane.get_forwarding_direction(src_fabric_node, dest_fabric_node);
    TT_FATAL(
        direction.has_value(),
        "No forwarding direction found for source {} to destination {}",
        src_fabric_node,
        dest_fabric_node);

    KernelSpec kernel{
        .unique_id = KernelSpecName{"traffic_generator"},
        .source = std::filesystem::path{
            "tests/tt_metal/tt_fabric/fabric_data_movement/kernels/fabric_traffic_generator.cpp"},
        .num_threads = 1,
        .hw_config =
            DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0},
            },
    };
    kernel.advanced_options.fabric_connection_bindings = {FabricConnectionBinding{
        .fabric_connections_spec_name = FabricConnectionsSpecName{"to_dest"}, .accessor_name = "to_dest"}};
    kernel.runtime_arg_schema.common_runtime_arg_names = {
        "packet_payload_size_bytes", "teardown_signal_address", "virt_noc_x", "virt_noc_y", "remote_buffer_addr"};

    ProgramSpec spec;
    spec.name = "fabric_traffic_generator";
    spec.work_units = {WorkUnitSpec{
        .name = "traffic_generator", .kernels = {KernelSpecName{"traffic_generator"}}, .target_nodes = logical_core}};
    spec.kernels = {std::move(kernel)};
    spec.advanced_options.fabric_connections = {FabricConnectionsSpec{
        .unique_id = FabricConnectionsSpecName{"to_dest"},
        .targets = Fabric1DTargets{*direction},
        .links = {{logical_core, 0}}}};

    ProgramRunArgs args;
    args.kernel_run_args.push_back(ProgramRunArgs::KernelRunArgs{
        .kernel = KernelSpecName{"traffic_generator"},
        .common_runtime_arg_values =
            {{"packet_payload_size_bytes", mem_layout.packet_payload_size_bytes},
             {"teardown_signal_address", mem_layout.teardown_signal_address},
             {"virt_noc_x", static_cast<uint32_t>(physical_core.x)},
             {"virt_noc_y", static_cast<uint32_t>(physical_core.y)},
             {"remote_buffer_addr", remote_buffer_addr}},
    });

    auto program = std::make_shared<tt_metal::Program>(*device, spec);
    program->set_program_run_args(args);
    return program;
}

void signal_worker_teardown(
    const std::shared_ptr<tt_metal::distributed::MeshDevice>& mesh_device,
    const tt::tt_metal::CoreCoord& logical_core,
    uint32_t teardown_signal_address) {

    // Write WORKER_TEARDOWN (1) to the teardown signal mailbox in L1
    // This signals the kernel to exit its main loop

    std::vector<uint32_t> data = {WORKER_TEARDOWN};

    auto virtual_core = mesh_device->virtual_core_from_logical_core(logical_core, CoreType::WORKER);

    // Use Cluster::write_core() to write to L1 on the device
    tt::tt_metal::MetalContext::instance().get_cluster().write_core(
        data.data(),
        sizeof(uint32_t),
        tt_cxy_pair(mesh_device->get_device_ids()[0], virtual_core),
        teardown_signal_address);
}

} // namespace tt::tt_fabric::test_utils

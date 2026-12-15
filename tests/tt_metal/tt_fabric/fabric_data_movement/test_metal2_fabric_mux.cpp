// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// End-to-end tests of Metal 2.0 fabric muxes (ProgramAdvancedOptions::fabric_muxes): Metal 2.0 client kernels on
// several nodes connect to one fabric mux from a binding token and up() a GlobalSemaphore on a neighbouring chip, where
// a Metal 2.0 receiver kernel down()s every increment.

#include <gtest/gtest.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/memory/cross_program/global_semaphore.hpp>
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "fabric_fixture.hpp"
#include "utils.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "impl/context/metal_context.hpp"

namespace tt::tt_fabric::fabric_router_tests {
namespace {

using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRange;
using tt::tt_metal::CoreRangeSet;
using tt::tt_metal::GlobalSemaphore;
using tt::tt_metal::ProgramSpec;
using tt::tt_metal::distributed::MeshDevice;
using tt::tt_metal::distributed::MeshWorkload;
using tt::tt_metal::experimental::FabricMuxBinding;
using tt::tt_metal::experimental::FabricMuxSpec;
using tt::tt_metal::experimental::FabricMuxSpecName;
using tt::tt_metal::experimental::FabricMuxSpecV1Config;
using tt::tt_metal::experimental::FabricMuxSpecV2Config;

constexpr uint32_t kIncrements = 32;
constexpr uint32_t kReportNotWritten = 0xFFFFFFFF;
const CoreCoord kMuxNode{0, 0};
const CoreRange kClientNodes{CoreCoord{1, 0}, CoreCoord{3, 0}};
constexpr uint32_t kNumClients = 3;
constexpr uint8_t kBuffersPerClient = 2;
const CoreCoord kReceiverNode{0, 0};

// Connects to the V1 mux of the binding token fabric_mux::v1::to_receiver, up()s the receiver's GlobalSemaphore
// `increments` times through it, and then ends its mux client.
constexpr const char* kV1ClientSource = R"(
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/global_semaphore.h"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_mux_interface.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"

void kernel_main() {
    constexpr auto token = fabric_mux::v1::to_receiver;
    auto mux = tt::tt_fabric::build_connection_to_program_local_fabric_mux<token.num_buffers_per_client()>(token);
    tt::tt_fabric::fabric_client_connect(mux);
    auto* hdr = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(PacketHeaderPool::allocate_header());
    const GlobalSemaphore::ToChip chip{.num_hops = 1};
    GlobalSemaphore sem(get_arg(args::sem_addr));
    Noc noc;
    for (uint32_t i = 0; i < get_arg(args::increments); i++) {
        sem.up(mux, hdr, chip, noc, get_arg(args::dst_noc_x), get_arg(args::dst_noc_y), 1);
    }
    tt::tt_fabric::fabric_client_disconnect(mux);
    tt::tt_fabric::fabric_endpoint_terminate(token);
}
)";

// Connects to the V2 mux of the binding token fabric_mux::v2::to_receiver, up()s the receiver's GlobalSemaphore
// `increments` times through it, and then ends its mux client.
constexpr const char* kV2ClientSource = R"(
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/global_semaphore.h"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_mux_v2_sender.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"

void kernel_main() {
    constexpr auto token = fabric_mux::v2::to_receiver;
    auto mux = tt::tt_fabric::FabricMuxV2Sender<false, token.num_buffers_per_client()>::build_from_binding(token);
    mux.open();
    auto* hdr = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(PacketHeaderPool::allocate_header());
    const GlobalSemaphore::ToChip chip{.num_hops = 1};
    GlobalSemaphore sem(get_arg(args::sem_addr));
    Noc noc;
    for (uint32_t i = 0; i < get_arg(args::increments); i++) {
        sem.up(mux, hdr, chip, noc, get_arg(args::dst_noc_x), get_arg(args::dst_noc_y), 1);
    }
    mux.close();
}
)";

// Like kV1ClientSource, but returns without disconnecting or ending its use of the mux.
constexpr const char* kV1ClientThatDoesNotEndSource = R"(
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/global_semaphore.h"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_mux_interface.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"

void kernel_main() {
    constexpr auto token = fabric_mux::v1::to_receiver;
    auto mux = tt::tt_fabric::build_connection_to_program_local_fabric_mux<token.num_buffers_per_client()>(token);
    tt::tt_fabric::fabric_client_connect(mux);
    auto* hdr = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(PacketHeaderPool::allocate_header());
    const GlobalSemaphore::ToChip chip{.num_hops = 1};
    GlobalSemaphore sem(get_arg(args::sem_addr));
    Noc noc;
    for (uint32_t i = 0; i < get_arg(args::increments); i++) {
        sem.up(mux, hdr, chip, noc, get_arg(args::dst_noc_x), get_arg(args::dst_noc_y), 1);
    }
}
)";

// Like kV2ClientSource, but returns without closing its sender.
constexpr const char* kV2ClientThatDoesNotCloseSource = R"(
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/global_semaphore.h"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_mux_v2_sender.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"

void kernel_main() {
    constexpr auto token = fabric_mux::v2::to_receiver;
    auto mux = tt::tt_fabric::FabricMuxV2Sender<false, token.num_buffers_per_client()>::build_from_binding(token);
    mux.open();
    auto* hdr = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(PacketHeaderPool::allocate_header());
    const GlobalSemaphore::ToChip chip{.num_hops = 1};
    GlobalSemaphore sem(get_arg(args::sem_addr));
    Noc noc;
    for (uint32_t i = 0; i < get_arg(args::increments); i++) {
        sem.up(mux, hdr, chip, noc, get_arg(args::dst_noc_x), get_arg(args::dst_noc_y), 1);
    }
}
)";

// Like kV2ClientThatDoesNotCloseSource, but its sender stages packets until the mux is ready (EAGER_STAGING).
constexpr const char* kV2StagingClientThatDoesNotCloseSource = R"(
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/global_semaphore.h"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_mux_v2_sender.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"

void kernel_main() {
    constexpr auto token = fabric_mux::v2::to_receiver;
    auto mux = tt::tt_fabric::FabricMuxV2Sender<true, token.num_buffers_per_client()>::build_from_binding(token);
    mux.open();
    auto* hdr = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(PacketHeaderPool::allocate_header());
    const GlobalSemaphore::ToChip chip{.num_hops = 1};
    GlobalSemaphore sem(get_arg(args::sem_addr));
    Noc noc;
    for (uint32_t i = 0; i < get_arg(args::increments); i++) {
        sem.up(mux, hdr, chip, noc, get_arg(args::dst_noc_x), get_arg(args::dst_noc_y), 1);
    }
}
)";

// A client that never uses its mux binding.
constexpr const char* kClientThatDoesNotUseTheMuxSource = R"(
void kernel_main() {}
)";

// Down()s `expected` increments, then writes {expected, remaining value} to report_addr.
constexpr const char* kReceiverSource = R"(
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/global_semaphore.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    const uint32_t expected = get_arg(args::expected);
    GlobalSemaphore sem(global_sem::remote);
    sem.down(expected);
    volatile tt_l1_ptr uint32_t* report = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg(args::report_addr));
    report[0] = expected;
    report[1] = sem.value();
}
)";

// Two neighbouring chips: the clients and their mux run on src_device, the receiver on dst_device.
struct NeighbourPairForTest {
    std::shared_ptr<MeshDevice> src_device;
    std::shared_ptr<MeshDevice> dst_device;
    RoutingDirection direction;  // from the clients' chip to the receiver's chip
};

// Not a public API: the first pair of neighbouring chips that the fixture opened, if any.
std::optional<NeighbourPairForTest> FindNeighbourPairForTest(BaseFabricFixture* fixture) {
    for (const auto direction : {RoutingDirection::E, RoutingDirection::W, RoutingDirection::N, RoutingDirection::S}) {
        FabricNodeId src_node(MeshId{0}, 0);
        FabricNodeId dst_node(MeshId{0}, 0);
        ChipId src_chip = 0;
        ChipId dst_chip = 0;
        if (find_device_with_neighbor_in_direction(fixture, src_node, dst_node, src_chip, dst_chip, direction)) {
            return NeighbourPairForTest{fixture->get_device(src_chip), fixture->get_device(dst_chip), direction};
        }
    }
    return std::nullopt;
}

// A ProgramSpec with `mux` and one RISCV_0 kernel "client" on kClientNodes, built from `source`, that binds `mux` as
// fabric_mux::<version>::to_receiver. The client also has the per-node arg client_index, so its mux args do not start
// at its first runtime arg.
ProgramSpec MakeClientsSpecForTest(const char* source, FabricMuxSpec mux) {
    using namespace tt::tt_metal;
    KernelSpec client{
        .unique_id = KernelSpecName{"client"},
        .source = KernelSpec::SourceCode{source},
        .num_threads = 1,
        .hw_config =
            DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0},
            },
    };
    client.advanced_options.fabric_mux_bindings = {
        FabricMuxBinding{.fabric_mux_spec_name = mux.unique_id, .accessor_name = "to_receiver"}};
    client.runtime_arg_schema.runtime_arg_names = {"client_index"};
    client.runtime_arg_schema.common_runtime_arg_names = {"sem_addr", "dst_noc_x", "dst_noc_y", "increments"};
    ProgramSpec spec;
    spec.name = "metal2_fabric_mux_clients";
    spec.kernels = {client};
    spec.advanced_options.fabric_muxes = {std::move(mux)};
    spec.work_units = {
        WorkUnitSpec{.name = "clients", .kernels = {KernelSpecName{"client"}}, .target_nodes = kClientNodes}};
    return spec;
}

// The clients' run args: each client up()s `sem` `increments` times on kReceiverNode of the receiver's chip. The
// client_index of each client is its position in kClientNodes.
tt::tt_metal::ProgramRunArgs MakeClientsRunArgsForTest(
    const NeighbourPairForTest& pair, const GlobalSemaphore& sem, uint32_t increments = kIncrements) {
    using namespace tt::tt_metal;
    const CoreCoord dst_virtual = pair.dst_device->worker_core_from_logical_core(kReceiverNode);
    ProgramRunArgs::KernelRunArgs::RuntimeArgValues per_node_args;
    uint32_t client_index = 0;
    for (const CoreCoord& node : corerange_to_cores(CoreRangeSet(kClientNodes))) {
        AddRuntimeArgsForNode(per_node_args, node, {{"client_index", client_index++}});
    }
    ProgramRunArgs args;
    args.kernel_run_args.push_back(ProgramRunArgs::KernelRunArgs{
        .kernel = KernelSpecName{"client"},
        .runtime_arg_values = std::move(per_node_args),
        .common_runtime_arg_values =
            {{"sem_addr", static_cast<uint32_t>(sem.address())},
             {"dst_noc_x", static_cast<uint32_t>(dst_virtual.x)},
             {"dst_noc_y", static_cast<uint32_t>(dst_virtual.y)},
             {"increments", increments}},
    });
    return args;
}

// Not a public API: an L1 address on kReceiverNode of `device` where the receiver writes its report.
uint32_t ReceiverReportAddressForTest(MeshDevice& device) {
    return device.allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1) + (32 * 1024);
}

// A workload whose Metal 2.0 kernel on kReceiverNode down()s `expected` increments from `sem`, then reports the
// increments it took and the semaphore value left.
MeshWorkload MakeReceiverWorkloadForTest(MeshDevice& device, const GlobalSemaphore& sem, uint32_t expected) {
    using namespace tt::tt_metal;
    KernelSpec receiver{
        .unique_id = KernelSpecName{"receiver"},
        .source = KernelSpec::SourceCode{kReceiverSource},
        .num_threads = 1,
        .hw_config =
            DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0},
            },
    };
    receiver.global_semaphore_bindings = {GlobalSemaphoreBinding{
        .global_semaphore_parameter_name = GlobalSemaphoreParamName{"remote"}, .accessor_name = "remote"}};
    receiver.runtime_arg_schema.common_runtime_arg_names = {"report_addr", "expected"};
    ProgramSpec spec;
    spec.name = "metal2_fabric_mux_receiver";
    spec.kernels = {receiver};
    spec.global_semaphore_parameters = {GlobalSemaphoreParameter{.unique_id = GlobalSemaphoreParamName{"remote"}}};
    spec.work_units = {
        WorkUnitSpec{.name = "receiver", .kernels = {KernelSpecName{"receiver"}}, .target_nodes = kReceiverNode}};

    ProgramRunArgs args;
    args.kernel_run_args.push_back(ProgramRunArgs::KernelRunArgs{
        .kernel = KernelSpecName{"receiver"},
        .common_runtime_arg_values = {{"report_addr", ReceiverReportAddressForTest(device)}, {"expected", expected}},
    });
    args.global_semaphore_args = {{GlobalSemaphoreParamName{"remote"}, std::cref(sem)}};
    MeshWorkload workload(device, spec);
    workload.get_programs().begin()->second.set_program_run_args(args);
    return workload;
}

// Not a public API: fills the receiver's report with kReportNotWritten, enqueues the receiver, then the clients, and
// waits for both.
void RunReceiverThenClientsForTest(const NeighbourPairForTest& pair, MeshWorkload& receiver, MeshWorkload& clients) {
    tt::tt_metal::IDevice* receiver_chip = pair.dst_device->get_devices().at(0);
    tt::tt_metal::MetalContext::instance().get_cluster().write_core(
        receiver_chip->id(),
        receiver_chip->worker_core_from_logical_core(kReceiverNode),
        std::vector<uint32_t>{kReportNotWritten, kReportNotWritten},
        ReceiverReportAddressForTest(*pair.dst_device));
    tt::tt_metal::distributed::EnqueueMeshWorkload(pair.dst_device->mesh_command_queue(), receiver, false);
    tt::tt_metal::distributed::EnqueueMeshWorkload(pair.src_device->mesh_command_queue(), clients, false);
    tt::tt_metal::distributed::Finish(pair.src_device->mesh_command_queue());
    tt::tt_metal::distributed::Finish(pair.dst_device->mesh_command_queue());
}

// Not a public API: the receiver's report: {increments it took, semaphore value left after it took them}.
std::vector<uint32_t> ReadReceiverReportForTest(MeshDevice& device) {
    tt::tt_metal::IDevice* chip = device.get_devices().at(0);
    return tt::tt_metal::MetalContext::instance().get_cluster().read_core(
        chip->id(),
        chip->worker_core_from_logical_core(kReceiverNode),
        ReceiverReportAddressForTest(device),
        2 * sizeof(uint32_t));
}

TEST_F(Fabric1DFixture, Metal2V1MuxCarriesEveryClientToNeighbour) {
    // A V1 fabric mux delivers every increment of each of its clients to the neighbouring chip.
    const std::optional<NeighbourPairForTest> pair = FindNeighbourPairForTest(this);
    if (!pair.has_value()) {
        GTEST_SKIP() << "No pair of neighbouring chips found";
    }
    GlobalSemaphore sem = tt::tt_metal::CreateGlobalSemaphore(*pair->dst_device, CoreRangeSet(kReceiverNode), 0);
    FabricMuxSpec mux{
        .unique_id = FabricMuxSpecName{"mux"},
        .node = kMuxNode,
        .target = pair->direction,
        .link = 0,
        .num_buffers_per_client = kBuffersPerClient,
        .version_specific_config = FabricMuxSpecV1Config{
            .termination_master = {
                .kernel = tt::tt_metal::KernelSpecName{"client"}, .node = kClientNodes.start_coord}}};
    MeshWorkload clients(*pair->src_device, MakeClientsSpecForTest(kV1ClientSource, mux));
    clients.get_programs().begin()->second.set_program_run_args(MakeClientsRunArgsForTest(*pair, sem));
    MeshWorkload receiver = MakeReceiverWorkloadForTest(*pair->dst_device, sem, kNumClients * kIncrements);
    RunReceiverThenClientsForTest(*pair, receiver, clients);
    EXPECT_EQ(ReadReceiverReportForTest(*pair->dst_device), (std::vector<uint32_t>{kNumClients * kIncrements, 0u}));
}

TEST_F(Fabric1DFixture, Metal2V1MuxWithTerminationMasterOnLastClientCarriesEveryClientToNeighbour) {
    // A V1 fabric mux whose termination master is its last client delivers every increment of each client.
    const std::optional<NeighbourPairForTest> pair = FindNeighbourPairForTest(this);
    if (!pair.has_value()) {
        GTEST_SKIP() << "No pair of neighbouring chips found";
    }
    GlobalSemaphore sem = tt::tt_metal::CreateGlobalSemaphore(*pair->dst_device, CoreRangeSet(kReceiverNode), 0);
    FabricMuxSpec mux{
        .unique_id = FabricMuxSpecName{"mux"},
        .node = kMuxNode,
        .target = pair->direction,
        .link = 0,
        .num_buffers_per_client = kBuffersPerClient,
        .version_specific_config = FabricMuxSpecV1Config{
            .termination_master = {.kernel = tt::tt_metal::KernelSpecName{"client"}, .node = kClientNodes.end_coord}}};
    MeshWorkload clients(*pair->src_device, MakeClientsSpecForTest(kV1ClientSource, mux));
    clients.get_programs().begin()->second.set_program_run_args(MakeClientsRunArgsForTest(*pair, sem));
    MeshWorkload receiver = MakeReceiverWorkloadForTest(*pair->dst_device, sem, kNumClients * kIncrements);
    RunReceiverThenClientsForTest(*pair, receiver, clients);
    EXPECT_EQ(ReadReceiverReportForTest(*pair->dst_device), (std::vector<uint32_t>{kNumClients * kIncrements, 0u}));
}

TEST_F(Fabric1DFixture, Metal2V2MuxCarriesEveryClientToNeighbour) {
    // A V2 fabric mux delivers every increment of each of its clients to the neighbouring chip.
    const std::optional<NeighbourPairForTest> pair = FindNeighbourPairForTest(this);
    if (!pair.has_value()) {
        GTEST_SKIP() << "No pair of neighbouring chips found";
    }
    GlobalSemaphore sem = tt::tt_metal::CreateGlobalSemaphore(*pair->dst_device, CoreRangeSet(kReceiverNode), 0);
    FabricMuxSpec mux{
        .unique_id = FabricMuxSpecName{"mux"},
        .node = kMuxNode,
        .target = pair->direction,
        .link = 0,
        .num_buffers_per_client = kBuffersPerClient,
        .version_specific_config = FabricMuxSpecV2Config{}};
    MeshWorkload clients(*pair->src_device, MakeClientsSpecForTest(kV2ClientSource, mux));
    clients.get_programs().begin()->second.set_program_run_args(MakeClientsRunArgsForTest(*pair, sem));
    MeshWorkload receiver = MakeReceiverWorkloadForTest(*pair->dst_device, sem, kNumClients * kIncrements);
    RunReceiverThenClientsForTest(*pair, receiver, clients);
    EXPECT_EQ(ReadReceiverReportForTest(*pair->dst_device), (std::vector<uint32_t>{kNumClients * kIncrements, 0u}));
}

TEST_F(Fabric1DFixture, Metal2V1MuxEndsAndDeliversClientsThatTheKernelDoesNotEnd) {
    // The program ends and the V1 mux delivers every increment when the client kernels return without ending.
    const std::optional<NeighbourPairForTest> pair = FindNeighbourPairForTest(this);
    if (!pair.has_value()) {
        GTEST_SKIP() << "No pair of neighbouring chips found";
    }
    GlobalSemaphore sem = tt::tt_metal::CreateGlobalSemaphore(*pair->dst_device, CoreRangeSet(kReceiverNode), 0);
    FabricMuxSpec mux{
        .unique_id = FabricMuxSpecName{"mux"},
        .node = kMuxNode,
        .target = pair->direction,
        .link = 0,
        .num_buffers_per_client = kBuffersPerClient,
        .version_specific_config = FabricMuxSpecV1Config{
            .termination_master = {
                .kernel = tt::tt_metal::KernelSpecName{"client"}, .node = kClientNodes.start_coord}}};
    MeshWorkload clients(*pair->src_device, MakeClientsSpecForTest(kV1ClientThatDoesNotEndSource, mux));
    clients.get_programs().begin()->second.set_program_run_args(MakeClientsRunArgsForTest(*pair, sem));
    MeshWorkload receiver = MakeReceiverWorkloadForTest(*pair->dst_device, sem, kNumClients * kIncrements);
    RunReceiverThenClientsForTest(*pair, receiver, clients);
    EXPECT_EQ(ReadReceiverReportForTest(*pair->dst_device), (std::vector<uint32_t>{kNumClients * kIncrements, 0u}));
}

TEST_F(Fabric1DFixture, Metal2V2MuxEndsAndDeliversClientsThatTheKernelDoesNotClose) {
    // The program ends and the V2 mux delivers every increment when the client kernels return without closing.
    const std::optional<NeighbourPairForTest> pair = FindNeighbourPairForTest(this);
    if (!pair.has_value()) {
        GTEST_SKIP() << "No pair of neighbouring chips found";
    }
    GlobalSemaphore sem = tt::tt_metal::CreateGlobalSemaphore(*pair->dst_device, CoreRangeSet(kReceiverNode), 0);
    FabricMuxSpec mux{
        .unique_id = FabricMuxSpecName{"mux"},
        .node = kMuxNode,
        .target = pair->direction,
        .link = 0,
        .num_buffers_per_client = kBuffersPerClient,
        .version_specific_config = FabricMuxSpecV2Config{}};
    MeshWorkload clients(*pair->src_device, MakeClientsSpecForTest(kV2ClientThatDoesNotCloseSource, mux));
    clients.get_programs().begin()->second.set_program_run_args(MakeClientsRunArgsForTest(*pair, sem));
    MeshWorkload receiver = MakeReceiverWorkloadForTest(*pair->dst_device, sem, kNumClients * kIncrements);
    RunReceiverThenClientsForTest(*pair, receiver, clients);
    EXPECT_EQ(ReadReceiverReportForTest(*pair->dst_device), (std::vector<uint32_t>{kNumClients * kIncrements, 0u}));
}

TEST_F(Fabric1DFixture, Metal2V2MuxDeliversStagedPacketsOfClientsThatTheKernelDoesNotClose) {
    // The program ends and the V2 mux delivers every increment when the client kernels return while their senders
    // still stage the increments. Each client sends as many increments as it has buffers, so it never connects itself.
    const std::optional<NeighbourPairForTest> pair = FindNeighbourPairForTest(this);
    if (!pair.has_value()) {
        GTEST_SKIP() << "No pair of neighbouring chips found";
    }
    GlobalSemaphore sem = tt::tt_metal::CreateGlobalSemaphore(*pair->dst_device, CoreRangeSet(kReceiverNode), 0);
    FabricMuxSpec mux{
        .unique_id = FabricMuxSpecName{"mux"},
        .node = kMuxNode,
        .target = pair->direction,
        .link = 0,
        .num_buffers_per_client = kBuffersPerClient,
        .version_specific_config = FabricMuxSpecV2Config{}};
    MeshWorkload clients(*pair->src_device, MakeClientsSpecForTest(kV2StagingClientThatDoesNotCloseSource, mux));
    clients.get_programs().begin()->second.set_program_run_args(
        MakeClientsRunArgsForTest(*pair, sem, kBuffersPerClient));
    MeshWorkload receiver = MakeReceiverWorkloadForTest(*pair->dst_device, sem, kNumClients * kBuffersPerClient);
    RunReceiverThenClientsForTest(*pair, receiver, clients);
    EXPECT_EQ(
        ReadReceiverReportForTest(*pair->dst_device), (std::vector<uint32_t>{kNumClients * kBuffersPerClient, 0u}));
}

TEST_F(Fabric1DFixture, Metal2V1MuxEndsWhenNoClientUsesItsBinding) {
    // The program ends when no client kernel uses its binding to a V1 mux.
    const std::optional<NeighbourPairForTest> pair = FindNeighbourPairForTest(this);
    if (!pair.has_value()) {
        GTEST_SKIP() << "No pair of neighbouring chips found";
    }
    GlobalSemaphore sem = tt::tt_metal::CreateGlobalSemaphore(*pair->dst_device, CoreRangeSet(kReceiverNode), 0);
    FabricMuxSpec mux{
        .unique_id = FabricMuxSpecName{"mux"},
        .node = kMuxNode,
        .target = pair->direction,
        .link = 0,
        .num_buffers_per_client = kBuffersPerClient,
        .version_specific_config = FabricMuxSpecV1Config{
            .termination_master = {
                .kernel = tt::tt_metal::KernelSpecName{"client"}, .node = kClientNodes.start_coord}}};
    MeshWorkload clients(*pair->src_device, MakeClientsSpecForTest(kClientThatDoesNotUseTheMuxSource, mux));
    clients.get_programs().begin()->second.set_program_run_args(MakeClientsRunArgsForTest(*pair, sem));
    MeshWorkload receiver = MakeReceiverWorkloadForTest(*pair->dst_device, sem, 0);
    RunReceiverThenClientsForTest(*pair, receiver, clients);
    EXPECT_EQ(ReadReceiverReportForTest(*pair->dst_device), (std::vector<uint32_t>{0u, 0u}));
}

TEST_F(Fabric1DFixture, Metal2V2MuxEndsWhenNoClientUsesItsBinding) {
    // The program ends when no client kernel uses its binding to a V2 mux.
    const std::optional<NeighbourPairForTest> pair = FindNeighbourPairForTest(this);
    if (!pair.has_value()) {
        GTEST_SKIP() << "No pair of neighbouring chips found";
    }
    GlobalSemaphore sem = tt::tt_metal::CreateGlobalSemaphore(*pair->dst_device, CoreRangeSet(kReceiverNode), 0);
    FabricMuxSpec mux{
        .unique_id = FabricMuxSpecName{"mux"},
        .node = kMuxNode,
        .target = pair->direction,
        .link = 0,
        .num_buffers_per_client = kBuffersPerClient,
        .version_specific_config = FabricMuxSpecV2Config{}};
    MeshWorkload clients(*pair->src_device, MakeClientsSpecForTest(kClientThatDoesNotUseTheMuxSource, mux));
    clients.get_programs().begin()->second.set_program_run_args(MakeClientsRunArgsForTest(*pair, sem));
    MeshWorkload receiver = MakeReceiverWorkloadForTest(*pair->dst_device, sem, 0);
    RunReceiverThenClientsForTest(*pair, receiver, clients);
    EXPECT_EQ(ReadReceiverReportForTest(*pair->dst_device), (std::vector<uint32_t>{0u, 0u}));
}

}  // namespace
}  // namespace tt::tt_fabric::fabric_router_tests

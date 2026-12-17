// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// End-to-end test of a MeshSocket bound to Metal 2.0 kernels on two neighbouring chips: the sender and the receiver
// build their socket interfaces from mesh_socket::<accessor> tokens and their fabric connections from
// fabric::<accessor> tokens, and move data over the fabric.

#include <gtest/gtest.h>
#include <gmock/gmock.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/sockets/mesh_socket.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "fabric_fixture.hpp"
#include "utils.hpp"

namespace tt::tt_fabric::fabric_router_tests {
namespace {

using tt::tt_metal::CoreCoord;
using tt::tt_metal::KernelSpec;
using tt::tt_metal::KernelSpecName;
using tt::tt_metal::ProgramRunArgs;
using tt::tt_metal::ProgramSpec;
using tt::tt_metal::distributed::MeshBuffer;
using tt::tt_metal::distributed::MeshCoordinate;
using tt::tt_metal::distributed::MeshCoreCoord;
using tt::tt_metal::distributed::MeshDevice;
using tt::tt_metal::distributed::MeshSocket;
using tt::tt_metal::distributed::MeshWorkload;
using tt::tt_metal::experimental::Fabric1DTargets;
using tt::tt_metal::experimental::FabricConnectionBinding;
using tt::tt_metal::experimental::FabricConnectionsSpec;
using tt::tt_metal::experimental::FabricConnectionsSpecName;
using tt::tt_metal::experimental::MeshSocketBinding;
using tt::tt_metal::experimental::MeshSocketParameter;
using tt::tt_metal::experimental::MeshSocketParamName;

const CoreCoord kCore{0, 0};
constexpr uint32_t kPageSize = 256;
constexpr uint32_t kFifoSize = 1024;
constexpr uint32_t kDataSize = 4096;

// Sends num_pages pages of page_size bytes from buffer_addr through mesh_socket::out, over fabric::to_receiver.
constexpr const char* kSenderSource = R"(
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/socket_api.h"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"

void kernel_main() {
    auto fabric_connection = tt::tt_fabric::WorkerToFabricEdmSender::build_from_binding(fabric::to_receiver);
    fabric_connection.open();
    auto* data_header = PacketHeaderPool::allocate_header();
    auto* socket_header = PacketHeaderPool::allocate_header();
    const uint32_t page_size = get_arg(args::page_size);
    uint32_t src_addr = get_arg(args::buffer_addr);
    SocketSenderInterface sender_socket = create_sender_socket_interface(mesh_socket::out);
    set_sender_socket_page_size(sender_socket, page_size);
    sender_downstream_encoding downstream = get_downstream_encoding(sender_socket, 0);
    fabric_set_unicast_route(data_header, downstream);
    for (uint32_t page = 0; page < get_arg(args::num_pages); page++) {
        socket_reserve_pages(sender_socket, 1);
        const uint64_t dst_addr = get_noc_addr(
            downstream.d2d.downstream_noc_x,
            downstream.d2d.downstream_noc_y,
            sender_socket.write_ptr + sender_socket.downstream_fifo_addr);
        data_header->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{dst_addr}, page_size);
        fabric_connection.wait_for_empty_write_slot();
        fabric_connection.send_payload_without_header_non_blocking_from_address(src_addr, page_size);
        fabric_connection.send_payload_flush_blocking_from_address((uint32_t)data_header, sizeof(PACKET_HEADER_TYPE));
        src_addr += page_size;
        socket_push_pages(sender_socket, 1);
        fabric_socket_notify_receiver(sender_socket, fabric_connection, socket_header);
    }
    socket_barrier(sender_socket);
    update_socket_config(sender_socket);
    fabric_connection.close();
}
)";

// Receives num_pages pages of page_size bytes through mesh_socket::in into buffer_addr, and acks over
// fabric::to_sender.
constexpr const char* kReceiverSource = R"(
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/socket_api.h"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"

void kernel_main() {
    auto fabric_connection = tt::tt_fabric::WorkerToFabricEdmSender::build_from_binding(fabric::to_sender);
    fabric_connection.open();
    auto* socket_header = PacketHeaderPool::allocate_header();
    const uint32_t page_size = get_arg(args::page_size);
    uint32_t dst_addr = get_arg(args::buffer_addr);
    SocketReceiverInterface receiver_socket = create_receiver_socket_interface(mesh_socket::in);
    set_receiver_socket_page_size(receiver_socket, page_size);
    for (uint32_t page = 0; page < get_arg(args::num_pages); page++) {
        socket_wait_for_pages(receiver_socket, 1);
        noc_async_write(receiver_socket.read_ptr, get_noc_addr(dst_addr), page_size);
        noc_async_write_barrier();
        dst_addr += page_size;
        socket_pop_pages(receiver_socket, 1);
        fabric_socket_notify_sender(receiver_socket, fabric_connection, socket_header);
    }
    update_socket_config(receiver_socket);
    fabric_connection.close();
}
)";

// Two neighbouring chips: the sender runs on src_device, the receiver on dst_device.
struct NeighbourPairForTest {
    std::shared_ptr<MeshDevice> src_device;
    std::shared_ptr<MeshDevice> dst_device;
    RoutingDirection direction;  // from the sender's chip to the receiver's chip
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

RoutingDirection OppositeDirectionForTest(RoutingDirection direction) {
    switch (direction) {
        case RoutingDirection::E: return RoutingDirection::W;
        case RoutingDirection::W: return RoutingDirection::E;
        case RoutingDirection::N: return RoutingDirection::S;
        default: return RoutingDirection::N;
    }
}

// A socket config with one connection, from kCore on the sender's chip to kCore on the receiver's chip.
tt::tt_metal::distributed::SocketConfig MakeSocketConfigForTest() {
    const tt::tt_metal::distributed::SocketConnection connection(
        MeshCoreCoord(MeshCoordinate(0, 0), kCore), MeshCoreCoord(MeshCoordinate(0, 0), kCore));
    return tt::tt_metal::distributed::SocketConfig(
        {connection}, tt::tt_metal::distributed::SocketMemoryConfig(tt::tt_metal::BufferType::L1, kFifoSize));
}

// Not a public API: a socket pair with MakeSocketConfigForTest(), from the sender's chip to the receiver's chip.
std::pair<MeshSocket, MeshSocket> MakeSocketPairForTest(const NeighbourPairForTest& pair) {
    return MeshSocket::create_socket_pair(pair.src_device, pair.dst_device, MakeSocketConfigForTest());
}

std::vector<uint32_t> PatternForTest() {
    std::vector<uint32_t> pattern(kDataSize / sizeof(uint32_t));
    std::iota(pattern.begin(), pattern.end(), 0u);
    return pattern;
}

// Not a public API: a kDataSize L1 buffer on kCore only, filled with `contents` when it is not empty.
std::shared_ptr<MeshBuffer> MakeL1BufferForTest(MeshDevice& device, std::vector<uint32_t> contents = {}) {
    using namespace tt::tt_metal;
    const ShardSpecBuffer shard(CoreRangeSet(kCore), {1, 1}, ShardOrientation::ROW_MAJOR, {1, 1}, {1, 1});
    const distributed::DeviceLocalBufferConfig local_config{
        .page_size = kDataSize,
        .buffer_type = BufferType::L1,
        .sharding_args = BufferShardingArgs(shard, TensorMemoryLayout::HEIGHT_SHARDED),
        .bottom_up = false};
    std::shared_ptr<MeshBuffer> buffer =
        MeshBuffer::create(distributed::ReplicatedBufferConfig{.size = kDataSize}, local_config, &device);
    if (!contents.empty()) {
        distributed::WriteShard(device.mesh_command_queue(0), buffer, contents, MeshCoordinate(0, 0), true);
    }
    return buffer;
}

// The source (on the sender's chip, holding PatternForTest()) and destination (on the receiver's chip) buffers.
struct TransferBuffersForTest {
    std::shared_ptr<MeshBuffer> src;
    std::shared_ptr<MeshBuffer> dst;
};

TransferBuffersForTest MakeTransferBuffersWithPatternForTest(const NeighbourPairForTest& pair) {
    return TransferBuffersForTest{
        .src = MakeL1BufferForTest(*pair.src_device, PatternForTest()), .dst = MakeL1BufferForTest(*pair.dst_device)};
}

std::vector<uint32_t> ReadBufferForTest(MeshDevice& device, const std::shared_ptr<MeshBuffer>& buffer) {
    std::vector<uint32_t> data;
    tt::tt_metal::distributed::ReadShard(device.mesh_command_queue(0), data, buffer, MeshCoordinate(0, 0));
    return data;
}

// A ProgramSpec with one RISCV_0 kernel `name` on kCore, built from `source`, that binds MeshSocketParameter "socket"
// as mesh_socket::<socket_accessor> and a fabric connection toward `direction` as fabric::<fabric_accessor>.
ProgramSpec MakeEndpointSpecForTest(
    const char* name,
    const char* source,
    const char* socket_accessor,
    const char* fabric_accessor,
    RoutingDirection direction) {
    using namespace tt::tt_metal;
    KernelSpec kernel{
        .unique_id = KernelSpecName{name},
        .source = KernelSpec::SourceCode{source},
        .num_threads = 1,
        .hw_config =
            DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0},
            },
    };
    kernel.runtime_arg_schema.common_runtime_arg_names = {"page_size", "num_pages", "buffer_addr"};
    kernel.advanced_options.mesh_socket_bindings = {MeshSocketBinding{
        .mesh_socket_parameter_name = MeshSocketParamName{"socket"}, .accessor_name = socket_accessor}};
    kernel.advanced_options.fabric_connection_bindings = {FabricConnectionBinding{
        .fabric_connections_spec_name = FabricConnectionsSpecName{"fabric"}, .accessor_name = fabric_accessor}};
    ProgramSpec spec{
        .name = name,
        .kernels = {kernel},
        .work_units = {WorkUnitSpec{.name = name, .kernels = {KernelSpecName{name}}, .target_nodes = kCore}}};
    spec.advanced_options.mesh_socket_parameters = {MeshSocketParameter{.unique_id = MeshSocketParamName{"socket"}}};
    spec.advanced_options.fabric_connections = {FabricConnectionsSpec{
        .unique_id = FabricConnectionsSpecName{"fabric"},
        .targets = Fabric1DTargets{direction},
        .links = {{kCore, 0}}}};
    return spec;
}

// The kernel's named args: move kDataSize bytes in kPageSize pages from or to `buffer`. No socket argument.
ProgramRunArgs MakeKernelRunArgsForTest(const char* kernel, const MeshBuffer& buffer) {
    ProgramRunArgs args;
    args.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
        .kernel = KernelSpecName{kernel},
        .common_runtime_arg_values = {
            {"page_size", kPageSize},
            {"num_pages", kDataSize / kPageSize},
            {"buffer_addr", static_cast<uint32_t>(buffer.address())}}}};
    return args;
}

// A sender endpoint spec: mesh_socket::out, with a fabric connection toward `direction` as fabric::to_receiver.
ProgramSpec MakeSenderSpecForTest(RoutingDirection direction) {
    return MakeEndpointSpecForTest("sender", kSenderSource, "out", "to_receiver", direction);
}

// A receiver endpoint spec: mesh_socket::in, with a fabric connection back toward the sender as fabric::to_sender.
// `sender_direction` is the direction from the sender's chip to the receiver's chip.
ProgramSpec MakeReceiverSpecForTest(RoutingDirection sender_direction) {
    return MakeEndpointSpecForTest(
        "receiver", kReceiverSource, "in", "to_sender", OppositeDirectionForTest(sender_direction));
}

MeshWorkload MakeWorkloadForTest(MeshDevice& device, const ProgramSpec& spec, const ProgramRunArgs& run_args) {
    MeshWorkload workload(device, spec);
    workload.get_programs().begin()->second.set_program_run_args(run_args);
    return workload;
}

// Not a public API: enqueues the receiver, then the sender, and waits for both.
void RunReceiverThenSenderForTest(const NeighbourPairForTest& pair, MeshWorkload& receiver, MeshWorkload& sender) {
    tt::tt_metal::distributed::EnqueueMeshWorkload(pair.dst_device->mesh_command_queue(0), receiver, false);
    tt::tt_metal::distributed::EnqueueMeshWorkload(pair.src_device->mesh_command_queue(0), sender, false);
    tt::tt_metal::distributed::Finish(pair.src_device->mesh_command_queue(0));
    tt::tt_metal::distributed::Finish(pair.dst_device->mesh_command_queue(0));
}

TEST_F(Fabric1DFixture, Metal2MeshSocketMovesDataToNeighbourChip) {
    // Kernels on neighbouring chips that get their socket ends from the run args move every page over the fabric.
    const std::optional<NeighbourPairForTest> pair = FindNeighbourPairForTest(this);
    if (!pair.has_value()) {
        GTEST_SKIP() << "No pair of neighbouring chips found";
    }
    auto [sender_socket, receiver_socket] = MakeSocketPairForTest(*pair);
    TransferBuffersForTest buffers = MakeTransferBuffersWithPatternForTest(*pair);
    ProgramRunArgs sender_args = MakeKernelRunArgsForTest("sender", *buffers.src);
    sender_args.advanced_options.mesh_socket_args = {{MeshSocketParamName{"socket"}, std::cref(sender_socket)}};
    ProgramRunArgs receiver_args = MakeKernelRunArgsForTest("receiver", *buffers.dst);
    receiver_args.advanced_options.mesh_socket_args = {{MeshSocketParamName{"socket"}, std::cref(receiver_socket)}};
    MeshWorkload sender = MakeWorkloadForTest(*pair->src_device, MakeSenderSpecForTest(pair->direction), sender_args);
    MeshWorkload receiver =
        MakeWorkloadForTest(*pair->dst_device, MakeReceiverSpecForTest(pair->direction), receiver_args);
    RunReceiverThenSenderForTest(*pair, receiver, sender);
    EXPECT_EQ(ReadBufferForTest(*pair->dst_device, buffers.dst), PatternForTest());
}

TEST_F(Fabric1DFixture, Metal2MeshSocketOnAnotherMeshDeviceFails) {
    // set_program_run_args rejects a socket end that lives on another MeshDevice than the Program.
    const std::optional<NeighbourPairForTest> pair = FindNeighbourPairForTest(this);
    if (!pair.has_value()) {
        GTEST_SKIP() << "No pair of neighbouring chips found";
    }
    auto [sender_socket, receiver_socket] = MakeSocketPairForTest(*pair);
    std::shared_ptr<MeshBuffer> src = MakeL1BufferForTest(*pair->src_device, PatternForTest());
    ProgramRunArgs sender_args = MakeKernelRunArgsForTest("sender", *src);
    sender_args.advanced_options.mesh_socket_args = {{MeshSocketParamName{"socket"}, std::cref(receiver_socket)}};
    MeshWorkload sender(*pair->src_device, MakeSenderSpecForTest(pair->direction));
    EXPECT_THAT(
        [&] { sender.get_programs().begin()->second.set_program_run_args(sender_args); },
        ::testing::ThrowsMessage<std::runtime_error>(::testing::HasSubstr("created on a different MeshDevice")));
}

}  // namespace
}  // namespace tt::tt_fabric::fabric_router_tests

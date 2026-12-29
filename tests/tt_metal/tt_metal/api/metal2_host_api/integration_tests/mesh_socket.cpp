// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// MeshSockets bound to Metal 2.0 kernels on WH/BH silicon: a sender kernel and a receiver kernel on one chip build
// their socket interfaces from mesh_socket::<accessor> tokens, and the host supplies the sockets in
// AdvancedProgramRunArgs::mesh_socket_args.

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/sockets/mesh_socket.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include "command_queue_fixture.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"

namespace tt::tt_metal {
namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

using distributed::MeshBuffer;
using distributed::MeshCoordinate;
using distributed::MeshCoreCoord;
using distributed::MeshDevice;
using distributed::MeshSocket;
using distributed::MeshWorkload;
using experimental::MeshSocketBinding;
using experimental::MeshSocketParameter;
using experimental::MeshSocketParamName;
using ::testing::HasSubstr;
using ::testing::ThrowsMessage;

const CoreCoord kSender{0, 0};
const CoreCoord kReceiver{0, 1};
constexpr uint32_t kPageSize = 256;
constexpr uint32_t kFifoSize = 1024;
constexpr uint32_t kDataSize = 4096;

// Sends num_pages pages of page_size bytes from src_addr through mesh_socket::out.
constexpr const char* kSenderSource = R"(
#include "api/dataflow/dataflow_api.h"
#include "api/socket_api.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    const uint32_t page_size = get_arg(args::page_size);
    uint32_t src_addr = get_arg(args::buffer_addr);
    SocketSenderInterface sender_socket = create_sender_socket_interface(mesh_socket::out);
    set_sender_socket_page_size(sender_socket, page_size);
    for (uint32_t page = 0; page < get_arg(args::num_pages); page++) {
        socket_reserve_pages(sender_socket, 1);
        sender_downstream_encoding downstream = get_downstream_encoding(sender_socket, 0);
        noc_async_write(
            src_addr,
            get_noc_addr(
                downstream.d2d.downstream_noc_x,
                downstream.d2d.downstream_noc_y,
                sender_socket.write_ptr + sender_socket.downstream_fifo_addr),
            page_size);
        noc_async_write_barrier();
        src_addr += page_size;
        socket_push_pages(sender_socket, 1);
        socket_notify_receiver(sender_socket);
    }
    socket_barrier(sender_socket);
    update_socket_config(sender_socket);
}
)";

// Receives num_pages pages of page_size bytes through mesh_socket::in and stores them at dst_addr.
constexpr const char* kReceiverSource = R"(
#include "api/dataflow/dataflow_api.h"
#include "api/socket_api.h"
#include "experimental/kernel_args.h"

void kernel_main() {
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
        socket_notify_sender(receiver_socket);
    }
    update_socket_config(receiver_socket);
}
)";

class MeshSocketMetal2Test : public UnitMeshCQSingleCardFixture {
protected:
    void SetUp() override {
        UnitMeshCQSingleCardFixture::SetUp();
        if (IsSkipped()) {
            return;
        }
        const auto arch = devices_.at(0)->arch();
        if (arch != tt::ARCH::WORMHOLE_B0 && arch != tt::ARCH::BLACKHOLE) {
            GTEST_SKIP() << "Skipping: test requires Wormhole B0 or Blackhole hardware";
        }
    }
};

// A socket config with one connection, from `sender_core` to kReceiver on the first chip of the unit mesh.
distributed::SocketConfig MakeSocketConfigForTest(const CoreCoord& sender_core = kSender) {
    const distributed::SocketConnection connection(
        MeshCoreCoord(MeshCoordinate(0, 0), sender_core), MeshCoreCoord(MeshCoordinate(0, 0), kReceiver));
    return distributed::SocketConfig({connection}, distributed::SocketMemoryConfig(BufferType::L1, kFifoSize));
}

// Not a public API: a kDataSize L1 buffer on `core` only.
std::shared_ptr<MeshBuffer> MakeL1BufferOnCoreForTest(MeshDevice& device, const CoreCoord& core) {
    const ShardSpecBuffer shard(CoreRangeSet(core), {1, 1}, ShardOrientation::ROW_MAJOR, {1, 1}, {1, 1});
    const distributed::DeviceLocalBufferConfig local_config{
        .page_size = kDataSize,
        .buffer_type = BufferType::L1,
        .sharding_args = BufferShardingArgs(shard, TensorMemoryLayout::HEIGHT_SHARDED),
        .bottom_up = false};
    return MeshBuffer::create(distributed::ReplicatedBufferConfig{.size = kDataSize}, local_config, &device);
}

std::vector<uint32_t> PatternForTest() {
    std::vector<uint32_t> pattern(kDataSize / sizeof(uint32_t));
    std::iota(pattern.begin(), pattern.end(), 0u);
    return pattern;
}

// Not a public API: a kDataSize L1 buffer on kSender that holds PatternForTest().
std::shared_ptr<MeshBuffer> MakeSourceBufferForTest(MeshDevice& device) {
    std::shared_ptr<MeshBuffer> buffer = MakeL1BufferOnCoreForTest(device, kSender);
    std::vector<uint32_t> pattern = PatternForTest();
    distributed::WriteShard(device.mesh_command_queue(0), buffer, pattern, MeshCoordinate(0, 0), /*blocking=*/true);
    return buffer;
}

// The source (on kSender, holding PatternForTest()) and destination (on kReceiver) buffers of a transfer.
struct TransferBuffersForTest {
    std::shared_ptr<MeshBuffer> src;
    std::shared_ptr<MeshBuffer> dst;
};

TransferBuffersForTest MakeTransferBuffersWithPatternForTest(MeshDevice& device) {
    return TransferBuffersForTest{
        .src = MakeSourceBufferForTest(device), .dst = MakeL1BufferOnCoreForTest(device, kReceiver)};
}

std::vector<uint32_t> ReadBufferForTest(MeshDevice& device, const std::shared_ptr<MeshBuffer>& buffer) {
    std::vector<uint32_t> data;
    distributed::ReadShard(device.mesh_command_queue(0), data, buffer, MeshCoordinate(0, 0));
    return data;
}

// Not a public API: the bytes_sent counter in the config of `sender_socket` on kSender.
uint32_t ReadBytesSentForTest(MeshDevice& device, const MeshSocket& sender_socket) {
    std::vector<uint32_t> word;
    slow_dispatch::ReadFromL1(
        device, kSender, static_cast<uint32_t>(sender_socket.get_config_buffer_address()), sizeof(uint32_t), word);
    return word.at(0);
}

KernelSpec MakeKernelForTest(const char* name, const char* source, const char* parameter, const char* accessor) {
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
    kernel.advanced_options.mesh_socket_bindings = {
        MeshSocketBinding{.mesh_socket_parameter_name = MeshSocketParamName{parameter}, .accessor_name = accessor}};
    return kernel;
}

// A sender kernel on kSender that binds parameter "send" as mesh_socket::out, and a receiver kernel on kReceiver that
// binds parameter "recv" as mesh_socket::in.
ProgramSpec MakeSendRecvSpecForTest() {
    ProgramSpec spec{
        .name = "metal2_mesh_socket",
        .kernels =
            {MakeKernelForTest("sender", kSenderSource, "send", "out"),
             MakeKernelForTest("receiver", kReceiverSource, "recv", "in")},
        .work_units = {
            WorkUnitSpec{.name = "sender", .kernels = {KernelSpecName{"sender"}}, .target_nodes = kSender},
            WorkUnitSpec{.name = "receiver", .kernels = {KernelSpecName{"receiver"}}, .target_nodes = kReceiver}}};
    spec.advanced_options.mesh_socket_parameters = {
        MeshSocketParameter{.unique_id = MeshSocketParamName{"send"}},
        MeshSocketParameter{.unique_id = MeshSocketParamName{"recv"}}};
    return spec;
}

// The kernels' named args: move kDataSize bytes in kPageSize pages from buffers.src to buffers.dst. No socket
// arguments.
ProgramRunArgs MakeKernelRunArgsForTest(const TransferBuffersForTest& buffers) {
    auto kernel_args = [](const char* name, const MeshBuffer& buffer) {
        return ProgramRunArgs::KernelRunArgs{
            .kernel = KernelSpecName{name},
            .common_runtime_arg_values = {
                {"page_size", kPageSize},
                {"num_pages", kDataSize / kPageSize},
                {"buffer_addr", static_cast<uint32_t>(buffer.address())}}};
    };
    ProgramRunArgs args;
    args.kernel_run_args = {kernel_args("sender", *buffers.src), kernel_args("receiver", *buffers.dst)};
    return args;
}

Program& OnlyProgramForTest(MeshWorkload& workload) { return workload.get_programs().begin()->second; }

// Not a public API: builds the send/recv workload, binds `sender_socket` and `receiver_socket`, and runs it once.
MeshWorkload MakeWorkloadAndRunItOnceForTest(
    MeshDevice& device,
    const TransferBuffersForTest& buffers,
    const MeshSocket& sender_socket,
    const MeshSocket& receiver_socket) {
    ProgramRunArgs run_args = MakeKernelRunArgsForTest(buffers);
    run_args.advanced_options.mesh_socket_args = {
        {MeshSocketParamName{"send"}, std::cref(sender_socket)},
        {MeshSocketParamName{"recv"}, std::cref(receiver_socket)}};
    MeshWorkload workload(device, MakeSendRecvSpecForTest());
    OnlyProgramForTest(workload).set_program_run_args(run_args);
    distributed::EnqueueMeshWorkload(device.mesh_command_queue(0), workload, /*blocking=*/true);
    return workload;
}

TEST_F(MeshSocketMetal2Test, KernelsMoveDataThroughSocketsFromRunArgs) {
    // Kernels that get their socket ends from the run args move every page from the source to the destination.
    std::shared_ptr<MeshDevice> device = devices_.at(0);
    auto [sender_socket, receiver_socket] = MeshSocket::create_socket_pair(device, device, MakeSocketConfigForTest());
    TransferBuffersForTest buffers = MakeTransferBuffersWithPatternForTest(*device);
    ProgramRunArgs run_args = MakeKernelRunArgsForTest(buffers);
    run_args.advanced_options.mesh_socket_args = {
        {MeshSocketParamName{"send"}, std::cref(sender_socket)},
        {MeshSocketParamName{"recv"}, std::cref(receiver_socket)}};
    MeshWorkload workload(*device, MakeSendRecvSpecForTest());
    OnlyProgramForTest(workload).set_program_run_args(run_args);
    distributed::EnqueueMeshWorkload(device->mesh_command_queue(0), workload, /*blocking=*/true);
    EXPECT_EQ(ReadBufferForTest(*device, buffers.dst), PatternForTest());
}

TEST_F(MeshSocketMetal2Test, UpdateProgramRunArgsSwitchesToAnotherSocket) {
    // After update_program_run_args supplies a second socket pair, the same Program sends through the second pair.
    std::shared_ptr<MeshDevice> device = devices_.at(0);
    auto [first_sender, first_receiver] = MeshSocket::create_socket_pair(device, device, MakeSocketConfigForTest());
    auto [second_sender, second_receiver] = MeshSocket::create_socket_pair(device, device, MakeSocketConfigForTest());
    TransferBuffersForTest buffers = MakeTransferBuffersWithPatternForTest(*device);
    MeshWorkload workload = MakeWorkloadAndRunItOnceForTest(*device, buffers, first_sender, first_receiver);
    ProgramRunArgs update;
    update.advanced_options.mesh_socket_args = {
        {MeshSocketParamName{"send"}, std::cref(second_sender)},
        {MeshSocketParamName{"recv"}, std::cref(second_receiver)}};
    OnlyProgramForTest(workload).update_program_run_args(update);
    distributed::EnqueueMeshWorkload(device->mesh_command_queue(0), workload, /*blocking=*/true);
    EXPECT_EQ(ReadBytesSentForTest(*device, first_sender), kDataSize);
    EXPECT_EQ(ReadBytesSentForTest(*device, second_sender), kDataSize);
}

TEST_F(MeshSocketMetal2Test, SetProgramRunArgsWithoutEverySocketFails) {
    // set_program_run_args rejects run args that leave a MeshSocketParameter without a socket.
    std::shared_ptr<MeshDevice> device = devices_.at(0);
    auto [sender_socket, receiver_socket] = MeshSocket::create_socket_pair(device, device, MakeSocketConfigForTest());
    TransferBuffersForTest buffers = MakeTransferBuffersWithPatternForTest(*device);
    ProgramRunArgs run_args = MakeKernelRunArgsForTest(buffers);
    run_args.advanced_options.mesh_socket_args = {{MeshSocketParamName{"send"}, std::cref(sender_socket)}};
    MeshWorkload workload(*device, MakeSendRecvSpecForTest());
    EXPECT_THAT(
        [&] { OnlyProgramForTest(workload).set_program_run_args(run_args); },
        ThrowsMessage<std::runtime_error>(
            HasSubstr("MeshSocketParameter 'recv' is declared in the Program but has no MeshSocketArgument entry")));
}

TEST_F(MeshSocketMetal2Test, SocketWhoseEndpointIsNotOnTheKernelNodeFails) {
    // set_program_run_args rejects a socket whose endpoint core is not a node of the kernel that binds it.
    std::shared_ptr<MeshDevice> device = devices_.at(0);
    auto [sender_socket, receiver_socket] =
        MeshSocket::create_socket_pair(device, device, MakeSocketConfigForTest(/*sender_core=*/CoreCoord{1, 0}));
    TransferBuffersForTest buffers = MakeTransferBuffersWithPatternForTest(*device);
    ProgramRunArgs run_args = MakeKernelRunArgsForTest(buffers);
    run_args.advanced_options.mesh_socket_args = {
        {MeshSocketParamName{"send"}, std::cref(sender_socket)},
        {MeshSocketParamName{"recv"}, std::cref(receiver_socket)}};
    MeshWorkload workload(*device, MakeSendRecvSpecForTest());
    EXPECT_THAT(
        [&] { OnlyProgramForTest(workload).set_program_run_args(run_args); },
        ThrowsMessage<std::runtime_error>(HasSubstr("is not an endpoint core of the supplied MeshSocket")));
}

TEST_F(MeshSocketMetal2Test, PerDeviceRunArgsWithSocketFail) {
    // Per-device run args reject a socket: a socket is supplied for the whole Program, not for one device.
    std::shared_ptr<MeshDevice> device = devices_.at(0);
    auto [sender_socket, receiver_socket] = MeshSocket::create_socket_pair(device, device, MakeSocketConfigForTest());
    MeshWorkload workload(*device, MakeSendRecvSpecForTest());
    ProgramRunArgs per_device_args;
    per_device_args.advanced_options.mesh_socket_args = {{MeshSocketParamName{"send"}, std::cref(sender_socket)}};
    const distributed::MeshCoordinateRange& range = workload.get_programs().begin()->first;
    EXPECT_THAT(
        [&] { workload.update_program_run_args_for_device(range, range.start_coord(), per_device_args); },
        ThrowsMessage<std::runtime_error>(HasSubstr("hold named kernel run args only")));
}

TEST_F(MeshSocketMetal2Test, UpdateProgramRunArgsWithoutSocketsKeepsTheLastSockets) {
    // An update_program_run_args call that supplies no socket keeps the Program on the sockets it already has.
    std::shared_ptr<MeshDevice> device = devices_.at(0);
    auto [sender_socket, receiver_socket] = MeshSocket::create_socket_pair(device, device, MakeSocketConfigForTest());
    TransferBuffersForTest buffers = MakeTransferBuffersWithPatternForTest(*device);
    MeshWorkload workload = MakeWorkloadAndRunItOnceForTest(*device, buffers, sender_socket, receiver_socket);
    OnlyProgramForTest(workload).update_program_run_args(ProgramRunArgs{});
    distributed::EnqueueMeshWorkload(device->mesh_command_queue(0), workload, /*blocking=*/true);
    EXPECT_EQ(ReadBytesSentForTest(*device, sender_socket), 2 * kDataSize);
}

TEST_F(MeshSocketMetal2Test, UpdateProgramRunArgsWithSocketNotOnTheKernelNodeFails) {
    // update_program_run_args rejects a socket whose endpoint core is not a node of the kernel that binds it.
    std::shared_ptr<MeshDevice> device = devices_.at(0);
    auto [sender_socket, receiver_socket] = MeshSocket::create_socket_pair(device, device, MakeSocketConfigForTest());
    auto [misplaced_sender, misplaced_receiver] =
        MeshSocket::create_socket_pair(device, device, MakeSocketConfigForTest(/*sender_core=*/CoreCoord{1, 0}));
    TransferBuffersForTest buffers = MakeTransferBuffersWithPatternForTest(*device);
    MeshWorkload workload = MakeWorkloadAndRunItOnceForTest(*device, buffers, sender_socket, receiver_socket);
    ProgramRunArgs update;
    update.advanced_options.mesh_socket_args = {{MeshSocketParamName{"send"}, std::cref(misplaced_sender)}};
    EXPECT_THAT(
        [&] { OnlyProgramForTest(workload).update_program_run_args(update); },
        ThrowsMessage<std::runtime_error>(HasSubstr("is not an endpoint core of the supplied MeshSocket")));
}

TEST_F(MeshSocketMetal2Test, SocketForUnknownParameterFails) {
    // set_program_run_args rejects a socket supplied under a name that no MeshSocketParameter declares.
    std::shared_ptr<MeshDevice> device = devices_.at(0);
    auto [sender_socket, receiver_socket] = MeshSocket::create_socket_pair(device, device, MakeSocketConfigForTest());
    TransferBuffersForTest buffers = MakeTransferBuffersWithPatternForTest(*device);
    ProgramRunArgs run_args = MakeKernelRunArgsForTest(buffers);
    run_args.advanced_options.mesh_socket_args = {
        {MeshSocketParamName{"send"}, std::cref(sender_socket)},
        {MeshSocketParamName{"recv"}, std::cref(receiver_socket)},
        {MeshSocketParamName{"other"}, std::cref(sender_socket)}};
    MeshWorkload workload(*device, MakeSendRecvSpecForTest());
    EXPECT_THAT(
        [&] { OnlyProgramForTest(workload).set_program_run_args(run_args); },
        ThrowsMessage<std::runtime_error>(HasSubstr("references unknown MeshSocketParameter 'other'")));
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace
}  // namespace tt::tt_metal

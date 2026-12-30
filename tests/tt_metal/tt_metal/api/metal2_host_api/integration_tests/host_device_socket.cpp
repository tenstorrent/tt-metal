// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// H2DSockets and D2HSockets bound to Metal 2.0 kernels on WH/BH silicon: a kernel builds its socket interfaces from
// host_device_socket::<accessor> tokens, and the host supplies the sockets in
// AdvancedProgramRunArgs::host_device_socket_args. Host-device sockets need an IOMMU, so these tests skip on a system
// without one.

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/pinned_memory.hpp>
#include <tt-metalium/experimental/sockets/d2h_socket.hpp>
#include <tt-metalium/experimental/sockets/h2d_socket.hpp>
#include <tt-metalium/experimental/sockets/hd_socket_descriptor.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "command_queue_fixture.hpp"

namespace tt::tt_metal {
namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

using distributed::D2HSocket;
using distributed::H2DMode;
using distributed::H2DSocket;
using distributed::MeshCoordinate;
using distributed::MeshCoreCoord;
using distributed::MeshDevice;
using distributed::MeshWorkload;
using experimental::HostDeviceSocketBinding;
using experimental::HostDeviceSocketParameter;
using experimental::HostDeviceSocketParamName;
using ::testing::HasSubstr;
using ::testing::ThrowsMessage;

const MeshCoreCoord kEndpoint{MeshCoordinate(0, 0), CoreCoord(0, 0)};
constexpr uint32_t kPageSize = 256;
constexpr uint32_t kNumPages = 16;
// Each FIFO holds all the data, so the host can write everything before it reads.
constexpr uint32_t kFifoSize = kPageSize * kNumPages;

// Copies num_pages pages of page_size bytes from the H2DSocket host_device_socket::in to the D2HSocket
// host_device_socket::out.
constexpr const char* kEchoSource = R"(
#include "api/dataflow/dataflow_api.h"
#include "api/socket_api.h"
#include "experimental/kernel_args.h"
#include "tests/tt_metal/tt_metal/test_kernels/misc/socket/pcie_noc_utils.h"

void kernel_main() {
    const uint32_t page_size = get_arg(args::page_size);
    SocketReceiverInterface in_socket = create_receiver_socket_interface(host_device_socket::in);
    SocketSenderInterface out_socket = create_sender_socket_interface(host_device_socket::out);
    set_receiver_socket_page_size(in_socket, page_size);
    set_sender_socket_page_size(out_socket, page_size);
    const uint64_t host_fifo_addr =
        (static_cast<uint64_t>(out_socket.d2h.data_addr_hi) << 32) | out_socket.downstream_fifo_addr;
    for (uint32_t page = 0; page < get_arg(args::num_pages); page++) {
        socket_wait_for_pages(in_socket, 1);
        socket_reserve_pages(out_socket, 1);
        noc_write_page_chunked(
            out_socket.d2h.pcie_xy_enc, in_socket.read_ptr, host_fifo_addr + out_socket.write_ptr, page_size);
        noc_async_write_barrier();
        socket_push_pages(out_socket, 1);
        socket_notify_receiver(out_socket);
        socket_pop_pages(in_socket, 1);
        socket_notify_sender(in_socket);
        // The next PCIe write sets up the command buffer again, so the notification must leave it first.
        noc_async_write_barrier();
    }
    update_socket_config(in_socket);
    update_socket_config(out_socket);
}
)";

class HostDeviceSocketMetal2Test : public UnitMeshCQSingleCardFixture {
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
        if (!experimental::GetMemoryPinningParameters(*devices_.at(0)).can_map_to_noc) {
            GTEST_SKIP() << "Mapping host memory to NOC is not supported on this system";
        }
    }
};

// A kernel on kEndpoint that binds parameter "from_host" as host_device_socket::in and "to_host" as
// host_device_socket::out.
ProgramSpec MakeEchoSpecForTest() {
    KernelSpec echo{
        .unique_id = KernelSpecName{"echo"},
        .source = KernelSpec::SourceCode{kEchoSource},
        .num_threads = 1,
        .hw_config =
            DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0},
            },
    };
    echo.runtime_arg_schema.common_runtime_arg_names = {"page_size", "num_pages"};
    echo.advanced_options.host_device_socket_bindings = {
        HostDeviceSocketBinding{
            .host_device_socket_parameter_name = HostDeviceSocketParamName{"from_host"}, .accessor_name = "in"},
        HostDeviceSocketBinding{
            .host_device_socket_parameter_name = HostDeviceSocketParamName{"to_host"}, .accessor_name = "out"}};
    ProgramSpec spec{
        .name = "metal2_host_device_socket",
        .kernels = {echo},
        .work_units = {
            WorkUnitSpec{.name = "echo", .kernels = {KernelSpecName{"echo"}}, .target_nodes = kEndpoint.core_coord}}};
    spec.advanced_options.host_device_socket_parameters = {
        HostDeviceSocketParameter{
            .unique_id = HostDeviceSocketParamName{"from_host"},
            .type = HostDeviceSocketParameter::H2D{H2DMode::HOST_PUSH}},
        HostDeviceSocketParameter{
            .unique_id = HostDeviceSocketParamName{"to_host"}, .type = HostDeviceSocketParameter::D2H{}}};
    return spec;
}

// The echo kernel's named args. No socket arguments.
ProgramRunArgs MakeEchoRunArgsForTest() {
    ProgramRunArgs args;
    args.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
        .kernel = KernelSpecName{"echo"},
        .common_runtime_arg_values = {{"page_size", kPageSize}, {"num_pages", kNumPages}}}};
    return args;
}

std::vector<uint32_t> PatternForTest() {
    std::vector<uint32_t> pattern(kFifoSize / sizeof(uint32_t));
    std::iota(pattern.begin(), pattern.end(), 1u);
    return pattern;
}

// Writes PatternForTest() to `from_host` and returns the same quantity of data read from `to_host`.
std::vector<uint32_t> WritePatternAndReadEchoForTest(H2DSocket& from_host, D2HSocket& to_host) {
    std::vector<uint32_t> sent = PatternForTest();
    std::vector<uint32_t> received(sent.size());
    from_host.set_page_size(kPageSize);
    to_host.set_page_size(kPageSize);
    from_host.write(sent.data(), kNumPages);
    to_host.read(received.data(), kNumPages);
    return received;
}

Program& OnlyProgramForTest(MeshWorkload& workload) { return workload.get_programs().begin()->second; }

TEST_F(HostDeviceSocketMetal2Test, KernelEchoesHostDataThroughSocketsFromRunArgs) {
    // A kernel that gets an H2DSocket and a D2HSocket from the run args returns the host's data to the host.
    std::shared_ptr<MeshDevice> device = devices_.at(0);
    H2DSocket from_host(device, kEndpoint, BufferType::L1, kFifoSize, H2DMode::HOST_PUSH);
    D2HSocket to_host(device, kEndpoint, kFifoSize);
    ProgramRunArgs run_args = MakeEchoRunArgsForTest();
    run_args.advanced_options.host_device_socket_args = {
        {HostDeviceSocketParamName{"from_host"}, std::cref(from_host)},
        {HostDeviceSocketParamName{"to_host"}, std::cref(to_host)}};
    MeshWorkload workload(*device, MakeEchoSpecForTest());
    OnlyProgramForTest(workload).set_program_run_args(run_args);
    distributed::EnqueueMeshWorkload(device->mesh_command_queue(0), workload, /*blocking=*/false);
    std::vector<uint32_t> echo = WritePatternAndReadEchoForTest(from_host, to_host);
    distributed::Finish(device->mesh_command_queue(0));
    EXPECT_EQ(echo, PatternForTest());
}

TEST_F(HostDeviceSocketMetal2Test, SocketFromConnectorFails) {
    // set_program_run_args rejects a connector socket: it has no MeshDevice, so a Program cannot use it.
    std::shared_ptr<MeshDevice> device = devices_.at(0);
    D2HSocket to_host(device, kEndpoint, kFifoSize);
    H2DSocket owner(device, kEndpoint, BufferType::L1, kFifoSize, H2DMode::HOST_PUSH);
    std::unique_ptr<H2DSocket> connector = H2DSocket::connect_from_descriptor(owner.populate_descriptor());
    ProgramRunArgs run_args = MakeEchoRunArgsForTest();
    run_args.advanced_options.host_device_socket_args = {
        {HostDeviceSocketParamName{"from_host"}, std::cref(*connector)},
        {HostDeviceSocketParamName{"to_host"}, std::cref(to_host)}};
    MeshWorkload workload(*device, MakeEchoSpecForTest());
    EXPECT_THAT(
        [&] { OnlyProgramForTest(workload).set_program_run_args(run_args); },
        ThrowsMessage<std::runtime_error>(HasSubstr("supplies a connector to a socket of another process")));
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace
}  // namespace tt::tt_metal
